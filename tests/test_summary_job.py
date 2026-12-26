"""summary_job 模块的离线测试（本地 http.server 桩，不访问外网，用假密钥）。

覆盖（docs/架构与逻辑.md §6 / §7 / §8 / §10）：
- ``parse_summary_response``：dict 直通、```json 围栏 + 前后废话、整体不是对象、
  垃圾 / 半截 JSON 都抛 ``SummaryRunnerError(kind="parse")``；
- ``validate_summary_result``：非逐字事实丢弃、编造来源段剔除 / 整条丢弃、
  受保护条目改回 keep、缺裁定补 keep、覆盖检查与 complete 以实际为准、
  超长条目截断、非法 kind/status 兜底、superseded 指向校验、dropped 缺理由、
  未提名条目改写忽略、字段全缺的安全默认值；
- ``HTTPSummaryRunner``：正常响应与用量逐次累加、截断（finish_reason=length）、
  content 为空、超时（假服务睡过客户端 timeout）、500 一次后成功（重试生效、
  假 sleep）、429 重试耗尽、401 只发一次且异常不带密钥、响应体非 JSON、
  content 非 JSON、请求体契约（无 thinking、extra_body 平铺、user 原样发送、
  Authorization 头格式、去掉 base_url 末尾斜杠）。
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from autocondense.summary_job import (
    HTTPSummaryRunner,
    parse_summary_response,
    validate_summary_result,
)
from autocondense.summarize import SummaryRunnerError

FAKE_KEY = "sk-fake-test-key"  # 假密钥，只用于断言 Authorization 头的形状


# ----------------------------------------------------------------------
# 本地假服务：OpenAI Chat Completions 形态，按 steps 顺序回放
# ----------------------------------------------------------------------
class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        pass  # 客户端超时断开是预期内的，别把栈回溯刷进测试输出


class _FakeServer:
    """每步一个 dict：

    - ``{"content": dict|str|None}``：HTTP 200，模型返回的 content；
    - ``{"status": 500|429|401|403, "body": "..."}``：HTTP 错误；
    - ``{"raw": "..."}``：HTTP 200 但响应体不是 JSON；
    - ``{"sleep": 秒}``：先睡再返回（配合更小的客户端超时模拟超时）；
    - 可覆写 ``finish_reason`` / ``usage``。
    步骤用尽后按最后一步循环。``requests`` 记录收到的路径、Authorization 与请求体。
    """

    def __init__(self, steps: list[dict]) -> None:
        self.steps = [dict(s) for s in steps]
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._idx = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0) or 0)
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                with outer._lock:
                    step = outer.steps[min(outer._idx, len(outer.steps) - 1)]
                    outer._idx += 1
                    outer.requests.append(
                        {"path": self.path, "auth": self.headers.get("Authorization", ""), "body": body}
                    )
                sleep_for = float(step.get("sleep", 0.0))
                if sleep_for > 0:
                    time.sleep(sleep_for)
                status = int(step.get("status", 200))
                if status != 200:
                    payload = json.dumps({"error": {"message": step.get("body", "boom")}}, ensure_ascii=False).encode("utf-8")
                elif "raw" in step:
                    payload = step["raw"].encode("utf-8")
                else:
                    content = step.get("content", {})
                    if isinstance(content, (dict, list)):
                        content = json.dumps(content, ensure_ascii=False)
                    usage = step.get(
                        "usage",
                        {
                            "prompt_tokens": 11,
                            "completion_tokens": 22,
                            "completion_tokens_details": {"reasoning_tokens": 7},
                        },
                    )
                    chat = {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": step.get("finish_reason", "stop"),
                            }
                        ],
                        "usage": usage,
                    }
                    payload = json.dumps(chat, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = _QuietServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture()
def fake_server():
    server = _FakeServer([{"content": {"items": [], "facts": []}}])
    yield server
    server.close()


def _make_runner(server: _FakeServer, **kw) -> HTTPSummaryRunner:
    # 默认用假 sleep（不真等），要测退避序列的用例自己传 sleep 收集
    kw.setdefault("retries", 2)
    kw.setdefault("backoff", 2.0)
    kw.setdefault("sleep", lambda _s: None)
    return HTTPSummaryRunner(server.url, FAKE_KEY, "test-model", **kw)


# ----------------------------------------------------------------------
# 校验器用的任务与段夹具（结构与 engine._build_summary_job 一致）
# ----------------------------------------------------------------------
_SEGMENTS = [
    {"seg_id": "s004", "turn": 4, "user_messages": ["把登录改成手机号验证码登录，密码登录下线"], "text": "段 4 原文"},
    {"seg_id": "s005", "turn": 5, "user_messages": ["订单号 A-1024 的物流到哪了"], "text": "段 5 原文"},
]


def _make_job(**context_over) -> dict:
    request_user = {
        "plan": {"reason": "soft_watermark", "pressure": 0.74, "segments_to_fold": ["s004", "s005"]},
        "current_items": [
            {"id": "i0001", "kind": "done", "text": "用 pnpm 安装依赖", "source_seg_ids": ["s001"]},
            {"id": "i0002", "kind": "files", "text": "配置在 config/app.py", "source_seg_ids": ["s002"]},
            {"id": "i0003", "kind": "open", "text": "是否支持批量导入", "source_seg_ids": ["s003"]},
        ],
        "segments": _SEGMENTS,
    }
    context = {
        "seg_ids": ["s004", "s005"],
        "base_blob_version": 3,
        "nominee_ids": ["i0002", "i0003"],
        "protected_ids": ["i0003"],
        "reason": "soft_watermark",
    }
    context.update(context_over)
    return {
        "job_id": "j-000001",
        "state": "pending",
        "request": {"system": "系统提示词", "user": json.dumps(request_user, ensure_ascii=False)},
        "context": context,
        "batch": {"index": 0, "total": 1},
    }


def _good_result() -> dict:
    """一份能通过全部验收的响应：覆盖两个段，裁定 i0002 被 n1 取代。"""
    return {
        "items": [
            {
                "id": "n1",
                "kind": "done",
                "text": "登录改造定为手机号验证码，密码登录下线",
                "source_seg_ids": ["s004"],
                "status": "keep",
                "superseded_by": None,
                "reason": "",
            },
            {"id": "i0002", "status": "superseded", "superseded_by": "n1", "reason": "路径已过时"},
        ],
        "facts": [{"text": "订单号 A-1024 的物流到哪了", "source_seg_id": "s005", "kind": "fact"}],
        "state_delta": {"goal": "改造登录", "task_progress": ["方案已定"], "next_step": "等待物流答复"},
        "coverage": {"seg_ids": ["s004", "s005"], "complete": True},
    }


# ----------------------------------------------------------------------
# parse_summary_response
# ----------------------------------------------------------------------
def test_parse_passthrough_dict():
    obj = {"items": []}
    assert parse_summary_response(obj) is obj


def test_parse_fence_and_chatter():
    raw = (
        "好的，以下是压缩结果：\n```json\n"
        + json.dumps({"items": [{"id": "n1"}]}, ensure_ascii=False)
        + "\n```\n以上请查收。"
    )
    assert parse_summary_response(raw) == {"items": [{"id": "n1"}]}
    # 没有围栏、前后带废话也要能取到第一个配平的对象
    assert parse_summary_response('结果 {"a": "含}花括号\\" 的串", "b": 1} 完毕') == {
        "a": '含}花括号" 的串',
        "b": 1,
    }


def test_parse_failures_raise_parse_error():
    for bad in ("完全没有 JSON", "[1, 2, 3]", '{"broken": [1,', "null", 123, None):
        with pytest.raises(SummaryRunnerError) as exc_info:
            parse_summary_response(bad)
        assert exc_info.value.kind == "parse"
    # 整体是合法 JSON 但不是对象（数组）也算 parse 失败
    with pytest.raises(SummaryRunnerError) as exc_info:
        parse_summary_response('[{"a": 1}]')
    assert exc_info.value.kind == "parse"


# ----------------------------------------------------------------------
# validate_summary_result
# ----------------------------------------------------------------------
def test_validate_drops_non_verbatim_fact():
    result = _good_result()
    result["facts"].append({"text": "用户要求改成手机号登录", "source_seg_id": "s004", "kind": "fact"})
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    # 转述句不是任何用户消息的逐字子串，丢弃；逐字的那条保留
    assert [f["text"] for f in normalized["facts"]] == ["订单号 A-1024 的物流到哪了"]
    assert any("逐字子串" in i for i in issues)


def test_validate_filters_fabricated_source_seg_ids():
    result = _good_result()
    result["items"].insert(
        0,
        {
            "id": "n2",
            "kind": "wip",
            "text": "在查物流",
            "source_seg_ids": ["s005", "s999"],
            "status": "keep",
            "superseded_by": None,
            "reason": "",
        },
    )
    result["items"].append(
        {
            "id": "n3",
            "kind": "wip",
            "text": "整条编造",
            "source_seg_ids": ["s888"],
            "status": "keep",
            "superseded_by": None,
            "reason": "",
        }
    )
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    by_id = {item["id"]: item for item in normalized["items"]}
    # 部分编造：非法来源段剔除，条目保留
    assert by_id["n2"]["source_seg_ids"] == ["s005"]
    assert any("s999" in i for i in issues)
    # 全部编造：剔除后为空，整条丢弃
    assert "n3" not in by_id
    assert any("n3" in i and "丢弃" in i for i in issues)


def test_validate_ignores_ruling_for_unnominated_protected_item():
    """受保护条目不进提名清单（引擎保证提名与受保护互斥，docs/架构与逻辑.md §7）：
    它不在 nominee_ids 里时，模型对它的裁定按「未提名条目的改写」忽略——受保护
    靠这条机制保证，validate 不对 protected_ids 做特判（特判分支已删：引擎构造的
    任务里 nominee_ids 与 protected_ids 永不相交）。"""
    job = _make_job(nominee_ids=["i0002"])  # i0003 仍在 protected_ids 里但没被提名
    result = _good_result()
    result["items"].append({"id": "i0003", "status": "dropped", "reason": "没人再问了"})
    normalized, issues = validate_summary_result(job, result, segments=_SEGMENTS)
    ids = [r["id"] for r in normalized["items"]]
    assert "i0003" not in ids
    assert normalized["ignored_rulings"] == 1
    assert any("未被提名" in i for i in issues)


def test_validate_missing_ruling_defaults_to_keep():
    result = _good_result()
    # i0003（受保护）没给裁定
    result["items"] = [r for r in result["items"] if r["id"] != "i0002"]
    result["items"].append({"id": "i0002", "status": "superseded", "superseded_by": "n1", "reason": "已取代"})
    normalized, _issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    rulings = {r["id"]: r for r in normalized["items"] if str(r["id"]).startswith("i")}
    assert rulings["i0002"]["status"] == "superseded"
    assert rulings["i0003"]["status"] == "keep"  # 缺裁定按保留（docs/架构与逻辑.md §7）
    # 裁定条目带上了旧条目自身信息，引擎合并时不必再查 blob
    assert rulings["i0002"]["kind"] == "files"
    assert rulings["i0002"]["text"] == "配置在 config/app.py"
    assert rulings["i0003"]["kind"] == "open"


def test_validate_coverage_uses_actual_not_claimed():
    result = _good_result()
    del result["facts"][:]  # s005 只剩模型口头声称的覆盖
    result["coverage"] = {"seg_ids": ["s004", "s005"], "complete": True}
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    assert normalized["covered_seg_ids"] == ["s004"]
    assert normalized["uncovered_seg_ids"] == ["s005"]
    assert normalized["complete"] is False
    assert normalized["coverage"] == {"seg_ids": ["s004"], "complete": False}
    assert any("coverage" in i or "覆盖" in i for i in issues)
    # 覆盖齐全且响应如实：complete 为真，不记问题
    full, issues_full = validate_summary_result(_make_job(), _good_result(), segments=_SEGMENTS)
    assert full["complete"] is True
    assert full["uncovered_seg_ids"] == []
    assert not any("覆盖" in i for i in issues_full)


def test_validate_truncates_overlong_item_text():
    result = _good_result()
    result["items"][0]["text"] = "长" * 120
    normalized, issues = validate_summary_result(
        _make_job(), result, segments=_SEGMENTS, blob_item_max_chars=50
    )
    item = next(r for r in normalized["items"] if r["id"] == "n1")
    assert len(item["text"]) == 50
    assert any("超长" in i for i in issues)


def test_validate_invalid_kind_status_and_superseded_target():
    result = _good_result()
    result["items"] = [
        {  # kind / status 都非法
            "id": "n1",
            "kind": "todo",
            "text": "在改造登录",
            "source_seg_ids": ["s004"],
            "status": "removed",
            "superseded_by": None,
            "reason": "",
        },
        {  # superseded 指向不存在的条目
            "id": "n2",
            "kind": "open",
            "text": "还差物流答复",
            "source_seg_ids": ["s005"],
            "status": "superseded",
            "superseded_by": "n9",
            "reason": "",
        },
        {  # dropped 缺理由
            "id": "i0002",
            "status": "dropped",
            "reason": "",
        },
    ]
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    by_id = {item["id"]: item for item in normalized["items"]}
    assert by_id["n1"]["kind"] == "done"
    assert by_id["n1"]["status"] == "keep"
    assert by_id["n2"]["status"] == "keep"
    assert by_id["n2"]["superseded_by"] is None
    assert by_id["i0002"]["status"] == "dropped"
    assert by_id["i0002"]["reason"]  # 补了默认理由
    assert len(issues) >= 4


def test_validate_ignores_unnominated_rewrite_and_empty_text():
    result = _good_result()
    result["items"] = [
        {  # i0001 在 current_items 里但没被提名：改写一律忽略
            "id": "i0001",
            "kind": "done",
            "text": "被模型擅自改写",
            "source_seg_ids": ["s004"],
            "status": "keep",
            "superseded_by": None,
            "reason": "",
        },
        {  # 新条目文本为空：整条丢弃
            "id": "n9",
            "kind": "done",
            "text": "   ",
            "source_seg_ids": ["s004"],
            "status": "keep",
            "superseded_by": None,
            "reason": "",
        },
    ]
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    # 响应里的两条全被处理掉，只剩被提名但缺裁定的 i0002 / i0003 的 keep 裁定
    assert [r["id"] for r in normalized["items"]] == ["i0002", "i0003"]
    assert all(r["status"] == "keep" for r in normalized["items"])
    assert any("未被提名" in i for i in issues)
    assert any("文本为空" in i for i in issues)


def test_validate_empty_result_gets_safe_defaults():
    normalized, issues = validate_summary_result(_make_job(), {}, segments=_SEGMENTS)
    # 新条目 / 事实全空；被提名但缺裁定的条目按 keep 补成显式裁定（docs/架构与逻辑.md §7）
    assert [(r["id"], r["status"]) for r in normalized["items"]] == [("i0002", "keep"), ("i0003", "keep")]
    assert normalized["facts"] == []
    assert normalized["state_delta"]["goal"] == ""
    assert normalized["uncovered_seg_ids"] == ["s004", "s005"]
    assert normalized["complete"] is False
    assert issues == []  # 字段缺失给安全默认值，不记问题
    assert normalized["ignored_rulings"] == 0


# ----------------------------------------------------------------------
# 裁定四字段契约（docs/架构与逻辑.md §6.3 / §7）：缺 text/kind/来源段从已有条目继承
# ----------------------------------------------------------------------
def test_validate_ruling_without_text_kind_inherits_from_current_items():
    result = _good_result()
    result["items"] = [r for r in result["items"] if r["id"] != "i0002"]
    # 裁定只有四个字段：id / status / superseded_by / reason
    result["items"].append({"id": "i0002", "status": "dropped", "superseded_by": None, "reason": "已被取代"})
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    ruling = next(r for r in normalized["items"] if r["id"] == "i0002")
    assert ruling["status"] == "dropped"
    assert ruling["kind"] == "files"  # 从已有条目继承
    assert ruling["text"] == "配置在 config/app.py"
    assert ruling["source_seg_ids"] == ["s002"]
    assert issues == []  # 不按“缺字段的新条目”丢弃


def test_validate_new_item_missing_fields_still_dropped():
    result = _good_result()
    result["items"].append({"id": "n7", "kind": "done", "text": "没有来源段的新条目"})
    result["items"].append({"id": "n8", "source_seg_ids": ["s004"], "status": "keep"})
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    ids = {r["id"] for r in normalized["items"]}
    assert "n7" not in ids and "n8" not in ids
    assert any("n7" in i and "来源段" in i for i in issues)
    assert any("n8" in i and "文本为空" in i for i in issues)
    assert normalized["ignored_rulings"] == 0  # 是残缺新条目，不是裁定回显


def test_validate_ignores_and_counts_non_nominee_rulings():
    result = _good_result()
    # 在 current_items 里但未被提名（旧格式任务）：改写忽略并计数
    result["items"].append({"id": "i0001", "status": "dropped", "superseded_by": None, "reason": "旧格式回显"})
    # 不在 current_items 里的 id（新契约下的回显形状）：忽略并计数
    result["items"].append({"id": "i0042", "status": "keep", "superseded_by": None, "reason": "回显"})
    normalized, issues = validate_summary_result(_make_job(), result, segments=_SEGMENTS)
    assert normalized["ignored_rulings"] == 2
    assert any("未被提名" in i for i in issues)
    assert any("不是本批被提名条目" in i for i in issues)
    ids = {r["id"] for r in normalized["items"]}
    assert "i0001" not in ids and "i0042" not in ids


def test_validate_superseded_by_rules():
    # 新契约请求形状：current_items 只含被提名条目（i0001 不在其中）
    job_nf = _make_job()
    user = json.loads(job_nf["request"]["user"])
    user["current_items"] = [it for it in user["current_items"] if it["id"] != "i0001"]
    job_nf["request"]["user"] = json.dumps(user, ensure_ascii=False)
    result = _good_result()
    result["items"] = [r for r in result["items"] if r["id"] != "i0002"]
    # superseded_by 指向不在 current_items 里的已有条目：不合法，改回 keep
    result["items"].append({"id": "i0002", "status": "superseded", "superseded_by": "i0001", "reason": "被已有条目取代"})
    normalized, issues = validate_summary_result(job_nf, result, segments=_SEGMENTS)
    ruling = next(r for r in normalized["items"] if r["id"] == "i0002")
    assert ruling["status"] == "keep"
    assert ruling["superseded_by"] is None
    assert any("superseded_by" in i for i in issues)
    # 正确表达「被已有的其他条目取代」：dropped + reason，验收干净通过
    result2 = _good_result()
    result2["items"] = [r for r in result2["items"] if r["id"] != "i0002"]
    result2["items"].append({"id": "i0002", "status": "dropped", "superseded_by": None, "reason": "被已有条目 i0001 取代"})
    normalized2, issues2 = validate_summary_result(_make_job(), result2, segments=_SEGMENTS)
    ruling2 = next(r for r in normalized2["items"] if r["id"] == "i0002")
    assert ruling2["status"] == "dropped"
    assert issues2 == []
    # 指向另一个被提名条目（在 current_items 里）：合法，保留 superseded
    result3 = _good_result()
    result3["items"] = [r for r in result3["items"] if r["id"] != "i0002"]
    result3["items"].append({"id": "i0002", "status": "superseded", "superseded_by": "i0003", "reason": "并入未决项"})
    normalized3, issues3 = validate_summary_result(_make_job(), result3, segments=_SEGMENTS)
    ruling3 = next(r for r in normalized3["items"] if r["id"] == "i0002")
    assert ruling3["status"] == "superseded"
    assert ruling3["superseded_by"] == "i0003"
    assert issues3 == []


# ----------------------------------------------------------------------
# 解析失败的诊断线索（docs/架构与逻辑.md §8）：SummaryRunnerError.detail
# ----------------------------------------------------------------------
def test_parse_failure_detail_carries_head_and_length():
    raw = "前缀废话\n" + "x" * 300
    with pytest.raises(SummaryRunnerError) as exc_info:
        parse_summary_response(raw)
    assert exc_info.value.kind == "parse"
    detail = exc_info.value.detail
    assert f"原始长度={len(raw)}" in detail
    assert "xxxx" in detail
    # str(exc) 压成一行：换行被折叠
    assert "\n" not in str(exc_info.value)
    assert str(exc_info.value).startswith("[parse]")


def test_summary_runner_error_detail_default_empty():
    err = SummaryRunnerError("timeout", "boom")
    assert err.detail == ""
    assert str(err) == "[timeout] boom"
    assert "boom" in str(err)


# ----------------------------------------------------------------------
# HTTPSummaryRunner（本地假服务）
# ----------------------------------------------------------------------
def test_runner_ok_and_usage_accumulates(fake_server):
    fake_server.steps = [{"content": {"items": [{"id": "n1"}], "facts": []}}]
    runner = _make_runner(fake_server)
    job = _make_job()
    result = runner(job)
    assert result == {"items": [{"id": "n1"}], "facts": []}
    assert runner.usage == {
        "prompt_tokens": 11,
        "completion_tokens": 22,
        "reasoning_tokens": 7,
        "calls": 1,
        "retries_used": 0,
    }
    assert runner.last_finish_reason == "stop"
    assert runner.last_http_status == 200
    # 第二次调用逐次累加
    runner(job)
    assert runner.usage["calls"] == 2
    assert runner.usage["prompt_tokens"] == 22
    assert fake_server.requests[0]["path"] == "/v1/chat/completions"


def test_runner_content_with_fence_and_chatter(fake_server):
    body = json.dumps({"items": [], "facts": []}, ensure_ascii=False)
    fake_server.steps = [{"content": f"```json\n{body}\n```\n以上。"}]
    runner = _make_runner(fake_server)
    assert runner(_make_job()) == {"items": [], "facts": []}


def test_runner_truncated_on_finish_reason_length(fake_server):
    fake_server.steps = [{"content": '{"items": [', "finish_reason": "length"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "truncated"
    assert runner.last_finish_reason == "length"


def test_runner_timeout(fake_server):
    fake_server.steps = [{"sleep": 1.0, "content": {}}]
    runner = _make_runner(fake_server, timeout=0.5, retries=0)
    start = time.monotonic()
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "timeout"
    assert runner.last_http_status == 0
    assert time.monotonic() - start < 5  # 0.5 秒超时生效，没有干等 1 秒的响应


def test_runner_retries_500_then_succeeds(fake_server):
    fake_server.steps = [{"status": 500, "body": "server boom"}, {"content": {"items": []}}]
    sleeps: list[float] = []
    runner = _make_runner(fake_server, retries=2, backoff=2.0, sleep=sleeps.append)
    assert runner(_make_job()) == {"items": []}
    assert len(fake_server.requests) == 2  # 失败一次后重试成功
    assert sleeps == [2.0]  # 第 1 次重试等 backoff
    assert runner.usage["calls"] == 1
    assert runner.usage["retries_used"] == 1


def test_runner_429_exhausts_retries(fake_server):
    fake_server.steps = [{"status": 429, "body": "rate limited"}]
    sleeps: list[float] = []
    runner = _make_runner(fake_server, retries=2, backoff=2.0, sleep=sleeps.append)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "http"
    assert len(fake_server.requests) == 3  # 初始 1 次 + 重试 2 次
    assert sleeps == [2.0, 4.0]  # 指数退避
    assert runner.usage["retries_used"] == 2


def test_runner_401_auth_no_retry(fake_server):
    fake_server.steps = [{"status": 401, "body": "invalid api key"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "auth"
    assert len(fake_server.requests) == 1  # 鉴权失败不重试
    assert runner.usage["retries_used"] == 0
    # 异常文本与 repr 都不带密钥、不带请求体
    assert FAKE_KEY not in str(exc_info.value)
    assert FAKE_KEY not in repr(runner)
    assert '"messages"' not in str(exc_info.value)


def test_runner_empty_content_truncated(fake_server):
    fake_server.steps = [{"content": ""}, {"content": None}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "truncated"
    with pytest.raises(SummaryRunnerError) as exc_info2:
        runner(_make_job())  # 第二步：content 为 null 同样算截断
    assert exc_info2.value.kind == "truncated"


def test_runner_bad_json_content_parse_error(fake_server):
    fake_server.steps = [{"content": "这不是 JSON {oops"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "parse"


def test_runner_bad_http_body_parse_error(fake_server):
    fake_server.steps = [{"raw": "<html>gateway error</html>"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "parse"


def test_runner_truncated_detail_has_finish_reason_and_length(fake_server):
    fake_server.steps = [{"content": '{"items": [', "finish_reason": "length"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "truncated"
    assert "finish_reason=length" in exc_info.value.detail
    assert "原始长度=11" in exc_info.value.detail
    assert "\n" not in str(exc_info.value)


def test_runner_parse_error_detail_includes_finish_reason(fake_server):
    fake_server.steps = [{"content": "这不是 JSON {oops"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "parse"
    assert "这不是 JSON" in exc_info.value.detail
    assert "原始长度=" in exc_info.value.detail
    assert "finish_reason=stop" in exc_info.value.detail  # 拿得到就带上


def test_runner_bad_http_body_detail(fake_server):
    fake_server.steps = [{"raw": "<html>gateway error</html>"}]
    runner = _make_runner(fake_server)
    with pytest.raises(SummaryRunnerError) as exc_info:
        runner(_make_job())
    assert exc_info.value.kind == "parse"
    assert "gateway error" in exc_info.value.detail
    assert "原始长度=" in exc_info.value.detail
    assert "HTTP 状态=200" in exc_info.value.detail


def test_runner_request_contract(fake_server):
    fake_server.steps = [{"content": {}}]
    runner = _make_runner(
        fake_server,
        max_tokens=1234,
        extra_body={"reasoning_effort": "low", "temperature": 0, "thinking": {"type": "disabled"}},
    )
    job = _make_job()
    user_raw = job["request"]["user"]
    assert runner(job) == {}
    sent = fake_server.requests[0]["body"]
    # 硬约定：不发送 thinking；extra_body 平铺，不出现嵌套
    assert "thinking" not in sent
    assert sent["reasoning_effort"] == "low"
    assert sent["temperature"] == 0
    assert "extra_body" not in sent
    # request.user 是序列化好的 JSON 字符串，原样作为 user 消息内容
    assert sent["messages"] == [
        {"role": "system", "content": "系统提示词"},
        {"role": "user", "content": user_raw},
    ]
    assert sent["model"] == "test-model"
    assert sent["max_tokens"] == 1234
    assert sent["stream"] is False
    assert fake_server.requests[0]["auth"] == f"Bearer {FAKE_KEY}"
    # base_url 末尾斜杠被去掉（runner 建在 server.url + "/" 上）
    assert fake_server.requests[0]["path"] == "/v1/chat/completions"
