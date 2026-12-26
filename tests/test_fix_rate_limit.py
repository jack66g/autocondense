"""限流错误码（HTTP 429 + 智谱 error.code=1302/1305）修复的回归测试。

背景（真实事故）：真实模型评测跑到一半，智谱服务端返回 HTTP 429 +
``{"error":{"code":"1302","message":"您的账户已达到速率限制，请您控制请求频率"}}``。
旧分类把 1302 归入额度类（quota），引擎对 auth / quota 失败把**整个会话**记为
「模型不可用」、之后不再发任何请求——一次瞬时限流之后，该会话全程只剩规则压缩，
模型再也不参与；评测架故障注入的 http_429 模式当时响应体没有 error.code，测试没抓到。

官方口径（https://docs.bigmodel.cn/cn/api/api-code）：
- 速率限制类（瞬时，退避重试可恢复）：1302（账户达到速率限制）、1305（模型访问量过大）；
- 欠费 / 用量上限 / 套餐类（重试无意义 → 记「模型不可用」）：1113 欠费、1308 用量上限、
  1309 套餐到期、1310 每周/每月使用上限、1311 套餐未开放该模型、1313 公平使用限频、
  1314 企业套餐失效、1315 API Key 仅限特定场景、1316–1321 5 小时 / 7 天使用上限及组合；
- 鉴权类：1000、1001、1002、1003、1005（官方表里没有 1002，保留无害）；官方表里
  **不存在** 1303（已从分类表删掉）。
HTTP 429 既可能是速率限制（1302）也可能是欠费（1113），必须按响应体 error.code 区分，
不能只看状态码。

覆盖（全部本地假服务 / monkeypatch urlopen，零外网，sleep 注入为记录函数）：
- 429 + 1302：退避重试后成功、retries_used 与 sleep 次数如实；重试用尽抛
  ``SummaryRunnerError(kind="http")``（**不是** quota）；1305 同口径；
- 429 + 1113（欠费）：立即抛 quota，零重试零退避；429 + 无 error.code 沿用瞬时重试；
- HTTP 200 + ``error.code=1302``：与 429 同口径退避重试后成功；200 + ``error.code=1310``
  立即 quota；
- 引擎级回归（事故本身）：限流失败的 ``submit_summary_result`` 返回 ``failed`` 而非
  ``unavailable``、会话 ``model_unavailable`` 为空、后续任务继续调用模型且成功结果以
  ``origin="llm"`` 写入；对照组 429/1113 → ``unavailable``、之后不再发请求；
- 引擎与评测架两个模块的 ``_error_kind_for_code`` 分类口径一致。

runner 级用例 monkeypatch ``urllib.request.urlopen``（确定性、无套接字）；引擎级用例起
本地 ``ThreadingHTTPServer``（127.0.0.1 随机端口）。不包含任何真实凭证。
"""
from __future__ import annotations

import io
import json
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autocondense import CondenseEngine, Config  # noqa: E402
from autocondense.summary_job import HTTPSummaryRunner, _error_kind_for_code  # noqa: E402
from autocondense.summarize import SummaryRunnerError  # noqa: E402
import eval.llm as eval_llm  # noqa: E402

_RETRY_BACKOFF = [1.5, 2.25]  # 现有退避节奏：backoff**1, backoff**2（不得为提速改动）


# ---------------------------------------------------------------------------
# runner 级：脚本化假 urlopen（逐次弹出 status + body；记录请求数）
# ---------------------------------------------------------------------------
class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def getcode(self):
        return 200


class _ScriptedHTTP:
    """按脚本逐次返回的假 ``urlopen``：每步 ``(status, body_dict_or_str)``。"""

    def __init__(self, steps: list[tuple[int, object]]):
        self.steps = list(steps)
        self.requests = 0

    def __call__(self, req, timeout=None):
        self.requests += 1
        assert self.steps, "脚本用尽：请求次数超出预期"
        status, body = self.steps.pop(0)
        data = body.encode("utf-8") if isinstance(body, str) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        if status >= 400:
            raise urllib.error.HTTPError("http://x", status, "err", {}, io.BytesIO(data))
        return _Resp(data)


def _error_body(code: int, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


_ZHIPU_429_1302 = {"code": 1302, "message": "您的账户已达到速率限制，请您控制请求频率"}
_ZHIPU_429_1305 = {"code": 1305, "message": "当前模型访问量过大，请稍后再试"}

_OK_CONTENT = {
    "items": [],
    "facts": [],
    "state_delta": {},
    "coverage": {"seg_ids": ["s001"], "complete": True},
}
_OK_BODY = {
    "id": "x",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": json.dumps(_OK_CONTENT, ensure_ascii=False)},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


def _make_runner(monkeypatch, steps, *, retries=2, sleeps: list[float] | None = None) -> tuple[HTTPSummaryRunner, _ScriptedHTTP]:
    fake = _ScriptedHTTP(steps)
    monkeypatch.setattr("autocondense.summary_job.urllib.request.urlopen", fake)
    runner = HTTPSummaryRunner(
        "http://x",
        "test-key",
        "test-model",
        retries=retries,
        sleep=(lambda s: sleeps.append(s)) if sleeps is not None else (lambda s: None),
    )
    return runner, fake


# 1. 429 + code 1302：前两次 429、第三次合法 completion → 成功，重试与退避如实记账
def test_429_1302_retries_then_success(monkeypatch):
    sleeps: list[float] = []
    runner, fake = _make_runner(
        monkeypatch,
        [
            (429, _error_body(**_ZHIPU_429_1302)),
            (429, _error_body(**_ZHIPU_429_1302)),
            (200, _OK_BODY),
        ],
        sleeps=sleeps,
    )
    answer = runner({"request": {"system": "s", "user": "{}"}})
    assert answer["items"] == [] and answer["coverage"]["complete"] is True
    assert fake.requests == 3, f"应恰好发 3 次请求（2 次限流 + 1 次成功），实际 {fake.requests}"
    assert runner.usage["retries_used"] == 2, runner.usage
    assert sleeps == _RETRY_BACKOFF, f"退避节奏不得改动：{sleeps}"


# 2. 429 + code 1302 一直返回：重试用尽抛 SummaryRunnerError(kind="http")，不是 quota
@pytest.mark.parametrize("code", [1302, 1305])
def test_429_rate_limit_exhausts_retries_raises_http(monkeypatch, code):
    body = _error_body(code, "限流")
    runner, fake = _make_runner(monkeypatch, [(429, body)] * 5)
    with pytest.raises(SummaryRunnerError) as ei:
        runner({"request": {"system": "s", "user": "{}"}})
    assert ei.value.kind == "http", ei.value
    assert "quota" not in ei.value.kind
    assert "HTTP 429" in str(ei.value)
    # 重试次数恰等于 retries：3 次请求（初试 + 2 重试），不多打
    assert fake.requests == 3, fake.requests
    assert runner.usage["retries_used"] == 2


# 3. 429 + code 1305：与 1302 同口径——重试后成功
def test_429_1305_retries_then_success(monkeypatch):
    sleeps: list[float] = []
    runner, fake = _make_runner(
        monkeypatch,
        [(429, _error_body(**_ZHIPU_429_1305)), (200, _OK_BODY)],
        sleeps=sleeps,
    )
    answer = runner({"request": {"system": "s", "user": "{}"}})
    assert answer["coverage"]["complete"] is True
    assert fake.requests == 2
    assert runner.usage["retries_used"] == 1
    assert sleeps == [1.5], sleeps


# 4. 429 + code 1113（欠费）：立即抛 quota，零重试、零退避
def test_429_1113_quota_raises_immediately(monkeypatch):
    sleeps: list[float] = []
    runner, fake = _make_runner(
        monkeypatch,
        [(429, _error_body(1113, "您的账户已欠费"))],
        sleeps=sleeps,
    )
    with pytest.raises(SummaryRunnerError) as ei:
        runner({"request": {"system": "s", "user": "{}"}})
    assert ei.value.kind == "quota", ei.value
    assert fake.requests == 1, "欠费不得重试"
    assert sleeps == [], "欠费不得退避等待"
    assert runner.usage["retries_used"] == 0


# 5. 429 + 无 error.code：钉住既有行为——按瞬时错误重试，用尽抛 http
def test_429_without_error_code_still_retries(monkeypatch):
    runner, fake = _make_runner(monkeypatch, [(429, {"error": {"message": "rate limited"}})] * 5)
    with pytest.raises(SummaryRunnerError) as ei:
        runner({"request": {"system": "s", "user": "{}"}})
    assert ei.value.kind == "http", ei.value
    assert fake.requests == 3, fake.requests


# 6. HTTP 200 + 响应体 error 对象：1302 与 429 同口径重试；1310 立即 quota
def test_http_200_error_body_rate_limit_retries_and_quota_raises(monkeypatch):
    sleeps: list[float] = []
    runner, fake = _make_runner(
        monkeypatch,
        [
            (200, _error_body(**_ZHIPU_429_1302)),
            (200, _error_body(**_ZHIPU_429_1302)),
            (200, _OK_BODY),
        ],
        sleeps=sleeps,
    )
    answer = runner({"request": {"system": "s", "user": "{}"}})
    assert answer["coverage"]["complete"] is True
    assert fake.requests == 3
    assert runner.usage["retries_used"] == 2
    assert sleeps == _RETRY_BACKOFF
    # 限流重试期间不做半截记账：只有成功那次计入 calls
    assert runner.usage["calls"] == 1

    runner_q, fake_q = _make_runner(monkeypatch, [(200, _error_body(1310, "您已达到每周/每月使用上限"))])
    with pytest.raises(SummaryRunnerError) as eq:
        runner_q({"request": {"system": "s", "user": "{}"}})
    assert eq.value.kind == "quota", eq.value
    assert fake_q.requests == 1
    assert runner_q.usage["retries_used"] == 0


# 7. 鉴权 / 额度口径不受本次改动影响（钉住）：401 直接触发验证；200+1005 鉴权；4xx+1310 quota 不重试
def test_auth_and_quota_paths_unchanged(monkeypatch):
    runner401, fake401 = _make_runner(monkeypatch, [(401, {"error": "unauthorized"})])
    with pytest.raises(SummaryRunnerError) as e1:
        runner401({"request": {"system": "s", "user": "{}"}})
    assert e1.value.kind == "auth"
    assert fake401.requests == 1

    runner_auth, _ = _make_runner(monkeypatch, [(200, _error_body(1005, "API Key 仅限特定场景"))])
    with pytest.raises(SummaryRunnerError) as e2:
        runner_auth({"request": {"system": "s", "user": "{}"}})
    assert e2.value.kind == "auth"

    runner_quota, fake_quota = _make_runner(monkeypatch, [(400, _error_body(1310, "您已达到每周/每月使用上限"))])
    with pytest.raises(SummaryRunnerError) as e3:
        runner_quota({"request": {"system": "s", "user": "{}"}})
    assert e3.value.kind == "quota"
    assert fake_quota.requests == 1


# 8. 两个模块分类口径一致（引擎 autocondense.summary_job 与评测架 eval.llm）
@pytest.mark.parametrize("code,expected", [(1302, "http"), (1305, "http"), (1113, "quota"), (1310, "quota"), (1005, "auth"), (None, "http"), (9999, "http")])
def test_error_kind_parity_between_modules(code, expected):
    for mod in (_error_kind_for_code, eval_llm._error_kind_for_code):
        assert mod(code) == expected, f"{mod.__module__} 对 {code!r} 应分类为 {expected}"
    assert _error_kind_for_code(code) == eval_llm._error_kind_for_code(code)
    # 两张表逐字一致（防止今后只改一处）
    import autocondense.summary_job as summary_job_mod

    assert set(summary_job_mod._AUTH_ERROR_CODES) == set(eval_llm._AUTH_ERROR_CODES)
    assert set(summary_job_mod._QUOTA_ERROR_CODES) == set(eval_llm._QUOTA_ERROR_CODES)
    assert set(summary_job_mod._RATE_LIMIT_ERROR_CODES) == set(eval_llm._RATE_LIMIT_ERROR_CODES)
    # 1303 官方错误码表里不存在，不得出现在任何分类集合里（按 http 处理）
    assert 1303 not in summary_job_mod._QUOTA_ERROR_CODES and 1303 not in eval_llm._QUOTA_ERROR_CODES
    assert _error_kind_for_code(1303) == "http" and eval_llm._error_kind_for_code(1303) == "http"


# ---------------------------------------------------------------------------
# 引擎级回归（事故本身）：真实引擎 + 真实 HTTPSummaryRunner + 本地假服务端
# ---------------------------------------------------------------------------
class _FakeZhipuServer:
    """本地假服务端：前 ``fail_first`` 个请求返回 429 + 指定 error.code，其后按请求构造合法摘要结果。

    ``code=1113``（欠费）时客户端不应重试，用大 ``fail_first`` 表达「一直返回」。
    """

    def __init__(self, *, fail_first: int = 3, status: int = 429, code: int = 1302, message: str = "您的账户已达到速率限制，请您控制请求频率"):
        self.requests = 0
        self._fail_first = int(fail_first)
        self._status = int(status)
        self._code = int(code)
        self._message = str(message)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {}
                outer.requests += 1
                if outer.requests <= outer._fail_first:
                    self._send_json(outer._status, {"error": {"code": outer._code, "message": outer._message}})
                    return
                self._send_json(200, _ok_completion_for(payload))

            def _send_json(self, status: int, obj: dict) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def _ok_completion_for(payload: dict) -> dict:
    """按请求里的 segments 构造合法摘要 completion（覆盖全部段，docs/架构与逻辑.md §6 契约）。"""
    user = payload.get("messages")[-1].get("content", "{}") if payload.get("messages") else "{}"
    try:
        doc = json.loads(user)
    except ValueError:
        doc = {}
    segments = doc.get("segments") if isinstance(doc, dict) else None
    if not isinstance(segments, list) or not segments:
        segments = [{"seg_id": "s001", "turn": 1, "user_messages": ["占位用户消息"], "text": "占位原文"}]
    items: list[dict] = []
    facts: list[dict] = []
    seg_ids: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        if not isinstance(seg, dict):
            continue
        seg_id = str(seg.get("seg_id") or f"s{idx:03d}")
        seg_ids.append(seg_id)
        users = [str(u) for u in seg.get("user_messages") or [] if str(u).strip()]
        head = users[0] if users else f"{seg_id} 的内容已并入摘要"
        items.append(
            {
                "id": f"n{idx:03d}",
                "kind": "done",
                "text": f"{head}（模型已确认完成）",
                "source_seg_ids": [seg_id],
                "status": "keep",
            }
        )
        if users:
            facts.append({"text": users[0][:12], "source_seg_id": seg_id, "kind": "fact"})
    content = {
        "items": items,
        "facts": facts,
        "state_delta": {"goal": "限流恢复", "task_progress": [], "next_step": "", "value_changes": [], "open_questions": [], "entities": []},
        "coverage": {"seg_ids": seg_ids, "complete": True},
    }
    return {
        "id": "rate-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content, ensure_ascii=False)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _filler(i: int) -> tuple[str, str]:
    """一轮普通杂项（带编号 / 路径 / 取值；各轮互不回指）。"""
    return (
        f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。",
        f"第{i}轮完成：已检查 src/m{i}.py，端口 {8000 + i}。修复 BUG_{i}，结果在 out_{i}.log。",
    )


_CFG = dict(usable_tokens=700, reserve_tokens=60, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=20)


def _run_jobs(engine, sid, runner) -> list[dict]:
    """宿主任务循环：取任务 → 真实 runner 执行 → 交结果（异常转 error 提交）。"""
    out = []
    for _ in range(60):
        job = engine.take_summary_job(sid)
        if job is None:
            break
        try:
            answer = runner(job)
            out.append(engine.submit_summary_result(sid, job["job_id"], answer))
        except Exception as exc:  # noqa: BLE001 - 与宿主一致：异常转 error 提交
            out.append(engine.submit_summary_result(sid, job["job_id"], None, error=str(exc)))
    return out


def _turn_until_job(engine, sid, runner, start: int, limit: int, msgs: list[dict] | None = None) -> tuple[int, list[dict], list[dict]]:
    """逐轮推 filler（累计完整历史），直到引擎生成摘要任务，返回 (轮数, submits, msgs)。

    宿主节奏与 tests/test_fix_summary_lifecycle.py 的 Host 一致：before_turn 收
    「截至本轮提示词的完整历史」，after_turn 收「含本轮回复的完整历史」。
    """
    if msgs is None:
        msgs = []
    submits: list[dict] = []
    turn = start
    for i in range(start, start + limit):
        turn = i
        user, assistant = _filler(i)
        msgs.append(make_msg(user))
        engine.before_turn(sid, user, msgs)
        msgs.append(make_msg(assistant, "assistant"))
        result = engine.after_turn(sid, msgs)
        if result.get("summary_job"):
            submits = _run_jobs(engine, sid, runner)
            break
    return turn, submits, msgs


def make_msg(text: str, role: str = "user") -> dict:
    return {"role": role, "content": text}


def test_engine_rate_limit_1302_fails_not_unavailable_then_recovers(tmp_path):
    """事故回归：429 + 1302 限流失败 → submit 记 failed（不是 unavailable），会话不标
    不可用，后续任务继续调用模型，成功结果以 origin="llm" 写入。"""
    sleeps: list[float] = []
    server = _FakeZhipuServer(fail_first=3, status=429, code=1302)
    try:
        runner = HTTPSummaryRunner(server.url, "test-key", "test-model", retries=2, timeout=10, sleep=sleeps.append)
        engine = CondenseEngine(tmp_path / "rl1302", Config(**_CFG), summary_runner=runner)
        sid = "rl1302"

        turn, submits, msgs = _turn_until_job(engine, sid, runner, start=1, limit=16)
        assert submits, "前置：应产生摘要任务"
        # 限流重试用尽：第一个任务的提交按普通失败处理（kind=http），不是 unavailable
        assert submits[0]["state"] == "failed", submits[0]
        assert submits[0]["reason"] == "http", submits[0]
        assert all(s["state"] != "unavailable" for s in submits), submits
        session = engine._store(sid).load_session()
        assert not str(session.get("model_unavailable") or ""), "限流失败不得把会话标为模型不可用"
        # 恰好初试 + 2 次重试 = 3 个请求，退避 2 次（1.5s / 2.25s 节奏）
        assert server.requests == 3, server.requests
        assert sleeps == _RETRY_BACKOFF, sleeps

        # 之后仍到软水位的任务继续调用模型：请求数增加，成功结果 origin="llm" 写入
        requests_before = server.requests
        turn2, submits2, _msgs = _turn_until_job(engine, sid, runner, start=turn + 1, limit=24, msgs=msgs)
        assert submits2, "限流恢复后应继续产生摘要任务并调用模型"
        assert server.requests > requests_before, "限流后模型应继续参与（假服务端请求计数应增加）"
        assert submits2[-1]["state"] == "done", submits2
        blob = engine._store(sid).load_blob()
        llm_items = [it for it in blob.get("items") or [] if it.get("origin") == "llm"]
        assert llm_items, "成功结果应以 origin=llm 写入摘要块"
    finally:
        server.close()


def test_engine_429_1113_quota_marks_unavailable_and_stops(tmp_path):
    """对照组：429 + 1113（欠费）→ 第一次提交即 unavailable、会话标记不可用、之后不再发请求。"""
    server = _FakeZhipuServer(fail_first=10**9, status=429, code=1113, message="您的账户已欠费")
    try:
        runner = HTTPSummaryRunner(server.url, "test-key", "test-model", retries=2, timeout=10, sleep=lambda s: None)
        engine = CondenseEngine(tmp_path / "rl1113", Config(**_CFG), summary_runner=runner)
        sid = "rl1113"

        _turn, submits, msgs = _turn_until_job(engine, sid, runner, start=1, limit=16)
        assert submits, "前置：应产生摘要任务"
        assert submits[0]["state"] == "unavailable", submits[0]
        assert submits[0]["reason"] == "quota", submits[0]
        assert str(engine._store(sid).load_session().get("model_unavailable") or "") == "quota"
        # 欠费零重试：只发 1 个请求
        assert server.requests == 1, server.requests

        # 标记不可用之后不再生成任务 → 假服务端请求数不再增加
        for i in range(20, 26):
            user, assistant = _filler(i)
            msgs.append(make_msg(user))
            engine.before_turn(sid, user, msgs)
            msgs.append(make_msg(assistant, "assistant"))
            engine.after_turn(sid, msgs)
        assert engine.take_summary_job(sid) is None, "标记不可用后不应再生成任务"
        assert server.requests == 1, "不可用之后不得再发任何请求"
    finally:
        server.close()
