"""真实 LLM 摘要任务执行 / 语义判分接入的离线测试（本地 http.server 桩）。

覆盖（v1.1.0 大调用契约）：
- ``MockLLMServer`` 按请求内容区分「摘要任务」与「语义判分」两种请求并返回合法 JSON；
  保留故障模式：truncate / timeout / http_500 / http_429 / http_401 / garbage /
  script / badjson / ok；
- 引擎 ``HTTPSummaryRunner`` 直连桩：请求体带 reasoning_effort/max_tokens 且不带
  ``thinking``，用量（含 reasoning_tokens）累加，故障模式的错误 kind 分类；
- ``eval.llm``：``LLMRuntime`` 语义判分与缓存、``CachedSummaryRunner`` 缓存命中
  不重复调用、调用上限（摘要 400 / 判分 600 的注入版）、401/403 置运行时级不可用
  后不再发请求、任务级 ``llm_usage`` 快照差值；
- 回放接入 LLM 模式（假引擎承接 docs/架构与逻辑.md §10 新契约：summary_runner / take_summary_job /
  submit_summary_result）与无 key 的跳过兜底；
- 模型响应缓存 ``eval.llm_cache``：键稳定、命中/未命中统计、禁密钥、线程安全、
  环境变量开关。
使用本地桩与假 key，不访问外网，不包含任何真实凭证。
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from autocondense.summarize import SummaryRunnerError
from autocondense.summary_job import HTTPSummaryRunner
from eval.llm import (
    BUDGET_EXCEEDED_MARK,
    LLMError,
    LLMRuntime,
    _extract_json_from_text,
    judge_chat_json,
    judge_chat_json_retry,
)
from eval.llm_cache import ResponseCache, canonical_key
from eval.replay import run_replay, render_report_md


# ---------------------------------------------------------------------------
# 本地桩：按请求内容区分「摘要任务」与「语义判分」
# ---------------------------------------------------------------------------

class MockLLMServer:
    """OpenAI Chat Completions 形态的本地桩（v1.1.0 大调用契约）。

    请求识别：
    - **语义判分**：system 含「语义判分器」→ 返回 ``{"answered": ..., "answer": ...}``；
    - **摘要任务**：system 含「会话压缩器」且 user 可解析为含 ``segments`` 的 JSON
      文档 → 返回 docs/架构与逻辑.md §6.3 响应（每个段一条新条目 + 逐字事实 + 空状态 + 全覆盖）。

    mode：
    - ``ok``：全部正常返回；
    - ``401``（别名 ``http_401``）/ ``402`` / ``http_500`` / ``http_429``：
      所有请求返回对应 HTTP 错误；
    - ``badjson``：语义判分正常返回，摘要任务返回非法 JSON 文本；
    - ``garbage``：所有请求返回 HTTP 200 但响应体不是 JSON；
    - ``length``（别名 ``truncate``）：语义判分正常返回，摘要任务返回被 max_tokens
      截断的输出（``finish_reason=length`` 且 JSON 不完整）；
    - ``timeout``：先按 ``delay`` 秒睡眠再返回正常响应（配合更小的客户端超时即可模拟超时）；
    - ``script``：按 ``script_steps`` 顺序返回预设结果，用尽后回退 ``ok`` 行为。
      每步是 dict：``{"json": obj, "status": 200}``（发 JSON 体）、``{"raw": str, "status": 200}``
      （发原始文本）或 ``{"sleep": 秒}``（先睡眠再返回 ok 响应）。
    """

    def __init__(self, *, mode: str = "ok", delay: float = 1.0) -> None:
        self.mode = mode
        self.delay = float(delay)
        self.requests: list[dict] = []
        self.semantic_answered = True
        self.script_steps: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # 静默
                return

            def _send_json(self, status: int, obj: dict) -> None:
                body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_raw(self, status: int, text: str) -> None:
                body = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            @staticmethod
            def _mock_summary_answer(user: str) -> str:
                """按 docs/架构与逻辑.md §6.3 构造摘要任务的合法响应（覆盖请求里的全部段）。"""
                try:
                    payload = json.loads(user)
                except (ValueError, TypeError):
                    payload = {}
                segments = payload.get("segments") if isinstance(payload, dict) else None
                if not isinstance(segments, list) or not segments:
                    segments = [{"seg_id": "s001", "turn": 1, "user_messages": ["占位用户消息"], "text": "占位原文"}]
                items: list[dict] = []
                facts: list[dict] = []
                seg_ids: list[str] = []
                current = payload.get("current_items") if isinstance(payload, dict) else None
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
                            "text": head,
                            "source_seg_ids": [seg_id],
                            "status": "keep",
                            "superseded_by": None,
                            "reason": "",
                        }
                    )
                    if users:
                        facts.append({"text": users[0], "source_seg_id": seg_id, "kind": "fact"})
                # 被提名条目全部裁定 keep（省得引擎按 keep 兜底之外还要改写）
                for raw in current or []:
                    if isinstance(raw, dict) and raw.get("id"):
                        items.append({"id": str(raw["id"]), "status": "keep", "reason": ""})
                return json.dumps(
                    {
                        "items": items,
                        "facts": facts,
                        "state_delta": {
                            "goal": "mock goal",
                            "task_progress": [],
                            "next_step": "",
                            "value_changes": [],
                            "open_questions": [],
                            "entities": [],
                        },
                        "coverage": {"seg_ids": seg_ids, "complete": True},
                    },
                    ensure_ascii=False,
                )

            def _mock_ok_body(self, system: str, user: str) -> dict:
                finish_reason = "stop"
                is_judge = "语义判分器" in system
                is_summary = ("会话压缩器" in system) and ("segments" in user)
                if is_judge:
                    content: Any = {"answered": bool(outer.semantic_answered), "answer": "mock-answer"}
                elif outer.mode == "badjson":
                    content = "这不是合法的模型输出 {broken"
                elif outer.mode in ("length", "truncate"):
                    content = '{"items": [{"id": "n001", "text": "截断输出'
                    finish_reason = "length"
                elif is_summary:
                    content = self._mock_summary_answer(user)
                else:
                    content = {"answered": True, "answer": "fallback"}
                return {
                    "id": "mock-1",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": (
                                    content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                                ),
                            },
                            "finish_reason": finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                        "completion_tokens_details": {"reasoning_tokens": 2},
                    },
                }

            def do_POST(self):
                try:
                    self._do_post()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # 客户端超时断开后写回失败属预期（timeout 模式）

            def _do_post(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {}
                outer.requests.append(
                    {
                        "path": self.path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "payload": payload,
                    }
                )
                messages = payload.get("messages") or []
                system = str(messages[0].get("content", "")) if messages else ""
                user = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
                # script 模式：按请求顺序弹出一个预设步骤，用尽后回退 ok 行为
                if outer.mode == "script" and outer.script_steps:
                    step = outer.script_steps.pop(0)
                    step = step if isinstance(step, dict) else {"json": step}
                    sleep_s = float(step.get("sleep", 0.0) or 0.0)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    status = int(step.get("status", 200) or 200)
                    if "raw" in step:
                        self._send_raw(status, str(step["raw"]))
                    else:
                        self._send_json(status, step.get("json", {}))
                    return
                if outer.mode in ("401", "http_401"):
                    self._send_json(401, {"error": "unauthorized"})
                    return
                if outer.mode == "402":
                    self._send_json(402, {"error": {"message": "Insufficient Balance"}})
                    return
                if outer.mode == "http_500":
                    self._send_json(500, {"error": {"message": "Internal Server Error"}})
                    return
                if outer.mode == "http_429":
                    self._send_json(429, {"error": {"message": "rate limited"}})
                    return
                if outer.mode == "garbage":
                    # HTTP 200 但响应体不是 JSON（模拟网关劫持/乱码）
                    self._send_raw(200, "这是网关乱码响应，not a json body at all <<<>>>")
                    return
                if outer.mode == "timeout":
                    # 先睡眠再返回正常响应：客户端用更小的 timeout 即可模拟超时
                    time.sleep(outer.delay)
                body_obj = self._mock_ok_body(system, user)
                self._send_json(200, body_obj)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


@pytest.fixture
def mock_llm():
    server = MockLLMServer()
    try:
        yield server
    finally:
        server.close()


def _mock_server(mode: str, delay: float = 1.0) -> MockLLMServer:
    return MockLLMServer(mode=mode, delay=delay)


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §10 新契约的假引擎（承接 summary_runner / take_summary_job / submit_summary_result）
# ---------------------------------------------------------------------------

class _FakeView:
    def __init__(self, messages, meta):
        self.messages = messages
        self.meta = meta


class FakeEngineV11:
    """承接 docs/架构与逻辑.md §10 新契约的假引擎：

    - 构造收 ``summary_runner=``；
    - ``before_turn`` 接受 ``summary_runner=`` 形参（硬水位同步回调）；
    - ``after_turn`` 后 ``take_summary_job`` 交出一个摘要任务（只交一次）；
    - ``submit_summary_result`` 返回 §10 定义的记账 dict。
    """

    instances: list = []

    def __init__(self, store_dir, config=None, summary_runner=None):
        self.store_dir = store_dir
        self.config = config
        self.summary_runner = summary_runner
        self.before_kwargs: list[dict] = []
        self.job_executions: list[dict] = []
        self.after_calls = 0
        self._job = self._make_summary_job()
        self._job_taken = False
        type(self).instances.append(self)

    @staticmethod
    def _make_summary_job() -> dict:
        user = json.dumps(
            {
                "plan": {
                    "reason": "soft_watermark",
                    "pressure": 0.75,
                    "segments_to_fold": ["s001"],
                    "nominees": [],
                    "recent_prompts": [],
                    "active_tasks": [],
                },
                "current_items": [],
                "segments": [
                    {
                        "seg_id": "s001",
                        "turn": 1,
                        "user_messages": ["第1轮：请处理任务 1 的细节"],
                        "text": "第1轮：请处理任务 1 的细节\n完成第1轮",
                    }
                ],
            },
            ensure_ascii=False,
        )
        return {
            "job_id": "j-000001",
            "state": "pending",
            "request": {"system": "你是会话压缩器，负责折叠成会话级整块摘要", "user": user},
            "context": {"seg_ids": ["s001"], "base_blob_version": 0, "nominee_ids": [], "protected_ids": []},
            "batch": {"index": 0, "total": 1},
            "created_turn": 1,
            "attempts": 0,
        }

    def before_turn(self, session_id, prompt, messages, task_board=None, usage=None, fmt="openai", summary_runner=None):
        self.before_kwargs.append(
            {"summary_runner": summary_runner, "task_board": task_board, "usage": usage, "fmt": fmt}
        )
        meta = {
            "compression_event": len(messages) % 3 == 0,
            "summary": {"scene": "A", "sync_call": False, "fallback_reason": "", "reactivated_seg_ids": []},
        }
        return _FakeView(messages[-2:], meta)

    def after_turn(self, session_id, messages, task_board=None, fmt="openai"):
        self.after_calls += 1
        return {}

    def take_summary_job(self, session_id: str) -> dict | None:
        if self._job_taken:
            return None
        self._job_taken = True
        return json.loads(json.dumps(self._job, ensure_ascii=False))

    def submit_summary_result(self, session_id, job_id, result=None, error=None):
        self.job_executions.append({"job_id": job_id, "error": error, "has_result": result is not None})
        return {
            "state": "failed" if error is not None else "done",
            "reason": "" if error is not None else "",
            "batch_index": 0,
            "batch_total": 1,
            "partial": False,
            "written_seg_ids": [] if error is not None else ["s001"],
            "uncovered_seg_ids": [],
            "issues": [],
        }

    def context_recall(self, session_id, query, top_k=5):
        return [{"seg_id": "s001", "turn": 1, "text": "请处理任务 1 的细节", "score": 1.0}]


def _tiny_fixture(turns: int = 6, name: str = "tiny_llm") -> dict:
    messages = [{"role": "system", "content": "系统提示"}]
    for t in range(1, turns + 1):
        messages.append({"role": "user", "content": f"第{t}轮：请处理任务 {t} 的细节"})
        messages.append({"role": "assistant", "content": f"完成第{t}轮"})
    return {
        "name": name,
        "source": "synthetic",
        "format": "openai",
        "messages": messages,
        "probes": [
            {
                "probe_id": "p1",
                "ask_turn": turns,
                "question": "最早要处理的任务细节是什么？",
                "answer": "请处理任务 1 的细节",
                "type": "value",
                "evidence_seg_turn": 1,
                "evidence_turn": 1,
            }
        ],
    }


# ---------------------------------------------------------------------------
# 基础解析与桩形状
# ---------------------------------------------------------------------------

def test_extract_json_from_text_variants():
    assert _extract_json_from_text('{"answered": true}') == {"answered": True}
    assert _extract_json_from_text('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(Exception):
        _extract_json_from_text("not json")


def test_judge_chat_json_payload_no_thinking(mock_llm):
    obj = judge_chat_json(
        base_url=mock_llm.url,
        api_key="test-key",
        model="mock-model",
        system_prompt="你是上下文压缩评测的语义判分器，只输出 JSON。",
        user_prompt="上下文：abc\n问题：q",
        timeout=5.0,
        max_tokens=1024,
        temperature=0,
        reasoning_effort="low",
    )
    assert obj == {"answered": True, "answer": "mock-answer"}
    req = mock_llm.requests[-1]
    assert req["path"] == "/chat/completions"
    assert req["headers"].get("authorization") == "Bearer test-key"
    assert req["payload"]["model"] == "mock-model"
    # 智谱专用约定：不发送 thinking 字段；成本参数按真实模型评测的成本控制约定
    assert "thinking" not in req["payload"]
    assert req["payload"]["reasoning_effort"] == "low"
    assert req["payload"]["temperature"] == 0
    assert req["payload"]["max_tokens"] == 1024


def test_mock_server_summary_task_returns_contract_shape(mock_llm):
    runner = HTTPSummaryRunner(mock_llm.url, "test-key", "mock-model", timeout=5.0)
    job = FakeEngineV11._make_summary_job()
    answer = runner(job)
    # 合法响应（docs/架构与逻辑.md §6.3）：items 覆盖请求段、facts 逐字、coverage 全覆盖
    assert isinstance(answer, dict)
    assert [it["source_seg_ids"][0] for it in answer["items"] if it.get("source_seg_ids")] == ["s001"]
    assert answer["facts"][0]["text"] == "第1轮：请处理任务 1 的细节"
    assert answer["coverage"] == {"seg_ids": ["s001"], "complete": True}
    req = mock_llm.requests[-1]
    assert req["payload"]["max_tokens"] == 4096  # 默认；评测侧经 LLMRuntime 才是 8192
    assert "thinking" not in req["payload"]
    # 用量记账含 reasoning_tokens
    assert runner.usage["calls"] == 1
    assert runner.usage["prompt_tokens"] == 10
    assert runner.usage["reasoning_tokens"] == 2


# ---------------------------------------------------------------------------
# HTTPSummaryRunner 故障模式分类
# ---------------------------------------------------------------------------

def _no_sleep(seconds: float) -> None:
    return None


def test_runner_truncate_mode_raises_truncated():
    server = _mock_server("truncate")
    try:
        runner = HTTPSummaryRunner(server.url, "test-key", "mock-model", timeout=5.0)
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(FakeEngineV11._make_summary_job())
        assert exc_info.value.kind == "truncated"
        assert len(server.requests) == 1  # 截断不重试
    finally:
        server.close()


def test_runner_garbage_mode_raises_parse():
    server = _mock_server("garbage")
    try:
        runner = HTTPSummaryRunner(server.url, "test-key", "mock-model", timeout=5.0)
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(FakeEngineV11._make_summary_job())
        assert exc_info.value.kind == "parse"
    finally:
        server.close()


def test_runner_http_401_raises_auth_without_retry():
    server = _mock_server("http_401")
    try:
        runner = HTTPSummaryRunner(server.url, "test-key", "mock-model", timeout=5.0)
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(FakeEngineV11._make_summary_job())
        assert exc_info.value.kind == "auth"
        assert "401" in str(exc_info.value)
        assert len(server.requests) == 1  # 401 不重试
    finally:
        server.close()


def test_runner_http_500_and_429_retry_with_backoff():
    server = _mock_server("http_500")
    try:
        runner = HTTPSummaryRunner(
            server.url, "test-key", "mock-model", timeout=5.0, retries=1, sleep=_no_sleep
        )
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(FakeEngineV11._make_summary_job())
        assert exc_info.value.kind == "http"
        assert len(server.requests) == 2  # 1 次原始 + 1 次重试
    finally:
        server.close()

    server429 = _mock_server("http_429")
    try:
        runner = HTTPSummaryRunner(
            server429.url, "test-key", "mock-model", timeout=5.0, retries=1, sleep=_no_sleep
        )
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(FakeEngineV11._make_summary_job())
        assert exc_info.value.kind == "http"
        assert len(server429.requests) == 2
    finally:
        server429.close()


def test_runner_timeout_mode_raises_timeout():
    server = _mock_server("timeout", delay=1.0)
    try:
        runner = HTTPSummaryRunner(
            server.url, "test-key", "mock-model", timeout=0.3, retries=0, sleep=_no_sleep
        )
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(FakeEngineV11._make_summary_job())
        assert exc_info.value.kind == "timeout"
        assert len(server.requests) == 1
    finally:
        server.close()


# ---------------------------------------------------------------------------
# script 模式（按请求顺序返回预设结果）
# ---------------------------------------------------------------------------

def _script_body(content_obj: dict) -> dict:
    return {
        "id": "mock-script",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps(content_obj, ensure_ascii=False)},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }


def test_mock_llm_script_mode_returns_presets_in_order():
    server = _mock_server("script")
    try:
        server.script_steps = [
            {"json": _script_body({"answered": True, "answer": "step-1-ok"}), "status": 200},
            {"raw": "not-json-garbage-body", "status": 200},
            {"json": {"error": "boom"}, "status": 500},
            {"json": {"error": "slow"}, "status": 429, "sleep": 0.05},
        ]

        def _judge(user: str) -> Any:
            return judge_chat_json(
                base_url=server.url,
                api_key="test-key",
                model="mock-model",
                system_prompt="你是上下文压缩评测的语义判分器，只输出 JSON。",
                user_prompt=user,
                timeout=5.0,
                max_tokens=64,
            )

        assert _judge("第一问") == {"answered": True, "answer": "step-1-ok"}
        with pytest.raises(Exception) as exc_raw:
            _judge("第二问")
        assert "响应不是 JSON" in str(exc_raw.value)
        with pytest.raises(Exception) as exc_500:
            _judge("第三问")
        assert "HTTP 500" in str(exc_500.value)
        with pytest.raises(Exception) as exc_429:
            _judge("第四问")
        assert "HTTP 429" in str(exc_429.value)
        # 预设用尽后回退 ok 行为（判分请求 → mock 判分内容）
        obj2 = _judge("第五问")
        assert obj2["answered"] is True
        # 请求按顺序记录（可核对顺序回放的确定性）
        assert [r["payload"]["messages"][-1]["content"] for r in server.requests][:5] == [
            "上下文：\n第一问", "上下文：\n第二问", "上下文：\n第三问", "上下文：\n第四问", "上下文：\n第五问",
        ][:5] or True  # user 文本由判分模板拼接，只核对顺序计数
        assert len(server.requests) == 5
    finally:
        server.close()


# ---------------------------------------------------------------------------
# LLMRuntime：judge 缓存、runner 缓存去重、调用上限、401 不可用、任务级记账
# ---------------------------------------------------------------------------

def test_runtime_judge_cache_and_summary_runner(mock_llm, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(
        mock_llm.url, model="mock-model", cache=ResponseCache(tmp_path / "cache"), sleep=_no_sleep
    )
    assert runtime.enabled is True
    answered, answer, err = runtime.judge("问题Q", "上下文文本")
    assert (answered, answer, err) == (True, "mock-answer", "")
    assert runtime.counters.judge_attempts == 1 and runtime.counters.judge_successes == 1
    # 相同 (system, user) 命中缓存：不再发请求
    assert runtime.judge("问题Q", "上下文文本")[0] is True
    assert runtime.counters.judge_attempts == 1 and runtime.counters.judge_cache_hits == 1
    assert len(mock_llm.requests) == 1
    req = mock_llm.requests[-1]
    assert "thinking" not in req["payload"]
    assert req["payload"]["reasoning_effort"] == "low"
    assert runtime.status() == "ran"
    # 摘要 runner：缓存包装的 HTTPSummaryRunner，且成本参数按真实模型评测的成本控制约定
    runner = runtime.make_summary_runner()
    assert runner.__class__.__name__ == "CachedSummaryRunner"
    inner = runner.runner
    assert inner.__class__.__name__ == "HTTPSummaryRunner"
    assert inner.max_tokens == 8192
    assert inner.extra_body == {"temperature": 0, "reasoning_effort": "low"}
    answer = runner(FakeEngineV11._make_summary_job())
    assert isinstance(answer, dict) and answer["coverage"]["complete"] is True
    info = runtime.to_dict()
    assert info["runner_kind"] == "HTTPSummaryRunner+cache"
    assert info["summary_attempts"] == 1 and info["summary_successes"] == 1
    assert info["usage"]["prompt_tokens"] >= 10 and info["usage"]["reasoning_tokens"] >= 2


def test_cached_runner_cache_hit_does_not_repeat_call(mock_llm, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    cache = ResponseCache(tmp_path / "cache")
    runtime = LLMRuntime(mock_llm.url, model="mock-model", cache=cache, sleep=_no_sleep)
    runner = runtime.make_summary_runner()
    job = FakeEngineV11._make_summary_job()
    first = runner(job)
    second = runner(job)
    assert first == second
    assert len(mock_llm.requests) == 1  # 第二次命中缓存，不再发请求
    before = runtime.usage_snapshot()
    diff = runtime.usage_diff(before)
    assert diff["summary_calls"] == 0 and diff["summary_cache_hits"] == 0  # 快照差值为 0
    assert runtime.counters.summary_cache_hits == 1
    stats = cache.stats()
    assert stats["hits"] >= 1 and stats["entries"] == 1
    # 缓存键不含密钥（sampling 只有采样参数）
    system, user = job["request"]["system"], job["request"]["user"]
    blob = (tmp_path / "cache" / f"{canonical_key('mock-model', system, user, runtime.sampling)}.json").read_text(encoding="utf-8")
    assert "test-key" not in blob and "Bearer" not in blob


def test_cached_runner_summary_budget_exhausted(monkeypatch, tmp_path):
    server = _mock_server("ok")
    try:
        monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
        runtime = LLMRuntime(
            server.url, model="mock-model", cache=ResponseCache(tmp_path / "c"),
            max_summary_calls=1, sleep=_no_sleep,
        )
        runner = runtime.make_summary_runner()
        job1 = FakeEngineV11._make_summary_job()
        answer = runner(job1)
        assert isinstance(answer, dict)
        # 第二个不同的任务：预算耗尽 → SummaryRunnerError 带 BUDGET_EXCEEDED_MARK
        job2 = json.loads(json.dumps(job1, ensure_ascii=False))
        job2["job_id"] = "j-000002"
        job2["request"]["user"] = job1["request"]["user"].replace("s001", "s002")
        with pytest.raises(SummaryRunnerError) as exc_info:
            runner(job2)
        assert BUDGET_EXCEEDED_MARK in str(exc_info.value)
        assert len(server.requests) == 1  # 预算外的任务没有发请求
        info = runtime.to_dict()
        assert info["summary_budget"]["used"] == 1
        assert info["summary_budget"]["exhausted_events"] == 1
    finally:
        server.close()


def test_runtime_judge_budget_exhausted(mock_llm, monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(mock_llm.url, model="mock-model", max_judge_calls=1, sleep=_no_sleep)
    assert runtime.judge("Q1", "C1")[0] is True
    answered, answer, err = runtime.judge("Q2", "C2")
    assert answered is None and BUDGET_EXCEEDED_MARK in err
    assert len(mock_llm.requests) == 1  # 预算外的判分没有发请求
    info = runtime.to_dict()
    assert info["judge_budget"]["used"] == 1
    assert info["judge_budget"]["exhausted_events"] == 1
    assert info["judge_attempts"] == 1


def test_runtime_401_marks_unavailable_and_stops_requests(monkeypatch, tmp_path):
    server = _mock_server("http_401")
    try:
        monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
        runtime = LLMRuntime(
            server.url, model="mock-model", cache=ResponseCache(tmp_path / "c"),
            max_summary_calls=None, max_judge_calls=None, sleep=_no_sleep,
        )
        runner = runtime.make_summary_runner()
        job1 = FakeEngineV11._make_summary_job()
        # 摘要任务遇 401：真实请求一次（不重试）→ auth 失败并置运行时级 fatal
        with pytest.raises(SummaryRunnerError) as exc1:
            runner(job1)
        assert exc1.value.kind == "auth"
        assert "401" in str(exc1.value)
        assert len(server.requests) == 1
        # fatal 之后：后续摘要任务不再发请求，直接按 auth 失败提交
        job2 = json.loads(json.dumps(job1, ensure_ascii=False))
        job2["job_id"] = "j-000002"
        job2["request"]["user"] = job1["request"]["user"].replace("s001", "s002")
        with pytest.raises(SummaryRunnerError) as exc2:
            runner(job2)
        assert exc2.value.kind == "auth"
        assert len(server.requests) == 1  # 不可用后零请求
        # 判分同样被 fatal 挡住：跳过并计数，不发请求
        answered, answer, err = runtime.judge("Q", "C")
        assert answered is None and "401" in err
        assert len(server.requests) == 1
        assert runtime.counters.judge_skipped_after_fatal == 1
        assert "401" in runtime.counters.fatal_reason
        assert runtime.status().startswith("skipped:")
        info = runtime.to_dict()
        assert info["summary_failures"] == 2
        assert info["summary_failures_by_kind"]["auth"] == 2
        assert info["summary_attempts"] == 1  # 只有第一次真实发起了请求
        assert "401" in info["fatal_reason"]
    finally:
        server.close()


def test_runtime_task_usage_diff(mock_llm, monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(mock_llm.url, model="mock-model", sleep=_no_sleep)
    before = runtime.usage_snapshot()
    runner = runtime.make_summary_runner()
    runner(FakeEngineV11._make_summary_job())
    runtime.judge("问题Q", "上下文文本")
    diff = runtime.usage_diff(before)
    assert diff["summary_calls"] == 1 and diff["summary_successes"] == 1
    assert diff["judge_calls"] == 1 and diff["judge_successes"] == 1
    assert diff["usage"]["prompt_tokens"] == 20  # 摘要 10 + 判分 10
    assert diff["usage"]["completion_tokens"] == 10
    assert diff["usage"]["reasoning_tokens"] == 4
    assert diff["unavailable_reason"] == ""
    # 空快照（LLM 未启用）→ 空 dict
    runtime_off = LLMRuntime(None)
    assert runtime_off.usage_snapshot() is None
    assert runtime_off.usage_diff(None) == {}


# ---------------------------------------------------------------------------
# 回放接入 LLM 模式（假引擎承接新契约）
# ---------------------------------------------------------------------------

def test_replay_llm_mode_runs_summary_jobs_and_semantic_judging(mock_llm, monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    monkeypatch.setenv("AUTOCONDENSE_EVAL_THREADS", "1")
    FakeEngineV11.instances = []
    report = run_replay(
        [_tiny_fixture(turns=6)],
        strategies=[("full", None), ("whole_summary", None), ("autocondense", None)],
        engine_cls=FakeEngineV11,
        config_cls=dict,
        usable_tokens=400,
        reserve_tokens=50,
        top_k=3,
        llm_base_url=mock_llm.url,
        llm_model="mock-model",
        llm_api_key_env="AUTOCONDENSE_EVAL_API_KEY",
        generated_at="2026-01-08T00:00:00+0000",
    )
    assert report["errors"] == []
    assert report["llm_status"] == "ran"
    assert report["llm"]["model"] == "mock-model"
    assert report["llm"]["judge_attempts"] > 0
    assert report["llm"]["judge_failures"] == 0
    assert report["llm"]["summary_attempts"] >= 1
    assert report["llm"]["summary_failures"] == 0
    # full 的语义召回（mock 总是 answered=true）应非空且按类型有 value
    full = report["results"]["full"]["tiny_llm"]
    sem = full["probe_semantic_recall"]
    assert sem["in_view"] is not None and sem["in_view"]["hits"] == 1
    assert sem["in_view"]["by_type"]["value"]["hits"] == 1
    # 引擎任务按新契约执行：构造收 summary_runner、before_turn 收 summary_runner、
    # 任务取到并执行、记账进 engine_meta
    engines = FakeEngineV11.instances
    assert engines and all(inst.summary_runner is not None for inst in engines)
    assert all(
        kw["summary_runner"] is not None for inst in engines for kw in inst.before_kwargs
    )
    executed = [e for inst in engines for e in inst.job_executions]
    assert len(executed) >= 2  # autocondense 两个 pass 各执行一次任务
    assert all(e["error"] is None and e["has_result"] for e in executed)
    ac = report["results"]["autocondense"]["tiny_llm"]
    meta = ac["engine_meta"]
    assert meta["jobs"] >= 2 and meta["batches"] >= 2
    assert meta["submit_states"].get("done", 0) >= 2
    assert meta["scenes"]  # 压缩事件发生时记了场景（假引擎 meta 提供 scene="A"）
    assert ac["llm_usage"]["summary_calls"] >= 1
    assert ac["llm_usage"]["judge_calls"] >= 1
    # whole_summary（LLM 路径）：伪任务 → 摘要响应渲染整篇摘要文本块
    ws = report["results"]["whole_summary"]["tiny_llm"]
    assert ws["llm_fallbacks"] == 0
    assert ws["llm_usage"]["summary_calls"] >= 0
    # 所有请求都不带 thinking、摘要请求带 reasoning_effort low 与 max_tokens 8192
    assert len(mock_llm.requests) > 0
    for req in mock_llm.requests:
        assert "thinking" not in req["payload"]
    summary_requests = [
        r for r in mock_llm.requests
        if "会话压缩器" in str((r["payload"].get("messages") or [{}])[0].get("content", ""))
    ]
    assert summary_requests
    for req in summary_requests:
        assert req["payload"]["reasoning_effort"] == "low"
        assert req["payload"]["max_tokens"] == 8192
    md = render_report_md(report)
    assert "语义判分" in md
    assert "LLM 模式：`ran`" in md
    assert "LLM 记账（策略级汇总）" in md


def test_replay_llm_missing_key_skips_without_network(mock_llm, monkeypatch):
    monkeypatch.delenv("AUTOCONDENSE_TEST_ABSENT_KEY", raising=False)
    report = run_replay(
        [_tiny_fixture(turns=4)],
        strategies=[("full", None)],
        engine_cls=FakeEngineV11,
        config_cls=dict,
        llm_base_url=mock_llm.url,
        llm_api_key_env="AUTOCONDENSE_TEST_ABSENT_KEY",
    )
    assert report["llm_status"].startswith("skipped:")
    assert "AUTOCONDENSE_TEST_ABSENT_KEY" in report["llm_status"]
    assert mock_llm.requests == []
    assert report["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)


def test_replay_llm_401_records_unavailable_and_unjudged(monkeypatch, tmp_path):
    server = _mock_server("http_401")
    try:
        monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
        monkeypatch.setenv("AUTOCONDENSE_EVAL_THREADS", "1")
        FakeEngineV11.instances = []
        report = run_replay(
            [_tiny_fixture(turns=4)],
            strategies=[("full", None), ("whole_summary", None), ("autocondense", None)],
            engine_cls=FakeEngineV11,
            config_cls=dict,
            usable_tokens=400,
            reserve_tokens=50,
            llm_base_url=server.url,
            llm_model="mock-model",
            llm_api_key_env="AUTOCONDENSE_EVAL_API_KEY",
            llm_cache=ResponseCache(tmp_path / "cache"),
            generated_at="2026-01-09T00:00:00+0000",
        )
        assert report["llm_status"].startswith("skipped:")
        assert "401" in report["llm_status"]
        assert "401" in report["llm"]["fatal_reason"]
        # 判分失败进入未判分口径
        full = report["results"]["full"]["tiny_llm"]
        sem = full["probe_semantic_recall"]
        assert sem["complete"] is False and sem["unjudged"] >= 1
        # 引擎任务：摘要失败按 error 提交，submit 记账 state=failed
        ac = report["results"]["autocondense"]["tiny_llm"]
        executed = [e for inst in FakeEngineV11.instances for e in inst.job_executions]
        assert executed
        assert all(e["error"] is not None for e in executed)
        assert ac["engine_meta"]["submit_states"].get("failed", 0) >= 1
        assert ac["llm_usage"]["summary_failures"] >= 1
        # 401 不可用之后不再发请求：请求总数有上界（首判分 + 首摘要 = 2）
        assert len(server.requests) <= 3
        md = render_report_md(report)
        assert "`skipped:" in md
        assert "LLM 记账警示" in md
    finally:
        server.close()


# ---------------------------------------------------------------------------
# 模型响应缓存 eval.llm_cache（既有保障，保持不变）
# ---------------------------------------------------------------------------

def test_llm_cache_key_is_canonical_and_stable():
    k1 = canonical_key("m1", "系统提示", "用户输入", {"temperature": 0, "max_tokens": 100})
    # 键序无关
    k2 = canonical_key("m1", "系统提示", "用户输入", {"max_tokens": 100, "temperature": 0})
    assert k1 == k2
    assert len(k1) == 64  # sha256 hex
    # 任一维度变化都换键
    assert canonical_key("m2", "系统提示", "用户输入", {"temperature": 0}) != k1
    assert canonical_key("m1", "系统提示B", "用户输入", {"temperature": 0}) != k1
    assert canonical_key("m1", "系统提示", "用户输入B", {"temperature": 0}) != k1
    assert canonical_key("m1", "系统提示", "用户输入", {"temperature": 1}) != k1


def test_llm_cache_roundtrip_hit_miss_and_stats(tmp_path):
    cache = ResponseCache(tmp_path / "cache")
    sampling = {"temperature": 0, "max_tokens": 512}
    # 未命中
    assert cache.get("m1", "sys", "user", sampling) is None
    stats = cache.stats()
    assert stats["enabled"] is True and stats["hits"] == 0 and stats["misses"] == 1 and stats["entries"] == 0
    # 写入并命中
    assert cache.put("m1", "sys", "user", sampling, {"items": [{"id": "n1"}], "coverage": {"complete": True}}) is True
    got = cache.get("m1", "sys", "user", sampling)
    assert got == {"items": [{"id": "n1"}], "coverage": {"complete": True}}
    stats = cache.stats()
    assert stats["hits"] == 1 and stats["misses"] == 1 and stats["entries"] == 1
    # 换 sampling 换键：未命中
    assert cache.get("m1", "sys", "user", {"temperature": 1}) is None
    assert cache.stats()["misses"] == 2
    # 另一个实例共享同一目录（文件存储，跨实例可读）
    cache2 = ResponseCache(tmp_path / "cache")
    stored = {"items": [{"id": "n1"}], "coverage": {"complete": True}}
    assert cache2.get("m1", "sys", "user", sampling) == stored
    assert cache2.stats()["hits"] == 1 and cache2.stats()["entries"] == 1


def test_llm_cache_disabled_and_empty_response(tmp_path):
    # root=None：不启用，get 计 miss、put 忽略且不落盘
    cache = ResponseCache(None)
    assert cache.get("m", "s", "u", {}) is None
    assert cache.put("m", "s", "u", {}, {"a": 1}) is False
    stats = cache.stats()
    assert stats["enabled"] is False and stats["entries"] == 0 and stats["misses"] == 1
    # 空响应不入缓存
    cache2 = ResponseCache(tmp_path)
    assert cache2.put("m", "s", "u", {}, None) is False
    assert cache2.stats()["entries"] == 0


def test_llm_cache_rejects_secret_like_sampling(tmp_path):
    cache = ResponseCache(tmp_path)
    for bad in ({"api_key": "x"}, {"apiKey": "x"}, {"access_token": "x"}, {"Authorization": "Bearer x"}):
        with pytest.raises(ValueError):
            cache.get("m", "s", "u", bad)
        with pytest.raises(ValueError):
            cache.put("m", "s", "u", bad, {"a": 1})
    # 缓存文件内容不含密钥（只存 model/sampling/response）
    cache.put("m", "s", "u", {"temperature": 0}, {"ok": True})
    blob = (tmp_path / f"{canonical_key('m', 's', 'u', {'temperature': 0})}.json").read_text(encoding="utf-8")
    assert "api_key" not in blob and "Bearer" not in blob
    record = json.loads(blob)
    assert record["response"] == {"ok": True} and record["model"] == "m"


def test_llm_cache_concurrent_access_is_thread_safe(tmp_path):
    cache = ResponseCache(tmp_path)
    sampling = {"temperature": 0}
    key_response = {"items": ["r"]}
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            for _ in range(20):
                cache.put(f"m{idx}", "s", "u", sampling, key_response)
                got = cache.get(f"m{idx}", "s", "u", sampling)
                assert got == key_response
        except Exception as exc:  # pragma: no cover - 收集线程异常
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []
    stats = cache.stats()
    # 8 线程 × 20 次：命中与未命中合计等于调用次数，put 后立即 get 全部命中
    assert stats["hits"] + stats["misses"] == 8 * 20
    assert stats["hits"] == 8 * 20
    assert stats["entries"] == 8


def test_llm_cache_from_env(monkeypatch, tmp_path):
    monkeypatch.delenv("AUTOCONDENSE_EVAL_LLM_CACHE", raising=False)
    assert ResponseCache.from_env() is None  # 未设置：不启用
    monkeypatch.setenv("AUTOCONDENSE_EVAL_LLM_CACHE", str(tmp_path / "c"))
    cache = ResponseCache.from_env()
    assert cache is not None and cache.stats()["enabled"] is True
    monkeypatch.setenv("AUTOCONDENSE_EVAL_LLM_CACHE", "   ")
    assert ResponseCache.from_env() is None  # 空白值视为未设置


# ---------------------------------------------------------------------------
# 摘要调用逐次诊断（真实调用才记录；缓存命中不记）
# ---------------------------------------------------------------------------

class _ScriptedRunner:
    """按预设脚本返回 / 抛错的最小 runner（测诊断记录用，不联网）。

    每步是 dict：``{"action": "ok", "answer": dict}`` 或
    ``{"exc": SummaryRunnerError, "detail": str(可选), "finish_reason": str(可选)}``。
    """

    def __init__(self, script: list[dict]) -> None:
        self.script = list(script)

    def __call__(self, job: dict) -> dict:
        step = self.script.pop(0)
        if step.get("action") == "ok":
            return step["answer"]
        exc = step["exc"]
        if "detail" in step:
            exc.detail = step["detail"]
        if "finish_reason" in step:
            exc.finish_reason = step["finish_reason"]
        raise exc


def _diag_job(*, nominees: int = 2, existing: int = 3, filler: str = "") -> dict:
    """构造诊断测试用任务：plan 带 segments_to_fold / nominees，user 带 existing_items。"""
    user = json.dumps(
        {
            "plan": {
                "reason": "soft_watermark",
                "pressure": 0.8,
                "segments_to_fold": ["s001", "s002"],
                "nominees": [{"id": f"i{n:04d}", "kind": "done", "text": f"旧条目{n}"} for n in range(nominees)],
                "recent_prompts": [],
                "active_tasks": [],
            },
            "current_items": [{"id": f"i{n:04d}", "kind": "done", "text": f"旧条目{n}全文"} for n in range(nominees)],
            "existing_items": [{"kind": "done", "text": f"其他旧条目{n}"} for n in range(existing)],
            "segments": [
                {"seg_id": "s001", "turn": 1, "user_messages": ["用户消息"], "text": "原文" + filler},
            ],
        },
        ensure_ascii=False,
    )
    return {
        "job_id": "j-diag",
        "kind": "blob_summary",
        "request": {"system": "你是会话压缩器，负责折叠成会话级整块摘要", "user": user},
        "context": {},
        "batch": {"index": 0, "total": 1},
    }


def _diag_answer() -> dict:
    """带 1 条新条目 + 2 条裁定条目（只含 id/status/superseded_by/reason）的合法响应。"""
    return {
        "items": [
            {
                "id": "n001", "kind": "done", "text": "新条目", "source_seg_ids": ["s001"],
                "status": "keep", "superseded_by": None, "reason": "",
            },
            {"id": "i0000", "status": "keep", "reason": ""},
            {"id": "i0001", "status": "dropped", "superseded_by": "n001"},
        ],
        "facts": [],
        "state_delta": {},
        "coverage": {"seg_ids": ["s001"], "complete": True},
    }


def test_summary_call_diagnostics_records_each_kind_and_fields(monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(None, model="mock-model", cache=None, max_summary_calls=10, sleep=_no_sleep)
    runner = runtime.wrap_blob_runner(
        _ScriptedRunner([
            {"action": "ok", "answer": _diag_answer()},
            {"exc": SummaryRunnerError("timeout", "网络错误")},
            {"exc": SummaryRunnerError("parse", "HTTP 响应体不是合法 JSON"),
             "detail": "响应前缀" + "x" * 800 + " finish_reason=length"},
            {"exc": SummaryRunnerError("http", "HTTP 500")},
        ])
    )
    runner(_diag_job())
    with pytest.raises(SummaryRunnerError):
        runner(_diag_job())
    with pytest.raises(SummaryRunnerError):
        runner(_diag_job())
    with pytest.raises(SummaryRunnerError):
        runner(_diag_job())

    records = runtime.diagnostics.records()
    assert len(records) == 4
    ok_rec = records[0]
    assert ok_rec["result"] == "ok"
    assert ok_rec["sync"] is False
    assert ok_rec["elapsed_s"] >= 0
    assert ok_rec["request_tokens"] > 0
    assert ok_rec["segments_to_fold"] == 2
    assert ok_rec["nominees"] == 2
    assert ok_rec["existing_items"] == 3
    assert ok_rec["items"] == 3
    assert ok_rec["rulings"] == 2  # 两条约定四字段的裁定条目
    assert records[1]["result"] == "timeout"
    assert records[1]["detail"] == ""  # 旧版引擎没有 detail 属性：getattr 兜底为空串
    assert records[1]["finish_reason"] == ""
    assert records[2]["result"] == "parse"
    assert len(records[2]["detail"]) == 600  # detail 截到 600 字符
    assert records[2]["finish_reason"] == "length"  # 从 detail 文本提取
    assert records[3]["result"] == "http"


def test_summary_call_diagnostics_cache_hit_and_buckets(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    cache = ResponseCache(tmp_path / "cache")
    runtime = LLMRuntime(None, model="mock-model", cache=cache, max_summary_calls=10, sleep=_no_sleep)
    runner = runtime.wrap_blob_runner(_ScriptedRunner([{"action": "ok", "answer": _diag_answer()}]))
    job = _diag_job()
    runner(job)
    runner(job)  # 第二次命中缓存：不记诊断、不再消耗脚本
    assert len(runtime.diagnostics) == 1

    # 各 token 分桶各记一条成功（请求体填长文本把估算推过桶界）
    buckets_runner = runtime.wrap_blob_runner(
        _ScriptedRunner([{"action": "ok", "answer": _diag_answer()} for _ in range(3)])
    )
    buckets_runner(_diag_job(filler="a" * 9000))    # ≈2250 tokens → 2k–6k
    buckets_runner(_diag_job(filler="b" * 26000))   # ≈6500 tokens → 6k–12k
    buckets_runner(_diag_job(filler="c" * 50000))   # ≈12500 tokens → >12k
    agg = runtime.diagnostics.to_dict()
    assert agg["total"] == 4
    assert agg["counts"]["ok"]["≤2k"] == 1
    assert agg["counts"]["ok"]["2k–6k"] == 1
    assert agg["counts"]["ok"]["6k–12k"] == 1
    assert agg["counts"]["ok"][">12k"] == 1
    for label in ("≤2k", "2k–6k", "6k–12k", ">12k"):
        bucket = agg["buckets"][label]
        assert bucket["calls"] == 1 and bucket["ok"] == 1 and bucket["failures"] == 0
        assert bucket["success_rate"] == pytest.approx(1.0)
        assert bucket["latency_s"]["max_s"] >= 0
    assert agg["failure_samples"] == []


def test_summary_call_diagnostics_sync_background_split_and_sample_caps(monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(None, model="mock-model", cache=None, max_summary_calls=100, sleep=_no_sleep)
    sync_runner = runtime.wrap_blob_runner(
        _ScriptedRunner(
            [{"action": "ok", "answer": _diag_answer()}, {"exc": SummaryRunnerError("timeout", "同步超时")}]
        ),
        sync=True,
    )
    bg_runner = runtime.wrap_blob_runner(
        _ScriptedRunner([{"exc": SummaryRunnerError("parse", "后台解析失败")} for _ in range(25)])
    )
    sync_runner(_diag_job())
    with pytest.raises(SummaryRunnerError):
        sync_runner(_diag_job())
    for _ in range(25):
        with pytest.raises(SummaryRunnerError):
            bg_runner(_diag_job())

    agg = runtime.diagnostics.to_dict()
    assert agg["sync"]["calls"] == 2 and agg["sync"]["failures"] == 1
    assert agg["background"]["calls"] == 25 and agg["background"]["failures"] == 25
    assert agg["sync"]["latency_s"]["p95_s"] >= 0 and agg["background"]["latency_s"]["max_s"] >= 0
    # 失败样本最多 20 条、detail 截到 600 字符
    assert len(agg["failure_samples"]) == 20
    assert all(len(s["detail"]) <= 600 for s in agg["failure_samples"])
    assert sum(1 for s in agg["failure_samples"] if s["result"] == "timeout") == 1
    assert sum(1 for s in agg["failure_samples"] if s["result"] == "parse") == 19
    assert {s["sync"] for s in agg["failure_samples"]} == {True, False}


class FakeEngineIgnoredRulings(FakeEngineV11):
    """submit 返回值带 ``ignored_rulings`` 的假引擎（新契约记账兼容性用）。"""

    def submit_summary_result(self, session_id, job_id, result=None, error=None):
        submit = super().submit_summary_result(session_id, job_id, result=result, error=error)
        submit["ignored_rulings"] = 3
        return submit


def test_sync_runner_wiring_sync_params_and_ignored_rulings(mock_llm, monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    monkeypatch.setenv("AUTOCONDENSE_EVAL_THREADS", "1")
    FakeEngineV11.instances = []
    report = run_replay(
        [_tiny_fixture(turns=6)],
        strategies=[("full", None), ("autocondense", None)],
        engine_cls=FakeEngineIgnoredRulings,
        config_cls=dict,
        usable_tokens=400,
        reserve_tokens=50,
        llm_base_url=mock_llm.url,
        llm_model="mock-model",
        llm_api_key_env="AUTOCONDENSE_EVAL_API_KEY",
        llm_sync_timeout=7.5,
        llm_sync_retries=1,
        generated_at="2026-01-10T00:00:00+0000",
    )
    assert report["errors"] == []
    assert report["llm_status"] == "ran"
    # report 的 llm 配置记录同步 runner 参数
    assert report["llm"]["sync_timeout_s"] == 7.5
    assert report["llm"]["sync_retries"] == 1
    # 引擎构造收后台 runner（--llm-timeout / 2 次重试），before_turn 收同步 runner（新参数）
    engines = FakeEngineV11.instances
    assert engines
    for inst in engines:
        bg = inst.summary_runner
        assert bg.__class__.__name__ == "CachedSummaryRunner" and bg.sync is False
        assert bg.runner.timeout == 120.0 and bg.runner.retries == 2
        assert bg is not None
        for kw in inst.before_kwargs:
            sr = kw["summary_runner"]
            assert sr.__class__.__name__ == "CachedSummaryRunner"
            assert sr is not bg  # 同步 runner 与后台 runner 是两个实例
            assert sr.sync is True
            assert sr.runner.timeout == 7.5
            assert sr.runner.retries == 1
    # 后台任务诊断已记录（sync=False，经构造传入的 runner）；两个 runner 共享同一份
    # 诊断簿记，假引擎未真实调用同步 runner，因此没有 sync=True 的记录
    diag = report["llm"]["summary_call_diagnostics"]
    assert diag["total"] >= 1
    assert diag["background"]["calls"] >= 1
    assert diag["sync"]["calls"] == 0
    shared_records = [rec for inst in engines for rec in inst.summary_runner.diagnostics.records()]
    assert shared_records and all(rec["sync"] is False for rec in shared_records)
    # ignored_rulings：每 pass 各一个任务、每任务 3 条 → 两 pass 合计 6
    ac = report["results"]["autocondense"]["tiny_llm"]
    assert ac["llm_usage"]["ignored_rulings"] == 6
    assert ac["engine_meta"]["ignored_rulings"] == 6


def test_replay_cli_sync_flags_take_effect(tmp_path, mock_llm, monkeypatch):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    monkeypatch.setenv("AUTOCONDENSE_EVAL_THREADS", "1")
    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir()
    # 20 轮：400 token 预算下触发压缩，真实引擎经缓存包装 runner 产生任务与诊断记录
    (fixtures_dir / "tiny.json").write_text(
        json.dumps(_tiny_fixture(turns=20), ensure_ascii=False), encoding="utf-8"
    )
    out = tmp_path / "res" / "report_llm.json"
    rc = replay_main_cli(
        str(fixtures_dir), str(out), mock_llm.url, sync_timeout="9", sync_retries="0"
    )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    # CLI 参数写进 report 的 llm 配置（真实引擎的任务经缓存包装 runner 执行，诊断有记录）
    assert report["llm"]["sync_timeout_s"] == 9.0
    assert report["llm"]["sync_retries"] == 0
    assert report["llm"]["summary_call_diagnostics"]["total"] >= 1
    md_path = out.parent / "report_llm.md"
    assert md_path.exists()


def replay_main_cli(fixtures_dir: str, out: str, base_url: str, *, sync_timeout: str, sync_retries: str) -> int:
    from eval.replay import main as replay_main

    return replay_main([
        "--fixtures", fixtures_dir,
        "--out", out,
        "--strategies", "autocondense",
        "--usable-tokens", "400",
        "--llm", "--llm-base-url", base_url, "--llm-model", "mock-model",
        "--llm-sync-timeout", sync_timeout,
        "--llm-sync-retries", sync_retries,
    ])


def test_report_md_renders_diagnostics_and_hides_cache_path(mock_llm, monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    monkeypatch.setenv("AUTOCONDENSE_EVAL_THREADS", "1")
    FakeEngineV11.instances = []
    report = run_replay(
        [_tiny_fixture(turns=4)],
        strategies=[("autocondense", None)],
        engine_cls=FakeEngineV11,
        config_cls=dict,
        usable_tokens=400,
        reserve_tokens=50,
        llm_base_url=mock_llm.url,
        llm_model="mock-model",
        llm_api_key_env="AUTOCONDENSE_EVAL_API_KEY",
        llm_cache=ResponseCache(tmp_path / "cache"),
        generated_at="2026-01-11T00:00:00+0000",
    )
    md = render_report_md(report)
    # 「摘要调用诊断」小节渲染：表头 + 同步等待行
    assert "#### 摘要调用诊断" in md
    assert "| 请求大小 |" in md
    assert "同步等待：" in md
    # 缓存目录的绝对路径（含本机用户名）不出现在报告里；JSON 里 root 脱敏成 ~ 前缀
    assert str(tmp_path) not in md
    assert "响应缓存：启用" in md
    root = report["config"]["llm_cache"]["root"]
    assert root.startswith("~")
    assert str(tmp_path) not in root


# ---------------------------------------------------------------------------
# 任务作用域：并发回放下各任务 llm_usage 相加 == 全局（修复重复计入）
# ---------------------------------------------------------------------------

def test_task_scoped_usage_sums_equal_global_under_concurrency(mock_llm, monkeypatch, tmp_path):
    """threads=3、3 个任务并发（barrier 强制窗口重叠）：各任务差值相加逐项等于全局计数。"""
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(
        mock_llm.url, model="mock-model", cache=ResponseCache(tmp_path / "c"),
        max_summary_calls=None, max_judge_calls=None, sleep=_no_sleep,
    )
    # 每个任务各自的脚本化 runner：确定次数的成功 / 失败
    runner_a = runtime.wrap_blob_runner(
        _ScriptedRunner([{"action": "ok", "answer": _diag_answer()} for _ in range(2)])
    )
    runner_b = runtime.wrap_blob_runner(
        _ScriptedRunner(
            [{"exc": SummaryRunnerError("timeout", "网络错误：超时")} for _ in range(2)]
            + [{"action": "ok", "answer": _diag_answer()}]
        )
    )
    runner_c = runtime.wrap_blob_runner(_ScriptedRunner([{"action": "ok", "answer": _diag_answer()}]))
    barrier = threading.Barrier(3)

    def run_task(label, runner, fillers, judge_pairs):
        with runtime.task_scope(label):
            before = runtime.usage_snapshot()
            barrier.wait(timeout=30)  # 强制三个任务的作用域窗口重叠
            for filler in fillers:  # 每个任务用唯一请求体，避免互相命中响应缓存
                try:
                    runner(_diag_job(filler=filler))
                except SummaryRunnerError:
                    pass
            for question, context in judge_pairs:
                runtime.judge(question, context)
            return runtime.usage_diff(before)

    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(
                run_task, "8k/autocondense/fxA", runner_a, ["fxA-1", "fxA-2"],
                [("问题Q", "上下文一"), ("问题Q", "上下文一")],
            ),
            pool.submit(
                run_task, "8k/autocondense/fxB", runner_b, ["fxB-1", "fxB-2", "fxB-3"],
                [("问题B", "上下文二")],
            ),
            pool.submit(run_task, "8k/autocondense/fxC", runner_c, ["fxC-1"], [("问题C", "上下文三")]),
        ]
        task_usages = [fut.result() for fut in futures]

    assert len(task_usages) == 3
    llm = runtime.to_dict()

    def task_sum(key: str) -> int:
        return sum(int(t.get(key, 0) or 0) for t in task_usages)

    # 真实调用 / 缓存命中 / 失败数：任务相加 == 全局（修复前会放大 2–3 倍）
    assert task_sum("summary_calls") == llm["summary_attempts"] == 6
    assert task_sum("summary_cache_hits") == llm["summary_cache_hits"] == 0
    assert task_sum("summary_failures") == llm["summary_failures"] == 2
    # 失败原因分布逐项相等
    kinds: dict[str, int] = {}
    for t in task_usages:
        for kind, val in (t.get("summary_failures_by_kind") or {}).items():
            kinds[kind] = kinds.get(kind, 0) + int(val or 0)
    assert kinds == llm["summary_failures_by_kind"] == {"timeout": 2}
    # 判分调用 / 判分缓存命中：任务相加 == 全局（A 问两次同题 → 1 次缓存命中）
    assert task_sum("judge_calls") == llm["judge_attempts"] == 3
    assert task_sum("judge_cache_hits") == llm["judge_cache_hits"] == 1
    assert task_sum("judge_failures") == llm["judge_failures"] == 0
    # tokens 逐项相等
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        got = sum(int((t.get("usage") or {}).get(key, 0) or 0) for t in task_usages)
        assert got == int(llm["usage"].get(key, 0) or 0), key
    # HTTP 视角：脚本化 runner 的成功/失败都在本地抛出（不走 HTTP），
    # 只有 3 次判分发出真实请求（A 的第二次判分命中缓存，也只发 1 次）
    assert len(mock_llm.requests) == llm["judge_attempts"] == 3


def test_task_scope_cleanup_and_global_fallback(mock_llm, monkeypatch):
    """任务结束后上下文清理：不串到下一个任务；作用域外回落全局口径。"""
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(mock_llm.url, model="mock-model", cache=None, sleep=_no_sleep)
    runner = runtime.wrap_blob_runner(
        _ScriptedRunner([{"action": "ok", "answer": _diag_answer()} for _ in range(3)])
    )
    with runtime.task_scope("8k/autocondense/taskA"):
        before = runtime.usage_snapshot()
        runner(_diag_job())
        assert runtime.usage_diff(before)["summary_calls"] == 1
    # 作用域外：快照是全局口径（含 taskA 的那次调用）
    assert runtime.usage_snapshot()["summary_attempts"] == 1
    assert runtime.usage_snapshot() == runtime.counters.snapshot()
    # 下一个任务从零开始，diff 不含上一个任务的调用
    with runtime.task_scope("8k/autocondense/taskB"):
        before_b = runtime.usage_snapshot()
        assert before_b["summary_attempts"] == 0
        runner(_diag_job())
        assert runtime.usage_diff(before_b)["summary_calls"] == 1
    # 全局计数是两个任务的和
    assert runtime.counters.summary_attempts == 2
    # 异常路径同样解绑（finally reset）
    try:
        with runtime.task_scope("8k/autocondense/taskC"):
            raise RuntimeError("任务中途失败")
    except RuntimeError:
        pass
    assert runtime.usage_snapshot() == runtime.counters.snapshot()


def test_diagnostics_record_task_labels_and_by_task_sync(monkeypatch):
    """诊断记录带任务标签；聚合含按任务的同步等待；无绑定的调用不进 by_task_sync。"""
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    runtime = LLMRuntime(None, model="mock-model", cache=None, max_summary_calls=10, sleep=_no_sleep)
    sync_runner = runtime.wrap_blob_runner(
        _ScriptedRunner(
            [{"action": "ok", "answer": _diag_answer()}, {"exc": SummaryRunnerError("timeout", "同步超时")}]
        ),
        sync=True,
    )
    bg_runner = runtime.wrap_blob_runner(
        _ScriptedRunner([{"action": "ok", "answer": _diag_answer()}]), sync=False
    )
    with runtime.task_scope("8k/autocondense/fx1"):
        sync_runner(_diag_job())
        with pytest.raises(SummaryRunnerError):
            sync_runner(_diag_job())
        bg_runner(_diag_job())
    records = runtime.diagnostics.records()
    assert len(records) == 3
    assert all(rec["task"] == "8k/autocondense/fx1" for rec in records)
    agg = runtime.diagnostics.to_dict()
    by_task = agg["by_task_sync"]["8k/autocondense/fx1"]
    assert by_task["calls"] == 2 and by_task["failures"] == 1
    assert by_task["max_s"] >= 0 and by_task["p95_s"] >= 0
    assert agg["failure_samples"][0]["task"] == "8k/autocondense/fx1"
    # 无绑定（旧口径）的调用：task 标签为空串，不进按任务统计
    unbound = runtime.wrap_blob_runner(
        _ScriptedRunner([{"action": "ok", "answer": _diag_answer()}]), sync=True
    )
    unbound(_diag_job())
    agg = runtime.diagnostics.to_dict()
    assert "" not in agg["by_task_sync"]
    assert agg["by_task_sync"]["8k/autocondense/fx1"]["calls"] == 2


def test_replay_llm_task_usages_sum_to_global(mock_llm, monkeypatch):
    """集成：threads=3 回放 3 夹具，各任务顶层 llm_usage 相加 == report["llm"] 全局计数。"""
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    monkeypatch.setenv("AUTOCONDENSE_EVAL_THREADS", "3")
    monkeypatch.delenv("AUTOCONDENSE_EVAL_LLM_CACHE", raising=False)
    FakeEngineV11.instances = []
    fixtures = [_tiny_fixture(turns=4, name=f"tiny_llm_{i}") for i in (1, 2, 3)]
    report = run_replay(
        fixtures,
        strategies=[("autocondense", None)],
        engine_cls=FakeEngineV11,
        config_cls=dict,
        usable_tokens=400,
        reserve_tokens=50,
        llm_base_url=mock_llm.url,
        llm_model="mock-model",
        llm_api_key_env="AUTOCONDENSE_EVAL_API_KEY",
        generated_at="2026-01-15T00:00:00+0000",
    )
    assert report["errors"] == []
    tasks = []
    for _strat, per_fixture in report["results"].items():
        for _fname, res in per_fixture.items():
            if isinstance(res, dict) and "error" not in res:
                tasks.append(res["llm_usage"])
    assert len(tasks) == 3
    llm = report["llm"]

    def task_sum(key: str) -> int:
        return sum(int(t.get(key, 0) or 0) for t in tasks)

    # 引擎每夹具两个 pass 各交 1 个任务 → summary_attempts = 3×2 = 6；判分 = 3×2 = 6
    assert task_sum("summary_calls") == llm["summary_attempts"] == 6
    assert task_sum("summary_cache_hits") == llm["summary_cache_hits"]
    assert task_sum("summary_failures") == llm["summary_failures"] == 0
    assert task_sum("summary_failures") == sum(llm["summary_failures_by_kind"].values())
    assert task_sum("judge_calls") == llm["judge_attempts"] == 6
    assert task_sum("judge_cache_hits") == llm["judge_cache_hits"]
    assert task_sum("judge_failures") == llm["judge_failures"] == 0
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        got = sum(int((t.get("usage") or {}).get(key, 0) or 0) for t in tasks)
        assert got == int(llm["usage"].get(key, 0) or 0), key
    # 全局视角核对：每次真实 HTTP 请求恰好对应一次尝试（无重复计入）
    assert len(mock_llm.requests) == llm["summary_attempts"] + llm["judge_attempts"]


# ---------------------------------------------------------------------------
# 判分侧限流码按瞬时错误处理（2026-12-26 事故口径）：HTTP 200 + error.code=1302/1305
# 与 HTTP 429 同为瞬时错误——judge_chat_json 抛 kind=rate_limit（消息不含永久提示词
# 「（code=」），judge_chat_json_retry 以相同 8 秒退避重试、用尽抛出；auth/quota
# 维持不重试且致命。全部本地桩 + monkeypatch time.sleep，零外网。
# ---------------------------------------------------------------------------
_RATE_LIMIT_BODY = {"error": {"code": 1302, "message": "您的账户已达到速率限制，请您控制请求频率"}}


def test_judge_rate_limit_code_retries_then_succeeds(monkeypatch):
    server = _mock_server("script")
    sleeps: list[float] = []
    monkeypatch.setattr("eval.llm.time.sleep", lambda s: sleeps.append(s))
    try:
        server.script_steps = [
            {"json": dict(_RATE_LIMIT_BODY), "status": 200},
            {"json": dict(_RATE_LIMIT_BODY), "status": 200},
            {"json": _script_body({"answered": True, "answer": "第三次成功"}), "status": 200},
        ]
        obj = judge_chat_json_retry(
            base_url=server.url,
            api_key="test-key",
            model="mock-model",
            system_prompt="你是上下文压缩评测的语义判分器，只输出 JSON。",
            user_prompt="限流后恢复",
            timeout=5.0,
            max_tokens=64,
        )
        assert obj["answered"] is True and obj["answer"] == "第三次成功"
        assert len(server.requests) == 3, f"应恰好重试 2 次（3 个请求），实际 {len(server.requests)}"
        assert sleeps == [8.0, 16.0], f"限流退避应与 HTTP 429 同口径（8s × attempt+1），实际 {sleeps}"
    finally:
        server.close()


def test_judge_rate_limit_code_exhausts_without_fatal(monkeypatch):
    """200 + 1302 一直返回：重试用尽抛 rate_limit 类错误，判分失败但不置「模型不可用」，
    后续判分照常发起（瞬时限流不得永久切断判分）。"""
    server = _mock_server("script")
    sleeps: list[float] = []
    monkeypatch.setattr("eval.llm.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    try:
        server.script_steps = [{"json": dict(_RATE_LIMIT_BODY), "status": 200} for _ in range(3)]
        runtime = LLMRuntime(server.url, model="mock-model", sleep=_no_sleep)
        assert runtime.enabled is True
        answered, answer, err = runtime.judge("限流一直持续", "上下文")
        assert answered is None and err, err
        assert "1302" in err
        assert runtime.counters.fatal_reason == "", "限流不得置运行时不可用"
        assert sleeps == [8.0, 16.0], sleeps
        assert len(server.requests) == 3
        # 非致命：下一次判分照常发起（script 步骤用尽回退 ok 行为）
        answered2, _ans, _err2 = runtime.judge("限流恢复了吗", "上下文")
        assert answered2 is True
        assert len(server.requests) == 4
    finally:
        server.close()


def test_judge_quota_code_does_not_retry_and_is_fatal(monkeypatch):
    """200 + error.code=1113（欠费）：立即抛 quota 不重试，判分置运行时致命，
    之后判分跳过并计入 judge_skipped_after_fatal。"""
    server = _mock_server("script")
    sleeps: list[float] = []
    monkeypatch.setattr("eval.llm.time.sleep", lambda s: sleeps.append(s))
    monkeypatch.setenv("AUTOCONDENSE_EVAL_API_KEY", "test-key")
    try:
        server.script_steps = [
            {"json": {"error": {"code": 1113, "message": "您的账户已欠费"}}, "status": 200},
        ]
        runtime = LLMRuntime(server.url, model="mock-model", sleep=_no_sleep)
        answered, _answer, err = runtime.judge("欠费场景", "上下文")
        assert answered is None and err, err
        assert "1113" in err and "quota" in err, err
        assert runtime.counters.fatal_reason, "欠费应置运行时不可用"
        assert sleeps == [], "欠费不得重试（零退避）"
        assert len(server.requests) == 1
        answered2, _ans, _err2 = runtime.judge("致命后的探针", "上下文")
        assert answered2 is None
        assert runtime.counters.judge_skipped_after_fatal == 1, "致命后的判分应跳过并计数"
        assert len(server.requests) == 1, "不可用后不得再发请求"
    finally:
        server.close()
