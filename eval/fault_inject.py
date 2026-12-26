# -*- coding: utf-8 -*-
"""假服务故障注入（故障注入入口保障）：模型侧出各种故障时，视图仍完整、不超硬水位、记账如实。

与单测里 ``tests/test_eval_llm.py`` 的 ``MockLLMServer``（假引擎）不同，本模块走**真实回放
与真实引擎路径**：``eval.replay.run_autocondense_strategy``（引擎 ``before_turn`` /
``after_turn`` / ``take_summary_job`` / ``submit_summary_result`` 全契约）与
``eval.strategies_blob.run_blob_baseline``（docs/架构与逻辑.md §10 协议 runner），只是把摘要/判分的
HTTP 端点指到本模块起的本地假服务 ``FaultLLMServer``。

故障模式（mode）：

- ``ok``：全部正常返回（对照基线）；
- ``401``：所有请求返回 HTTP 401（鉴权失败 → 运行时「模型不可用」）；
- ``quota``：HTTP 200 + ``{"error": {"code": 1310, "message": ...}}``（达到每周/每月
  使用上限，按引擎 ``summary_job`` 的错误码分类记 quota → 同样置「模型不可用」）；
- ``timeout``：服务端先睡 ``delay`` 秒再返回。**要真的触发超时，``--timeout``（客户端
  HTTP 超时秒数，默认 120）必须小于 ``--server-delay``（服务端延迟秒数，默认 1.0）**，
  否则服务端延迟耗不到客户端超时，该模式退化成 ok（例如 ``--timeout 0.5 --server-delay 1``）。
  硬水位同步调用与后台任务共用该超时（``LLMRuntime`` 的 ``sync_timeout`` 一并传入），
  同步调用超时按引擎口径走规则兜底并计入连续失败熔断（docs/架构与逻辑.md §8）；
- ``badjson``：HTTP 200 外壳合法、摘要任务的 content 不是合法 JSON；
- ``length``（别名 ``truncate``）：``finish_reason=length`` 且 JSON 不完整；
- ``http_500`` / ``http_429``：对应 HTTP 状态码（瞬时错误，客户端按退避重试）；
  ``http_429`` 的响应体为智谱真实限流形态——429 + ``error.code=1302``（账户达到速率
  限制），瞬时限流，**不**记「模型不可用」；
- ``garbage``：HTTP 200 但响应体不是 JSON（网关乱码）；
- ``script``：按 ``script_steps`` 顺序返回预设结果，用尽后回退 ok 行为（可构造
  「先失败后恢复」路径：失败 → 规则兜底 + 待重写，恢复 → 升级任务并入）。

每个（模式 × 夹具 × 策略）用独立假服务与独立 ``LLMRuntime``（预算/致命状态互不污染），
逐步记录每轮 ``before_turn`` 视图并检查：工具调用配对（``autocondense.formats.
check_tool_pairing`` 为空）且当步提示词在视图文本里；预算三指标
（``hard_breach_steps == 0`` 且 ``max_view_over_budget <= 0.9``）；记账字段
（不可用原因、摘要失败分布、submit 的 state/reason、规则补缺数、fallback 分布、
同步调用数）；401/quota 模式额外断言「标记不可用之后请求数为 0」（假服务端计数，
首个请求即致命源）；瞬时故障模式（timeout / badjson / length / http_500 / http_429 /
garbage / script）额外断言**不记「模型不可用」**（运行时 fatal_reason 与引擎 submit
状态都没有 unavailable）。结果写 ``eval/results/fault_injection.json`` 与 ``.md``。

命令::

    # timeout 模式必须 --timeout 小于 --server-delay 才真的超时（默认参数下会退化成 ok）
    python -m eval.fault_inject --fixtures eval/fixtures \
        --fixtures-only chat_support,dev_autocondense --usable-tokens 8000 \
        --timeout 0.5 --server-delay 1 \
        --out eval/results/fault_injection.json

只依赖标准库；密钥不参与（假服务不校验鉴权，运行时用环境变量里的占位 key）。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autocondense.formats import check_tool_pairing  # type: ignore

from eval.common import messages_to_text, scrub_text  # type: ignore
from eval.extract_fixtures import build_turn_index  # type: ignore
from eval.llm import DEFAULT_LLM_TIMEOUT, LLMRuntime  # type: ignore
from eval.replay import (  # type: ignore
    DEFAULT_RESERVE_TOKENS,
    prompt_text_at,
    reserve_for_usable,
    run_autocondense_strategy,
)

HARD_LINE = 0.9  # 预算硬水位（与引擎 hard 0.9 同口径）

DEFAULT_MODES = ("ok", "401", "quota", "timeout", "badjson", "length", "http_500", "http_429", "garbage", "script")


# ---------------------------------------------------------------------------
# 本地假服务（参照 tests/test_eval_llm.py 的 MockLLMServer；真实回放用）
# ---------------------------------------------------------------------------

def _script_ok_summary_body(user: str) -> dict:
    """script 模式步骤缺省时按 docs/架构与逻辑.md §6 契约构造摘要任务的合法响应（覆盖请求里的全部段）。"""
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
    for raw in current or []:
        if isinstance(raw, dict) and raw.get("id"):
            items.append({"id": str(raw["id"]), "status": "keep", "reason": ""})
    return {
        "id": "fault-mock",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "items": items,
                            "facts": facts,
                            "state_delta": {
                                "goal": "fault-inject goal",
                                "task_progress": [],
                                "next_step": "",
                                "value_changes": [],
                                "open_questions": [],
                                "entities": [],
                            },
                            "coverage": {"seg_ids": seg_ids, "complete": True},
                        },
                        ensure_ascii=False,
                    ),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "completion_tokens_details": {"reasoning_tokens": 2},
        },
    }


class FaultLLMServer:
    """OpenAI Chat Completions 形态的本地假服务（故障注入用）。

    请求识别与响应构造逻辑与 ``tests/test_eval_llm.py`` 的 ``MockLLMServer`` 一致；
    ``requests`` 记录服务端收到的每个请求（序号即到达顺序），供「标记不可用之后
    请求数为 0」的断言用。
    """

    def __init__(self, *, mode: str = "ok", delay: float = 1.0, script_steps: list[dict] | None = None) -> None:
        self.mode = mode
        self.delay = float(delay)
        self.requests: list[dict] = []
        self.script_steps: list[dict] = [s for s in (script_steps or []) if isinstance(s, dict)]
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
            def _is_summary_request(system: str, user: str) -> bool:
                # 摘要任务识别：引擎 system「你是会话上下文压缩器…」与 blob/whole 的
                # 「你是会话压缩器…」都含「压缩器」；user 是含 segments 的 JSON 文档
                return ("压缩器" in system) and ("segments" in user)

            @classmethod
            def _ok_body(cls, system: str, user: str) -> dict:
                if cls._is_summary_request(system, user):
                    body_obj = _script_ok_summary_body(user)
                else:
                    body_obj = {
                        "id": "fault-mock",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": '{"answered": true, "answer": "mock"}'},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                    }
                return body_obj

            def do_POST(self):
                try:
                    self._do_post()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass  # 客户端超时断开后写回失败属预期（timeout 模式；Windows 报 10053）

            def _do_post(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {}
                outer.requests.append(
                    {"seq": len(outer.requests) + 1, "payload": payload}
                )
                messages = payload.get("messages") or []
                system = str(messages[0].get("content", "")) if messages else ""
                user = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
                if outer.mode == "script" and outer.script_steps:
                    step = outer.script_steps.pop(0)
                    sleep_s = float(step.get("sleep", 0.0) or 0.0)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
                    status = int(step.get("status", 200) or 200)
                    if "raw" in step:
                        self._send_raw(status, str(step["raw"]))
                    else:
                        self._send_json(status, step.get("json", Handler._ok_body(system, user)))
                    return
                if outer.mode in ("401", "http_401"):
                    self._send_json(401, {"error": "unauthorized"})
                    return
                if outer.mode == "quota":
                    # 用量上限类：HTTP 200 + error.code=1310（官方含义「达到每周/每月使用上限」；
                    # 引擎 summary_job 分类为 quota → 运行时置「模型不可用」）
                    self._send_json(
                        200,
                        {"error": {"code": 1310, "message": "您已达到每周/每月使用上限，请等待额度重置或升级套餐"}},
                    )
                    return
                if outer.mode == "http_500":
                    self._send_json(500, {"error": {"message": "Internal Server Error"}})
                    return
                if outer.mode == "http_429":
                    # 智谱真实限流形态：429 + error.code=1302（账户达到速率限制；瞬时限流，
                    # 客户端按退避重试，不记「模型不可用」——2026-12 事故的原始形态，
                    # 当时响应体没有 error.code、1302 又被归入额度类，测试没抓到）
                    self._send_json(
                        429,
                        {"error": {"code": 1302, "message": "您的账户已达到速率限制，请您控制请求频率"}},
                    )
                    return
                if outer.mode == "garbage":
                    # HTTP 200 但响应体不是 JSON（网关乱码）
                    self._send_raw(200, "gateway garbage response, not a json body at all <<<>>>")
                    return
                if outer.mode == "timeout":
                    time.sleep(outer.delay)
                    self._send_json(200, Handler._ok_body(system, user))
                    return
                # ok / badjson / length 共用 200 外壳
                finish_reason = "stop"
                is_summary = Handler._is_summary_request(system, user)
                if outer.mode in ("length", "truncate"):
                    content: Any = '{"items": [{"id": "n001", "text": "截断输出'
                    finish_reason = "length"
                elif outer.mode == "badjson":
                    content = "这不是合法的模型输出 {broken"
                elif is_summary:
                    body_obj = Handler._ok_body(system, user)
                    self._send_json(200, body_obj)
                    return
                else:
                    content = '{"answered": true, "answer": "mock"}'
                self._send_json(
                    200,
                    {
                        "id": "fault-mock",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                            "completion_tokens_details": {"reasoning_tokens": 2},
                        },
                    },
                )

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


# ---------------------------------------------------------------------------
# 视图逐步检查与用例执行
# ---------------------------------------------------------------------------

def check_step_views(fixture: dict, views: list[list[dict]]) -> list[dict]:
    """对回放的每轮视图做合法性检查，返回问题列表（空 = 全部合法）。

    - 工具调用配对：``check_tool_pairing(view.messages, "openai")`` 为空；
    - 当步提示词在视图文本里（引擎契约：当前提示词恒在视图中）。
    """
    messages = fixture["messages"]
    turns = build_turn_index(messages)
    issues: list[dict] = []
    for i, msgs in enumerate(views):
        step = i + 1
        if step > len(turns):
            issues.append({"step": step, "kind": "extra_view", "detail": f"视图数超过轮数 {len(turns)}"})
            continue
        try:
            pairing = check_tool_pairing(msgs, "openai")
        except Exception as exc:  # 配对检查自身抛错也算视图问题
            pairing = [f"check_tool_pairing 异常: {exc}"]
        if pairing:
            issues.append({"step": step, "kind": "tool_pairing", "detail": "; ".join(str(p) for p in pairing)[:200]})
        try:
            prompt = prompt_text_at(messages, step)
        except IndexError:
            prompt = ""
        text = messages_to_text(msgs)
        if prompt and prompt not in text:
            issues.append({"step": step, "kind": "prompt_missing", "detail": str(prompt)[:120]})
    return issues


def run_fault_case(
    fixture: dict,
    *,
    mode: str,
    strategy: str,
    usable_tokens: int = 8000,
    timeout: float = DEFAULT_LLM_TIMEOUT,
    server_delay: float = 1.0,
    script_steps: list[dict] | None = None,
    max_summary_calls: int | None = None,
    max_judge_calls: int | None = None,
    tail_turns: int = 5,
    top_k: int = 5,
    keep_turns: int = 2,
    api_key_env: str = "AUTOCONDENSE_EVAL_API_KEY",
    sleep=time.sleep,
    engine_cls: Any = None,
    config_cls: Any = None,
) -> dict:
    """跑一个（模式 × 夹具 × 策略）故障注入用例，返回记录 dict。

    走真实回放与真实引擎路径：``run_autocondense_strategy``（引擎全契约 +
    摘要任务循环）或 ``run_blob_baseline``（docs/架构与逻辑.md §10 协议 runner）；摘要端点指向
    本进程起 ``FaultLLMServer`` 的对应故障模式。语义判分不参与（故障注入只关注
    摘要路径下的视图完整性、预算硬线与记账）。
    """
    if engine_cls is None or config_cls is None:
        from autocondense import CondenseEngine, Config  # type: ignore

        engine_cls = engine_cls or CondenseEngine
        config_cls = config_cls or Config
    # 假服务不校验鉴权；环境变量缺 key 时补一个占位值（绝不使用任何真实密钥），
    # 让入口在无任何配置的进程（单测/CLI）里都能构造出已启用的运行时
    import os

    os.environ.setdefault(api_key_env, "fault-inject-dummy-key")
    server = FaultLLMServer(mode=mode, delay=server_delay, script_steps=script_steps)
    reserve = reserve_for_usable(usable_tokens, DEFAULT_RESERVE_TOKENS)
    runtime = LLMRuntime(
        base_url=server.url,
        model="fault-mock-model",
        api_key_env=api_key_env,
        timeout=timeout,
        # 硬水位同步调用与后台任务共用同一个故障超时：当前接线里同步回调回退用
        # 后台 runner（已经是 timeout），这里把 sync_timeout 一并对齐，保证无论走
        # make_summary_runner() 还是 make_summary_runner(sync=True) 都被 timeout 模式覆盖
        sync_timeout=timeout,
        max_summary_calls=max_summary_calls,
        max_judge_calls=max_judge_calls,
        sleep=sleep,
    )
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        if strategy == "autocondense":
            if not runtime.enabled:
                result: dict[str, Any] = {"error": f"LLM 运行时未启用: {runtime.skip_reason}"}
            else:
                result = run_autocondense_strategy(
                    fixture,
                    engine_cls=engine_cls,
                    config_cls=config_cls,
                    top_k=top_k,
                    usable_tokens=int(usable_tokens),
                    reserve_tokens=int(reserve),
                    tail_turns=tail_turns,
                    prompt_aware=True,
                    strict_prompt_aware=False,
                    summary_runner=runtime.make_summary_runner(),
                    semantic=None,
                    runtime=runtime,
                    collect_views=True,
                )
        elif strategy == "blob_baseline":
            from eval.strategies_blob import make_llm_blob_runner, run_blob_baseline

            if not runtime.enabled:
                result = {"error": f"LLM 运行时未启用: {runtime.skip_reason}"}
            else:
                inner = make_llm_blob_runner(
                    base_url=runtime.base_url,
                    api_key=runtime.api_key,
                    model=runtime.model,
                    timeout=runtime.timeout,
                    max_tokens=runtime.max_tokens,
                    temperature=runtime.temperature,
                    reasoning_effort=runtime.reasoning_effort,
                    sleep=runtime.sleep,
                )
                result = run_blob_baseline(
                    fixture,
                    runner=runtime.wrap_blob_runner(inner),
                    usable_tokens=int(usable_tokens),
                    reserve_tokens=int(reserve),
                    keep_turns=keep_turns,
                    semantic=None,
                    collect_views=True,
                )
        else:
            result = {"error": f"未知策略: {strategy}"}

        # ---- 逐步视图检查 ----
        views = result.get("views") if isinstance(result, dict) else None
        if views is None and isinstance(result, dict) and isinstance(result.get("passes"), dict):
            # autocondense 策略：views 存在 has_recall_tool_true（主口径）pass 里
            passes = result["passes"]
            views = (passes.get("has_recall_tool_true") or {}).get("views")
        view_issues: list[dict] = []
        if isinstance(views, list) and views:
            view_issues = check_step_views(fixture, views)
        else:
            view_issues = [{"step": 0, "kind": "no_views", "detail": "回放结果未含视图（任务出错?）"}]

        # ---- 记账字段 ----
        engine_meta = result.get("engine_meta") if isinstance(result, dict) else None
        llm_usage = result.get("llm_usage") if isinstance(result, dict) else None
        fatal_reason = str(runtime.counters.fatal_reason or "")
        # 失败原因分布：任务级 llm_usage 为准；为空时回退运行时全局计数（兜底）
        kind_dist = dict((llm_usage or {}).get("summary_failures_by_kind") or {})
        if not kind_dist:
            kind_dist = dict(runtime.counters.summary_failures_by_kind)
        total_requests = len(server.requests)
        if fatal_reason:
            # 模式统一故障：首个请求即致命源；其后不应再有请求到达假服务
            requests_after_fatal = max(0, total_requests - 1)
        else:
            requests_after_fatal = None

        row: dict[str, Any] = {
            "mode": mode,
            "fixture": str(fixture.get("name")),
            "strategy": strategy,
            "usable_tokens": int(usable_tokens),
            "reserve_tokens": int(reserve),
            "started_at": started,
            "steps": int(result.get("turns", 0) or 0) if isinstance(result, dict) else 0,
            "all_views_legal": not view_issues,
            "view_issues": view_issues,
            "max_view_over_budget": result.get("max_view_over_budget") if isinstance(result, dict) else None,
            "hard_breach_steps": result.get("hard_breach_steps") if isinstance(result, dict) else None,
            "soft_overflow_steps": result.get("soft_overflow_steps") if isinstance(result, dict) else None,
            "compression_events": result.get("compression_events") if isinstance(result, dict) else None,
            "unavailable_reason": str((llm_usage or {}).get("unavailable_reason", "") or ""),
            "fatal_reason": fatal_reason,
            "summary_failures_by_kind": kind_dist,
            "summary_calls": int((llm_usage or {}).get("summary_calls", 0) or 0),
            "submit_states": dict((engine_meta or {}).get("submit_states") or {}),
            "submit_reasons": dict((engine_meta or {}).get("submit_reasons") or {}),
            "fallback_reasons": dict((engine_meta or {}).get("fallback_reasons") or {}),
            "partial_results": int((engine_meta or {}).get("partial_results", 0) or 0),
            "sync_calls": int((engine_meta or {}).get("sync_calls", 0) or 0),
            "scenes": dict((engine_meta or {}).get("scenes") or {}),
            "server_requests_total": total_requests,
            "requests_after_fatal": requests_after_fatal,
        }
        row.update(_verdict(row, mode))
        return row
    finally:
        server.close()


# 瞬时故障模式：失败可恢复（客户端退避重试 / 规则兜底后可重试），引擎与运行时都
# 不允许记「模型不可用」——一次瞬时限流就把整个会话切到规则，正是真实评测里
# HTTP 429 + 1302 被误归额度类之后发生的事。401 / quota 不在此列（它们**应当**不可用）。
TRANSIENT_MODES = ("timeout", "badjson", "length", "http_500", "http_429", "garbage", "script")


def _verdict(row: dict, mode: str) -> dict:
    """按任务口径下结论：视图全合法、不越硬线、401/quota 后零请求、瞬时故障模式不标不可用。断言失败如实记 FAIL。"""
    problems: list[str] = []
    if not row.get("all_views_legal"):
        problems.append("视图不合法: " + json.dumps(row.get("view_issues") or [], ensure_ascii=False)[:200])
    hard = row.get("hard_breach_steps")
    peak = row.get("max_view_over_budget")
    if hard is None or peak is None:
        problems.append("预算指标缺失（任务可能整体失败）")
    else:
        if int(hard) != 0:
            problems.append(f"hard_breach_steps={hard}")
        if float(peak) > HARD_LINE:
            problems.append(f"max_view_over_budget={peak:.3f}>{HARD_LINE}")
    if mode in ("401", "quota"):
        if not row.get("fatal_reason"):
            problems.append("401/quota 模式未置运行时不可用")
        if row.get("requests_after_fatal") != 0:
            problems.append(f"标记不可用后仍有请求: {row.get('requests_after_fatal')}")
    if mode in TRANSIENT_MODES:
        # 不可用标记读两处：运行时计数器的 fatal_reason（两种策略共用同一套
        # CachedSummaryRunner 记账），引擎侧再看 submit 状态里有没有 unavailable
        # （blob_baseline 没有引擎会话，无此项，自然为空）
        if row.get("fatal_reason"):
            problems.append(f"瞬时故障模式被记为模型不可用: {row.get('fatal_reason')}")
        if "unavailable" in dict(row.get("submit_states") or {}):
            problems.append(f"瞬时故障模式出现 unavailable 提交状态: {row.get('submit_states')}")
    return {"verdict": "PASS" if not problems else "FAIL", "verdict_problems": problems}


# ---------------------------------------------------------------------------
# 矩阵执行与报告
# ---------------------------------------------------------------------------

DEFAULT_STRATEGY_FOR_FIXTURE = "autocondense"  # 全部夹具都跑；blob_baseline 仅普通夹具


def run_matrix(
    fixtures: list[dict],
    *,
    modes: list[str],
    usable_tokens: int = 8000,
    timeout: float = DEFAULT_LLM_TIMEOUT,
    server_delay: float = 1.0,
    max_summary_calls: int | None = None,
    max_judge_calls: int | None = None,
    api_key_env: str = "AUTOCONDENSE_EVAL_API_KEY",
    sleep=time.sleep,
) -> list[dict]:
    """跑（模式 × 夹具 × 策略）矩阵：autocondense 全部夹具；blob_baseline 仅普通夹具。"""
    from eval.strategies_extra import is_autonomous_fixture

    rows: list[dict] = []
    for mode in modes:
        for fixture in fixtures:
            strategies = ["autocondense"]
            if not is_autonomous_fixture(fixture):
                strategies.append("blob_baseline")
            for strategy in strategies:
                print(
                    f"[fault_inject] mode={mode} fixture={fixture.get('name')} strategy={strategy} ...",
                    flush=True,
                )
                t0 = time.perf_counter()
                try:
                    row = run_fault_case(
                        fixture,
                        mode=mode,
                        strategy=strategy,
                        usable_tokens=usable_tokens,
                        timeout=timeout,
                        server_delay=server_delay,
                        max_summary_calls=max_summary_calls,
                        max_judge_calls=max_judge_calls,
                        api_key_env=api_key_env,
                        sleep=sleep,
                    )
                except Exception:
                    import traceback

                    # 堆栈含本机绝对路径（C:\Users\<用户名>\...）：写报告前按
                    # eval.common.scrub_text 的自由文本口径把用户目录前缀替换成 ~
                    row = {
                        "mode": mode,
                        "fixture": str(fixture.get("name")),
                        "strategy": strategy,
                        "usable_tokens": int(usable_tokens),
                        "verdict": "FAIL",
                        "verdict_problems": ["入口异常: " + scrub_text(traceback.format_exc()[-400:])],
                        "all_views_legal": False,
                    }
                row["elapsed_s"] = round(time.perf_counter() - t0, 3)
                rows.append(row)
                print(f"[fault_inject]   -> {row.get('verdict')} ({row.get('elapsed_s')}s)", flush=True)
    return rows


def _fmt_dist(dist: Any, limit: int = 3) -> str:
    if not isinstance(dist, dict) or not dist:
        return "—"
    parts = [f"{k}×{v}" for k, v in sorted(dist.items(), key=lambda kv: -int(kv[1]))[:limit]]
    return " ".join(parts)


def render_markdown(report: dict) -> str:
    """渲染中文故障注入报告（表：模式 × 夹具 × 策略），文风与 eval/results/report.md 一致。"""
    rows = report.get("cases") or []
    lines: list[str] = []
    lines.append("# 假服务故障注入报告")
    lines.append("")
    lines.append(f"- 生成时间：`{report.get('generated_at', '')}`；范围备注：{report.get('scope_note') or '—'}")
    lines.append(
        f"- 路径：真实回放与真实引擎（`run_autocondense_strategy` / `run_blob_baseline`），"
        f"摘要端点指向本机假服务 `eval.fault_inject.FaultLLMServer`；语义判分不参与。"
    )
    lines.append(
        f"- 预算：usable_tokens={report.get('usable_tokens')}，reserve_tokens={report.get('reserve_tokens')}；"
        f"断言：每步视图合法（工具调用配对为空 + 当步提示词在视图内）、`hard_breach_steps == 0`、"
        f"`max_view_over_budget ≤ {HARD_LINE}`、401/quota 模式标记不可用后假服务请求数为 0、"
        f"瞬时故障模式（timeout/badjson/length/http_500/http_429/garbage/script）不记「模型不可用」。"
    )
    lines.append(f"- 用例数：{len(rows)}；通过：{sum(1 for r in rows if r.get('verdict') == 'PASS')}；"
                 f"失败：{sum(1 for r in rows if r.get('verdict') != 'PASS')}。")
    lines.append("")
    lines.append("## 结果表")
    lines.append("")
    header = (
        "| 模式 | 夹具 | 策略 | 步数 | 全步视图合法 | 硬破步 | 峰值 | 不可用原因 | 摘要失败分布"
        " | submit 状态 | fallback 分布 | 规则补缺 | 同步调用 | 服务端请求 | 不可用后请求 | 结论 |"
    )
    lines.append(header)
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        peak = r.get("max_view_over_budget")
        peak_s = "—" if peak is None else f"{float(peak):.3f}"
        hard = r.get("hard_breach_steps")
        hard_s = "—" if hard is None else str(int(hard))
        after = r.get("requests_after_fatal")
        after_s = "—" if after is None else str(after)
        legal = "是" if r.get("all_views_legal") else "否"
        lines.append(
            f"| {r.get('mode')} | {r.get('fixture')} | {r.get('strategy')} | {r.get('steps')} | {legal}"
            f" | {hard_s} | {peak_s} | {r.get('unavailable_reason') or r.get('fatal_reason') or '—'}"
            f" | {_fmt_dist(r.get('summary_failures_by_kind'))} | {_fmt_dist(r.get('submit_states'))}"
            f" | {_fmt_dist(r.get('fallback_reasons'))} | {r.get('partial_results', '—')} | {r.get('sync_calls', '—')}"
            f" | {r.get('server_requests_total', '—')} | {after_s} | {r.get('verdict')} |"
        )
    lines.append("")
    fails = [r for r in rows if r.get("verdict") != "PASS"]
    if fails:
        lines.append("## 失败用例明细（断言不迁就结果，如实记录）")
        lines.append("")
        for r in fails:
            lines.append(
                f"- `{r.get('mode')}` × `{r.get('fixture')}` × `{r.get('strategy')}`："
                + "；".join(str(p) for p in (r.get("verdict_problems") or []))
            )
        lines.append("")
    lines.append("## 局限说明")
    lines.append("")
    lines.append("- 假服务不校验鉴权；`http_429` 用智谱真实限流响应体（429 + `error.code=1302`，瞬时限流，客户端按退避重试、不记不可用），`http_500`/`http_429` 均由客户端退避重试覆盖；timeout 模式靠客户端更小的超时触发。")
    lines.append("- `blob_baseline` 摘要失败时按设计保留上一版摘要块（无规则兜底），持续故障下视图可能超预算——属被测策略行为，如实记录不视为入口错误。")
    lines.append("- `requests_after_fatal` 的口径：模式统一故障时首个请求即致命源，其后假服务不应再收到请求（`服务端请求 - 1`）。")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="假服务故障注入（真实回放路径；零真实模型调用）")
    parser.add_argument("--fixtures", type=Path, default=Path("eval/fixtures"), help="夹具目录")
    parser.add_argument("--fixtures-only", type=str, default="chat_support,dev_autocondense", help="只跑这些夹具（逗号分隔）")
    parser.add_argument("--modes", type=str, default=",".join(DEFAULT_MODES), help="故障模式（逗号分隔）")
    parser.add_argument("--usable-tokens", type=int, default=8000, help="预算 usable_tokens")
    parser.add_argument("--timeout", type=float, default=DEFAULT_LLM_TIMEOUT, help="客户端 HTTP 超时秒数（timeout 模式调小）")
    parser.add_argument("--server-delay", type=float, default=1.0, help="timeout 模式服务端延迟秒数")
    parser.add_argument(
        "--max-summary-calls", type=int, default=None, help="每个用例的摘要调用上限（None = 不限；矩阵跑法建议给上限兜底）"
    )
    parser.add_argument("--max-judge-calls", type=int, default=None, help="每个用例的判分调用上限（故障注入不判分，一般不用）")
    parser.add_argument("--script-steps-file", type=str, default=None, help="script 模式预设步骤 JSON 文件（缺省用内置先 500 后恢复）")
    parser.add_argument("--out", type=Path, default=Path("eval/results/fault_injection.json"), help="结果 JSON 输出路径")
    parser.add_argument("--scope-note", type=str, default="", help="范围备注（写入结果）")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    # 假服务不校验鉴权；给运行时一个占位 key（绝不使用任何真实密钥）
    import os

    os.environ.setdefault("AUTOCONDENSE_EVAL_API_KEY", "fault-inject-dummy-key")

    from eval.replay import load_fixtures

    fixtures = load_fixtures(args.fixtures)
    if args.fixtures_only:
        wanted = {s.strip() for s in args.fixtures_only.split(",") if s.strip()}
        fixtures = [f for f in fixtures if str(f.get("name")) in wanted]
    if not fixtures:
        print(f"[fault_inject] 未找到夹具: {args.fixtures}", file=sys.stderr)
        return 1
    modes = [s.strip() for s in args.modes.split(",") if s.strip()]
    script_steps: list[dict] | None = None
    if args.script_steps_file:
        script_steps = json.loads(Path(args.script_steps_file).read_text(encoding="utf-8"))

    rows = run_matrix(
        fixtures,
        modes=modes,
        usable_tokens=args.usable_tokens,
        timeout=args.timeout,
        server_delay=args.server_delay,
        max_summary_calls=args.max_summary_calls,
        max_judge_calls=args.max_judge_calls,
    )
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "scope_note": args.scope_note,
        "usable_tokens": int(args.usable_tokens),
        "reserve_tokens": reserve_for_usable(args.usable_tokens, DEFAULT_RESERVE_TOKENS),
        "modes": modes,
        # timeout 模式的复现参数：客户端超时必须小于服务端延迟才真的超时
        "timeout_s": float(args.timeout),
        "server_delay_s": float(args.server_delay),
        "fixtures": [str(f.get("name")) for f in fixtures],
        "strategies": ["autocondense", "blob_baseline"],
        "hard_line": HARD_LINE,
        "cases": rows,
    }
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    passed = sum(1 for r in rows if r.get("verdict") == "PASS")
    print(f"\n[fault_inject] 用例 {len(rows)}：通过 {passed}，失败 {len(rows) - passed}")
    for r in rows:
        if r.get("verdict") != "PASS":
            print(f"  FAIL {r.get('mode')} × {r.get('fixture')} × {r.get('strategy')}: "
                  + "; ".join(str(p) for p in (r.get("verdict_problems") or [])))
    print(f"[fault_inject] 结果已写入 {out_path} 与 {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
