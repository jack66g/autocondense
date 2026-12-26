"""整块摘要基线（``blob_baseline``）：「同一个模型写会话级整块摘要」的主流做法。

与 docs/架构与逻辑.md §6（一次大调用契约）/ §10（引擎接口）的契约对齐：

- 视图 token 超过软水位（默认 0.7 × 可用预算）时，把除最近 ``keep_turns`` 个已完成轮
  之外的历史（含逐字用户消息）连同**上一版摘要块条目**一起交给 ``runner``，得到新的
  摘要块；视图 = 前导 system + 摘要块 + 最近 ``keep_turns`` 轮原文 + 当前提示词；
  没有任何回取工具（``top_k`` 仅为接口对齐保留）。
- ``runner`` 是可调用：入参任务描述 dict（含 ``request.system`` / ``request.user``），
  返回解析后的 dict；失败返回 None 或抛异常——与 §10 的 ``summary_runner`` 协议一致。
  请求按 §6 的请求体形状由本模块自行构造（``_build_blob_task``，**不复用引擎的
  请求构造函数**）：``plan.segments_to_fold`` 为要并入的段，``current_items`` 恒为
  **上一版摘要块的全部条目**（带 id 与全文）——这是「整块摘要基线」的语义：每次
  都让模型重写整块，故不采用引擎 §6.2 的成本控制拆分（被提名条目发全文、其余旧
  条目只发 ``existing_items`` 摘要）；响应为 ``items`` / ``facts`` / ``state_delta`` /
  ``coverage``。
- 失败按引擎任务的错误口径记账（``kind`` 取
  timeout/http/auth/truncated/parse/bad_response），与引擎任务同一套错误口径；
  真实模型版 ``make_llm_blob_runner`` 直接用引擎的 ``HTTPSummaryRunner``（评测侧再包
  一层 ``eval.llm.CachedSummaryRunner`` 做响应缓存），不再保留本地的错误分类实现。
- 调用失败的处理：**保留上一版摘要块并记录失败**（``fold_failures``、失败 ``kind``
  分布与 ``last_error``）；覆盖率检查按 docs/架构与逻辑.md §7 的轻量版：带 ``coverage`` 且
  ``complete=False`` 或段清单不齐时视为失败，缺失 ``coverage`` 视为通过。
- 产出与其它策略同口径的指标（复用 ``strategies_extra`` 的指标函数）：视图占比、字面
  召回、约束保留、压缩事件数、峰值、硬破步、软超步、延迟，外加调用次数与 token 用量
  （``llm_usage``）与 ``view_tokens_total`` / ``full_tokens_total``。
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable


from eval.common import estimate_messages_tokens, estimate_tokens, message_text, messages_to_text  # type: ignore
from eval.extract_fixtures import build_turn_index  # type: ignore
# 复用 strategies_extra 的指标函数与预算压力统计，保证与其它策略口径一致。
from eval.strategies_extra import (  # type: ignore
    _constraint_stats,
    _latency_stats,
    _prefix_stability,
    _probe_stats,
    _semantic_fields,
    _semantic_recall,
    _view_ratio,
    budget_pressure_stats,
)
from eval.llm import DEFAULT_LLM_TIMEOUT, SUMMARY_MAX_TOKENS  # type: ignore

DEFAULT_SOFT_RATIO = 0.7

BLOB_SYSTEM_PROMPT = (
    "你是会话压缩器，负责把一段客服 / 商品咨询对话折叠成一块会话级整块摘要。规则："
    "只按给定清单折叠清单内的段，清单外的内容不碰；只输出一个 JSON 对象；"
    "不许编造，用户说过的事实与约束必须逐字摘自用户消息；"
    "响应格式为 {\"items\": [...], \"facts\": [...], \"state_delta\": {...}, \"coverage\": {...}}："
    "items 是摘要条目（id/kind/text/source_seg_ids/status/superseded_by/reason），"
    "只返回新条目和被提名条目的裁定，没被提名的旧条目不要重写；"
    "facts 逐字摘录用户原话（kind 取 fact/constraint/correction/decision）；"
    "coverage.seg_ids 列出本次实际覆盖的段号且 complete 如实标注。"
)


# ---------------------------------------------------------------------------
# runner 构造
# ---------------------------------------------------------------------------

def make_llm_blob_runner(
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: float = DEFAULT_LLM_TIMEOUT,
    max_tokens: int = SUMMARY_MAX_TOKENS,
    temperature: float = 0.0,
    reasoning_effort: str | None = "low",
    retries: int = 2,
    sleep=time.sleep,
) -> Callable[[dict], dict]:
    """构造真实 LLM 版 runner：引擎的 ``HTTPSummaryRunner``（docs/架构与逻辑.md §10 协议）。

    任务描述 dict 进、解析后的响应 dict 出；失败按引擎的错误分类记账（kind 已由
    引擎实现分类）。成本参数与引擎任务一致（``reasoning_effort: "low"``、
    ``temperature = 0``、``max_tokens = 8192``）。密钥只进 ``Authorization`` 头，
    不写入任务描述、缓存或任何落盘内容；响应缓存由调用方的 ``CachedSummaryRunner``
    包装负责，这里不重复做。
    """
    from autocondense.summary_job import HTTPSummaryRunner

    inner = HTTPSummaryRunner(
        base_url,
        api_key,
        model,
        timeout=timeout,
        max_tokens=max_tokens,
        extra_body={"temperature": temperature, "reasoning_effort": reasoning_effort},
        retries=retries,
        sleep=sleep,
    )
    return inner  # HTTPSummaryRunner.__call__(job) 即 docs/架构与逻辑.md §10 协议本身


def _first_sentence(text: str, limit: int = 60) -> str:
    """取第一条用户消息的首句（对齐 docs/架构与逻辑.md §2.5 的规则索引行口径），超长截断。"""
    s = str(text or "").strip()
    for sep in ("。", "！", "？", "；", "\n"):
        if sep in s:
            s = s.split(sep, 1)[0]
            break
    return s[:limit].strip()


def make_rule_blob_runner() -> Callable[[dict], dict | None]:
    """构造确定性规则版 runner（离线冒烟用，零调用）。

    按 docs/架构与逻辑.md §6.3 响应形状产出：每个折叠段一条 ``done`` 条目，条目文本取该段第一条用户
    消息的首句（对齐 §2.5 的规则索引行口径，不逐字回灌整段，避免离线体积膨胀）；
    条目 ``origin = "rule"``。真实模型模式用 ``make_llm_blob_runner``。
    """
    def runner(task: dict) -> dict | None:
        request = task.get("request") or {}
        user = request.get("user")
        try:
            payload = json.loads(user) if isinstance(user, str) else user
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        segments = payload.get("segments") or []
        items: list[dict] = []
        seg_ids: list[str] = []
        for idx, seg in enumerate(segments, start=1):
            if not isinstance(seg, dict):
                continue
            seg_id = str(seg.get("seg_id") or f"s{idx:03d}")
            seg_ids.append(seg_id)
            turn_no = seg.get("turn")
            users = [str(u) for u in seg.get("user_messages") or [] if str(u).strip()]
            head = _first_sentence(users[0]) if users else ""
            text = f"第{turn_no}轮沟通完成：" + head if head else f"第{turn_no}轮沟通完成。"
            items.append(
                {
                    "id": f"n{idx:03d}",
                    "kind": "done",
                    "text": text,
                    "source_seg_ids": [seg_id],
                    "status": "keep",
                    "superseded_by": None,
                    "reason": "",
                    "origin": "rule",
                }
            )
        return {
            "items": items,
            "facts": [],
            "state_delta": {"goal": "", "task_progress": [], "next_step": ""},
            "coverage": {"seg_ids": seg_ids, "complete": True},
        }

    return runner


# ---------------------------------------------------------------------------
# 摘要块内部状态与渲染
# ---------------------------------------------------------------------------

def _new_item(raw: dict, *, origin: str, born_turn: int, seq: int) -> dict:
    """把响应条目规范化为内部条目（缺省值兜底，id 冲突时重新编号）。"""
    return {
        "id": str(raw.get("id") or f"i{seq:04d}"),
        "kind": str(raw.get("kind") or "done"),
        "text": str(raw.get("text") or ""),
        "source_seg_ids": [str(s) for s in (raw.get("source_seg_ids") or [])],
        "status": str(raw.get("status") or "keep"),
        "superseded_by": raw.get("superseded_by"),
        "reason": str(raw.get("reason") or ""),
        "origin": origin,
        "born_turn": int(born_turn),
    }


def _blob_messages(items: list[dict], facts: list[dict], state: dict) -> list[dict]:
    """把摘要块渲染成一条视图消息（dropped 条目不渲染）。"""
    if not items and not facts:
        return []
    lines = ["【会话摘要块】"]
    kept = [it for it in items if it.get("status") != "dropped"]
    for it in kept:
        src = ",".join(it.get("source_seg_ids") or [])
        lines.append(f"- [{it.get('id')}][{it.get('kind')}] {it.get('text')}（来源 {src}）")
    if facts:
        lines.append("【用户事实】")
        for f in facts:
            lines.append(f"- [{f.get('kind')}] {f.get('text')}（{f.get('source_seg_id')}）")
    if isinstance(state, dict) and (state.get("goal") or state.get("next_step")):
        goal = str(state.get("goal") or "")
        next_step = str(state.get("next_step") or "")
        lines.append(f"【状态】目标：{goal}；下一步：{next_step}")
    return [{"role": "user", "content": "\n".join(lines)}]


def _coverage_ok(response: dict, folded_seg_ids: list[str]) -> bool:
    """轻量覆盖率检查：带 coverage 且 complete=False 或段清单不齐时视为失败。"""
    cov = response.get("coverage")
    if not isinstance(cov, dict):
        return True  # 骨架宽容：缺失 coverage 视为通过（引擎侧定稿后再收紧）
    if cov.get("complete") is False:
        return False
    seg_ids = cov.get("seg_ids")
    if isinstance(seg_ids, list):
        have = {str(s) for s in seg_ids}
        if any(s not in have for s in folded_seg_ids):
            return False
    return True


def _merge_blob(
    items: list[dict],
    facts: list[dict],
    state: dict,
    response: dict,
    *,
    origin: str,
    turn: int,
    user_texts_by_seg: dict[str, list[str]],
    usage_totals: dict[str, int],
) -> tuple[list[dict], list[dict], dict]:
    """把 docs/架构与逻辑.md §6.3 响应并进当前摘要块：裁定更新旧条目、追加新条目、事实逐字校验。"""
    by_id = {it["id"]: it for it in items}
    seq = len(items)
    for raw in response.get("items") or []:
        if not isinstance(raw, dict):
            continue
        seq += 1
        item_id = str(raw.get("id") or "")
        if item_id and item_id in by_id:
            # 裁定：更新状态字段，旧文本原样保留（对齐 docs/架构与逻辑.md §7「没被提名的旧条目由引擎原样保留」）
            existing = by_id[item_id]
            existing["status"] = str(raw.get("status") or existing["status"])
            existing["superseded_by"] = raw.get("superseded_by", existing["superseded_by"])
            existing["reason"] = str(raw.get("reason") or existing["reason"])
        else:
            item = _new_item(raw, origin=origin, born_turn=turn, seq=seq)
            if item["text"].strip():
                items.append(item)
                by_id[item["id"]] = item
    # 事实逐字校验：必须是折叠段用户消息的逐字子串（对齐 docs/架构与逻辑.md §7），否则丢弃
    for raw in response.get("facts") or []:
        if not isinstance(raw, dict):
            continue
        text = str(raw.get("text") or "").strip()
        seg_id = str(raw.get("source_seg_id") or "")
        if not text:
            continue
        allowed = user_texts_by_seg.get(seg_id)
        if allowed is None or not any(text in u for u in allowed):
            continue
        facts.append({"text": text, "source_seg_id": seg_id, "kind": str(raw.get("kind") or "fact")})
    delta = response.get("state_delta")
    if isinstance(delta, dict):
        state = delta
    usage = response.get("usage")
    if isinstance(usage, dict):
        for key, val in usage.items():
            try:
                usage_totals[key] = int(usage_totals.get(key, 0) or 0) + int(val)
            except (TypeError, ValueError):
                continue
    return items, facts, state


def _build_blob_task(
    job_id: str,
    folded: list[dict],
    items: list[dict],
    state: dict,
    *,
    pressure: float,
    recent_prompts: list[str],
    turn: int,
) -> dict:
    """按 docs/架构与逻辑.md §6.2 的请求体形状构造一次大调用的任务描述（request.user 是一个 JSON 字符串）。

    整块摘要基线**不复用引擎的请求构造函数**，``current_items`` 恒为上一版摘要块
    的全部条目（带 id 与全文）——基线语义是每次重写整块，不做引擎 §6.2 的
    「被提名条目发全文、其余旧条目只发 ``existing_items`` 摘要」成本控制拆分。
    """
    segments = []
    seg_ids: list[str] = []
    for t in folded:
        seg_id = f"s{t['turn']:03d}"
        seg_ids.append(seg_id)
        segments.append(
            {
                "seg_id": seg_id,
                "turn": t["turn"],
                "user_messages": t["user_messages"],
                "text": t["text"],
            }
        )
    nominees = [
        {
            "id": it.get("id"),
            "kind": it.get("kind"),
            "text": it.get("text"),
            "age_turns": max(0, turn - int(it.get("born_turn", turn))),
            "touched_recently": False,
            "protected": False,
        }
        for it in items
    ]
    plan = {
        "reason": "soft_watermark",
        "pressure": round(float(pressure), 4),
        "segments_to_fold": seg_ids,
        "nominees": nominees,
        "recent_prompts": recent_prompts,
        "active_tasks": [],
    }
    user_payload = {
        "plan": plan,
        "current_items": [
            {"id": it.get("id"), "kind": it.get("kind"), "text": it.get("text"), "source_seg_ids": it.get("source_seg_ids")}
            for it in items
        ],
        "segments": segments,
    }
    return {
        "job_id": job_id,
        "kind": "blob_summary",
        "request": {
            "system": BLOB_SYSTEM_PROMPT,
            "user": json.dumps(user_payload, ensure_ascii=False, sort_keys=False),
        },
        "context": {"seg_ids": seg_ids, "base_blob_version": 0, "reason": "soft_watermark"},
        "batch": {"index": 0, "total": 1},
        "created_turn": int(turn),
        "attempts": 0,
    }


# ---------------------------------------------------------------------------
# 主回放
# ---------------------------------------------------------------------------

def run_blob_baseline(
    fixture: dict,
    *,
    runner: Callable[[dict], dict | None],
    usable_tokens: int,
    reserve_tokens: int,
    keep_turns: int = 2,
    top_k: int = 5,
    soft_ratio: float = DEFAULT_SOFT_RATIO,
    semantic: Any = None,
    collect_views: bool = False,
) -> dict:
    """整块摘要基线回放（普通多轮夹具；无回取工具）。

    - ``runner``：docs/架构与逻辑.md §10 协议的可调用（任务描述 dict → 解析后的 dict | None | 异常）；
    - ``usable_tokens`` / ``reserve_tokens``：与其它策略同口径的预算参数（reserve 仅
      进入返回记录供报告展示，触发条件按软水位 ``soft_ratio × usable_tokens``）；
    - ``keep_turns``：压缩时保留原文的最近已完成轮数（当前提示词永不压缩）；
    - ``top_k``：仅为与其它策略接口对齐保留（整块基线没有回取工具）。
    """
    messages = fixture["messages"]
    turns = build_turn_index(messages)
    probes_by_turn: dict[int, list[dict]] = {}
    for probe in fixture.get("probes") or []:
        try:
            probes_by_turn.setdefault(int(probe.get("ask_turn")), []).append(probe)
        except (TypeError, ValueError):
            continue
    preamble_len = turns[0]["start"] if turns else len(messages)
    preamble = messages[:preamble_len]
    usable = max(1, int(usable_tokens))
    soft_limit = float(usable) * float(soft_ratio)

    blob_items: list[dict] = []
    blob_facts: list[dict] = []
    blob_state: dict = {}
    covered_turns: set[int] = set()
    fold_calls = 0
    fold_failures = 0
    failure_kinds: dict[str, int] = {}
    last_error = ""
    usage_totals: dict[str, int] = {}
    compression_events = 0
    first_compression_step: int | None = None
    event_seen = False
    views: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    latencies: list[float] = []
    event_flags: list[bool] = []
    probe_results: list[dict] = []
    start_wall = time.perf_counter()

    for t_idx, turn in enumerate(turns, start=1):
        prompt_idx = int(turn.get("prompt_index", turn["start"]))
        history = messages[: prompt_idx + 1]
        full_tokens.append(estimate_messages_tokens(history))
        t0 = time.perf_counter()
        turns_h = build_turn_index(history)
        # 最近窗口 = 最近 keep_turns 个已完成轮 + 当前提示词轮（当前提示词永不压缩）
        keep = max(1, int(keep_turns) + 1)
        recent_start = turns_h[-keep]["start"] if len(turns_h) > keep else turns_h[0]["start"]
        window_turns = turns_h[:-keep] if len(turns_h) > keep else []
        foldable = [t for t in window_turns if int(t["turn"]) not in covered_turns]

        # 当前视图：preamble + 摘要块 + 未折叠轮的原文（未折叠 = 最近窗口 + 新增轮）
        def _uncovered_msgs() -> list[dict]:
            out: list[dict] = []
            for t in turns_h:
                if int(t["turn"]) in covered_turns:
                    continue
                out.extend(messages[t["start"] : t["end"]])
            return out

        blob_msg = _blob_messages(blob_items, blob_facts, blob_state)
        view = list(preamble) + blob_msg + _uncovered_msgs()
        view_text_est = estimate_tokens(messages_to_text(view))
        if view_text_est > soft_limit and foldable:
            folded_seg_ids = [f"s{t['turn']:03d}" for t in foldable]
            folded = []
            user_texts_by_seg: dict[str, list[str]] = {}
            for t in foldable:
                seg_msgs = messages[t["start"] : t["end"]]
                users = [str(m.get("content") or "") for m in seg_msgs if m.get("role") == "user"]
                folded.append(
                    {
                        "turn": int(t["turn"]),
                        "user_messages": [u for u in users if u.strip()],
                        "text": messages_to_text(seg_msgs),
                    }
                )
                user_texts_by_seg[f"s{t['turn']:03d}"] = [u for u in users if u.strip()]
            recent_prompts = [
                # content 可能是块列表，用统一的消息文本提取（避免 repr 进请求）
                message_text(messages[int(t["prompt_index"])])
                for t in turns_h[-(keep + 1) : -1]
                if t.get("prompt_index") is not None
            ]
            fold_calls += 1
            task = _build_blob_task(
                f"blob-{t_idx:04d}-{fold_calls:03d}",
                folded,
                blob_items,
                blob_state,
                pressure=view_text_est / float(usable),
                recent_prompts=recent_prompts,
                turn=t_idx,
            )
            response: Any = None
            raised = False
            try:
                response = runner(task)
            except Exception as exc:  # docs/架构与逻辑.md §10：失败抛异常或返回 None，统一按失败记录
                raised = True
                response = None
                last_error = f"{type(exc).__name__}: {exc}"
                # 抛异常的失败只记一次、按异常 kind 归类；bad_response 只留给
                # 「runner 正常返回了非 dict」（避免一次失败在分布里记两条）
                kind = str(getattr(exc, "kind", "") or "error")
                failure_kinds[kind] = int(failure_kinds.get(kind, 0)) + 1
                fold_failures += 1
            if not raised:
                if not isinstance(response, dict) or not (response.get("items") or response.get("facts")):
                    fold_failures += 1
                    if not isinstance(response, dict):
                        failure_kinds["bad_response"] = int(failure_kinds.get("bad_response", 0)) + 1
                    if not last_error:
                        last_error = "runner 返回空响应（保留上一版摘要块）"
                elif not _coverage_ok(response, folded_seg_ids):
                    fold_failures += 1
                    failure_kinds["empty_coverage"] = int(failure_kinds.get("empty_coverage", 0)) + 1
                    last_error = f"覆盖率检查未通过（coverage={json.dumps(response.get('coverage'), ensure_ascii=False)[:120]}）"
                else:
                    # 条目来源标记：规则 runner 的条目带 origin=rule，其余按 llm 记
                    any_rule = any(
                        isinstance(x, dict) and str(x.get("origin") or "") == "rule"
                        for x in (response.get("items") or [])
                    )
                    origin = "rule" if any_rule else "llm"
                    blob_items, blob_facts, blob_state = _merge_blob(
                        blob_items,
                        blob_facts,
                        blob_state,
                        response,
                        origin=origin,
                        turn=t_idx,
                        user_texts_by_seg=user_texts_by_seg,
                        usage_totals=usage_totals,
                    )
                    covered_turns.update(int(t["turn"]) for t in foldable)
                    compression_events += 1
                    event_seen = True
                    if first_compression_step is None:
                        first_compression_step = t_idx
                    blob_msg = _blob_messages(blob_items, blob_facts, blob_state)
                    view = list(preamble) + blob_msg + _uncovered_msgs()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)
        event_flags.append(event_seen)
        views.append(list(view))
        view_text = messages_to_text(view)
        view_tokens.append(estimate_tokens(view_text))
        for probe in probes_by_turn.get(t_idx, []):
            answer = str(probe.get("answer", ""))
            in_view = answer in view_text
            entry: dict[str, Any] = {
                "probe_id": probe.get("probe_id"),
                "type": probe.get("type"),
                "ask_turn": t_idx,
                "evidence_seg_turn": probe.get("evidence_seg_turn"),
                "in_view": in_view,
                "recall_hit": None,
                "with_tool": None,
            }
            entry.update(_semantic_fields(semantic, probe, view_text, "in_view"))
            probe_results.append(entry)

    elapsed = time.perf_counter() - start_wall
    result = {
        "turns": len(turns),
        "elapsed_s": elapsed,
        # token 记账：全程每轮视图 token 之和 / 全量历史 token 之和
        "view_tokens_total": int(sum(view_tokens)),
        "full_tokens_total": int(sum(full_tokens)),
        "view_token_ratio": _view_ratio(view_tokens, full_tokens),
        "prefix_stability": _prefix_stability(views),
        "probe_recall_inview": _probe_stats(probe_results, "in_view") or {"hits": 0, "total": 0, "rate": None, "by_type": {}},
        "probe_recall_with_tool": None,
        "constraint_retention": _constraint_stats(probe_results, "in_view"),
        "compression_events": compression_events,
        "first_compression_step": first_compression_step,
        "before_turn_latency_ms": _latency_stats(latencies),
        "probe_results": probe_results,
        "probe_semantic_recall": _semantic_recall(probe_results, None),
        "llm_usage": {
            "summary_calls": fold_calls,
            "summary_failures": fold_failures,
            "summary_failures_by_kind": dict(failure_kinds),
            "unavailable_reason": "",
            "usage": dict(usage_totals),
        },
        "fold_calls": fold_calls,
        "fold_failures": fold_failures,
        "last_error": last_error,
        "blob_items_final": len([it for it in blob_items if it.get("status") != "dropped"]),
        "blob_facts_final": len(blob_facts),
        "usable_budget": usable,
        "reserve_tokens": int(reserve_tokens),
        **budget_pressure_stats(view_tokens, usable, event_flags),
    }
    if collect_views:
        # 故障注入等外部检查用：每轮视图消息列表的副本
        result["views"] = views
    return result
