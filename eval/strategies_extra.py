"""扩展策略与自主长跑回放：whole_summary、autonomous 夹具、消融/任务板回放。

本模块只依赖标准库与 eval 内部工具；引擎按公开契约调用（Config/Engine 可被替换/注入）。
"""
from __future__ import annotations

import copy
import json
import tempfile
import time
from typing import Any

from eval.common import (
    estimate_messages_tokens,
    estimate_tokens,
    is_prefix_messages,
    mean,
    message_text,
    messages_to_text,
    percentile,
)
from eval.extract_fixtures import build_turn_index
from eval.llm import SUMMARY_JOB_LOOP_LIMIT

DEFAULT_SOFT = 0.7
DEFAULT_HARD = 0.9


class UnsupportedFeatureError(RuntimeError):
    """引擎 Config 不支持所需新字段（如 prompt_aware）时抛出，由调用方记录跳过。"""


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------

def is_autonomous_fixture(fixture: dict) -> bool:
    """autonomous 夹具：带 steps 列表或 kind == autonomous。"""
    return fixture.get("kind") == "autonomous" or isinstance(fixture.get("steps"), list)


def is_long_autonomous_fixture(fixture: dict) -> bool:
    """长会话真实预算夹具：autonomous 且 meta.long 或名字含 long。"""
    if not is_autonomous_fixture(fixture):
        return False
    meta = fixture.get("meta") if isinstance(fixture.get("meta"), dict) else {}
    return bool(meta.get("long")) or "long" in str(fixture.get("name", "")).lower()


def prompt_text_for_autonomous(fixture: dict) -> str:
    """autonomous 夹具唯一一条用户提示词文本。"""
    for msg in fixture.get("messages", []):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            return message_text(msg)
    return ""


def over_watermark(tokens: int, usable: int, reserve: int, soft: float = DEFAULT_SOFT, hard: float = DEFAULT_HARD) -> bool:
    """与引擎一致的水位触发：软阈值 0.7 或剩余 < reserve 或硬阈值 0.9。"""
    if usable <= 0:
        return False
    ratio = float(tokens) / float(usable)
    return ratio >= float(soft) or (int(usable) - int(tokens)) < int(reserve) or ratio >= float(hard)


def config_supports_prompt_aware(config_cls: Any) -> bool:
    """检测 Config 类是否支持 prompt_aware 字段（dataclass 字段或构造参数）。"""
    import dataclasses
    import inspect

    try:
        if dataclasses.is_dataclass(config_cls):
            if any(getattr(f, "name", "") == "prompt_aware" for f in dataclasses.fields(config_cls)):
                return True
        sig = inspect.signature(config_cls)
        for name, param in sig.parameters.items():
            if name == "prompt_aware":
                return True
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return True
    except (TypeError, ValueError):
        return False
    return False


def make_engine_config(
    config_cls: Any,
    *,
    usable_tokens: int,
    reserve_tokens: int,
    tail_turns: int,
    has_recall_tool: bool,
    prompt_aware: bool | None = None,
    strict_prompt_aware: bool = False,
) -> Any:
    """构造引擎 Config；对 prompt_aware 做兼容探测。

    - prompt_aware=None：不传该字段；
    - prompt_aware=False 且 strict_prompt_aware=True：若 Config 不支持该字段，
      抛 UnsupportedFeatureError（供 autocondense_noprompt 消融策略记录错误并跳过）；
    - prompt_aware=True（正常 autocondense）：支持则传，不支持则退回旧构造（不报错）。
    """
    kwargs: dict[str, Any] = {
        "usable_tokens": int(usable_tokens),
        "reserve_tokens": int(reserve_tokens),
        "tail_turns": int(tail_turns),
        "has_recall_tool": bool(has_recall_tool),
    }
    if prompt_aware is not None:
        try:
            return config_cls(prompt_aware=bool(prompt_aware), **kwargs)
        except TypeError as exc:
            if strict_prompt_aware:
                raise UnsupportedFeatureError(
                    f"引擎 Config 不支持 prompt_aware 字段，已跳过该策略: {exc}"
                ) from exc
            # 正常 autocondense 模式回退到旧构造
    try:
        return config_cls(**kwargs)
    except TypeError as exc:
        if strict_prompt_aware:
            raise UnsupportedFeatureError(f"构造 Config 失败: {exc}") from exc
        raise


def _probe_stats(probe_results: list[dict], field: str) -> dict | None:
    if not probe_results:
        return None
    total = 0
    hits = 0
    by_type: dict[str, dict] = {}
    for item in probe_results:
        val = item.get(field)
        if val is None:
            continue
        ptype = str(item.get("type") or "unknown")
        bucket = by_type.setdefault(ptype, {"hits": 0, "total": 0})
        bucket["total"] += 1
        total += 1
        if bool(val):
            bucket["hits"] += 1
            hits += 1
    if total == 0:
        return None
    return {
        "hits": hits,
        "total": total,
        "rate": hits / total,
        "by_type": {
            k: {"hits": v["hits"], "total": v["total"], "rate": (v["hits"] / v["total"]) if v["total"] else None}
            for k, v in sorted(by_type.items())
        },
    }


def _semantic_field_stats(probe_results: list[dict], field: str) -> dict | None:
    """语义判分统计（带未判分口径）。

    ``unjudged`` = 字段存在但值为 None 的探针条数（即已尝试判分但没判成的，例如 fatal 后
    跳过）；字段完全不存在的探针视为从未参与语义判分，不计入。``complete`` = 无未判分。
    """
    if not probe_results:
        return None
    unjudged = sum(1 for p in probe_results if field in p and p.get(field) is None)
    stats = _probe_stats(probe_results, field)
    if stats is None:
        if unjudged == 0:
            return None
        stats = {"hits": 0, "total": 0, "rate": None, "by_type": {}}
    stats["unjudged"] = unjudged
    stats["complete"] = unjudged == 0
    return stats


def _sum_semantic_unjudged(stats_list: list[Any]) -> int:
    """汇总多份语义统计中的未判分条数。"""
    total = 0
    for stats in stats_list:
        if isinstance(stats, dict):
            try:
                total += int(stats.get("unjudged", 0) or 0)
            except (TypeError, ValueError):
                pass
    return total


def _semantic_recall(probe_results: list[dict], with_tool_results: list[dict] | None) -> dict:
    in_view = _semantic_field_stats(probe_results, "semantic_in_view")
    with_tool = _semantic_field_stats(with_tool_results, "semantic_with_tool") if with_tool_results is not None else None
    unjudged = _sum_semantic_unjudged([in_view, with_tool])
    return {
        "in_view": in_view,
        "with_tool": with_tool,
        "unjudged": unjudged,
        "complete": unjudged == 0,
    }


def _semantic_fields(runtime: Any, probe: dict, context: str, field: str) -> dict:
    if runtime is None or not getattr(runtime, "enabled", False):
        return {}
    answered, answer, err = runtime.judge(str(probe.get("question", "")), context)
    fields: dict[str, Any] = {f"semantic_{field}": answered, f"semantic_answer_{field}": answer}
    # 未判分（answered=None）时保留原因，供报告区分“判为否”与“没判分”
    if answered is None and err:
        fields[f"semantic_error_{field}"] = err
    return fields


def _latency_stats(latencies: list[float]) -> dict:
    values = [float(x) for x in latencies]
    if not values:
        return {
            "count": 0,
            "first_ms": 0.0,
            "mean_ms": 0.0,
            "p95_ms": 0.0,
            "warm_count": 0,
            "warm_mean_ms": 0.0,
            "warm_p95_ms": 0.0,
        }
    warm = values[1:] if len(values) > 1 else values
    return {
        "count": len(values),
        "first_ms": values[0],
        "mean_ms": mean(values),
        "p95_ms": percentile(values, 0.95),
        "warm_count": len(warm),
        "warm_mean_ms": mean(warm),
        "warm_p95_ms": percentile(warm, 0.95),
        "values_ms": values,
    }


def _view_ratio(view_tokens: list[int], full_tokens: list[int]) -> dict:
    ratios = [(float(v) / float(f)) if f > 0 else 1.0 for v, f in zip(view_tokens, full_tokens)]
    if not ratios:
        return {"mean": 0.0, "final": 0.0, "min": 0.0, "max": 0.0, "ratios": []}
    return {
        "mean": mean(ratios),
        "final": ratios[-1],
        "min": min(ratios),
        "max": max(ratios),
        "ratios": ratios,
    }


def _prefix_stability(views: list[list[dict]]) -> dict:
    if len(views) < 2:
        return {"pairs": 0, "stable": 0, "rate": 1.0}
    pairs = len(views) - 1
    stable = sum(1 for a, b in zip(views, views[1:]) if is_prefix_messages(a, b))
    return {"pairs": pairs, "stable": stable, "rate": stable / pairs}


def budget_pressure_stats(
    view_tokens: list[int],
    usable: int | None,
    event_flags: list[bool] | None = None,
) -> dict:
    """预算压力三指标。

    - ``max_view_over_budget``：全程 max(视图 token ÷ 可用预算)；
    - ``hard_breach_steps``：比值 > 0.9（硬水位）的步数；
    - ``soft_overflow_steps``：首次压缩事件之后（含压缩当步）比值仍 > 0.7（软水位）的步数；
      没有压缩事件的策略不适用（记 0，``soft_overflow_applicable=False``）。
    ``usable`` 缺失或非正、或无步数据时三项均为 0。
    """
    empty = {
        "max_view_over_budget": 0.0,
        "hard_breach_steps": 0,
        "soft_overflow_steps": 0,
        "soft_overflow_applicable": False,
    }
    try:
        usable_val = int(usable) if usable is not None else 0
    except (TypeError, ValueError):
        usable_val = 0
    if usable_val <= 0 or not view_tokens:
        return empty
    ratios = [float(v) / float(usable_val) for v in view_tokens]
    hard = sum(1 for r in ratios if r > 0.9)
    soft = 0
    applicable = False
    if event_flags is not None:
        seen_event = False
        for ratio, is_event in zip(ratios, event_flags):
            if is_event:
                seen_event = True
                applicable = True
            if seen_event and ratio > 0.7:
                soft += 1
    return {
        "max_view_over_budget": max(ratios),
        "hard_breach_steps": hard,
        "soft_overflow_steps": soft,
        "soft_overflow_applicable": applicable,
    }


def effective_usable_budget(config: Any, fallback: int | None) -> int | None:
    """取引擎 Config 的实际可用预算（优先 ``usable_budget()``），否则用回退值。"""
    getter = getattr(config, "usable_budget", None)
    if callable(getter):
        try:
            val = int(getter())
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    try:
        val = int(fallback) if fallback is not None else 0
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


# ---------------------------------------------------------------------------
# LLM 记账辅助（新契约）：任务级 llm_usage 合并与引擎事件（engine_meta）聚合
# ---------------------------------------------------------------------------

def merge_llm_usage(*usages: dict | None) -> dict:
    """合并多个任务/pass 的 ``llm_usage``（调用数、缓存命中、失败、用量求和）。

    口径与 ``eval.llm.LLMCounters.diff`` 的输出一致：``summary_calls`` /
    ``summary_cache_hits`` / ``judge_*`` 为真实发起或命中的次数，``usage`` 为
    prompt / completion / reasoning tokens；``unavailable_reason`` 取首个非空。
    """
    merged: dict[str, Any] = {
        "summary_calls": 0,
        "summary_cache_hits": 0,
        "summary_failures": 0,
        "summary_failures_by_kind": {},
        "judge_calls": 0,
        "judge_cache_hits": 0,
        "judge_failures": 0,
        "ignored_rulings": 0,
        "usage": {},
        "unavailable_reason": "",
    }
    for usage in usages:
        if not isinstance(usage, dict):
            continue
        # 失败原因分布逐类相加（不合并会导致跨 pass 的失败分布丢失）
        for kind, val in (usage.get("summary_failures_by_kind") or {}).items():
            try:
                merged["summary_failures_by_kind"][str(kind)] = (
                    int(merged["summary_failures_by_kind"].get(str(kind), 0)) + int(val or 0)
                )
            except (TypeError, ValueError):
                continue
        for key in (
            "summary_calls", "summary_cache_hits", "summary_failures",
            "judge_calls", "judge_cache_hits", "judge_failures", "ignored_rulings",
        ):
            try:
                merged[key] = int(merged.get(key, 0) or 0) + int(usage.get(key, 0) or 0)
            except (TypeError, ValueError):
                continue
        for key, val in (usage.get("usage") or {}).items():
            try:
                merged["usage"][key] = int(merged["usage"].get(key, 0) or 0) + int(val or 0)
            except (TypeError, ValueError):
                continue
        if not merged["unavailable_reason"]:
            merged["unavailable_reason"] = str(usage.get("unavailable_reason", "") or "")
    return merged


def new_engine_meta() -> dict:
    """新建引擎事件记账块（任务级；离线与 LLM 模式都记录 meta 可得的部分）。"""
    return {
        "jobs": 0,
        "batches": 0,
        "submit_states": {},
        "submit_reasons": {},
        "partial_results": 0,
        "sync_calls": 0,
        "reactivated_steps": 0,
        "ignored_rulings": 0,
        "scenes": {},
        "fallback_reasons": {},
    }


def _bump(counter: dict, key: str, amount: int = 1) -> None:
    key = str(key or "unknown")
    counter[key] = int(counter.get(key, 0) or 0) + int(amount)


def submit_ignored_rulings(submit: Any) -> int:
    """读取 ``submit_summary_result`` 返回值里的 ``ignored_rulings``（本批被忽略的非提名裁定条数）。

    引擎按新契约返回该字段；旧版引擎没有时按 0 兜底（dict.get 兼容，不因字段缺失崩）。
    """
    if not isinstance(submit, dict):
        return 0
    try:
        return max(0, int(submit.get("ignored_rulings") or 0))
    except (TypeError, ValueError):
        return 0


def note_summary_job_result(meta: dict, submit: Any) -> None:
    """把一次 ``submit_summary_result`` 返回值记进 engine_meta（state / reason / partial / ignored_rulings）。"""
    meta["batches"] += 1
    if not isinstance(submit, dict):
        _bump(meta["submit_states"], "unknown")
        return
    _bump(meta["submit_states"], str(submit.get("state") or "unknown"))
    reason = str(submit.get("reason") or "")
    if reason:
        _bump(meta["submit_reasons"], reason)
    if submit.get("partial"):
        meta["partial_results"] += 1
    meta["ignored_rulings"] = int(meta.get("ignored_rulings", 0) or 0) + submit_ignored_rulings(submit)


def note_view_summary_meta(meta: dict, view_meta: dict, *, compression_event: bool) -> None:
    """从 ``view.meta["summary"]`` 记场景 / 同步调用 / 回退原因 / 回原文（键缺失不报错）。"""
    summary_meta = view_meta.get("summary") if isinstance(view_meta, dict) else None
    if not isinstance(summary_meta, dict):
        summary_meta = {}
    if compression_event:
        # scene 键可能尚未由引擎写入（联调中），取不到按 unknown 计
        _bump(meta["scenes"], str(summary_meta.get("scene") or "unknown"))
    if summary_meta.get("sync_call"):
        meta["sync_calls"] += 1
    fallback_reason = str(summary_meta.get("fallback_reason") or "")
    if fallback_reason:
        _bump(meta["fallback_reasons"], fallback_reason)
    reactivated = summary_meta.get("reactivated_seg_ids")
    if isinstance(reactivated, list) and reactivated:
        meta["reactivated_steps"] += 1


def merge_engine_meta(*metas: dict | None) -> dict:
    """合并多个 pass 的 engine_meta（求和、直方图合并）。"""
    out = new_engine_meta()
    for meta in metas:
        if not isinstance(meta, dict):
            continue
        for key in ("jobs", "batches", "partial_results", "sync_calls", "reactivated_steps", "ignored_rulings"):
            try:
                out[key] = int(out.get(key, 0) or 0) + int(meta.get(key, 0) or 0)
            except (TypeError, ValueError):
                continue
        for key in ("submit_states", "submit_reasons", "scenes", "fallback_reasons"):
            for k, v in (meta.get(key) or {}).items():
                _bump(out[key], str(k), int(v or 0))
    return out


# ---------------------------------------------------------------------------
# whole_summary 基线
# ---------------------------------------------------------------------------

def _pseudo_units(messages: list[dict]) -> list[dict]:
    """把 OpenAI 风格消息列表展开成摘要器可用的 units（不依赖引擎内部模块）。"""
    units: list[dict] = []
    for mi, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            if isinstance(content, str):
                if content:
                    units.append({"type": "user", "text": content, "message_index": mi})
            elif isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text"):
                        units.append({"type": "user", "text": str(b.get("text", "")), "message_index": mi})
        elif role == "system":
            text = content if isinstance(content, str) else messages_to_text([msg])
            if text:
                units.append({"type": "system", "text": text, "message_index": mi})
        elif role == "assistant":
            if isinstance(content, str) and content:
                units.append({"type": "assistant_text", "text": content, "message_index": mi})
            elif isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") in ("text", "output_text"):
                        units.append({"type": "assistant_text", "text": str(b.get("text", "")), "message_index": mi})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else {}
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (ValueError, TypeError):
                        pass
                units.append(
                    {
                        "type": "tool_call",
                        "id": str(tc.get("id", "")),
                        "name": str(fn.get("name", "")),
                        "arguments": args,
                        "message_index": mi,
                    }
                )
        elif role == "tool":
            units.append(
                {
                    "type": "tool_result",
                    "tool_call_id": str(msg.get("tool_call_id", "")),
                    "name": msg.get("name"),
                    "content": str(content or ""),
                    "is_error": bool(msg.get("is_error", False)),
                    "message_index": mi,
                }
            )
    return units


def build_pseudo_segment(messages: list[dict], *, seg_id: str = "whole", turn: int = 1) -> dict:
    """构造伪段：把所有要摘要的真实消息交给规则摘要器的 ``summarize_segment``
    （whole_summary 的离线路径与 LLM 失败回退共用；LLM 路径走 docs/架构与逻辑.md §6 的伪任务）。"""
    units = _pseudo_units(messages)
    users = [u["text"] for u in units if u.get("type") == "user"]
    parts: list[str] = []
    for u in units:
        t = u.get("type")
        if t in ("user", "system", "assistant_text"):
            parts.append(str(u.get("text", "")))
        elif t == "tool_call":
            parts.append(f"{u.get('name', '')}({json.dumps(u.get('arguments', {}), ensure_ascii=False)})")
        elif t == "tool_result":
            parts.append(str(u.get("content", "")))
    raw_text = "\n".join(p for p in parts if p != "")
    return {
        "seg_id": seg_id,
        "turn": int(turn),
        "units": units,
        "messages": messages,
        "user_messages": users,
        "user_prompt": "\n".join(users),
        "raw_text": raw_text,
        "close_status": "done",
    }


def render_whole_summary(summary: Any) -> str:
    """把摘要字典渲染成整篇摘要文本块（结论+细节+决策+坑+用户消息+剩余工作）。"""
    data = summary if isinstance(summary, dict) else {}
    lines = ["【整篇摘要】"]

    def arr(key: str) -> list[str]:
        val = data.get(key)
        if isinstance(val, list):
            return [str(x) for x in val if str(x).strip()]
        if isinstance(val, str) and val.strip():
            return [val]
        return []

    conclusions = arr("conclusion") or arr("conclusions")
    if conclusions:
        lines.append("结论：" + "；".join(conclusions[:6]))
    details = arr("reusable_details")
    if details:
        lines.append("细节：")
        for item in details[:20]:
            lines.append(f"- {item}")
    decisions = arr("decisions")
    if decisions:
        lines.append("决策：" + "；".join(decisions[:6]))
    pitfalls = arr("pitfalls")
    if pitfalls:
        lines.append("坑：" + "；".join(pitfalls[:6]))
    users = arr("user_messages")
    if users:
        lines.append("用户消息：")
        for item in users:
            lines.append(f"- {item}")
    remaining = arr("remaining_work")
    if remaining:
        lines.append("剩余工作：" + "；".join(remaining[:6]))
    if len(lines) == 1:
        lines.append("（无可摘要内容）")
    return "\n".join(lines)


def _make_rule_summarizer() -> Any:
    """离线规则摘要器（whole_summary 的离线路径与 LLM 失败回退共用）。"""
    from autocondense.summarize import RuleSummarizer  # type: ignore

    return RuleSummarizer()


def _rule_summarize(segment: dict) -> dict:
    """规则摘要（不调模型、不中断回放；失败返回空 dict）。"""
    try:
        raw = _make_rule_summarizer().summarize_segment(segment)
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _build_whole_summary_task(old_msgs: list[dict]) -> dict:
    """把整段历史打包成 docs/架构与逻辑.md §6 大调用契约的伪任务（whole_summary 的 LLM 路径）。"""
    from eval.strategies_blob import BLOB_SYSTEM_PROMPT  # 局部导入避免模块环

    users: list[str] = []
    parts: list[str] = []
    for msg in old_msgs:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            text = content if isinstance(content, str) else messages_to_text([msg])
            if text:
                users.append(text)
                parts.append(text)
        elif role in ("system", "assistant"):
            text = content if isinstance(content, str) else messages_to_text([msg])
            if text:
                parts.append(text)
        elif role == "tool":
            parts.append(str(content or ""))
        if isinstance(msg.get("tool_calls"), list):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else {}
                args = fn.get("arguments", "")
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                parts.append(f"{fn.get('name', '')}({args})")
    payload = {
        "plan": {
            "reason": "watermark",
            "pressure": 0.0,
            "segments_to_fold": ["whole"],
            "nominees": [],
            "recent_prompts": [],
            "active_tasks": [],
        },
        "current_items": [],
        "segments": [
            {"seg_id": "whole", "turn": 1, "user_messages": users, "text": "\n".join(p for p in parts if p)}
        ],
    }
    return {
        "job_id": "whole-summary",
        "kind": "whole_summary",
        "request": {
            "system": BLOB_SYSTEM_PROMPT,
            "user": json.dumps(payload, ensure_ascii=False, sort_keys=False),
        },
        "context": {"seg_ids": ["whole"], "reason": "watermark"},
        "batch": {"index": 0, "total": 1},
    }


def _render_llm_whole_summary(response: Any) -> str | None:
    """把 docs/架构与逻辑.md §6.3 响应渲染成整篇摘要文本块；响应不合法返回 None（走规则回退）。"""
    if not isinstance(response, dict):
        return None
    raw_items = response.get("items")
    if not isinstance(raw_items, list):
        return None
    lines = ["【整篇摘要】"]
    for it in raw_items:
        if not isinstance(it, dict):
            continue
        if str(it.get("status") or "keep") == "dropped":
            continue
        text = str(it.get("text") or "").strip()
        if text:
            lines.append(f"- {text}")
    for f in response.get("facts") or []:
        if isinstance(f, dict) and str(f.get("text") or "").strip():
            lines.append(f"- 用户原话：{f['text']}")
    delta = response.get("state_delta")
    if isinstance(delta, dict):
        goal = str(delta.get("goal") or "").strip()
        next_step = str(delta.get("next_step") or "").strip()
        if goal or next_step:
            lines.append(f"状态：目标：{goal}；下一步：{next_step}")
    if len(lines) == 1:
        return None
    return "\n".join(lines)


def _whole_summary_via_runner(old_msgs: list[dict], summary_runner: Any) -> str | None:
    """LLM 路径：伪任务 → 缓存包装的 runner → 整篇摘要文本；失败返回 None。"""
    try:
        response = summary_runner(_build_whole_summary_task(old_msgs))
    except Exception:
        return None
    return _render_llm_whole_summary(response)


def run_whole_summary_regular(
    fixture: dict,
    *,
    usable: int,
    reserve: int,
    semantic: Any = None,
    summary_runner: Any = None,
) -> dict:
    """主流式整篇摘要基线（普通多轮夹具）。

    ``summary_runner`` 非 None（LLM 模式）：触发水位时把历史打包成 docs/架构与逻辑.md §6 伪任务、经
    缓存包装的 ``HTTPSummaryRunner`` 执行并渲染整篇摘要文本块；调用失败或响应不合法
    时回退规则摘要（``llm_fallbacks`` 计数）。None（离线模式）：行为与 v1.0 一致，
    直接用规则摘要器（零模型调用）。任务级 ``llm_usage`` 由回放层按运行时快照差值
    填写，这里只带 ``llm_fallbacks``。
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
    start_wall = time.perf_counter()
    last_view: list[dict] | None = None
    covered = 0
    compression_events = 0
    first_compression_step: int | None = None
    event_seen = False
    llm_fallbacks = 0
    views: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    latencies: list[float] = []
    event_flags: list[bool] = []
    probe_results: list[dict] = []

    for t_idx, turn in enumerate(turns, start=1):
        prompt_idx = int(turn.get("prompt_index", turn["start"]))
        history = messages[: prompt_idx + 1]
        tokens = estimate_messages_tokens(history)
        over = over_watermark(tokens, usable, reserve)
        t0 = time.perf_counter()
        if over:
            turns_h = build_turn_index(history)
            preamble = history[:preamble_len]
            if len(turns_h) >= 2:
                recent_start = turns_h[-2]["start"]
            elif turns_h:
                recent_start = turns_h[0]["start"]
            else:
                recent_start = len(history)
            old_msgs = history[preamble_len:recent_start]
            recent_msgs = history[recent_start:]
            if old_msgs:
                summary_text = None
                if summary_runner is not None:
                    summary_text = _whole_summary_via_runner(old_msgs, summary_runner)
                    if summary_text is None:
                        llm_fallbacks += 1
                if summary_text is None:
                    segment = build_pseudo_segment(old_msgs, turn=1)
                    summary_text = render_whole_summary(_rule_summarize(segment))
                view = list(preamble) + [{"role": "user", "content": summary_text}] + list(recent_msgs)
                compression_events += 1
                event_seen = True
                if first_compression_step is None:
                    first_compression_step = t_idx
            else:
                view = list(history)
            last_view = copy.deepcopy(view)
            covered = len(history)
        else:
            if last_view is None:
                view = list(history)
                last_view = copy.deepcopy(view)
                covered = len(history)
            else:
                view = list(last_view) + copy.deepcopy(history[covered:])
                last_view = copy.deepcopy(view)
                covered = len(history)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(latency_ms)
        event_flags.append(event_seen)
        views.append(copy.deepcopy(view))
        view_text = messages_to_text(view)
        view_tokens.append(estimate_tokens(view_text))
        full_tokens.append(estimate_messages_tokens(history))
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
    return {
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
        "llm_fallbacks": llm_fallbacks,
        **budget_pressure_stats(view_tokens, usable, event_flags),
    }


def _constraint_stats(probe_results: list[dict], field: str) -> dict | None:
    subset = [p for p in probe_results if p.get("type") in ("constraint", "correction")]
    stats = _probe_stats(subset, field)
    if stats is None:
        return None
    return {"hits": stats["hits"], "total": stats["total"], "rate": stats["rate"]}


# ---------------------------------------------------------------------------
# autonomous 夹具回放
# ---------------------------------------------------------------------------

def _steps_probes_index(probes: list[dict]) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for probe in probes:
        try:
            out.setdefault(int(probe.get("ask_step")), []).append(probe)
        except (TypeError, ValueError):
            continue
    return out


def _autonomous_probe_entry(
    probe: dict,
    step_no: int,
    in_view: bool,
    with_tool: bool | None,
    semantic_fields: dict,
    recall_hit: bool | None = None,
) -> dict:
    entry: dict[str, Any] = {
        "probe_id": probe.get("probe_id"),
        "type": probe.get("type"),
        "ask_step": step_no,
        "evidence_step": probe.get("evidence_step"),
        "in_view": in_view,
        "recall_hit": recall_hit,
        "with_tool": with_tool,
    }
    entry.update(semantic_fields)
    return entry


def run_autonomous_baseline(
    fixture: dict, strategy: str, *, tail_turns: int = 5, semantic: Any = None, usable: int | None = None
) -> dict:
    """autonomous 夹具的 full / tail_5 基线。tail_5 按最后 5 个已完成步骤近似。"""
    messages = fixture["messages"]
    steps = fixture.get("steps") or []
    probes_by_step = _steps_probes_index(fixture.get("probes") or [])
    prompt_prefix_end = int(steps[0]["message_start"]) if steps else 1
    prompt_prefix = messages[:prompt_prefix_end]
    start_wall = time.perf_counter()
    views: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    probe_results: list[dict] = []

    for idx, step in enumerate(steps, start=1):
        start = int(step["message_start"])
        messages_so_far = messages[:start]
        if strategy == "full":
            view = list(messages_so_far)
        else:
            completed = steps[: idx - 1]
            recent = completed[-max(1, int(tail_turns)) :]
            if recent:
                view = list(prompt_prefix) + list(messages[int(recent[0]["message_start"]) : start])
            else:
                view = list(prompt_prefix)
        views.append(copy.deepcopy(view))
        view_text = messages_to_text(view)
        view_tokens.append(estimate_tokens(view_text))
        full_tokens.append(estimate_messages_tokens(messages_so_far))
        for probe in probes_by_step.get(idx, []):
            answer = str(probe.get("answer", ""))
            in_view = answer in view_text
            sem = _semantic_fields(semantic, probe, view_text, "in_view")
            if strategy == "full":
                with_tool = in_view
                if sem:
                    sem["semantic_with_tool"] = sem.get("semantic_in_view")
                    sem["semantic_answer_with_tool"] = sem.get("semantic_answer_in_view")
            else:
                with_tool = None
            probe_results.append(_autonomous_probe_entry(probe, idx, in_view, with_tool, sem))

    elapsed = time.perf_counter() - start_wall
    with_tool_stats = _probe_stats(probe_results, "with_tool") if strategy == "full" else None
    return {
        "turns": 1,
        "steps": len(steps),
        "elapsed_s": elapsed,
        "view_token_ratio": _view_ratio(view_tokens, full_tokens),
        "prefix_stability": _prefix_stability(views),
        # token 记账：全程每步视图 token 之和 / 全量历史 token 之和
        "view_tokens_total": int(sum(view_tokens)),
        "full_tokens_total": int(sum(full_tokens)),
        "probe_recall_inview": _probe_stats(probe_results, "in_view") or {"hits": 0, "total": 0, "rate": None, "by_type": {}},
        "probe_recall_with_tool": with_tool_stats,
        "constraint_retention": _constraint_stats(probe_results, "in_view"),
        "compression_events": 0,
        "first_compression_step": None,
        "before_turn_latency_ms": None,
        "probe_results": probe_results,
        "probe_semantic_recall": _semantic_recall(probe_results, probe_results if strategy == "full" else None),
        **budget_pressure_stats(view_tokens, usable, None),
    }


def run_whole_summary_autonomous(
    fixture: dict,
    *,
    usable: int,
    reserve: int,
    semantic: Any = None,
    summary_runner: Any = None,
) -> dict:
    """autonomous 夹具的整篇摘要基线（以 step 作为“轮/步骤”单位，保留最近 2 步原文）。

    ``summary_runner`` 语义与 ``run_whole_summary_regular`` 相同（LLM 伪任务 + 失败
    回退规则）；离线路径行为不变。
    """
    messages = fixture["messages"]
    steps = fixture.get("steps") or []
    probes_by_step = _steps_probes_index(fixture.get("probes") or [])
    prompt_prefix_end = int(steps[0]["message_start"]) if steps else 1
    preamble = messages[:prompt_prefix_end]
    start_wall = time.perf_counter()
    last_view: list[dict] | None = None
    covered = 0
    compression_events = 0
    first_compression_step: int | None = None
    event_seen = False
    llm_fallbacks = 0
    views: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    latencies: list[float] = []
    event_flags: list[bool] = []
    probe_results: list[dict] = []

    for idx, step in enumerate(steps, start=1):
        start = int(step["message_start"])
        history = messages[:start]
        tokens = estimate_messages_tokens(history)
        over = over_watermark(tokens, usable, reserve)
        t0 = time.perf_counter()
        if over:
            completed = steps[: idx - 1]
            recent = completed[-2:] if len(completed) >= 2 else []
            recent_start = int(recent[0]["message_start"]) if recent else start
            old_msgs = history[prompt_prefix_end:recent_start]
            recent_msgs = history[recent_start:]
            if old_msgs:
                summary_text = None
                if summary_runner is not None:
                    summary_text = _whole_summary_via_runner(old_msgs, summary_runner)
                    if summary_text is None:
                        llm_fallbacks += 1
                if summary_text is None:
                    segment = build_pseudo_segment(old_msgs, turn=1)
                    summary_text = render_whole_summary(_rule_summarize(segment))
                view = list(preamble) + [{"role": "user", "content": summary_text}] + list(recent_msgs)
                compression_events += 1
                event_seen = True
                if first_compression_step is None:
                    first_compression_step = idx
            else:
                view = list(history)
            last_view = copy.deepcopy(view)
            covered = len(history)
        else:
            if last_view is None:
                view = list(history)
                last_view = copy.deepcopy(view)
                covered = len(history)
            else:
                view = list(last_view) + copy.deepcopy(history[covered:])
                last_view = copy.deepcopy(view)
                covered = len(history)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        event_flags.append(event_seen)
        views.append(copy.deepcopy(view))
        view_text = messages_to_text(view)
        view_tokens.append(estimate_tokens(view_text))
        full_tokens.append(estimate_messages_tokens(history))
        for probe in probes_by_step.get(idx, []):
            answer = str(probe.get("answer", ""))
            in_view = answer in view_text
            sem = _semantic_fields(semantic, probe, view_text, "in_view")
            probe_results.append(_autonomous_probe_entry(probe, idx, in_view, None, sem))

    elapsed = time.perf_counter() - start_wall
    return {
        "turns": 1,
        "steps": len(steps),
        "elapsed_s": elapsed,
        # token 记账：全程每步视图 token 之和 / 全量历史 token 之和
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
        "llm_fallbacks": llm_fallbacks,
        **budget_pressure_stats(view_tokens, usable, event_flags),
    }


def _run_autonomous_engine_pass(
    fixture: dict,
    *,
    engine_cls: Any,
    config_cls: Any,
    has_recall_tool: bool,
    top_k: int,
    usable_tokens: int,
    reserve_tokens: int,
    tail_turns: int,
    prompt_aware: bool | None,
    strict_prompt_aware: bool,
    summary_runner: Any,
    semantic: Any,
    runtime: Any = None,
    sync_summary_runner: Any = None,
) -> dict:
    messages = fixture["messages"]
    steps = fixture.get("steps") or []
    fmt = str(fixture.get("format") or "openai")
    prompt = prompt_text_for_autonomous(fixture)
    probes_by_step = _steps_probes_index(fixture.get("probes") or [])
    session_id = str(fixture.get("name") or "autonomous")
    config = make_engine_config(
        config_cls,
        usable_tokens=usable_tokens,
        reserve_tokens=reserve_tokens,
        tail_turns=tail_turns,
        has_recall_tool=has_recall_tool,
        prompt_aware=prompt_aware,
        strict_prompt_aware=strict_prompt_aware,
    )
    views: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    latencies: list[float] = []
    probe_results: list[dict] = []
    compression_events = 0
    first_compression_step: int | None = None
    event_steps: list[int] = []
    event_flags: list[bool] = []
    budget_view_tokens: list[int] = []
    usable_eff = effective_usable_budget(config, usable_tokens)
    engine_meta = new_engine_meta()
    # LLM 模式：before_turn 传同步 summary_runner（docs/架构与逻辑.md §10，硬水位同步回调用，
    # 默认回退到后台 runner 以兼容只传一个 runner 的调用方）；离线模式不传（引擎按规则
    # 并入，行为确定），也不进任务循环。
    sync_runner = sync_summary_runner if sync_summary_runner is not None else summary_runner
    before_extra: dict[str, Any] = {"summary_runner": sync_runner} if summary_runner is not None else {}

    with tempfile.TemporaryDirectory(prefix=f"eval-ac-{session_id}-") as tmp:
        usage_before = runtime.usage_snapshot() if runtime is not None else None
        engine = engine_cls(store_dir=tmp, config=config, summary_runner=summary_runner)
        for idx, step in enumerate(steps, start=1):
            start = int(step["message_start"])
            end = int(step["message_end"])
            messages_so_far = messages[:start]
            task_board = step.get("task_board")
            t0 = time.perf_counter()
            view = engine.before_turn(
                session_id, prompt, messages_so_far, task_board=task_board, usage=None, fmt=fmt, **before_extra
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency_ms)
            if isinstance(view, dict):
                v_msgs, meta = view.get("messages") or [], view.get("meta") or {}
            else:
                v_msgs, meta = getattr(view, "messages", None) or [], getattr(view, "meta", None) or {}
            if not isinstance(v_msgs, list):
                raise TypeError("before_turn 返回的 view.messages 不是列表")
            if not isinstance(meta, dict):
                meta = {}
            event = bool(meta.get("compression_event") or meta.get("compressed") or meta.get("is_compression_event"))
            if event:
                compression_events += 1
                event_steps.append(idx)
                if first_compression_step is None:
                    first_compression_step = idx
            event_flags.append(compression_events > 0)
            note_view_summary_meta(engine_meta, meta, compression_event=event)
            meta_tokens = meta.get("token_estimate") if isinstance(meta, dict) else None
            views.append(copy.deepcopy(v_msgs))
            view_text = messages_to_text(v_msgs)
            est_tokens = estimate_tokens(view_text)
            view_tokens.append(est_tokens)
            budget_view_tokens.append(int(meta_tokens) if isinstance(meta_tokens, int) and meta_tokens > 0 else est_tokens)
            full_tokens.append(estimate_messages_tokens(messages_so_far))
            for probe in probes_by_step.get(idx, []):
                answer = str(probe.get("answer", ""))
                in_view = answer in view_text
                recall_hit = None
                with_tool = None
                sem_fields: dict[str, Any] = {}
                if has_recall_tool:
                    recalled = engine.context_recall(session_id, str(probe.get("question", "")), top_k=top_k)
                    recall_text = ""
                    if isinstance(recalled, str):
                        recall_text = recalled
                    elif isinstance(recalled, (list, tuple)):
                        parts = []
                        for item in recalled:
                            if isinstance(item, dict):
                                parts.append(str(item.get("text", "")) if item.get("text") is not None else json.dumps(item, ensure_ascii=False))
                            else:
                                parts.append(str(item))
                        recall_text = "\n".join(parts)
                    elif recalled is not None:
                        recall_text = str(recalled)
                    recall_hit = answer in recall_text
                    with_tool = in_view or recall_hit
                    if semantic is not None and getattr(semantic, "enabled", False):
                        sem_fields = _semantic_fields(semantic, probe, view_text + "\n" + recall_text, "with_tool")
                else:
                    sem_fields = _semantic_fields(semantic, probe, view_text, "in_view")
                probe_results.append(_autonomous_probe_entry(probe, idx, in_view, with_tool, sem_fields, recall_hit))
            engine.after_turn(session_id, messages[:end], task_board=task_board, fmt=fmt)
            # 摘要任务循环（docs/架构与逻辑.md §6.1）：取任务 →（缓存包装）执行 → 交回；50 次上限防死循环
            if summary_runner is not None:
                for _ in range(SUMMARY_JOB_LOOP_LIMIT):
                    job = engine.take_summary_job(session_id)
                    if job is None:
                        break
                    engine_meta["jobs"] += 1
                    try:
                        answer = summary_runner(job)
                    except Exception as exc:
                        submit = engine.submit_summary_result(session_id, job.get("job_id"), None, error=str(exc))
                    else:
                        submit = engine.submit_summary_result(session_id, job.get("job_id"), answer)
                    note_summary_job_result(engine_meta, submit)

    # 任务级 llm_usage：运行时差值 + submit 返回值累加的 ignored_rulings（非提名裁定被忽略条数）
    task_usage = runtime.usage_diff(usage_before) if runtime is not None else {}
    task_usage["ignored_rulings"] = int(task_usage.get("ignored_rulings", 0) or 0) + int(
        engine_meta.get("ignored_rulings", 0) or 0
    )
    return {
        "has_recall_tool": has_recall_tool,
        "steps": len(steps),
        # token 记账：全程每步视图 token 之和 / 全量历史 token 之和
        "view_tokens_total": int(sum(view_tokens)),
        "full_tokens_total": int(sum(full_tokens)),
        "view_token_ratio": _view_ratio(view_tokens, full_tokens),
        "prefix_stability": _prefix_stability(views),
        "probe_recall_inview": _probe_stats(probe_results, "in_view") or {"hits": 0, "total": 0, "rate": None, "by_type": {}},
        "probe_recall_with_tool": (_probe_stats(probe_results, "with_tool") if has_recall_tool else None),
        "constraint_retention": _constraint_stats(probe_results, "in_view"),
        "compression_events": compression_events,
        "first_compression_step": first_compression_step,
        "event_steps": event_steps,
        "before_turn_latency_ms": _latency_stats(latencies),
        "probe_results": probe_results,
        "usable_budget": usable_eff,
        "llm_usage": task_usage,
        "engine_meta": engine_meta,
        **budget_pressure_stats(budget_view_tokens, usable_eff, event_flags),
    }


def run_autonomous_engine_strategy(
    fixture: dict,
    *,
    engine_cls: Any,
    config_cls: Any,
    top_k: int = 5,
    usable_tokens: int = 8000,
    reserve_tokens: int = 1500,
    tail_turns: int = 5,
    prompt_aware: bool | None = True,
    strict_prompt_aware: bool = False,
    summary_runner: Any = None,
    semantic: Any = None,
    runtime: Any = None,
    sync_summary_runner: Any = None,
) -> dict:
    """autonomous 夹具的 autocondense / autocondense_noprompt 回放（每步传 task_board）。

    ``sync_summary_runner``：硬水位同步回调（before_turn）单独使用的 runner（超时更短、
    不重试）；为 None 时回退到后台 ``summary_runner``（兼容既有调用方）。
    """
    start_wall = time.perf_counter()
    no_tool = _run_autonomous_engine_pass(
        fixture,
        engine_cls=engine_cls,
        config_cls=config_cls,
        has_recall_tool=False,
        top_k=top_k,
        usable_tokens=usable_tokens,
        reserve_tokens=reserve_tokens,
        tail_turns=tail_turns,
        prompt_aware=prompt_aware,
        strict_prompt_aware=strict_prompt_aware,
        summary_runner=summary_runner,
        semantic=semantic,
        runtime=runtime,
        sync_summary_runner=sync_summary_runner,
    )
    with_tool = _run_autonomous_engine_pass(
        fixture,
        engine_cls=engine_cls,
        config_cls=config_cls,
        has_recall_tool=True,
        top_k=top_k,
        usable_tokens=usable_tokens,
        reserve_tokens=reserve_tokens,
        tail_turns=tail_turns,
        prompt_aware=prompt_aware,
        strict_prompt_aware=strict_prompt_aware,
        summary_runner=summary_runner,
        semantic=semantic,
        runtime=runtime,
        sync_summary_runner=sync_summary_runner,
    )
    elapsed = time.perf_counter() - start_wall
    budget_fields = {
        key: with_tool.get(key)
        for key in ("max_view_over_budget", "hard_breach_steps", "soft_overflow_steps", "soft_overflow_applicable")
    }
    return {
        "turns": 1,
        "steps": with_tool["steps"],
        "elapsed_s": elapsed,
        # token 记账：两遍全量历史一致，视图 token 取默认配置（有回取工具）的口径
        "view_tokens_total": with_tool.get("view_tokens_total"),
        "full_tokens_total": with_tool.get("full_tokens_total"),
        "view_token_ratio": with_tool["view_token_ratio"],
        "prefix_stability": with_tool["prefix_stability"],
        "probe_recall_inview": no_tool["probe_recall_inview"],
        "probe_recall_with_tool": with_tool["probe_recall_with_tool"],
        "constraint_retention": no_tool["constraint_retention"],
        "compression_events": with_tool["compression_events"],
        "first_compression_step": with_tool["first_compression_step"],
        "before_turn_latency_ms": with_tool["before_turn_latency_ms"],
        "probe_results": no_tool["probe_results"],
        "probe_results_with_recall_tool": with_tool["probe_results"],
        "probe_semantic_recall": _semantic_recall(no_tool["probe_results"], with_tool["probe_results"]),
        "usable_budget": with_tool.get("usable_budget"),
        "llm_usage": merge_llm_usage(no_tool.get("llm_usage"), with_tool.get("llm_usage")),
        "engine_meta": merge_engine_meta(no_tool.get("engine_meta"), with_tool.get("engine_meta")),
        **budget_fields,
        "passes": {
            "has_recall_tool_false": no_tool,
            "has_recall_tool_true": with_tool,
        },
    }


# ---------------------------------------------------------------------------
# autonomous 汇总
# ---------------------------------------------------------------------------

def _merge_probe_stats(stats_list: list[dict | None]) -> dict | None:
    valid = [
        s for s in stats_list
        if isinstance(s, dict) and (int(s.get("total", 0) or 0) > 0 or int(s.get("unjudged", 0) or 0) > 0)
    ]
    if not valid:
        return None
    hits = sum(int(s.get("hits", 0)) for s in valid)
    total = sum(int(s.get("total", 0)) for s in valid)
    unjudged = _sum_semantic_unjudged(valid)
    by_type: dict[str, dict] = {}
    for s in valid:
        for ptype, b in (s.get("by_type") or {}).items():
            bucket = by_type.setdefault(ptype, {"hits": 0, "total": 0})
            bucket["hits"] += int(b.get("hits", 0))
            bucket["total"] += int(b.get("total", 0))
    return {
        "hits": hits,
        "total": total,
        "rate": hits / total if total else None,
        "by_type": {
            k: {"hits": v["hits"], "total": v["total"], "rate": (v["hits"] / v["total"]) if v["total"] else None}
            for k, v in sorted(by_type.items())
        },
        "unjudged": unjudged,
        "complete": unjudged == 0,
    }


def aggregate_autonomous_strategy(fixture_results: dict[str, dict]) -> dict:
    """跨夹具汇总 autonomous 指标（按步数/探针数/相邻步对加权）。"""
    ok = {name: r for name, r in fixture_results.items() if isinstance(r, dict) and "error" not in r}
    if not ok:
        return {
            "fixture_count": 0,
            "turns": 0,
            "steps": 0,
            "view_tokens_total": 0,
            "full_tokens_total": 0,
            "view_token_ratio": None,
            "view_token_ratio_final": None,
            "view_token_ratio_max": None,
            "probe_recall_inview": None,
            "probe_recall_with_tool": None,
            "constraint_retention": None,
            "prefix_stability": None,
            "compression_events": 0,
            "first_compression_step": None,
            "before_turn_latency_ms": None,
            "elapsed_s": 0.0,
            "probe_semantic_recall": {"in_view": None, "with_tool": None, "unjudged": 0, "complete": True},
            "max_view_over_budget": None,
            "hard_breach_steps": 0,
            "soft_overflow_steps": 0,
            "soft_overflow_applicable": False,
            "llm_usage": merge_llm_usage(),
            "engine_meta": merge_engine_meta(),
        }
    total_steps = sum(int(r.get("steps", 0)) for r in ok.values())
    ratio_sum = sum(float((r.get("view_token_ratio") or {}).get("mean", 0.0)) * int(r.get("steps", 0)) for r in ok.values())
    final_sum = sum(float((r.get("view_token_ratio") or {}).get("final", 0.0)) * int(r.get("steps", 0)) for r in ok.values())
    max_ratio = max((float((r.get("view_token_ratio") or {}).get("max", 0.0)) for r in ok.values()), default=0.0)
    pairs = sum(int((r.get("prefix_stability") or {}).get("pairs", 0)) for r in ok.values())
    stable = sum(int((r.get("prefix_stability") or {}).get("stable", 0)) for r in ok.values())
    firsts = [int(r["first_compression_step"]) for r in ok.values() if r.get("first_compression_step") is not None]
    all_lat: list[float] = []
    warm_lat: list[float] = []
    for r in ok.values():
        lat = r.get("before_turn_latency_ms")
        if isinstance(lat, dict) and lat.get("values_ms"):
            vals = [float(x) for x in lat["values_ms"]]
            all_lat.extend(vals)
            warm_lat.extend(vals[1:])
    if all_lat:
        lat_summary = {
            "count": len(all_lat),
            "first_ms": all_lat[0],
            "mean_ms": mean(all_lat),
            "p95_ms": percentile(all_lat, 0.95),
            "warm_count": len(warm_lat),
            "warm_mean_ms": mean(warm_lat),
            "warm_p95_ms": percentile(warm_lat, 0.95),
        }
    else:
        lat_summary = None
    constraint_stats = [r.get("constraint_retention") for r in ok.values()]
    c_hits = sum(int(s.get("hits", 0)) for s in constraint_stats if isinstance(s, dict))
    c_total = sum(int(s.get("total", 0)) for s in constraint_stats if isinstance(s, dict))
    sem_in = [((r.get("probe_semantic_recall") or {}).get("in_view")) for r in ok.values()]
    sem_wt = [((r.get("probe_semantic_recall") or {}).get("with_tool")) for r in ok.values()]
    over_budget_values = [float(r.get("max_view_over_budget")) for r in ok.values() if r.get("max_view_over_budget") is not None]
    sem_unjudged = _sum_semantic_unjudged(sem_in) + _sum_semantic_unjudged(sem_wt)
    return {
        "fixture_count": len(ok),
        "turns": len(ok),
        "steps": total_steps,
        # token 记账：跨夹具直接求和（视图 token 总账 / 全量历史总账）
        "view_tokens_total": sum(int(r.get("view_tokens_total", 0) or 0) for r in ok.values()),
        "full_tokens_total": sum(int(r.get("full_tokens_total", 0) or 0) for r in ok.values()),
        "view_token_ratio": (ratio_sum / total_steps) if total_steps else 0.0,
        "view_token_ratio_final": (final_sum / total_steps) if total_steps else 0.0,
        "view_token_ratio_max": max_ratio,
        "probe_recall_inview": _merge_probe_stats([r.get("probe_recall_inview") for r in ok.values()]) or {
            "hits": 0, "total": 0, "rate": None, "by_type": {}
        },
        "probe_recall_with_tool": _merge_probe_stats([r.get("probe_recall_with_tool") for r in ok.values()]),
        "constraint_retention": (
            {"hits": c_hits, "total": c_total, "rate": (c_hits / c_total) if c_total else None} if c_total else None
        ),
        "prefix_stability": {"pairs": pairs, "stable": stable, "rate": (stable / pairs) if pairs else 1.0},
        "compression_events": sum(int(r.get("compression_events", 0) or 0) for r in ok.values()),
        "first_compression_step": min(firsts) if firsts else None,
        "before_turn_latency_ms": lat_summary,
        "elapsed_s": sum(float(r.get("elapsed_s", 0.0) or 0.0) for r in ok.values()),
        "probe_semantic_recall": {
            "in_view": _merge_probe_stats(sem_in),
            "with_tool": _merge_probe_stats(sem_wt),
            "unjudged": sem_unjudged,
            "complete": sem_unjudged == 0,
        },
        "max_view_over_budget": max(over_budget_values) if over_budget_values else None,
        "hard_breach_steps": sum(int(r.get("hard_breach_steps", 0) or 0) for r in ok.values()),
        "soft_overflow_steps": sum(int(r.get("soft_overflow_steps", 0) or 0) for r in ok.values()),
        "soft_overflow_applicable": any(bool(r.get("soft_overflow_applicable")) for r in ok.values()),
        # LLM 记账与引擎事件聚合（任务级 llm_usage / engine_meta 跨夹具求和与直方图合并）
        "llm_usage": merge_llm_usage(*(r.get("llm_usage") for r in ok.values())),
        "engine_meta": merge_engine_meta(*(r.get("engine_meta") for r in ok.values())),
    }
