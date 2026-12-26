"""回放评测器：按轮重放真实会话夹具，对比 full / tail_N / autocondense。

运行方式::

    python -m eval.replay --fixtures eval/fixtures --out eval/results/report.json
    python -m eval.replay --usable-tokens 8000,16000 --out eval/results/report.json
    python eval/replay.py

只依赖标准库（autocondense 引擎在可用时按公开契约接入；不可用时仍跑基线并记录错误）。
支持多个预算档（逗号分隔），每档各输出一份 summary/markdown 表，并默认随 `--out`
同目录写出一份中文 `report.md`（可用 `--report-md` 指定路径）。
所有指标、报告与 markdown 表均用中文注释/表头。
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.common import (  # type: ignore
    display_path,
    estimate_messages_tokens,
    estimate_tokens,
    is_prefix_messages,
    mean,
    message_text,
    messages_to_text,
    percentile,
    scrub_text,
)
from eval.extract_fixtures import build_turn_index  # type: ignore
from eval.llm import (  # type: ignore
    DEFAULT_API_KEY_ENV,
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_SYNC_RETRIES,
    DEFAULT_LLM_SYNC_TIMEOUT,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_MAX_JUDGE_CALLS,
    DEFAULT_MAX_SUMMARY_CALLS,
    LLMRuntime,
    SUMMARY_JOB_LOOP_LIMIT,
)
from eval.llm_cache import ResponseCache  # type: ignore
from eval.strategies_extra import (  # type: ignore
    UnsupportedFeatureError,
    aggregate_autonomous_strategy,
    budget_pressure_stats,
    config_supports_prompt_aware,
    effective_usable_budget,
    is_autonomous_fixture,
    is_long_autonomous_fixture,
    make_engine_config,
    merge_engine_meta,
    merge_llm_usage,
    new_engine_meta,
    note_summary_job_result,
    note_view_summary_meta,
    run_autonomous_baseline,
    run_autonomous_engine_strategy,
    run_whole_summary_autonomous,
    run_whole_summary_regular,
)

ROOT = Path(__file__).resolve().parent.parent
# 并发上限（fixture × strategy 任务级线程池）；结果按键聚合，与完成顺序无关。
# 真实模型评测的成本控制：线程数 3；离线回放是 CPU 密集，测延迟请置 1。
DEFAULT_EVAL_THREADS = 3
# CLI 语义判分白名单（语义判分只做两个用模型的策略）——full / tail_N /
# whole_summary 不判分（full 判分属白花调用）。run_replay 的默认（None）保持旧行为
# （LLM 启用时所有策略判分），只有 CLI 入口按此白名单收窄；直接调 run_replay 的
# 既有测试不受影响。
CLI_JUDGE_STRATEGIES = frozenset({"autocondense", "blob_baseline"})


def eval_threads() -> int:
    """回放策略矩阵的并发线程数：环境变量 ``AUTOCONDENSE_EVAL_THREADS`` 覆盖，默认 3。

    真实模型评测的成本控制：线程数 3。离线回放是 CPU 密集（GIL 下多线程不提速，
    只会放大单步延迟），测延迟指标请置 1。
    """
    raw = str(os.environ.get("AUTOCONDENSE_EVAL_THREADS", "") or "").strip()
    if not raw:
        return DEFAULT_EVAL_THREADS
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_EVAL_THREADS
DEFAULT_FIXTURES_DIR = ROOT / "eval" / "fixtures"
DEFAULT_OUT = ROOT / "eval" / "results" / "report.json"
DEFAULT_STRATEGIES = "full,tail_5,whole_summary,autocondense_noprompt,autocondense"
DEFAULT_USABLE_TOKENS = 8000
DEFAULT_RESERVE_TOKENS = 1500
DEFAULT_LONG_USABLE_TOKENS = 160000
DEFAULT_LONG_RESERVE_TOKENS = 20000
RESERVE_RULE = "min(reserve_tokens_arg, usable//5)"

CONSTRAINT_TYPES = ("constraint", "correction")


# ---------------------------------------------------------------------------
# 预算档解析
# ---------------------------------------------------------------------------

def parse_usable_tokens(value: Any) -> list[int]:
    """解析 usable_tokens 预算档：支持整数、逗号分隔字符串或整数列表。

    例如 ``8000``、``"8000,16000"``、``[8000, 16000]``。去重并保持输入顺序。
    """
    if value is None:
        return [DEFAULT_USABLE_TOKENS]
    if isinstance(value, bool):
        raise ValueError("usable_tokens 不能是布尔值")
    if isinstance(value, (int, float)):
        raw_values: list[Any] = [value]
    elif isinstance(value, str):
        raw_values = [part.strip() for part in value.split(",") if part.strip()]
    elif isinstance(value, Iterable):
        raw_values = list(value)
    else:
        raise ValueError(f"无法解析 usable_tokens: {value!r}")
    out: list[int] = []
    seen: set[int] = set()
    for raw in raw_values:
        try:
            num = int(str(raw).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"usable_tokens 含非整数项: {raw!r}") from exc
        if num <= 0:
            raise ValueError(f"usable_tokens 必须为正整数: {num}")
        if num not in seen:
            out.append(num)
            seen.add(num)
    if not out:
        raise ValueError("至少需要一个 usable_tokens 预算档")
    return out


def reserve_for_usable(usable: int, reserve_arg: int = DEFAULT_RESERVE_TOKENS) -> int:
    """每个预算档的 reserve_tokens：``min(reserve_arg, usable // 5)``。

    默认档位 8000 / 16000 都得到 1500；更小预算（如 4000）会按 20% 收缩到 800。
    """
    usable = int(usable)
    reserve_arg = int(reserve_arg)
    if reserve_arg <= 0:
        return 0
    cap = max(1, usable // 5)
    return max(1, min(reserve_arg, cap))


def profile_label(usable: int) -> str:
    """预算档中文标签：8000 为“压力档 8k”，16000 为“常规档 16k”。"""
    usable = int(usable)
    k_text = f"{usable / 1000.0:g}k"
    if usable <= 8000:
        return f"压力档 {k_text}"
    if usable >= 16000:
        return f"常规档 {k_text}"
    return f"中间档 {k_text}"


# ---------------------------------------------------------------------------
# 夹具加载与轮/消息辅助
# ---------------------------------------------------------------------------

def load_fixture_file(path: Path) -> dict:
    """读取单个夹具 JSON 并做最小结构检查。"""
    fixture = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(fixture, dict):
        raise ValueError(f"夹具不是 JSON 对象: {path}")
    if not isinstance(fixture.get("messages"), list) or not fixture["messages"]:
        raise ValueError(f"夹具缺少 messages: {path}")
    if not isinstance(fixture.get("probes"), list):
        raise ValueError(f"夹具缺少 probes: {path}")
    fixture.setdefault("name", Path(path).stem)
    fixture.setdefault("format", "openai")
    return fixture


def load_fixtures(fixtures_dir: Path) -> list[dict]:
    """按文件名排序列出目录下所有夹具。"""
    fixtures_dir = Path(fixtures_dir)
    paths = sorted(fixtures_dir.glob("*.json"))
    return [load_fixture_file(p) for p in paths]


def split_preamble(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """把首条用户消息之前的消息（通常是系统提示）与对话消息分开。"""
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user":
            return messages[:idx], messages[idx:]
    return messages, []


def prompt_text_at(messages: list[dict], turn_number: int) -> str:
    """取第 turn_number 轮（1 基）的提示词文本（用于 before_turn 的 prompt 参数）。"""
    turns = build_turn_index(messages)
    if not (1 <= turn_number <= len(turns)):
        raise IndexError(f"轮号越界: {turn_number}/{len(turns)}")
    turn = turns[turn_number - 1]
    msg = messages[int(turn.get("prompt_index", turn["start"]))]
    content = msg.get("content")
    if isinstance(content, str):
        return content
    return message_text(msg)


def probes_index(probes: list[dict]) -> dict[int, list[dict]]:
    """按 ask_turn 分组探针。"""
    out: dict[int, list[dict]] = {}
    for probe in probes:
        try:
            ask = int(probe.get("ask_turn"))
        except (TypeError, ValueError):
            continue
        out.setdefault(ask, []).append(probe)
    return out


def recall_result_text(result: Any) -> str:
    """把 ``context_recall`` 的返回值拼成可检索文本。

    兼容 ``list[dict]``（每项含 text）、``list[str]``、字符串等形态。
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("text", "")) or json.dumps(result, ensure_ascii=False)
    if isinstance(result, Iterable):
        parts: list[str] = []
        for item in result:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text is not None:
                    parts.append(str(text))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(result)


# ---------------------------------------------------------------------------
# 指标计算（纯函数，便于单测）
# ---------------------------------------------------------------------------

def compute_view_token_ratio(view_tokens: list[int], full_tokens: list[int]) -> dict:
    """各轮 view/full 的 token 占比统计。"""
    ratios: list[float] = []
    for v, f in zip(view_tokens, full_tokens):
        ratios.append((float(v) / float(f)) if f > 0 else 1.0)
    if not ratios:
        return {"mean": 0.0, "final": 0.0, "min": 0.0, "max": 0.0, "ratios": []}
    return {
        "mean": mean(ratios),
        "final": ratios[-1],
        "min": min(ratios),
        "max": max(ratios),
        "ratios": ratios,
    }


def compute_prefix_stability(view_messages: list[list[dict]]) -> dict:
    """相邻两轮 view.messages 序列化后，前一轮是否为后一轮前缀的比例。"""
    if len(view_messages) < 2:
        return {"pairs": 0, "stable": 0, "rate": 1.0}
    pairs = len(view_messages) - 1
    stable = 0
    for prev, curr in zip(view_messages, view_messages[1:]):
        if is_prefix_messages(prev, curr):
            stable += 1
    return {"pairs": pairs, "stable": stable, "rate": stable / pairs}


def compute_latency_stats(latency_ms: list[float], warm_latency_ms: list[float] | None = None) -> dict:
    """before_turn 延迟统计；首次含冷启动，warm 剔除首轮。

    ``warm_latency_ms`` 为空时默认剔除 ``latency_ms`` 的第 1 个值；
    跨夹具汇总时可传入“每个夹具各自剔除首轮后”的池化值。
    """
    values = [float(x) for x in latency_ms]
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
    if warm_latency_ms is None:
        warm = values[1:] if len(values) > 1 else values
    else:
        warm = [float(x) for x in warm_latency_ms]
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


def summarize_probe_results(probe_results: list[dict], field: str) -> dict:
    """统计探针命中率（可带按 type 分组）。"""
    total = 0
    hits = 0
    by_type: dict[str, dict] = {}
    for item in probe_results:
        value = item.get(field)
        if value is None:
            continue
        ptype = str(item.get("type") or "unknown")
        bucket = by_type.setdefault(ptype, {"hits": 0, "total": 0})
        bucket["total"] += 1
        total += 1
        if bool(value):
            bucket["hits"] += 1
            hits += 1
    rate = (hits / total) if total else None
    by_type_out = {
        ptype: {
            "hits": b["hits"],
            "total": b["total"],
            "rate": (b["hits"] / b["total"]) if b["total"] else None,
        }
        for ptype, b in sorted(by_type.items())
    }
    return {"hits": hits, "total": total, "rate": rate, "by_type": by_type_out}


def summarize_constraint_retention(probe_results: list[dict], field: str = "in_view") -> dict | None:
    """constraint/correction 型探针在 view 中的保留率。"""
    subset = [p for p in probe_results if p.get("type") in CONSTRAINT_TYPES]
    if not subset:
        return None
    stats = summarize_probe_results(subset, field)
    return {"hits": stats["hits"], "total": stats["total"], "rate": stats["rate"]}


def _rate_or_none(hits: int, total: int) -> float | None:
    return (hits / total) if total else None


def _merge_stat_dicts(stats_list: list[Any]) -> dict | None:
    """合并多个 {hits,total,by_type} 统计；无可计数且无未判分时返回 None（带未判分口径）。

    全部未判分（total=0 但 unjudged>0）时也返回统计：语义表要能展示“0 已判 / N 未判”。
    """
    valid = [
        s for s in stats_list
        if isinstance(s, dict)
        and (int(s.get("total", 0) or 0) > 0 or int(s.get("unjudged", 0) or 0) > 0)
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
        "rate": _rate_or_none(hits, total),
        "by_type": {
            k: {"hits": v["hits"], "total": v["total"], "rate": _rate_or_none(v["hits"], v["total"])}
            for k, v in sorted(by_type.items())
        },
        "unjudged": unjudged,
        "complete": unjudged == 0,
    }


def aggregate_strategy(fixture_results: dict[str, dict]) -> dict:
    """跨夹具加权汇总（按轮数/探针数/相邻对数加权）。"""
    ok = {name: r for name, r in fixture_results.items() if isinstance(r, dict) and "error" not in r}
    if not ok:
        return {
            "fixture_count": 0,
            "turns": 0,
            "view_tokens_total": 0,
            "full_tokens_total": 0,
            "view_token_ratio": None,
            "view_token_ratio_final": None,
            "probe_recall_inview": None,
            "probe_recall_with_tool": None,
            "constraint_retention": None,
            "prefix_stability": None,
            "compression_events": 0,
            "before_turn_latency_ms": None,
            "elapsed_s": 0.0,
            "probe_recall_inview_by_type": {},
            "probe_semantic_recall": {"in_view": None, "with_tool": None, "unjudged": 0, "complete": True},
            "max_view_over_budget": None,
            "hard_breach_steps": 0,
            "soft_overflow_steps": 0,
            "soft_overflow_applicable": False,
            "llm_usage": merge_llm_usage(),
            "engine_meta": merge_engine_meta(),
        }

    total_turns = sum(int(r.get("turns", 0)) for r in ok.values())
    # 视图占比：按轮数加权
    ratio_sum = sum(float((r.get("view_token_ratio") or {}).get("mean", 0.0)) * int(r.get("turns", 0)) for r in ok.values())
    ratio_final_sum = sum(float((r.get("view_token_ratio") or {}).get("final", 0.0)) * int(r.get("turns", 0)) for r in ok.values())
    ratio_mean = ratio_sum / total_turns if total_turns else 0.0
    ratio_final = ratio_final_sum / total_turns if total_turns else 0.0

    # 探针召回：按探针数加权（总命中/总探针）
    inview = {"hits": 0, "total": 0}
    with_tool = {"hits": 0, "total": 0}
    inview_by_type: dict[str, dict] = {}
    constraint = {"hits": 0, "total": 0}
    for r in ok.values():
        s = r.get("probe_recall_inview") or {}
        inview["hits"] += int(s.get("hits", 0))
        inview["total"] += int(s.get("total", 0))
        for ptype, b in (s.get("by_type") or {}).items():
            bucket = inview_by_type.setdefault(ptype, {"hits": 0, "total": 0})
            bucket["hits"] += int(b.get("hits", 0))
            bucket["total"] += int(b.get("total", 0))
        st = r.get("probe_recall_with_tool")
        if st is not None:
            with_tool["hits"] += int(st.get("hits", 0))
            with_tool["total"] += int(st.get("total", 0))
        cr = r.get("constraint_retention")
        if cr is not None:
            constraint["hits"] += int(cr.get("hits", 0))
            constraint["total"] += int(cr.get("total", 0))

    # 前缀稳定率：按相邻对数加权
    pairs = sum(int((r.get("prefix_stability") or {}).get("pairs", 0)) for r in ok.values())
    stable = sum(int((r.get("prefix_stability") or {}).get("stable", 0)) for r in ok.values())

    # 延迟：汇总各夹具逐轮值（warm 剔除每个夹具各自的首轮）
    all_latencies: list[float] = []
    warm_latencies: list[float] = []
    for r in ok.values():
        lat = r.get("before_turn_latency_ms")
        if isinstance(lat, dict) and lat.get("values_ms"):
            vals = [float(x) for x in lat["values_ms"]]
            all_latencies.extend(vals)
            warm_latencies.extend(vals[1:])
    if all_latencies:
        latency = compute_latency_stats(all_latencies, warm_latencies)
        latency.pop("values_ms", None)
    else:
        latency = None

    by_type_summary = {
        ptype: {
            "hits": b["hits"],
            "total": b["total"],
            "rate": _rate_or_none(b["hits"], b["total"]),
        }
        for ptype, b in sorted(inview_by_type.items())
    }
    return {
        "fixture_count": len(ok),
        "turns": total_turns,
        # token 记账：跨夹具直接求和（视图 token 总账 / 全量历史总账）
        "view_tokens_total": sum(int(r.get("view_tokens_total", 0) or 0) for r in ok.values()),
        "full_tokens_total": sum(int(r.get("full_tokens_total", 0) or 0) for r in ok.values()),
        "view_token_ratio": ratio_mean,
        "view_token_ratio_final": ratio_final,
        "probe_recall_inview": {
            "hits": inview["hits"],
            "total": inview["total"],
            "rate": _rate_or_none(inview["hits"], inview["total"]),
            "by_type": by_type_summary,
        },
        "probe_recall_with_tool": (
            {
                "hits": with_tool["hits"],
                "total": with_tool["total"],
                "rate": _rate_or_none(with_tool["hits"], with_tool["total"]),
            }
            if with_tool["total"] > 0
            else None
        ),
        "constraint_retention": (
            {
                "hits": constraint["hits"],
                "total": constraint["total"],
                "rate": _rate_or_none(constraint["hits"], constraint["total"]),
            }
            if constraint["total"] > 0
            else None
        ),
        "prefix_stability": {
            "pairs": pairs,
            "stable": stable,
            "rate": (stable / pairs) if pairs else 1.0,
        },
        "compression_events": sum(int(r.get("compression_events", 0) or 0) for r in ok.values()),
        "before_turn_latency_ms": latency,
        "probe_semantic_recall": {
            "in_view": _merge_stat_dicts([
                ((r.get("probe_semantic_recall") or {}).get("in_view")) for r in ok.values()
            ]),
            "with_tool": _merge_stat_dicts([
                ((r.get("probe_semantic_recall") or {}).get("with_tool")) for r in ok.values()
            ]),
            "unjudged": sum(
                int(((r.get("probe_semantic_recall") or {}).get("unjudged")) or 0) for r in ok.values()
            ),
            "complete": all(
                bool(((r.get("probe_semantic_recall") or {}).get("complete", True))) for r in ok.values()
            ),
        },
        "max_view_over_budget": max(
            (float(r["max_view_over_budget"]) for r in ok.values() if r.get("max_view_over_budget") is not None),
            default=None,
        ),
        "hard_breach_steps": sum(int(r.get("hard_breach_steps", 0) or 0) for r in ok.values()),
        "soft_overflow_steps": sum(int(r.get("soft_overflow_steps", 0) or 0) for r in ok.values()),
        "soft_overflow_applicable": any(bool(r.get("soft_overflow_applicable")) for r in ok.values()),
        "elapsed_s": sum(float(r.get("elapsed_s", 0.0) or 0.0) for r in ok.values()),
        # LLM 记账与引擎事件聚合（任务级 llm_usage / engine_meta 跨夹具求和与直方图合并）
        "llm_usage": merge_llm_usage(*(r.get("llm_usage") for r in ok.values())),
        "engine_meta": merge_engine_meta(*(r.get("engine_meta") for r in ok.values())),
    }


# ---------------------------------------------------------------------------
# 策略：full / tail_N
# ---------------------------------------------------------------------------

def _semantic_stats(probe_results: list[dict], field: str) -> dict | None:
    """语义判分统计（带未判分口径）。

    ``unjudged`` = 字段存在但值为 None 的探针条数（fatal 后跳过 / 判分失败），``complete``
    表示无未判分。字段完全不存在（LLM 未启用）时不产生语义统计，返回 None（与旧口径一致）。
    """
    if not probe_results:
        return None
    unjudged = sum(1 for p in probe_results if field in p and p.get(field) is None)
    stats = summarize_probe_results(probe_results, field)
    if stats.get("total", 0) == 0:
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


def unjudged_probe_count(probe_results: list[dict] | None) -> int:
    """统计任务结果里“已尝试语义判分但未判分”的探针条数（按 探针×字段 计）。"""
    results = probe_results or []
    total = 0
    for probe in results:
        for field in ("semantic_in_view", "semantic_with_tool"):
            if field in probe and probe.get(field) is None:
                total += 1
    return total


def _semantic_recall_block(probe_results: list[dict], with_tool_results: list[dict] | None = None) -> dict:
    in_view = _semantic_stats(probe_results, "semantic_in_view")
    with_tool = _semantic_stats(with_tool_results, "semantic_with_tool") if with_tool_results is not None else None
    unjudged = _sum_semantic_unjudged([in_view, with_tool])
    return {
        "in_view": in_view,
        "with_tool": with_tool,
        "unjudged": unjudged,
        "complete": unjudged == 0,
    }


def _semantic_probe_fields(semantic: Any, probe: dict, context: str, field: str) -> dict:
    if semantic is None or not getattr(semantic, "enabled", False):
        return {}
    answered, answer, err = semantic.judge(str(probe.get("question", "")), context)
    fields: dict[str, Any] = {f"semantic_{field}": answered, f"semantic_answer_{field}": answer}
    # 未判分（answered=None）时保留原因，供报告区分“判为否”与“没判分”
    if answered is None and err:
        fields[f"semantic_error_{field}"] = err
    return fields


def _result_common(
    *,
    turns_count: int,
    probe_results: list[dict],
    view_messages: list[list[dict]],
    view_tokens: list[int],
    full_tokens: list[int],
    elapsed_s: float,
) -> dict:
    return {
        "turns": turns_count,
        "elapsed_s": elapsed_s,
        # token 记账（2026-12-25 起）：全程每轮视图 token 之和 / 全量历史 token 之和
        "view_tokens_total": int(sum(view_tokens)),
        "full_tokens_total": int(sum(full_tokens)),
        "view_token_ratio": compute_view_token_ratio(view_tokens, full_tokens),
        "prefix_stability": compute_prefix_stability(view_messages),
        "probe_recall_inview": summarize_probe_results(probe_results, "in_view"),
        "probe_recall_with_tool": None,
        "constraint_retention": summarize_constraint_retention(probe_results, "in_view"),
        "compression_events": 0,
        "before_turn_latency_ms": None,
        "probe_results": probe_results,
        "probe_semantic_recall": {"in_view": None, "with_tool": None, "unjudged": 0, "complete": True},
    }


def run_baseline_strategy(
    fixture: dict, strategy: str, tail_turns: int = 5, semantic: Any = None, usable: int | None = None
) -> dict:
    """运行 full 或 tail_N 基线策略。

    轮边界按 ``build_turn_index`` 的真实人类轮口径：宿主注入的 user 消息留在消息流
    但不开启新轮，每轮以 ``prompt_index`` 指向的真实人类 user 作为 prompt。第 t 轮的
    before_turn 视图包含「前 t-1 轮完整消息 + 本轮 prompt」；tail_N 按真实人类轮数
    保留最后 N 轮（前导 system 消息固定保留）。
    """
    messages = fixture["messages"]
    turns = build_turn_index(messages)
    preamble, _rest = split_preamble(messages)
    probes = probes_index(fixture["probes"])
    start_wall = time.perf_counter()

    view_messages: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    probe_results: list[dict] = []

    for t_idx, turn in enumerate(turns, start=1):
        prompt_idx = int(turn.get("prompt_index", turn["start"]))
        history = messages[: prompt_idx + 1]
        if strategy == "full":
            view = list(history)
        elif strategy.startswith("tail_"):
            start_turn_idx = max(0, t_idx - tail_turns)
            view = list(preamble) + list(messages[turns[start_turn_idx]["start"] : prompt_idx + 1])
        else:
            raise ValueError(f"未知基线策略: {strategy}")
        view_text = messages_to_text(view)
        view_messages.append(view)
        view_tokens.append(estimate_tokens(view_text))
        full_tokens.append(estimate_messages_tokens(history))
        for probe in probes.get(t_idx, []):
            answer = str(probe.get("answer", ""))
            in_view = answer in view_text
            sem_fields = _semantic_probe_fields(semantic, probe, view_text, "in_view")
            if strategy == "full" and sem_fields:
                sem_fields["semantic_with_tool"] = sem_fields.get("semantic_in_view")
                sem_fields["semantic_answer_with_tool"] = sem_fields.get("semantic_answer_in_view")
            entry: dict[str, Any] = {
                "probe_id": probe.get("probe_id"),
                "type": probe.get("type"),
                "ask_turn": t_idx,
                "evidence_seg_turn": probe.get("evidence_seg_turn"),
                "in_view": in_view,
                "recall_hit": None,
                "with_tool": in_view if strategy == "full" else None,
            }
            entry.update(sem_fields)
            probe_results.append(entry)

    elapsed = time.perf_counter() - start_wall
    result = _result_common(
        turns_count=len(turns),
        probe_results=probe_results,
        view_messages=view_messages,
        view_tokens=view_tokens,
        full_tokens=full_tokens,
        elapsed_s=elapsed,
    )
    if strategy == "full":
        # 按任务约定：full 策略 probe_recall_with_tool = in_view
        result["probe_recall_with_tool"] = summarize_probe_results(probe_results, "with_tool")
        result["probe_semantic_recall"] = _semantic_recall_block(probe_results, probe_results)
    else:
        result["probe_recall_with_tool"] = None
        result["probe_semantic_recall"] = _semantic_recall_block(probe_results, None)
    # 基线没有压缩事件：soft_overflow 不适用（0），budget 用估算 token ÷ usable
    result.update(budget_pressure_stats(view_tokens, usable, None))
    return result


def run_whole_summary_strategy(
    fixture: dict,
    *,
    usable: int,
    reserve: int,
    semantic: Any = None,
    summary_runner: Any = None,
    runtime: Any = None,
) -> dict:
    """普通夹具的整篇摘要基线（mainstream whole-summary）。

    LLM 模式下 ``summary_runner`` 为缓存包装的 ``HTTPSummaryRunner``（伪任务 + 失败
    回退规则）；任务级 ``llm_usage`` 由运行时快照差值得到。
    """
    usage_before = runtime.usage_snapshot() if runtime is not None else None
    result = run_whole_summary_regular(
        fixture, usable=usable, reserve=reserve, semantic=semantic, summary_runner=summary_runner
    )
    if runtime is not None:
        result["llm_usage"] = runtime.usage_diff(usage_before)
    return result


# ---------------------------------------------------------------------------
# 策略：autocondense（真实引擎 / 可注入假引擎）
# ---------------------------------------------------------------------------

def make_config(
    config_cls: Any,
    *,
    usable_tokens: int,
    reserve_tokens: int,
    tail_turns: int,
    has_recall_tool: bool,
    prompt_aware: bool | None = None,
    strict_prompt_aware: bool = False,
) -> Any:
    """构造引擎 Config；兼容探测 prompt_aware 字段。"""
    return make_engine_config(
        config_cls,
        usable_tokens=usable_tokens,
        reserve_tokens=reserve_tokens,
        tail_turns=tail_turns,
        has_recall_tool=has_recall_tool,
        prompt_aware=prompt_aware,
        strict_prompt_aware=strict_prompt_aware,
    )


def _view_messages_and_meta(view: Any) -> tuple[list[dict], dict]:
    """兼容 View 对象和 dict 两种返回形态。"""
    if isinstance(view, dict):
        msgs = view.get("messages")
        meta = view.get("meta")
    else:
        msgs = getattr(view, "messages", None)
        meta = getattr(view, "meta", None)
    if not isinstance(msgs, list):
        raise TypeError(f"before_turn 返回的 view.messages 不是列表: {type(msgs).__name__}")
    if not isinstance(meta, dict):
        meta = {}
    return msgs, meta


def _compression_event_from_meta(meta: dict) -> bool:
    """读取引擎 meta 里的压缩事件标记（兼容常见键名）。"""
    for key in ("compression_event", "compressed", "is_compression_event"):
        if key in meta:
            return bool(meta.get(key))
    return False


def _run_engine_pass(
    fixture: dict,
    *,
    engine_cls: Any,
    config_cls: Any,
    has_recall_tool: bool,
    top_k: int,
    usable_tokens: int,
    reserve_tokens: int,
    tail_turns: int,
    prompt_aware: bool | None = None,
    strict_prompt_aware: bool = False,
    summary_runner: Any = None,
    semantic: Any = None,
    runtime: Any = None,
    collect_views: bool = False,
    sync_summary_runner: Any = None,
) -> dict:
    """用指定 has_recall_tool 配置跑一遍完整夹具。

    每一轮：before_turn 接收「前 t-1 轮完整消息 + 本轮第一条 user（该轮 prompt）」；
    该轮所有探针在 before_turn 返回的 view 上评估；after_turn 接收截至本轮末尾的
    完整真实消息（含本轮宿主注入 user 上下文与 assistant/tool 输出）。

    LLM 模式（``summary_runner`` 非 None）按 docs/架构与逻辑.md §6.1 的宿主节奏回放：构造引擎传
    ``summary_runner``（后台任务 runner）；每步 ``before_turn`` 传
    ``summary_runner=``（硬水位同步回调，用 ``sync_summary_runner``——超时更短、
    不重试的单独 runner；为 None 时回退后台 runner）；``after_turn`` 后循环
    「取任务 →（缓存包装）执行 → 交回结果」，直到没有待执行任务（上限 50 次
    防死循环）；任务级记账取 ``submit_summary_result`` 返回值的 ``state`` / ``reason``
    / ``partial`` / ``ignored_rulings``。离线模式不传 runner、不进任务循环
    （引擎按规则并入，行为确定）。
    """
    messages = fixture["messages"]
    fmt = str(fixture.get("format") or "openai")
    turns = build_turn_index(messages)
    probes = probes_index(fixture["probes"])
    session_id = str(fixture.get("name") or "fixture")
    config = make_config(
        config_cls,
        usable_tokens=usable_tokens,
        reserve_tokens=reserve_tokens,
        tail_turns=tail_turns,
        has_recall_tool=has_recall_tool,
        prompt_aware=prompt_aware,
        strict_prompt_aware=strict_prompt_aware,
    )
    view_messages: list[list[dict]] = []
    view_tokens: list[int] = []
    full_tokens: list[int] = []
    latencies: list[float] = []
    probe_results: list[dict] = []
    compression_events = 0
    event_flags: list[bool] = []
    budget_view_tokens: list[int] = []
    usable_eff = effective_usable_budget(config, usable_tokens)
    engine_meta = new_engine_meta()
    # LLM 模式：before_turn 传同步 summary_runner=（docs/架构与逻辑.md §10，硬水位同步回调，
    # 默认回退后台 runner 兼容只传一个 runner 的调用方）；离线模式不传（引擎走规则）
    sync_runner = sync_summary_runner if sync_summary_runner is not None else summary_runner
    before_extra: dict[str, Any] = {"summary_runner": sync_runner} if summary_runner is not None else {}

    with tempfile.TemporaryDirectory(prefix=f"eval-ac-{session_id}-") as tmp:
        usage_before = runtime.usage_snapshot() if runtime is not None else None
        engine = engine_cls(store_dir=tmp, config=config, summary_runner=summary_runner)
        for t_idx, turn in enumerate(turns, start=1):
            prompt_idx = int(turn.get("prompt_index", turn["start"]))
            history = messages[: prompt_idx + 1]
            prompt = prompt_text_at(messages, t_idx)
            t0 = time.perf_counter()
            view = engine.before_turn(
                session_id, prompt, history, task_board=None, usage=None, fmt=fmt, **before_extra
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(latency_ms)
            v_msgs, meta = _view_messages_and_meta(view)
            event = _compression_event_from_meta(meta)
            event_flags.append(event)
            if event:
                compression_events += 1
            note_view_summary_meta(engine_meta, meta, compression_event=event)
            meta_tokens = meta.get("token_estimate") if isinstance(meta, dict) else None
            view_messages.append(copy.deepcopy(v_msgs))
            view_text = messages_to_text(v_msgs)
            est_tokens = estimate_tokens(view_text)
            view_tokens.append(est_tokens)
            budget_view_tokens.append(int(meta_tokens) if isinstance(meta_tokens, int) and meta_tokens > 0 else est_tokens)
            full_tokens.append(estimate_messages_tokens(history))

            for probe in probes.get(t_idx, []):
                answer = str(probe.get("answer", ""))
                in_view = answer in view_text
                recall_hit = None
                with_tool = None
                sem_fields: dict[str, Any] = {}
                if has_recall_tool:
                    recalled = engine.context_recall(session_id, str(probe.get("question", "")), top_k=top_k)
                    recall_text = recall_result_text(recalled)
                    recall_hit = answer in recall_text
                    with_tool = in_view or recall_hit
                    sem_fields = _semantic_probe_fields(semantic, probe, view_text + "\n" + recall_text, "with_tool")
                else:
                    sem_fields = _semantic_probe_fields(semantic, probe, view_text, "in_view")
                entry: dict[str, Any] = {
                    "probe_id": probe.get("probe_id"),
                    "type": probe.get("type"),
                    "ask_turn": t_idx,
                    "evidence_seg_turn": probe.get("evidence_seg_turn"),
                    "in_view": in_view,
                    "recall_hit": recall_hit,
                    "with_tool": with_tool,
                }
                entry.update(sem_fields)
                probe_results.append(entry)

            # 当轮结束：把到本轮末尾为止的完整真实消息交给 after_turn
            engine.after_turn(session_id, messages[: turn["end"]], fmt=fmt)
            # 摘要任务循环（docs/架构与逻辑.md §6.1）：取任务 →（缓存包装）执行 → 交回结果；None 则结束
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

    # 任务级 llm_usage：运行时差值 + submit 返回值累加的 ignored_rulings（本批被忽略的非提名裁定条数）
    task_usage = runtime.usage_diff(usage_before) if runtime is not None else {}
    task_usage["ignored_rulings"] = int(task_usage.get("ignored_rulings", 0) or 0) + int(
        engine_meta.get("ignored_rulings", 0) or 0
    )
    result = {
        "has_recall_tool": has_recall_tool,
        # token 记账：全程每轮视图 token 之和 / 全量历史 token 之和
        "view_tokens_total": int(sum(view_tokens)),
        "full_tokens_total": int(sum(full_tokens)),
        "view_token_ratio": compute_view_token_ratio(view_tokens, full_tokens),
        "prefix_stability": compute_prefix_stability(view_messages),
        "probe_recall_inview": summarize_probe_results(probe_results, "in_view"),
        "probe_recall_with_tool": summarize_probe_results(probe_results, "with_tool") if has_recall_tool else None,
        "constraint_retention": summarize_constraint_retention(probe_results, "in_view"),
        "compression_events": compression_events,
        "event_flags": event_flags,
        "before_turn_latency_ms": compute_latency_stats(latencies),
        "probe_results": probe_results,
        "turns": len(turns),
        "usable_budget": usable_eff,
        "llm_usage": task_usage,
        "engine_meta": engine_meta,
        **budget_pressure_stats(budget_view_tokens, usable_eff, event_flags),
    }
    if collect_views:
        # 故障注入等外部检查用：每轮 before_turn 视图的消息副本（深拷贝，避免引擎内部状态泄漏）
        result["views"] = view_messages
    return result


def run_autocondense_strategy(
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
    collect_views: bool = False,
    sync_summary_runner: Any = None,
) -> dict:
    """autocondense 策略：分别以 has_recall_tool=False/True 各跑一遍。

    ``summary_runner`` 给引擎构造（后台任务）与任务循环；``sync_summary_runner``
    单独给每步 ``before_turn`` 的硬水位同步回调（超时更短、不重试的 runner，用户在
    等结果）；为 None 时回退 ``summary_runner``（兼容既有调用方与离线注入）。
    """
    start_wall = time.perf_counter()
    no_tool = _run_engine_pass(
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
        collect_views=collect_views,
        sync_summary_runner=sync_summary_runner,
    )
    with_tool = _run_engine_pass(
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
        collect_views=collect_views,
        sync_summary_runner=sync_summary_runner,
    )
    elapsed = time.perf_counter() - start_wall

    # 主指标：in-view 用 has_recall_tool=False 的严格口径；
    # +回取工具用 has_recall_tool=True 的检索结果；视图占比/前缀/延迟取默认配置（有回取工具）。
    budget_fields = {
        key: with_tool.get(key)
        for key in ("max_view_over_budget", "hard_breach_steps", "soft_overflow_steps", "soft_overflow_applicable")
    }
    result = {
        "turns": with_tool["turns"],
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
        "before_turn_latency_ms": with_tool["before_turn_latency_ms"],
        "probe_results": no_tool["probe_results"],
        "probe_results_with_recall_tool": with_tool["probe_results"],
        "probe_semantic_recall": _semantic_recall_block(
            no_tool["probe_results"], with_tool["probe_results"]
        ),
        "usable_budget": with_tool.get("usable_budget"),
        "llm_usage": merge_llm_usage(no_tool.get("llm_usage"), with_tool.get("llm_usage")),
        "engine_meta": merge_engine_meta(no_tool.get("engine_meta"), with_tool.get("engine_meta")),
        **budget_fields,
        "passes": {
            "has_recall_tool_false": no_tool,
            "has_recall_tool_true": with_tool,
        },
    }
    return result


# ---------------------------------------------------------------------------
# 总流程与报告
# ---------------------------------------------------------------------------

def parse_strategies(spec: str, default_tail: int) -> list[tuple[str, int | None]]:
    """解析策略列表，返回 [(策略名, tail 轮数)]。"""
    out: list[tuple[str, int | None]] = []
    for raw in str(spec or "").split(","):
        token = raw.strip().lower()
        if not token:
            continue
        if token == "full":
            out.append(("full", None))
        elif token == "whole_summary":
            out.append(("whole_summary", None))
        elif token == "blob_baseline":
            out.append(("blob_baseline", None))
        elif token == "autocondense_noprompt":
            out.append(("autocondense_noprompt", None))
        elif token == "autocondense":
            out.append(("autocondense", None))
        elif token == "tail" or token.startswith("tail_"):
            suffix = token[5:] if token.startswith("tail_") else ""
            n = int(suffix) if suffix.isdigit() else int(default_tail)
            out.append((f"tail_{n}", n))
        else:
            raise ValueError(f"未知策略: {raw!r}")
    if not out:
        out = [
            ("full", None),
            (f"tail_{int(default_tail)}", int(default_tail)),
            ("whole_summary", None),
            ("autocondense_noprompt", None),
            ("autocondense", None),
        ]
    return out


def _default_strategies(tail_turns: int = 5) -> list[tuple[str, int | None]]:
    return [
        ("full", None),
        (f"tail_{int(tail_turns)}", int(tail_turns)),
        ("whole_summary", None),
        ("autocondense_noprompt", None),
        ("autocondense", None),
    ]


def _build_fixture_meta(fixtures: list[dict]) -> dict[str, dict]:
    """汇总夹具元信息（供 report.json 与 report.md 使用）。"""
    fixture_meta: dict[str, dict] = {}
    for fixture in fixtures:
        name = str(fixture.get("name"))
        meta = fixture.get("meta") if isinstance(fixture.get("meta"), dict) else {}
        truncations = meta.get("truncations") if isinstance(meta.get("truncations"), list) else []
        auto = is_autonomous_fixture(fixture)
        steps = fixture.get("steps") if isinstance(fixture.get("steps"), list) else []
        fixture_meta[name] = {
            "kind": "autonomous" if auto else "regular",
            "turns": len(build_turn_index(fixture["messages"])),
            "steps": len(steps) if auto else None,
            "long": bool(is_long_autonomous_fixture(fixture)),
            "messages": len(fixture["messages"]),
            "estimated_tokens": estimate_messages_tokens(fixture["messages"]),
            "format": fixture.get("format"),
            "probes": len(fixture.get("probes") or []),
            "description": meta.get("description", ""),
            "truncations": meta.get("truncation_count", len(truncations)),
            "task_board_todos": meta.get("task_board_todos"),
        }
    return fixture_meta


def _error_result(message: str, turns_count: int) -> dict:
    # 错误文本（含堆栈）进入结果对象前统一脱敏：堆栈里的本机绝对路径可能带用户名，
    # 会随透传写进 report.json 的 errors（eval.common.scrub_text，用户目录前缀 → ~）。
    return {"error": scrub_text(message), "turns": int(turns_count)}


def _first_summary_unavailable_location(
    profiles: dict,
    profile_order: list[str],
    autonomous_sections: dict,
    real_budget: dict | None,
    strategies: list[str],
) -> dict | None:
    """定位摘要 LLM 从哪个任务开始不可用（按 档位→策略→夹具 的确定顺序扫描任务 llm_usage）。

    返回 ``{"section", "profile", "strategy", "fixture"}``；全程可用（没有任何任务被标注
    ``unavailable_reason``）时返回 None。
    """

    def scan(results: Any, section: str, key: str) -> dict | None:
        if not isinstance(results, dict):
            return None
        for strat_name in strategies:
            fixtures = results.get(strat_name)
            if not isinstance(fixtures, dict):
                continue
            for fname in sorted(fixtures.keys()):
                res = fixtures.get(fname)
                if not isinstance(res, dict) or "error" in res:
                    continue
                usage = res.get("llm_usage")
                if isinstance(usage, dict) and str(usage.get("unavailable_reason", "") or "").strip():
                    return {"section": section, "profile": key, "strategy": strat_name, "fixture": fname}
        return None

    for key in profile_order:
        prof = profiles.get(key) if isinstance(profiles, dict) else None
        if isinstance(prof, dict):
            hit = scan(prof.get("results"), "主表", key)
            if hit:
                return hit
    for key in profile_order:
        sec = autonomous_sections.get(key) if isinstance(autonomous_sections, dict) else None
        if isinstance(sec, dict):
            hit = scan(sec.get("results"), "autonomous", key)
            if hit:
                return hit
    if isinstance(real_budget, dict):
        return scan(real_budget.get("results"), "real_budget", str(real_budget.get("usable_tokens", "")))
    return None


def _merge_runtime_diff(task_usage: dict, diff: dict) -> dict:
    """把运行时差值记账并进任务自带的 llm_usage（usage tokens / 缓存 / 判分 / 不可用原因）。

    ``summary_calls`` / ``summary_failures`` 保留任务自带口径（如 blob 基线的操作数
    与覆盖率失败），差值里的缓存命中、判分调用与 token 用量求和并入。
    """
    out = dict(task_usage)
    for key in ("summary_cache_hits", "judge_calls", "judge_cache_hits", "judge_failures"):
        try:
            out[key] = int(out.get(key, 0) or 0) + int(diff.get(key, 0) or 0)
        except (TypeError, ValueError):
            continue
    usage = dict(diff.get("usage") or {})
    for key, val in (out.get("usage") or {}).items():
        try:
            usage[key] = int(usage.get(key, 0) or 0) + int(val or 0)
        except (TypeError, ValueError):
            continue
    out["usage"] = usage
    if not str(out.get("unavailable_reason", "") or ""):
        out["unavailable_reason"] = str(diff.get("unavailable_reason", "") or "")
    return out


def _run_strategy_on_fixture(
    fixture: dict,
    strat_name: str,
    *,
    tail_n: int | None,
    tail_turns: int,
    top_k: int,
    usable: int,
    reserve: int,
    engine_cls: Any,
    config_cls: Any,
    engine_available: bool,
    engine_import_error: str | None,
    runtime: LLMRuntime,
    judge_strategies: frozenset | None = None,
) -> dict:
    """对单个普通夹具运行一个策略。

    ``judge_strategies``：语义判分白名单（None = LLM 启用时全部策略判分的旧行为）。
    """
    name = str(fixture.get("name"))
    turns_count = len(build_turn_index(fixture["messages"]))
    llm_enabled = bool(getattr(runtime, "enabled", False))
    # 语义判分只做用模型的策略；judge_strategies=None 保持旧行为（全部判分）
    judge_here = llm_enabled and (judge_strategies is None or strat_name in judge_strategies)
    semantic = runtime if judge_here else None

    def summary_runner():
        return runtime.make_summary_runner() if llm_enabled else None

    def sync_summary_runner():
        # 硬水位同步回调专用 runner（--llm-sync-timeout / --llm-sync-retries；sync=True 进诊断）
        return runtime.make_summary_runner(sync=True) if llm_enabled else None

    if strat_name == "full":
        return run_baseline_strategy(fixture, "full", semantic=semantic, usable=int(usable))
    if strat_name.startswith("tail_"):
        return run_baseline_strategy(
            fixture, strat_name, tail_turns=int(tail_n or tail_turns), semantic=semantic, usable=int(usable)
        )
    if strat_name == "whole_summary":
        return run_whole_summary_strategy(
            fixture,
            usable=usable,
            reserve=reserve,
            semantic=semantic,
            summary_runner=summary_runner(),
            runtime=runtime if llm_enabled else None,
        )
    if strat_name == "blob_baseline":
        # 整块摘要基线：LLM 模式用引擎 HTTPSummaryRunner（经缓存包装），离线模式用
        # 确定性规则 runner（零调用）；任务级 usage tokens 等由运行时差值并入。
        from eval.strategies_blob import make_llm_blob_runner, make_rule_blob_runner, run_blob_baseline

        if llm_enabled:
            usage_before = runtime.usage_snapshot()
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
            runner = runtime.wrap_blob_runner(inner)
            result = run_blob_baseline(
                fixture,
                runner=runner,
                usable_tokens=int(usable),
                reserve_tokens=int(reserve),
                semantic=semantic,
            )
            result["llm_usage"] = _merge_runtime_diff(result.get("llm_usage") or {}, runtime.usage_diff(usage_before))
            return result
        return run_blob_baseline(
            fixture,
            runner=make_rule_blob_runner(),
            usable_tokens=int(usable),
            reserve_tokens=int(reserve),
            semantic=semantic,
        )
    if strat_name in ("autocondense", "autocondense_noprompt"):
        if not engine_available:
            return _error_result(engine_import_error or "autocondense 包不可用", turns_count)
        prompt_aware = False if strat_name == "autocondense_noprompt" else True
        strict = strat_name == "autocondense_noprompt"
        try:
            return run_autocondense_strategy(
                fixture,
                engine_cls=engine_cls,
                config_cls=config_cls,
                top_k=top_k,
                usable_tokens=int(usable),
                reserve_tokens=int(reserve),
                tail_turns=tail_turns,
                prompt_aware=prompt_aware,
                strict_prompt_aware=strict,
                summary_runner=summary_runner(),
                semantic=semantic,
                runtime=runtime if llm_enabled else None,
                sync_summary_runner=sync_summary_runner(),
            )
        except UnsupportedFeatureError as exc:
            return _error_result(str(exc), turns_count)
        except Exception:
            return _error_result(traceback.format_exc(), turns_count)
    raise ValueError(f"未知策略: {strat_name}")


def _run_profile(
    fixtures: list[dict],
    *,
    strategies: list[tuple[str, int | None]],
    fixture_meta: dict[str, dict],
    tail_turns: int,
    top_k: int,
    usable: int,
    reserve: int,
    engine_cls: Any,
    config_cls: Any,
    engine_available: bool,
    engine_import_error: str | None,
    runtime: LLMRuntime,
    judge_strategies: frozenset | None = None,
) -> tuple[dict[str, dict[str, dict]], dict[str, dict], list[dict]]:
    """在单个预算档下运行所有普通夹具 × 策略，返回 (results, summary, errors)。"""
    errors: list[dict] = []
    wants_engine = any(name in ("autocondense", "autocondense_noprompt") for name, _ in strategies)
    if wants_engine and not engine_available:
        errors.append(
            {
                "strategy": "autocondense",
                "fixture": None,
                "stage": "import",
                "error": engine_import_error or "autocondense 包不可用",
            }
        )
    results: dict[str, dict[str, dict]] = {name: {} for name, _ in strategies}

    def _one(fixture: dict, strat_name: str, tail_n: int | None) -> dict:
        name = str(fixture.get("name"))
        turns_count = fixture_meta[name]["turns"]
        # 任务作用域：本任务的 LLM 调用只进自己的 llm_usage（并发窗口互不串扰），
        # 标签（usable/策略/夹具）同时进逐次诊断记录
        scope = (
            runtime.task_scope(f"{usable}/{strat_name}/{name}")
            if bool(getattr(runtime, "enabled", False))
            else contextlib.nullcontext()
        )
        try:
            with scope:
                return _run_strategy_on_fixture(
                    fixture,
                    strat_name,
                    tail_n=tail_n,
                    tail_turns=tail_turns,
                    top_k=top_k,
                    usable=usable,
                    reserve=reserve,
                    engine_cls=engine_cls,
                    config_cls=config_cls,
                    engine_available=engine_available,
                    engine_import_error=engine_import_error,
                    runtime=runtime,
                    judge_strategies=judge_strategies,
                )
        except Exception:
            return _error_result(traceback.format_exc(), turns_count)

    tasks = [(fixture, strat_name, tail_n) for fixture in fixtures for strat_name, tail_n in strategies]
    workers = max(1, min(eval_threads(), len(tasks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, f, s, t) for f, s, t in tasks]
        for (fixture, strat_name, _tail_n), fut in zip(tasks, futures):
            res = fut.result()
            name = str(fixture.get("name"))
            results[strat_name][name] = res
            if isinstance(res, dict) and res.get("error"):
                errors.append(
                    {
                        "strategy": strat_name,
                        "fixture": name,
                        "stage": "replay",
                        "error": str(res.get("error")),
                    }
                )
    errors.sort(key=lambda e: (str(e.get("strategy")), str(e.get("fixture")), str(e.get("stage"))))
    summary = {strat_name: aggregate_strategy(results[strat_name]) for strat_name, _ in strategies}
    return results, summary, errors


def _run_autonomous_group(
    fixtures: list[dict],
    *,
    strategies: list[tuple[str, int | None]],
    fixture_meta: dict[str, dict],
    tail_turns: int,
    top_k: int,
    usable: int,
    reserve: int,
    engine_cls: Any,
    config_cls: Any,
    engine_available: bool,
    engine_import_error: str | None,
    runtime: LLMRuntime,
    judge_strategies: frozenset | None = None,
) -> tuple[dict[str, dict[str, dict]], dict[str, dict], list[dict]]:
    """对一组 autonomous 夹具跑所有策略（每步传 task_board 快照）。"""

    def _semantic_for(strat_name: str) -> Any:
        llm_enabled = bool(getattr(runtime, "enabled", False))
        return runtime if llm_enabled and (judge_strategies is None or strat_name in judge_strategies) else None

    def _llm_enabled() -> bool:
        return bool(getattr(runtime, "enabled", False))

    def summary_runner():
        return runtime.make_summary_runner() if _llm_enabled() else None

    def sync_summary_runner():
        # 硬水位同步回调专用 runner（--llm-sync-timeout / --llm-sync-retries；sync=True 进诊断）
        return runtime.make_summary_runner(sync=True) if _llm_enabled() else None

    errors: list[dict] = []
    results: dict[str, dict[str, dict]] = {name: {} for name, _ in strategies}

    def _one(fixture: dict, strat_name: str, tail_n: int | None) -> dict:
        fname = str(fixture.get("name"))
        steps_count = len(fixture.get("steps") or [])
        # 任务作用域：同 _run_profile._one（llm_usage 任务隔离 + 诊断任务标签）
        scope = (
            runtime.task_scope(f"{usable}/{strat_name}/{fname}")
            if _llm_enabled()
            else contextlib.nullcontext()
        )
        try:
            with scope:
                if strat_name == "full":
                    return run_autonomous_baseline(fixture, "full", semantic=_semantic_for(strat_name), usable=int(usable))
                if strat_name.startswith("tail_"):
                    return run_autonomous_baseline(
                        fixture,
                        strat_name,
                        tail_turns=int(tail_n or tail_turns),
                        semantic=_semantic_for(strat_name),
                        usable=int(usable),
                    )
                if strat_name == "whole_summary":
                    usage_before = runtime.usage_snapshot() if _llm_enabled() else None
                    res = run_whole_summary_autonomous(
                        fixture,
                        usable=int(usable),
                        reserve=int(reserve),
                        semantic=_semantic_for(strat_name),
                        summary_runner=summary_runner(),
                    )
                    if _llm_enabled():
                        res["llm_usage"] = runtime.usage_diff(usage_before)
                    return res
                if strat_name in ("autocondense", "autocondense_noprompt"):
                    if not engine_available:
                        return {"error": engine_import_error or "autocondense 包不可用", "steps": steps_count, "turns": 1}
                    prompt_aware = False if strat_name == "autocondense_noprompt" else True
                    strict = strat_name == "autocondense_noprompt"
                    return run_autonomous_engine_strategy(
                        fixture,
                        engine_cls=engine_cls,
                        config_cls=config_cls,
                        top_k=top_k,
                        usable_tokens=int(usable),
                        reserve_tokens=int(reserve),
                        tail_turns=tail_turns,
                        prompt_aware=prompt_aware,
                        strict_prompt_aware=strict,
                        summary_runner=summary_runner(),
                        semantic=_semantic_for(strat_name),
                        runtime=runtime if _llm_enabled() else None,
                        sync_summary_runner=sync_summary_runner(),
                    )
                if strat_name == "blob_baseline":
                    return {
                        "error": "blob_baseline 仅支持普通多轮夹具（autonomous 夹具请用 whole_summary）",
                        "steps": steps_count,
                        "turns": 1,
                    }
                return {"error": f"未知策略: {strat_name}", "steps": steps_count, "turns": 1}
        except UnsupportedFeatureError as exc:
            return {"error": scrub_text(str(exc)), "steps": steps_count, "turns": 1}
        except Exception:
            # 堆栈全文在进入结果对象前脱敏（与 _error_result 同口径）。
            return {"error": scrub_text(traceback.format_exc()), "steps": steps_count, "turns": 1}

    tasks = [(fixture, strat_name, tail_n) for fixture in fixtures for strat_name, tail_n in strategies]
    workers = max(1, min(eval_threads(), len(tasks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, f, s, t) for f, s, t in tasks]
        for (fixture, strat_name, _tail_n), fut in zip(tasks, futures):
            res = fut.result()
            fname = str(fixture.get("name"))
            results[strat_name][fname] = res
            if isinstance(res, dict) and res.get("error"):
                errors.append(
                    {"strategy": strat_name, "fixture": fname, "stage": "autonomous", "error": str(res.get("error"))}
                )
    errors.sort(key=lambda e: (str(e.get("strategy")), str(e.get("fixture")), str(e.get("stage"))))
    summary = {strat_name: aggregate_autonomous_strategy(results[strat_name]) for strat_name, _ in strategies}
    return results, summary, errors


def run_replay(
    fixtures: list[dict],
    *,
    strategies: list[tuple[str, int | None]] | None = None,
    tail_turns: int = 5,
    top_k: int = 5,
    usable_tokens: int | str | Iterable[int] = DEFAULT_USABLE_TOKENS,
    reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
    engine_cls: Any = None,
    config_cls: Any = None,
    generated_at: str | None = None,
    long_usable_tokens: int = DEFAULT_LONG_USABLE_TOKENS,
    long_reserve_tokens: int = DEFAULT_LONG_RESERVE_TOKENS,
    llm_base_url: str | None = None,
    llm_model: str = DEFAULT_LLM_MODEL,
    llm_api_key_env: str = DEFAULT_API_KEY_ENV,
    llm_timeout: float = DEFAULT_LLM_TIMEOUT,
    llm_runtime: LLMRuntime | None = None,
    llm_max_summary_calls: int | None = DEFAULT_MAX_SUMMARY_CALLS,
    llm_max_judge_calls: int | None = DEFAULT_MAX_JUDGE_CALLS,
    llm_sync_timeout: float = DEFAULT_LLM_SYNC_TIMEOUT,
    llm_sync_retries: int = DEFAULT_LLM_SYNC_RETRIES,
    llm_cache: ResponseCache | None = None,
    scope_note: str = "",
    autonomous_long_only_real_budget: bool = False,
    judge_strategies: Iterable[str] | None = None,
) -> dict:
    """执行回放并返回 report 字典（支持多预算档、自主长跑、真实预算与 LLM 模式）。

    - 普通夹具结果在 ``report["profiles"][usable]["results"/"summary"]``；
    - 自主长跑夹具（autonomous short）在 ``report["autonomous"][usable]``；
    - 长会话夹具（autonomous_long）在 ``report["real_budget"]``（160k/20k）；
    - 单档时顶层保留旧的 ``results`` / ``summary`` / ``errors`` / ``markdown_table`` 结构。
    ``autonomous_long_only_real_budget=True`` 时长夹具不进 8k/16k 自主矩阵（真实 LLM 采样省调用），仅保留 160k 档。
    LLM 模式（``llm_base_url`` 提供）遵守真实模型评测的成本控制：不跑 160k 档（160k 及以上预算档
    直接报错），长会话夹具自动排除（真实摘要调用太多），响应缓存经
    ``AUTOCONDENSE_EVAL_LLM_CACHE`` 指定的目录启用。
    ``judge_strategies``：语义判分策略白名单（None = LLM 启用时全部策略判分的
    旧行为；CLI 入口传 ``CLI_JUDGE_STRATEGIES``，判分只做用模型的策略
    ）。
    ``llm_sync_timeout`` / ``llm_sync_retries``：硬水位同步摘要（before_turn 回调）
    单独 runner 的超时与重试（默认 45s / 0 次；后台任务仍用 ``llm_timeout`` 与 2 次
    重试）；两者随 report 的 ``llm`` 配置记录，同步与后台调用在逐次诊断里分开统计。
    """
    strategies = strategies or _default_strategies(tail_turns)
    judge_filter = (
        None if judge_strategies is None else frozenset(str(n).strip() for n in judge_strategies if str(n).strip())
    )
    strategy_names = [name for name, _ in strategies]
    usable_list = parse_usable_tokens(usable_tokens)
    timestamp = generated_at or time.strftime("%Y-%m-%dT%H:%M:%S%z")
    fixture_meta = _build_fixture_meta(fixtures)
    if llm_runtime is not None:
        runtime = llm_runtime
        cache = getattr(runtime, "cache", None)
    else:
        cache = llm_cache if llm_cache is not None else ResponseCache.from_env()
        runtime = LLMRuntime(
            base_url=llm_base_url,
            model=llm_model,
            api_key_env=llm_api_key_env,
            timeout=llm_timeout,
            cache=cache,
            max_summary_calls=llm_max_summary_calls,
            max_judge_calls=llm_max_judge_calls,
            sync_timeout=llm_sync_timeout,
            sync_retries=llm_sync_retries,
        )

    regular_fixtures = [f for f in fixtures if not is_autonomous_fixture(f)]
    # 自主档（8k/16k 常规自主矩阵）：默认包含长会话夹具，让“超长会话撞小预算窗口”进入常规评测；
    # 长夹具同时仍在 real_budget（160k/20k）档单独跑。autonomous_long_only_real_budget=True 时
    # 把长夹具从 8k/16k 自主矩阵排除（真实 LLM 采样省调用），仅保留 160k 档。
    autonomous_fixtures = [f for f in fixtures if is_autonomous_fixture(f)]
    if autonomous_long_only_real_budget:
        autonomous_fixtures = [f for f in autonomous_fixtures if not is_long_autonomous_fixture(f)]
    # 真实模型评测的成本控制：LLM 模式不跑 160k 档——长夹具整体排除（含 8k/16k 自主矩阵），160k
    # 真实预算档不建；显式要求 ≥100k 的普通预算档时直接报错。按 runtime.requested
    # 判定模式（--llm 但缺密钥时模式约束同样生效，避免行为漂移）。
    llm_mode_long_excluded = False
    if runtime.requested:
        for value in usable_list:
            if int(value) >= 100_000:
                raise ValueError(
                    f"LLM 模式不跑 {value} 档（成本控制：160k 长会话档只在离线模式跑）；"
                    "请去掉 ≥100k 的 --usable-tokens 档位，或改用离线模式评测长会话"
                )
        excluded = [f for f in autonomous_fixtures if is_long_autonomous_fixture(f)]
        if excluded:
            autonomous_fixtures = [f for f in autonomous_fixtures if not is_long_autonomous_fixture(f)]
        llm_mode_long_excluded = bool(excluded)
    long_fixtures = [] if runtime.requested else [f for f in fixtures if is_long_autonomous_fixture(f)]

    engine_available = False
    engine_import_error: str | None = None
    wants_engine = any(name in ("autocondense", "autocondense_noprompt") for name, _ in strategies)
    if engine_cls is None or config_cls is None:
        try:
            from autocondense import CondenseEngine, Config  # type: ignore

            engine_cls = engine_cls or CondenseEngine
            config_cls = config_cls or Config
            engine_available = True
        except Exception:
            # 导入失败堆栈在赋值处脱敏：它会透传进各任务的 error 结果与 report 的
            # errors（_error_result 与 autonomous 分支之外的全部漏网点都经这里）。
            engine_import_error = scrub_text(traceback.format_exc())
    else:
        engine_available = True
    prompt_aware_supported = bool(config_supports_prompt_aware(config_cls)) if engine_available and config_cls else False

    profiles: dict[str, dict] = {}
    profile_order: list[str] = []
    autonomous_sections: dict[str, dict] = {}
    for usable in usable_list:
        key = str(usable)
        reserve = reserve_for_usable(usable, reserve_tokens)
        results, summary, errors = _run_profile(
            regular_fixtures,
            strategies=strategies,
            fixture_meta=fixture_meta,
            tail_turns=tail_turns,
            top_k=top_k,
            usable=usable,
            reserve=reserve,
            engine_cls=engine_cls,
            config_cls=config_cls,
            engine_available=engine_available,
            engine_import_error=engine_import_error,
            runtime=runtime,
            judge_strategies=judge_filter,
        )
        profile_config = {
            "strategies": [name for name, _ in strategies],
            "tail_turns": int(tail_turns),
            "top_k": int(top_k),
            "usable_tokens": int(usable),
            "reserve_tokens": int(reserve),
            "reserve_tokens_arg": int(reserve_tokens),
            "reserve_rule": RESERVE_RULE,
            "engine_available": engine_available,
            "engine_requested": wants_engine,
            "prompt_aware_supported": prompt_aware_supported,
            "fixture_count": len(regular_fixtures),
            "fixtures": [str(f.get("name")) for f in regular_fixtures],
        }
        profile_report = {
            "generated_at": timestamp,
            "config": profile_config,
            "fixtures": fixture_meta,
            "results": results,
            "summary": summary,
            "errors": errors,
        }
        label = profile_label(usable)
        summary_table = render_summary_table(profile_report)
        detail_table = render_detail_table(profile_report)
        heading = f"### {label}（usable_tokens={usable}，reserve_tokens={reserve}）"
        profiles[key] = {
            "profile": key,
            "label": label,
            "usable_tokens": int(usable),
            "reserve_tokens": int(reserve),
            "config": profile_config,
            "results": results,
            "summary": summary,
            "errors": errors,
            "markdown_table": f"{heading}\n\n{summary_table}",
            "markdown_details": f"{heading}\n\n{detail_table}",
        }
        profile_order.append(key)

        if autonomous_fixtures:
            aut_results, aut_summary, aut_errors = _run_autonomous_group(
                autonomous_fixtures,
                strategies=strategies,
                fixture_meta=fixture_meta,
                tail_turns=tail_turns,
                top_k=top_k,
                usable=usable,
                reserve=reserve,
                engine_cls=engine_cls,
                config_cls=config_cls,
                engine_available=engine_available,
                engine_import_error=engine_import_error,
                runtime=runtime,
                judge_strategies=judge_filter,
            )
            aut_label = profile_label(usable)
            aut_md = (
                f"### 自主长跑 · {aut_label}（usable_tokens={usable}，reserve_tokens={reserve}）\n\n"
                + render_autonomous_summary_table(aut_summary, strategy_names)
            )
            aut_detail = (
                f"### 自主长跑明细 · {aut_label}（usable_tokens={usable}，reserve_tokens={reserve}）\n\n"
                + render_autonomous_detail_table(aut_results, fixture_meta, strategy_names)
            )
            autonomous_sections[key] = {
                "profile": key,
                "label": aut_label,
                "usable_tokens": int(usable),
                "reserve_tokens": int(reserve),
                "fixtures": [str(f.get("name")) for f in autonomous_fixtures],
                "results": aut_results,
                "summary": aut_summary,
                "errors": aut_errors,
                "markdown_table": aut_md,
                "markdown_details": aut_detail,
            }

    real_budget: dict | None = None
    if long_fixtures:
        long_reserve = int(long_reserve_tokens)
        lb_usable = int(long_usable_tokens)
        lb_results, lb_summary, lb_errors = _run_autonomous_group(
            long_fixtures,
            strategies=strategies,
            fixture_meta=fixture_meta,
            tail_turns=tail_turns,
            top_k=top_k,
            usable=lb_usable,
            reserve=long_reserve,
            engine_cls=engine_cls,
            config_cls=config_cls,
            engine_available=engine_available,
            engine_import_error=engine_import_error,
            runtime=runtime,
            judge_strategies=judge_filter,
        )
        lb_label = f"真实预算（{lb_usable // 1000}k，reserve={long_reserve}）"
        real_budget = {
            "label": lb_label,
            "usable_tokens": lb_usable,
            "reserve_tokens": long_reserve,
            "fixtures": [str(f.get("name")) for f in long_fixtures],
            "results": lb_results,
            "summary": lb_summary,
            "errors": lb_errors,
            "markdown_table": f"### {lb_label}\n\n" + render_autonomous_summary_table(lb_summary, strategy_names),
            "markdown_details": f"### {lb_label}\n\n" + render_autonomous_detail_table(lb_results, fixture_meta, strategy_names),
        }

    llm_status = runtime.status()
    llm_dict = runtime.to_dict()
    # 定位“摘要 LLM 从哪个段/任务开始不可用”：按 档位→策略→夹具 顺序找到首个被标注原因的任务
    llm_dict["summary_unavailable_from"] = _first_summary_unavailable_location(
        profiles, profile_order, autonomous_sections, real_budget, strategy_names
    )
    for prof in profiles.values():
        prof["config"]["llm_status"] = llm_status
    for sec in autonomous_sections.values():
        sec["llm_status"] = llm_status
    if real_budget is not None:
        real_budget["llm_status"] = llm_status

    single = len(profile_order) == 1
    all_errors: list[dict] = []
    has_extra_sections = bool(autonomous_sections) or real_budget is not None
    if single and not has_extra_sections:
        all_errors = profiles[profile_order[0]]["errors"]
    else:
        for key in profile_order:
            for err in profiles[key]["errors"]:
                entry = dict(err)
                entry["profile"] = key
                all_errors.append(entry)
            if key in autonomous_sections:
                for err in autonomous_sections[key]["errors"]:
                    entry = dict(err)
                    entry["profile"] = key
                    entry["section"] = "autonomous"
                    all_errors.append(entry)
        if real_budget is not None:
            for err in real_budget["errors"]:
                entry = dict(err)
                entry["profile"] = str(long_usable_tokens)
                entry["section"] = "real_budget"
                all_errors.append(entry)

    report: dict[str, Any] = {
        "generated_at": timestamp,
        "config": {
            "strategies": [name for name, _ in strategies],
            "tail_turns": int(tail_turns),
            "top_k": int(top_k),
            "usable_tokens": usable_list[0] if single else usable_list,
            "reserve_tokens": (
                profiles[profile_order[0]]["reserve_tokens"]
                if single
                else [profiles[key]["reserve_tokens"] for key in profile_order]
            ),
            "reserve_tokens_arg": int(reserve_tokens),
            "reserve_rule": RESERVE_RULE,
            "long_usable_tokens": int(long_usable_tokens),
            "long_reserve_tokens": int(long_reserve_tokens),
            "engine_available": engine_available,
            "engine_requested": wants_engine,
            "prompt_aware_supported": prompt_aware_supported,
            "fixture_count": len(fixtures),
            "profiles": list(profile_order),
            "fixture_groups": {
                "regular": [str(f.get("name")) for f in regular_fixtures],
                "autonomous": [str(f.get("name")) for f in autonomous_fixtures],
                "long": [str(f.get("name")) for f in long_fixtures],
            },
            "llm_status": llm_status,
            "llm_max_summary_calls": llm_max_summary_calls,
            "llm_max_judge_calls": llm_max_judge_calls,
            "llm_cache": (runtime.to_dict().get("cache") if isinstance(runtime, LLMRuntime) else {}),
            "llm_mode_long_excluded": bool(llm_mode_long_excluded),
            "scope_note": scope_note,
            "eval_threads": eval_threads(),
            "eval_threads_env": "AUTOCONDENSE_EVAL_THREADS",
            "autonomous_long_only_real_budget": bool(autonomous_long_only_real_budget),
        },
        "fixtures": fixture_meta,
        "profiles": profiles,
        "profile_order": list(profile_order),
        "autonomous": autonomous_sections,
        "real_budget": real_budget,
        "llm_status": llm_status,
        "llm": llm_dict,
        "errors": all_errors,
    }
    if single:
        only = profiles[profile_order[0]]
        report["results"] = only["results"]
        report["summary"] = only["summary"]
        report["markdown_table"] = render_summary_table(report)
        report["markdown_details"] = render_detail_table(report)
    else:
        report["markdown_table"] = "\n\n".join(profiles[key]["markdown_table"] for key in profile_order)
        report["markdown_details"] = "\n\n".join(profiles[key]["markdown_details"] for key in profile_order)
    return report


# ---------------------------------------------------------------------------
# Markdown 渲染
# ---------------------------------------------------------------------------

def _fmt_ratio(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _fmt_rate(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value) * 100.0:.1f}%"


def _fmt_rate_count(stat: Any) -> str:
    if not isinstance(stat, dict) or stat.get("rate") is None:
        return "—"
    return f"{_fmt_rate(stat.get('rate'))} ({stat.get('hits')}/{stat.get('total')})"


def _fmt_sem_rate_count(stat: Any) -> str:
    """语义判分单元格：分母只含已判分探针，存在未判分时显式追加条数，防止比率虚高。"""
    base = _fmt_rate_count(stat)
    if isinstance(stat, dict):
        unjudged = int(stat.get("unjudged", 0) or 0)
        if unjudged > 0:
            base += f"（{unjudged} 条未判）"
    return base


def _fmt_latency(lat: Any) -> str:
    if not isinstance(lat, dict) or not lat.get("count"):
        return "—"
    overall = f"{float(lat.get('p95_ms', 0.0)):.3f}"
    warm = f"{float(lat.get('warm_p95_ms', 0.0)):.3f}"
    return f"{overall}（warm {warm}）"


def _fmt_budget_cells(source: Any) -> list[str]:
    """预算压力三指标的表格单元格：峰值比值、硬破步、软超步（不适用时为 —）。"""
    if not isinstance(source, dict):
        source = {}
    if source.get("max_view_over_budget") is None:
        peak = "—"
    else:
        peak = f"{float(source['max_view_over_budget']):.2f}"
    hard = source.get("hard_breach_steps")
    if source.get("soft_overflow_applicable"):
        soft = str(source.get("soft_overflow_steps", 0))
    else:
        soft = "—"
    return [peak, "—" if hard is None else str(hard), soft]




def render_summary_table(report: dict) -> str:
    """渲染跨夹具汇总 markdown 表（含预算压力三指标）。"""
    """渲染跨夹具加权汇总 markdown 表（列顺序对齐任务约定）。"""
    columns = [
        "策略",
        "夹具数",
        "视图占比",
        "探针召回(in-view)",
        "探针召回(+回取工具)",
        "约束保留率",
        "前缀稳定率",
        "压缩事件数",
        "视图/预算峰值",
        "硬破步(>0.9)",
        "软超步(>0.7)",
        "before_turn 延迟 P95(ms)",
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for strat_name in (report.get("config", {}).get("strategies") or list(report.get("summary", {}).keys())):
        s = report.get("summary", {}).get(strat_name, {})
        if not s or not s.get("fixture_count"):
            lines.append(
                f"| {strat_name} | 0 | — | — | — | — | — | — | — | — | — | — |"
            )
            continue
        ratio = f"{_fmt_ratio(s.get('view_token_ratio'))}（终 {_fmt_ratio(s.get('view_token_ratio_final'))}）"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(strat_name),
                    str(s.get("fixture_count", 0)),
                    ratio,
                    _fmt_rate_count(s.get("probe_recall_inview")),
                    _fmt_rate_count(s.get("probe_recall_with_tool")),
                    _fmt_rate_count(s.get("constraint_retention")),
                    _fmt_rate((s.get("prefix_stability") or {}).get("rate")),
                    str(s.get("compression_events", 0)),
                    *_fmt_budget_cells(s),
                    _fmt_latency(s.get("before_turn_latency_ms")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def render_detail_table(report: dict) -> str:
    """渲染按夹具 × 策略的明细 markdown 表。"""
    columns = [
        "夹具",
        "策略",
        "轮数",
        "视图占比(终)",
        "探针召回(in-view)",
        "探针召回(+回取工具)",
        "约束保留率",
        "前缀稳定率",
        "压缩事件数",
        "视图/预算峰值",
        "硬破步(>0.9)",
        "软超步(>0.7)",
        "延迟P95(ms)",
        "耗时(s)",
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    results = report.get("results", {})
    for fixture_name in sorted(report.get("fixtures", {}).keys()):
        for strat_name in (report.get("config", {}).get("strategies") or list(results.keys())):
            r = results.get(strat_name, {}).get(fixture_name)
            if not r:
                continue
            if "error" in r:
                lines.append(
                    f"| {fixture_name} | {strat_name} | {r.get('turns', '—')} | 运行失败 | — | — | — | — | — | — | — | — | — |"
                )
                continue
            ratio = _fmt_ratio((r.get("view_token_ratio") or {}).get("mean"))
            final = _fmt_ratio((r.get("view_token_ratio") or {}).get("final"))
            lines.append(
                "| "
                + " | ".join(
                    [
                        fixture_name,
                        strat_name,
                        str(r.get("turns", 0)),
                        f"{ratio}（终 {final}）",
                        _fmt_rate_count(r.get("probe_recall_inview")),
                        _fmt_rate_count(r.get("probe_recall_with_tool")),
                        _fmt_rate_count(r.get("constraint_retention")),
                        _fmt_rate((r.get("prefix_stability") or {}).get("rate")),
                        str(r.get("compression_events", 0)),
                        *_fmt_budget_cells(r),
                        _fmt_latency(r.get("before_turn_latency_ms")),
                        f"{float(r.get('elapsed_s', 0.0)):.3f}",
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def _ordered_section_items(report: dict, section: str) -> list[tuple[str, Any]]:
    """按 profile_order 顺序返回某个分组章节（如 autonomous）的 (key, payload)。"""
    data = report.get(section) or {}
    if not isinstance(data, dict):
        return []
    order = report.get("profile_order") or []
    keys = [k for k in order if k in data] + [k for k in data if k not in order]
    return [(k, data[k]) for k in keys]


def render_autonomous_summary_table(summary: dict, strategies: list[str] | tuple[str, ...]) -> str:
    """渲染自主长跑（autonomous）汇总表。"""
    columns = [
        "策略",
        "夹具数",
        "步数",
        "视图占比(mean/终/max)",
        "探针召回(in-view)",
        "探针召回(+回取工具)",
        "约束保留率",
        "前缀稳定率",
        "压缩事件数",
        "首次压缩步",
        "视图/预算峰值",
        "硬破步(>0.9)",
        "软超步(>0.7)",
        "延迟P95(ms)",
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for strat_name in strategies:
        s = (summary or {}).get(strat_name) or {}
        if not s or not s.get("fixture_count"):
            lines.append(f"| {strat_name} | 0 | — | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        ratio = (
            f"{_fmt_ratio(s.get('view_token_ratio'))} / {_fmt_ratio(s.get('view_token_ratio_final'))} / "
            f"{_fmt_ratio(s.get('view_token_ratio_max'))}"
        )
        first = s.get("first_compression_step")
        lines.append(
            "| "
            + " | ".join(
                [
                    str(strat_name),
                    str(s.get("fixture_count", 0)),
                    str(s.get("steps", 0)),
                    ratio,
                    _fmt_rate_count(s.get("probe_recall_inview")),
                    _fmt_rate_count(s.get("probe_recall_with_tool")),
                    _fmt_rate_count(s.get("constraint_retention")),
                    _fmt_rate((s.get("prefix_stability") or {}).get("rate")),
                    str(s.get("compression_events", 0)),
                    ("—" if first is None else str(first)),
                    *_fmt_budget_cells(s),
                    _fmt_latency(s.get("before_turn_latency_ms")),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def render_autonomous_detail_table(results: dict, fixture_meta: dict, strategies: list[str] | tuple[str, ...]) -> str:
    """渲染自主长跑按夹具明细表。"""
    columns = [
        "夹具",
        "策略",
        "步数",
        "视图占比(mean/终/max)",
        "探针召回(in-view)",
        "探针召回(+回取工具)",
        "约束保留率",
        "前缀稳定率",
        "压缩事件数",
        "首次压缩步",
        "视图/预算峰值",
        "硬破步(>0.9)",
        "软超步(>0.7)",
        "延迟P95(ms)",
        "耗时(s)",
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for fixture_name in sorted((fixture_meta or {}).keys()):
        if (fixture_meta or {}).get(fixture_name, {}).get("kind") != "autonomous":
            continue
        for strat_name in strategies:
            r = (results or {}).get(strat_name, {}).get(fixture_name)
            if not r:
                continue
            if "error" in r:
                lines.append(
                    f"| {fixture_name} | {strat_name} | {r.get('steps', '—')} | 运行失败 | — | — | — | — | — | — | — | — | — | — |"
                )
                continue
            vr = r.get("view_token_ratio") or {}
            ratio = f"{_fmt_ratio(vr.get('mean'))} / {_fmt_ratio(vr.get('final'))} / {_fmt_ratio(vr.get('max'))}"
            first = r.get("first_compression_step")
            lines.append(
                "| "
                + " | ".join(
                    [
                        fixture_name,
                        strat_name,
                        str(r.get("steps", 0)),
                        ratio,
                        _fmt_rate_count(r.get("probe_recall_inview")),
                        _fmt_rate_count(r.get("probe_recall_with_tool")),
                        _fmt_rate_count(r.get("constraint_retention")),
                        _fmt_rate((r.get("prefix_stability") or {}).get("rate")),
                        str(r.get("compression_events", 0)),
                        ("—" if first is None else str(first)),
                        *_fmt_budget_cells(r),
                        _fmt_latency(r.get("before_turn_latency_ms")),
                        f"{float(r.get('elapsed_s', 0.0)):.3f}",
                    ]
                )
                + " |"
            )
    return "\n".join(lines)


def _fmt_by_type(stat: Any) -> str:
    if not isinstance(stat, dict):
        return "—"
    by_type = stat.get("by_type") or {}
    if not by_type:
        return "—"
    return "，".join(
        f"{k}:{v.get('hits', 0)}/{v.get('total', 0)}" for k, v in sorted(by_type.items())
    )


def render_semantic_table(summary: dict, strategies: list[str] | tuple[str, ...]) -> str:
    """渲染语义判分（LLM judge）召回表；无结果时返回空串。"""
    rows: list[str] = []
    for strat_name in strategies:
        s = (summary or {}).get(strat_name) or {}
        sem = s.get("probe_semantic_recall") if isinstance(s, dict) else None
        if not isinstance(sem, dict):
            continue
        inview = sem.get("in_view")
        with_tool = sem.get("with_tool")
        if inview is None and with_tool is None:
            continue
        rows.append(
            "| "
            + " | ".join(
                [
                    str(strat_name),
                    _fmt_sem_rate_count(inview),
                    _fmt_by_type(inview),
                    _fmt_sem_rate_count(with_tool),
                    _fmt_by_type(with_tool),
                ]
            )
            + " |"
        )
    if not rows:
        return ""
    columns = ["策略", "语义判分(in-view)", "按类型(in-view)", "语义判分(+回取工具)", "按类型(+回取工具)"]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    return "\n".join(lines + rows)


# ---------------------------------------------------------------------------
# LLM 记账警示块（规则回退 / 纯规则任务 / 未判分探针）
# ---------------------------------------------------------------------------

def _iter_task_results(report: dict) -> Iterable[tuple[str, str, str, dict]]:
    """按确定顺序遍历 report 中所有 (来源, profile, 策略/夹具, 任务结果)。

    顺序：主表 profiles（profile_order）→ autonomous 各档 → real_budget → llm_run。
    """
    for key, prof in _profile_entries(report):
        results = prof.get("results") if isinstance(prof, dict) else None
        if not isinstance(results, dict):
            continue
        for strat_name in sorted(results.keys()):
            fixtures = results.get(strat_name)
            if not isinstance(fixtures, dict):
                continue
            for fname in sorted(fixtures.keys()):
                res = fixtures.get(fname)
                if isinstance(res, dict) and "error" not in res:
                    yield ("主表", str(prof.get("label", key)), f"{strat_name}/{fname}", res)
    for key, sec in _ordered_section_items(report, "autonomous"):
        results = sec.get("results") if isinstance(sec, dict) else None
        if not isinstance(results, dict):
            continue
        for strat_name in sorted(results.keys()):
            fixtures = results.get(strat_name)
            if not isinstance(fixtures, dict):
                continue
            for fname in sorted(fixtures.keys()):
                res = fixtures.get(fname)
                if isinstance(res, dict) and "error" not in res:
                    yield ("自主长跑", str(sec.get("label", key)), f"{strat_name}/{fname}", res)
    rb = report.get("real_budget")
    if isinstance(rb, dict):
        results = rb.get("results")
        if isinstance(results, dict):
            for strat_name in sorted(results.keys()):
                fixtures = results.get(strat_name)
                if not isinstance(fixtures, dict):
                    continue
                for fname in sorted(fixtures.keys()):
                    res = fixtures.get(fname)
                    if isinstance(res, dict) and "error" not in res:
                        yield ("真实预算", str(rb.get("label", "真实预算")), f"{strat_name}/{fname}", res)
    llm_run = report.get("llm_run")
    if isinstance(llm_run, dict) and llm_run.get("profiles"):
        for key, prof in _profile_entries(llm_run):
            results = prof.get("results") if isinstance(prof, dict) else None
            if not isinstance(results, dict):
                continue
            for strat_name in sorted(results.keys()):
                fixtures = results.get(strat_name)
                if not isinstance(fixtures, dict):
                    continue
                for fname in sorted(fixtures.keys()):
                    res = fixtures.get(fname)
                    if isinstance(res, dict) and "error" not in res:
                        yield ("真实LLM采样", str(prof.get("label", key)), f"{strat_name}/{fname}", res)


def _task_unjudged_count(result: dict) -> int:
    """单个任务结果里的未判分条数（优先用语义统计块的 unjudged 口径，缺失时兜底重算）。"""
    block = result.get("probe_semantic_recall")
    if isinstance(block, dict) and "unjudged" in block:
        try:
            return int(block.get("unjudged", 0) or 0)
        except (TypeError, ValueError):
            pass
    return unjudged_probe_count(result.get("probe_results")) + unjudged_probe_count(
        result.get("probe_results_with_recall_tool")
    )


def render_llm_usage_warnings(report: dict) -> str:
    """渲染 LLM 记账警示块（markdown 引用块）；没有可警示的问题时返回空串。

    警示三类问题，避免把规则回退读成「100% 真实摘要」或忽略未判分探针：
    (1) 摘要失败占比 ≥10% 的任务（失败=调用失败或覆盖率不达标，走规则兜底）；
    (2) 零真实调用（0 尝试但有回退或不可用原因）的任务；
    (3) 有未判分探针的任务及条数。
    """
    problems: list[tuple[str, str, str]] = []
    for source, label, task_path, result in _iter_task_results(report):
        usage = result.get("llm_usage") if isinstance(result.get("llm_usage"), dict) else {}
        calls = int(usage.get("summary_calls", 0) or 0)
        failures = int(usage.get("summary_failures", 0) or 0)
        # whole_summary 的 LLM 失败回退计数在任务顶层 llm_fallbacks
        fallbacks = int(usage.get("llm_fallbacks", 0) or 0) + int(result.get("llm_fallbacks", 0) or 0)
        reason = str(usage.get("unavailable_reason", "") or "").strip()
        total = calls + fallbacks
        where = f"{source} · {label} · {task_path}"
        if total > 0 and (failures + fallbacks) / total >= 0.10:
            ratio = 1.0 - (failures + fallbacks) / float(total)
            problems.append(
                ("规则兜底", where, f"真实摘要占比仅 {ratio * 100.0:.1f}%（{calls} 次真实调用 / {failures + fallbacks} 次失败回退）")
            )
        if calls == 0 and (fallbacks > 0 or reason or failures > 0):
            detail = f"0 次真实 LLM 调用、{failures + fallbacks} 次规则回退"
            if reason:
                detail += f"；不可用原因：{reason[:160]}"
            problems.append(("纯规则", where, detail))
        unjudged = _task_unjudged_count(result)
        if unjudged > 0:
            problems.append(("未判分探针", where, f"{unjudged} 条探针未判分（语义召回率的分母只含已判分条目，请勿直接采信）"))
    if not problems:
        return ""
    lines = [
        "> **LLM 记账警示：以下任务存在规则回退或未判分探针，其“真实摘要”占比与语义判分分母需打折理解。**",
    ]
    for category, where, detail in problems:
        lines.append(f"> - [{category}] {where}：{detail}")
    return "\n".join(lines)


def render_llm_bookkeeping_table(report: dict) -> str:
    """渲染 LLM 记账表（策略级汇总：调用 / 缓存 / 任务批次 / 引擎事件）。

    只在存在任何真实调用、缓存命中或引擎事件时返回表格，否则返回空串
    （离线报告保持原样）。
    """

    def _has_data(usage: Any, meta: Any) -> bool:
        if isinstance(usage, dict):
            keys = (
                "summary_calls", "summary_cache_hits", "summary_failures",
                "judge_calls", "judge_cache_hits", "judge_failures", "llm_fallbacks",
            )
            if any(int(usage.get(k, 0) or 0) > 0 for k in keys) or usage.get("usage"):
                return True
        if isinstance(meta, dict):
            for key in ("jobs", "batches", "partial_results", "sync_calls", "reactivated_steps"):
                if int(meta.get(key, 0) or 0) > 0:
                    return True
            for key in ("submit_states", "submit_reasons", "scenes", "fallback_reasons"):
                if meta.get(key):
                    return True
        return False

    def _fmt_dist(dist: Any) -> str:
        if not isinstance(dist, dict) or not dist:
            return "—"
        return "，".join(f"{k}×{v}" for k, v in sorted(dist.items()))

    rows: list[str] = []

    def _rows_from(summary: dict, label: str, strategies: list[str]) -> None:
        for strat_name in strategies:
            s = (summary or {}).get(strat_name) or {}
            usage = s.get("llm_usage") if isinstance(s.get("llm_usage"), dict) else {}
            meta = s.get("engine_meta") if isinstance(s.get("engine_meta"), dict) else {}
            if not _has_data(usage, meta):
                continue
            tokens = usage.get("usage") or {}
            rows.append(
                "| "
                + " | ".join(
                    [
                        label,
                        str(strat_name),
                        str(usage.get("summary_calls", 0) or 0),
                        str(usage.get("summary_cache_hits", 0) or 0),
                        str(usage.get("summary_failures", 0) or 0),
                        _fmt_dist(usage.get("summary_failures_by_kind")),
                        str(usage.get("judge_calls", 0) or 0),
                        str(usage.get("judge_cache_hits", 0) or 0),
                        str(usage.get("judge_failures", 0) or 0),
                        f"{tokens.get('prompt_tokens', 0)} / {tokens.get('completion_tokens', 0)} / {tokens.get('reasoning_tokens', 0)}",
                        f"{meta.get('jobs', 0)} / {meta.get('batches', 0)}",
                        str(meta.get("partial_results", 0) or 0),
                        str(meta.get("sync_calls", 0) or 0),
                        _fmt_dist(meta.get("submit_states")),
                        _fmt_dist(meta.get("submit_reasons")),
                        _fmt_dist(meta.get("fallback_reasons")),
                        _fmt_dist(meta.get("scenes")),
                        str(meta.get("reactivated_steps", 0) or 0),
                    ]
                )
                + " |"
            )

    strategies = (report.get("config") or {}).get("strategies") or []
    for key, prof in _profile_entries(report):
        _rows_from(prof.get("summary", {}), f"{prof.get('label', key)} 主表", strategies)
    for key, sec in _ordered_section_items(report, "autonomous"):
        _rows_from(sec.get("summary", {}), f"自主长跑 {sec.get('label', key)}", strategies)
    rb = report.get("real_budget")
    if isinstance(rb, dict):
        _rows_from(rb.get("summary", {}), str(rb.get("label", "真实预算")), strategies)
    if not rows:
        return ""
    columns = [
        "范围",
        "策略",
        "摘要调用",
        "摘要缓存命中",
        "摘要失败",
        "失败原因",
        "判分调用",
        "判分缓存命中",
        "判分失败",
        "tokens (P/C/R)",
        "任务/批次",
        "partial",
        "同步调用",
        "submit 状态",
        "submit 失败原因",
        "回退原因",
        "场景直方图",
        "回原文步数",
    ]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    return "\n".join(lines + rows)


def collect_budget_violations(report: dict) -> list[dict]:
    """「引擎总账必须小于 full」硬检查：返回 view_tokens_total >= full_tokens_total 的夹具。

    只检查引擎策略（autocondense / autocondense_noprompt）发生过压缩（compression_events
    > 0）的任务记录——没触发压缩的档位（如 160k 真实预算下夹具装得下）两本总账相等是
    字面上界行为，不算「越压越费」。违反即报告里单列（不在此处抛错，如实列出）。
    """
    violations: list[dict] = []
    engine_strategies = ("autocondense", "autocondense_noprompt")

    def _check(section_label: str, results: Any) -> None:
        if not isinstance(results, dict):
            return
        for strat_name, fixtures in results.items():
            if strat_name not in engine_strategies or not isinstance(fixtures, dict):
                continue
            for fname, res in fixtures.items():
                if not isinstance(res, dict) or "error" in res:
                    continue
                if not int(res.get("compression_events", 0) or 0):
                    continue  # 未发生压缩：view == full 属正常，不检查
                view_total = res.get("view_tokens_total")
                full_total = res.get("full_tokens_total")
                if isinstance(view_total, int) and isinstance(full_total, int) and full_total > 0:
                    if view_total >= full_total:
                        violations.append(
                            {
                                "section": section_label,
                                "strategy": strat_name,
                                "fixture": fname,
                                "view_tokens_total": view_total,
                                "full_tokens_total": full_total,
                            }
                        )

    for key, prof in _profile_entries(report):
        _check(f"主表 {prof.get('label', key)}", prof.get("results"))
    for key, sec in _ordered_section_items(report, "autonomous"):
        _check(f"自主长跑 {sec.get('label', key)}", sec.get("results"))
    rb = report.get("real_budget")
    if isinstance(rb, dict):
        _check(str(rb.get("label", "真实预算")), rb.get("results"))
    return violations


def render_budget_violations(report: dict) -> str:
    """渲染「越压越费」硬检查结果（无违反时返回空串）。"""
    violations = collect_budget_violations(report)
    if not violations:
        return ""
    lines = [
        f"> **硬性检查失败：以下 {len(violations)} 个夹具上引擎的 view_tokens_total ≥ full_tokens_total（越压越费）：**",
    ]
    for v in violations:
        lines.append(
            f"> - [{v['section']}] {v['strategy']}/{v['fixture']}："
            f"view_tokens_total={v['view_tokens_total']} ≥ full_tokens_total={v['full_tokens_total']}"
        )
    return "\n".join(lines)


def render_summary_call_diagnostics(report: dict) -> str:
    """渲染「摘要调用诊断」小节（markdown；无任何真实调用记录时返回空串）。

    内容：任务大小（请求 token 估算分桶）× 成功率 / 耗时表、同步等待与后台调用
    分开的次数 / 失败 / 耗时一行、失败样本列表（detail 截断显示）。数据来自
    ``report["llm"]["summary_call_diagnostics"]``。
    """
    info = report.get("llm") if isinstance(report.get("llm"), dict) else {}
    diag = info.get("summary_call_diagnostics")
    if not isinstance(diag, dict) or int(diag.get("total", 0) or 0) <= 0:
        return ""
    buckets = diag.get("buckets") if isinstance(diag.get("buckets"), dict) else {}
    lines: list[str] = [
        "| 请求大小 | 调用 | 成功 | 失败 | 成功率 | 耗时中位(s) | P95(s) | 最大(s) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def _lat_cell(stats: Any, key: str) -> str:
        if not isinstance(stats, dict):
            return "—"
        val = stats.get(key)
        return "—" if val is None else f"{float(val):.2f}"

    rendered_buckets = 0
    for label in ("≤2k", "2k–6k", "6k–12k", ">12k"):
        b = buckets.get(label)
        if not isinstance(b, dict) or int(b.get("calls", 0) or 0) <= 0:
            continue
        rendered_buckets += 1
        rate = b.get("success_rate")
        lines.append(
            "| " + " | ".join([
                label,
                str(b.get("calls", 0)),
                str(b.get("ok", 0)),
                str(b.get("failures", 0)),
                ("—" if rate is None else f"{float(rate) * 100.0:.1f}%"),
                _lat_cell(b.get("latency_s"), "median_s"),
                _lat_cell(b.get("latency_s"), "p95_s"),
                _lat_cell(b.get("latency_s"), "max_s"),
            ]) + " |"
        )
    if not rendered_buckets:
        return ""
    sync = diag.get("sync") if isinstance(diag.get("sync"), dict) else {}
    bg = diag.get("background") if isinstance(diag.get("background"), dict) else {}
    lines.append("")

    def _side_text(side: dict, name: str) -> str:
        lat = side.get("latency_s") if isinstance(side.get("latency_s"), dict) else {}
        return (
            f"{name} {int(side.get('calls', 0) or 0)} 次（失败 {int(side.get('failures', 0) or 0)}），"
            f"耗时 P95 {_lat_cell(lat, 'p95_s')}s / 最大 {_lat_cell(lat, 'max_s')}s"
        )

    lines.append(f"- 同步等待：{_side_text(sync, '硬水位同步回调')}；{_side_text(bg, '后台任务')}")
    by_task_sync = diag.get("by_task_sync") if isinstance(diag.get("by_task_sync"), dict) else {}
    if by_task_sync:
        # 按会话（任务）看「用户等了多久」：每个任务的同步调用次数 / 失败数 / 最大耗时
        lines.append("")
        lines.append("按任务的同步等待（每个任务：同步调用次数、失败数、最大耗时）：")
        for task_label in sorted(by_task_sync.keys()):
            entry = by_task_sync.get(task_label) or {}
            lat = entry.get("latency_s") if isinstance(entry.get("latency_s"), dict) else {}
            max_s = lat.get("max_s") if lat else entry.get("max_s")
            max_text = "—" if max_s is None else f"{float(max_s):.2f}s"
            lines.append(
                f"- {task_label}：同步 {int(entry.get('calls', 0) or 0)} 次"
                f"（失败 {int(entry.get('failures', 0) or 0)}），最大 {max_text}"
            )
    samples = diag.get("failure_samples") if isinstance(diag.get("failure_samples"), list) else []
    if samples:
        lines.append("")
        lines.append(f"失败样本（前 {len(samples)} 条，detail 截断显示）：")
        for sample in samples:
            detail = str(sample.get("detail") or "").replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"- [{sample.get('result')}] tokens≈{sample.get('request_tokens', 0)}"
                f"（{sample.get('bucket', '—')}，段数 {sample.get('segments_to_fold', 0)}，"
                f"提名 {sample.get('nominees', 0)}）耗时 {float(sample.get('elapsed_s', 0.0) or 0.0):.2f}s"
                + f"（{'同步' if sample.get('sync') else '后台'}）"
                + (f" finish_reason={sample.get('finish_reason')}" if sample.get("finish_reason") else "")
                + (f" detail：{detail[:160]}" if detail else "")
            )
    return "\n".join(lines)


def render_llm_section_markdown(report: dict) -> str:
    """渲染 LLM / 语义判分章节文本（report.md 与 CLI 共用）。"""
    info = report.get("llm") if isinstance(report.get("llm"), dict) else {}
    status = str(report.get("llm_status") or info.get("status") or "skipped: 未运行")
    lines = ["### LLM / 语义判分", ""]
    lines.append(f"- 状态：`{status}`")
    warning = render_llm_usage_warnings(report)
    if warning:
        lines.extend(["", warning])
    if info.get("requested"):
        # 详细调用统计只在请求过 LLM 模式（--llm）时渲染；离线报告保持原样
        lines.append(
            f"- 模型：`{info.get('model') or '—'}`；base_url：`{info.get('base_url') or '—'}`；"
            f"key 来源环境变量：`{info.get('api_key_env') or '—'}`（不记录密钥值）；"
            f"runner：`{info.get('runner_kind') or '—'}`"
        )
        cache_stats = info.get("cache") or {}
        lines.append(
            f"- 调用统计：摘要调用 {info.get('summary_attempts', 0)} 次（成功 {info.get('summary_successes', 0)}，"
            f"失败 {info.get('summary_failures', 0)}，缓存命中 {info.get('summary_cache_hits', 0)}），"
            f"判分调用 {info.get('judge_attempts', 0)} 次（成功 {info.get('judge_successes', 0)}，"
            f"失败 {info.get('judge_failures', 0)}，缓存命中 {info.get('judge_cache_hits', 0)}，"
            f"fatal 后跳过 {info.get('judge_skipped_after_fatal', 0)}）"
        )
        lines.append(
            f"- 用量：prompt {int((info.get('usage') or {}).get('prompt_tokens', 0)):,} / "
            f"completion {int((info.get('usage') or {}).get('completion_tokens', 0)):,} / "
            f"reasoning {int((info.get('usage') or {}).get('reasoning_tokens', 0)):,} tokens；"
            f"调用上限：摘要 {info.get('summary_budget', {}).get('max')} / 判分 {info.get('judge_budget', {}).get('max')}"
        )
        lines.append(
            # 仓库公开：报告只展示缓存的启用状态与命中 / 未命中 / 条目数，不打印缓存目录路径
            f"- 响应缓存：{'启用' if cache_stats.get('enabled') else '未启用'}；"
            f"命中 {cache_stats.get('hits', 0)} / 未命中 {cache_stats.get('misses', 0)} / 条目 {cache_stats.get('entries', 0)}"
        )
        failures_by_kind = info.get("summary_failures_by_kind") or {}
        if failures_by_kind:
            dist = "，".join(f"{k}×{v}" for k, v in sorted(failures_by_kind.items()))
            lines.append(f"- 摘要失败原因分布：{dist}")
    if not status.startswith("ran"):
        # 跳过/中途失败（如 401/402）时语义判分可能只覆盖部分探针：
        # 已有的判分与未判分统计仍要展示，避免“有探针未判分”在报告里不可见。
        lines.append("- 说明：LLM 不可用/未配置或中途失败，语义判分可能只覆盖部分探针；已有的判分与未判分统计仍如下展示。")
    bookkeeping = render_llm_bookkeeping_table(report)
    if bookkeeping and bool(info.get("requested")):
        # 仅 LLM 模式（--llm）渲染策略级记账表；离线报告保持原样
        lines.extend(["", "#### LLM 记账（策略级汇总）", "", bookkeeping])
    diagnostics_md = render_summary_call_diagnostics(report)
    if diagnostics_md and bool(info.get("requested")):
        # 摘要调用逐次诊断（任务大小 × 成功率/耗时 + 同步等待 + 失败样本）
        lines.extend(["", "#### 摘要调用诊断", "", diagnostics_md])
    strategies = (report.get("config") or {}).get("strategies") or []
    any_table = False
    llm_run = report.get("llm_run")
    if not status.startswith("ran"):
        llm_run = None  # 采样运行章节仅在 LLM 正常运行时展示
    if isinstance(llm_run, dict) and llm_run.get("profiles"):
        strategies_run = (llm_run.get("config") or {}).get("strategies") or strategies
        lines.extend(
            [
                "",
                f"- 真实 LLM 运行范围：{llm_run.get('scope_note') or (llm_run.get('config') or {}).get('scope_note') or '—'}（本节为采样 LLM 运行，非主表全量基线）",
            ]
        )
        for key, prof in _profile_entries(llm_run):
            pseudo = _profile_pseudo_report(llm_run, key, prof)
            lines.extend(
                [
                    "",
                    f"#### 真实 LLM 运行 · {prof.get('label', key)}（usable_tokens={prof.get('usable_tokens')}）",
                    "",
                    render_summary_table(pseudo),
                    "",
                ]
            )
            sem_table = render_semantic_table(prof.get("summary", {}), strategies_run)
            if sem_table:
                any_table = True
                lines.extend(["语义判分：", "", sem_table, ""])
        if not any_table:
            any_table = True  # llm_run 已展示，不再提示无结果
    for key, prof in _profile_entries(report):
        table = render_semantic_table(prof.get("summary", {}), strategies)
        if table:
            any_table = True
            lines.extend(["", f"#### 语义判分 · {prof.get('label', key)}（usable_tokens={prof.get('usable_tokens')}）", "", table])
    for key, sec in _ordered_section_items(report, "autonomous"):
        table = render_semantic_table(sec.get("summary", {}), strategies)
        if table:
            any_table = True
            lines.extend(["", f"#### 语义判分 · 自主长跑 {sec.get('label', key)}", "", table])
    rb = report.get("real_budget")
    if isinstance(rb, dict):
        table = render_semantic_table(rb.get("summary", {}), strategies)
        if table:
            any_table = True
            lines.extend(["", f"#### 语义判分 · {rb.get('label', '真实预算')}", "", table])
    if not any_table and status.startswith("ran"):
        lines.append("- 说明：已启用 LLM 但本次没有语义判分结果（可能策略/探针为空）。")
    return "\n".join(lines)


def _profile_pseudo_report(report: dict, key: str, profile: dict) -> dict:
    """构造供 render_summary_table/render_detail_table 使用的单档伪 report。"""
    cfg = profile.get("config")
    if not isinstance(cfg, dict):
        cfg = {
            "strategies": report.get("config", {}).get("strategies"),
            "tail_turns": report.get("config", {}).get("tail_turns"),
            "top_k": report.get("config", {}).get("top_k"),
            "usable_tokens": profile.get("usable_tokens"),
            "reserve_tokens": profile.get("reserve_tokens"),
        }
    return {
        "config": cfg,
        "summary": profile.get("summary", {}),
        "results": profile.get("results", {}),
        "fixtures": report.get("fixtures", {}),
    }


def _profile_entries(report: dict) -> list[tuple[str, dict]]:
    """返回 [(profile_key, profile_dict)]；兼容手工构造的旧版单档 report。"""
    profiles = report.get("profiles")
    if isinstance(profiles, dict) and profiles:
        order = report.get("profile_order") or list(profiles.keys())
        return [(key, profiles[key]) for key in order]
    cfg = report.get("config", {}) if isinstance(report.get("config"), dict) else {}
    usable = cfg.get("usable_tokens", DEFAULT_USABLE_TOKENS)
    try:
        usable_int = int(usable) if not isinstance(usable, (list, tuple)) else int(usable[0])
    except (TypeError, ValueError):
        usable_int = DEFAULT_USABLE_TOKENS
    key = str(usable_int)
    return [
        (
            key,
            {
                "profile": key,
                "label": profile_label(usable_int),
                "usable_tokens": usable_int,
                "reserve_tokens": cfg.get("reserve_tokens"),
                "config": cfg,
                "results": report.get("results", {}),
                "summary": report.get("summary", {}),
                "errors": report.get("errors", []),
            },
        )
    ]


def render_markdown(report: dict) -> str:
    """拼接汇总表与明细表（多档/自主长跑/真实预算/LLM 状态）。"""
    profiles = report.get("profiles")
    errors = report.get("errors") or []
    strategies = (report.get("config") or {}).get("strategies") or []
    if isinstance(profiles, dict) and profiles:
        order = report.get("profile_order") or list(profiles.keys())
        if len(order) == 1 and "summary" in report and "results" in report:
            parts = [
                "### 汇总（跨夹具加权平均）",
                render_summary_table(report),
                "",
                "### 按夹具明细",
                render_detail_table(report),
            ]
        else:
            parts = []
            for key in order:
                prof = profiles[key]
                pseudo = _profile_pseudo_report(report, key, prof)
                if parts:
                    parts.append("")
                parts.extend(
                    [
                        f"## {prof.get('label', key)}（usable_tokens={prof.get('usable_tokens', key)}，"
                        f"reserve_tokens={prof.get('reserve_tokens')}）",
                        "",
                        "### 汇总（跨夹具加权平均）",
                        render_summary_table(pseudo),
                        "",
                        "### 按夹具明细",
                        render_detail_table(pseudo),
                    ]
                )
    else:
        parts = [
            "### 汇总（跨夹具加权平均）",
            render_summary_table(report),
            "",
            "### 按夹具明细",
            render_detail_table(report),
        ]
    fixtures_meta = report.get("fixtures", {})
    for key, sec in _ordered_section_items(report, "autonomous"):
        if parts:
            parts.append("")
        parts.extend(
            [
                f"## 自主长跑 · {sec.get('label', key)}（usable_tokens={sec.get('usable_tokens')}，"
                f"reserve_tokens={sec.get('reserve_tokens')}）",
                "",
                "### 自主长跑汇总",
                render_autonomous_summary_table(sec.get("summary", {}), strategies),
                "",
                "### 自主长跑明细",
                render_autonomous_detail_table(sec.get("results", {}), fixtures_meta, strategies),
            ]
        )
    rb = report.get("real_budget")
    if isinstance(rb, dict):
        if parts:
            parts.append("")
        parts.extend(
            [
                f"## {rb.get('label', '真实预算（160k）')}",
                "",
                "### 真实预算汇总",
                render_autonomous_summary_table(rb.get("summary", {}), strategies),
                "",
                "### 真实预算明细",
                render_autonomous_detail_table(rb.get("results", {}), fixtures_meta, strategies),
            ]
        )
    if parts:
        parts.append("")
    parts.append(f"### LLM / 语义判分状态：`{report.get('llm_status', 'skipped: 未运行')}`")
    warning = render_llm_usage_warnings(report)
    if warning:
        parts.append("")
        parts.append(warning)
    budget_warning = render_budget_violations(report)
    if budget_warning:
        parts.append("")
        parts.append(budget_warning)
    if errors:
        parts.append("")
        parts.append("### 错误")
        for err in errors:
            profile_part = f"{err.get('profile')}/" if err.get("profile") else ""
            parts.append(
                f"- [{profile_part}{err.get('strategy')}/{err.get('fixture')}] "
                f"{err.get('stage')}: 见 report.json errors"
            )
    return "\n".join(parts)


def _render_fixture_table(report: dict) -> str:
    """渲染 report.md 的夹具表。"""
    columns = ["夹具", "类型", "轮数/步数", "token估算", "探针数", "格式", "截断处数", "说明"]
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for name in sorted((report.get("fixtures") or {}).keys()):
        meta = report["fixtures"][name]
        desc = str(meta.get("description") or "").replace("|", "\\|").replace("\n", " ")
        kind = meta.get("kind") or "regular"
        if kind == "autonomous":
            size = f"{meta.get('steps', '—')} 步（单提示词）"
        else:
            size = f"{meta.get('turns', '—')} 轮"
        lines.append(
            "| "
            + " | ".join(
                [
                    str(name),
                    str(kind),
                    size,
                    f"{int(meta.get('estimated_tokens', 0)):,}",
                    str(meta.get("probes", "—")),
                    str(meta.get("format", "—")),
                    str(meta.get("truncations", "—")),
                    desc or "—",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def render_report_md(report: dict) -> str:
    """渲染可直接贴进 docs 的中文 Markdown 报告（含消融/自主长跑/真实预算/LLM 状态）。"""
    entries = _profile_entries(report)
    cfg = report.get("config", {}) if isinstance(report.get("config"), dict) else {}
    strategies = cfg.get("strategies") or []
    usable_desc = "、".join(
        f"{p.get('usable_tokens')}（{p.get('label', key)}，reserve={p.get('reserve_tokens')}）"
        for key, p in entries
    )
    engine_available = bool(cfg.get("engine_available"))
    wants_engine = bool(cfg.get("engine_requested", any(s in ("autocondense", "autocondense_noprompt") for s in strategies)))
    if wants_engine:
        engine_desc = "是" if engine_available else "否"
    else:
        engine_desc = f"未请求（本次策略不含引擎策略；包{'已' if engine_available else '未'}安装）"
    prompt_aware_supported = bool(cfg.get("prompt_aware_supported"))
    llm_status = str(report.get("llm_status") or cfg.get("llm_status") or "skipped: 未运行")
    lines: list[str] = [
        "# autocondense 回放评测报告",
        "",
        f"- 生成时间：{report.get('generated_at', '')}",
        f"- 策略：{', '.join(str(x) for x in strategies)}；tail_turns={cfg.get('tail_turns')}；top_k={cfg.get('top_k')}",
        f"- 预算档：{usable_desc}",
        f"- long 真实预算档：usable_tokens={cfg.get('long_usable_tokens', DEFAULT_LONG_USABLE_TOKENS)}，"
        f"reserve_tokens={cfg.get('long_reserve_tokens', DEFAULT_LONG_RESERVE_TOKENS)}",
        f"- reserve_tokens 规则：`{cfg.get('reserve_rule', RESERVE_RULE)}`（原始参数 {cfg.get('reserve_tokens_arg', cfg.get('reserve_tokens'))}）",
        f"- autocondense 引擎可用：{engine_desc}；prompt_aware 消融支持：{'是' if prompt_aware_supported else '否'}；"
        f"夹具数：{cfg.get('fixture_count', len(report.get('fixtures') or {}))}",
        f"- LLM 模式：`{llm_status}`",
        (f"- 运行范围备注：{cfg.get('scope_note')}" if cfg.get("scope_note") else ""),
    ]
    warning = render_llm_usage_warnings(report)
    if warning:
        # LLM 状态行下方的显眼警示块：规则回退占比过高 / 纯规则任务 / 未判分探针
        lines.extend(["", warning])
    budget_warning = render_budget_violations(report)
    if budget_warning:
        # 「引擎总账必须小于 full」硬检查：违反的夹具在报告头部单列
        lines.extend(["", budget_warning])
    lines.extend(
        [
            "",
            "## 1. 夹具清单",
            "",
            _render_fixture_table(report),
            "",
            "> 普通夹具按「真实人类用户轮」计数（宿主注入 user 消息不开启新轮）；autonomous 夹具为单条用户提示词 + 多个 assistant/tool 步（含 task_board 时间线）。"
            "token 估算规则为 CJK×1 + 其他×0.25（向上取整）；截断处数与明细记录在夹具 JSON 的 `meta.truncations`。",
            "",
            "## 2. 每档汇总表（跨夹具加权平均；即消融对比表：full / tail_5 / whole_summary / autocondense_noprompt / autocondense）",
            "",
        ]
    )
    for key, prof in entries:
        pseudo = _profile_pseudo_report(report, key, prof)
        lines.extend(
            [
                f"### {prof.get('label', key)}（usable_tokens={prof.get('usable_tokens', key)}，"
                f"reserve_tokens={prof.get('reserve_tokens')}）",
                "",
                render_summary_table(pseudo),
                "",
            ]
        )
    lines.extend(["## 3. 按夹具明细", ""])
    for key, prof in entries:
        pseudo = _profile_pseudo_report(report, key, prof)
        lines.extend(
            [
                f"### {prof.get('label', key)}（usable_tokens={prof.get('usable_tokens', key)}，"
                f"reserve_tokens={prof.get('reserve_tokens')}）",
                "",
                render_detail_table(pseudo),
                "",
            ]
        )
    lines.extend(
        [
            "## 4. 配置与局限说明",
            "",
            "- **策略与消融**：`full`（全量历史）、`tail_5`（最后 5 轮/步）、`whole_summary`（主流式整篇摘要：水位触发时把除最近 2 轮/步外的历史交给摘要器生成一份摘要块，两次触发间只追加）、"
            "`autocondense_noprompt`（同一引擎，`Config(prompt_aware=False)`）、`autocondense`（prompt_aware=True 默认）。"
            + ("当前引擎 Config 支持 prompt_aware 字段。" if prompt_aware_supported else "当前引擎 Config 不支持 prompt_aware 字段，`autocondense_noprompt` 已按设计记录错误并跳过。"),
            "- **预算档与 reserve**：`--usable-tokens` 支持逗号分隔多档（默认 8000）；每档 `reserve_tokens = "
            f"{RESERVE_RULE}`。夹具总量为 12k–35k token，采用较小预算档是为了让压缩在回放中真正触发；"
            "8000 标为压力档，16000 标为常规档。不同预算档共用同一套夹具，但各自使用独立临时 store 重新回放。"
            f"长会话真实预算档单独使用 usable_tokens={cfg.get('long_usable_tokens', DEFAULT_LONG_USABLE_TOKENS)}、"
            f"reserve_tokens={cfg.get('long_reserve_tokens', DEFAULT_LONG_RESERVE_TOKENS)}（autonomous_long_fullstack 约 130k token，软阈值 112k 触发）。",
            "- **轮与回放口径**：普通夹具仅真实人类 `role=user` 消息开启新轮（宿主注入 user 消息保留在消息流但不计轮，`prompt_index` 指向本轮真实 prompt，`start` 可含前导连续注入）；第 t 轮 `before_turn` 接收前 t-1 轮完整消息 + 本轮 prompt，"
            "`after_turn` 接收截至本轮末尾的完整真实消息。autonomous 夹具只有开头一条 user 提示词，按 step 回放：每步 `before_turn(prompt=该提示词, messages=截至该步前真实消息, task_board=该步任务板快照)`，"
            "每步结束调用 `after_turn(messages=截至该步末, task_board=该步任务板快照)`；探针在 `ask_step` 的视图上评估，并在 `evidence_step` 原文中字面校验、禁止泄漏到其他步。",
            "- **autocondense 口径**：每档分别以 `has_recall_tool=False/True` 各跑一遍；`probe_recall_inview` 与 `constraint_retention` 取无回取工具的严格口径，"
            "`probe_recall_with_tool` 取有回取工具口径并叠加 `context_recall(question, top_k)` 的结果文本；视图占比、前缀稳定率、压缩事件数、延迟取默认配置（有回取工具）。"
            "`full` 策略的 `probe_recall_with_tool` 按约定等于 in-view；`tail_5` / `whole_summary` 无回取工具。autonomous 表另含 `首次压缩步`。",
            "- **延迟与序列化**：延迟只统计 `before_turn`（whole_summary 含同步摘要生成）单次调用；P95 用线性插值，warm 剔除各夹具首轮（首轮含冷启动，另在 report.json 的 `first_ms` 中给出）；"
            "前缀稳定率按相邻两轮/步 `view.messages` 逐条确定性序列化后比较前缀。",
            "- **预算压力三指标**：`视图/预算峰值`＝全程 max(视图 token ÷ 可用预算)（引擎策略用 `view.meta[\"token_estimate\"]` 与 `Config.usable_budget()`；full/tail_5/whole_summary 无引擎，用 eval 估算 token ÷ 该档 usable）；"
            "`硬破步(>0.9)`＝该比值超过硬水位 0.9 的轮/步数；`软超步(>0.7)`＝首次压缩事件之后（含压缩当步）该比值仍超过软水位 0.7 的轮/步数，"
            "没有压缩事件的策略（full、tail_5）不适用，记 `—`（JSON 中 `soft_overflow_applicable=false`、`soft_overflow_steps=0`）。"
            "自主矩阵自本版起在 8k/16k 档同时回放 `autonomous_long_fullstack`（约 130k token 撞小窗口），160k 真实预算档保持不变"
            + (
                "（本次按 `--autonomous-long-only-real-budget` 将长夹具仅保留在 160k 档）"
                if isinstance(cfg.get("autonomous_long_only_real_budget"), bool) and cfg.get("autonomous_long_only_real_budget")
                else ""
            )
            + "。",
            "- **并发线程**：本次策略矩阵回放使用 "
            f"**{cfg.get('eval_threads', '3')}** 线程"
            "（环境变量 `AUTOCONDENSE_EVAL_THREADS` 覆盖，默认 3；`--strategies` 矩阵按 夹具×策略 并行，结果按键聚合与完成顺序无关）。"
            "离线回放是 CPU 密集，GIL 下多线程不提速、只会放大单步延迟：**`before_turn` 延迟（P95）类指标必须在 `AUTOCONDENSE_EVAL_THREADS=1` 下测**，多线程跑出的延迟数值只可作相对参考。",
            "- **LLM 模式与语义判分**：`--llm` 显式启用（`--llm-base-url` / `--llm-model` 有默认值）。摘要任务统一走引擎的 `HTTPSummaryRunner`（docs/架构与逻辑.md §6 契约），外层经响应缓存包装；"
            "成本参数：`reasoning_effort: \"low\"`、摘要 `max_tokens = 8192`、`temperature = 0`、调用上限摘要 400 次 / 判分 600 次（超限即停止并记账）、不跑 160k 长会话档。"
            "硬水位同步摘要（before_turn 回调）用单独 runner：`--llm-sync-timeout`（默认 45s）/ `--llm-sync-retries`（默认 0），后台任务用 `--llm-timeout`（默认 120s）与 2 次重试；"
            "逐次诊断（任务大小 × 成功率 / 耗时、同步与后台分开、失败样本）见第 7 节的「摘要调用诊断」。"
            "语义判分对每条探针的上下文文本（view 文本，或 view+回取文本）单独调用，输出 `probe_semantic_recall`（按类型、in-view/+回取工具）。"
            f"本次 LLM 状态：`{llm_status}`。无 key / 网络错误 / HTTP 401 等失败不中断，字面指标照常产出并在 `llm` 字段记录调用/失败数；key 只通过环境变量传入，不写入报告或夹具。"
            + ("主表全量夹具结果仍为规则离线基线；真实 LLM 采样运行的范围与结果见第 7 节。" if isinstance(report.get("llm_run"), dict) else ""),
            "- **夹具来源与处理**：普通夹具优先从 rollout JSONL 的 `request.messages` 抽取；本机 rollout 被 CLI 轮转清理的会话回退到 "
            "`~/.zcode/cli/db/db.sqlite` 的 `message`/`part` 表重建并在 provenance 中记录。dev 会话仍在增长，规格固定 `seq 0..69` 保证可复跑；"
            "autonomous 夹具由 `eval/gen_autonomous_fixtures.py` 确定性合成（单提示词、32/42 个工具步、5 个 todo 任务板时间线、12 条探针）；"
            "超长工具输出/参数与提醒文本按上限截断并记录；夹具已脱敏——凭证与本机个人信息（用户名、用户目录路径、会话 ID、子智能体 ID 等）替换为占位值，"
            "宿主系统提示词与注入上下文用等长的中性占位文本替换以保持 token 量（`eval/deidentify.py`），并扫描确认无残留。",
            "- **局限**：普通夹具 4 个（含 multi_turn_ablation）+ autonomous 2 个；普通探针 48 条、autonomous 各 12 条；"
            + (
                "主表全量结果为规则离线基线；真实 LLM 采样见第 7 节（单模型 judge、样本小、未人工校准、部分摘要调用可能因上限或失败回退规则）；"
                if isinstance(report.get("llm_run"), dict)
                else "离线模式未评测真实 LLM 摘要质量（引擎与 whole_summary 走规则路径，零模型调用）；"
            )
            + "回取为 BM25 字面检索；跨夹具汇总按轮数/步数/探针数/相邻对数加权；"
            "报告中所有数值随夹具与引擎代码版本变化，以生成时间为准。",
            "",
        ]
    )
    # 自主长跑
    aut = report.get("autonomous") or {}
    lines.extend(["## 5. 自主长跑（autonomous_fullstack，按 step + task_board 回放）", ""])
    if aut:
        for key, sec in _ordered_section_items(report, "autonomous"):
            lines.extend(
                [
                    f"### 自主长跑 · {sec.get('label', key)}（usable_tokens={sec.get('usable_tokens')}，"
                    f"reserve_tokens={sec.get('reserve_tokens')}）",
                    "",
                    render_autonomous_summary_table(sec.get("summary", {}), strategies),
                    "",
                    render_autonomous_detail_table(sec.get("results", {}), report.get("fixtures", {}), strategies),
                    "",
                ]
            )
    else:
        lines.extend(["本次未提供 autonomous 夹具。", ""])
    # 真实预算
    rb = report.get("real_budget")
    lines.extend(["## 6. 真实预算（160k）长会话", ""])
    if isinstance(rb, dict):
        lines.extend(
            [
                f"### {rb.get('label', '真实预算（160k）')}（usable_tokens={rb.get('usable_tokens')}，"
                f"reserve_tokens={rb.get('reserve_tokens')}）",
                "",
                render_autonomous_summary_table(rb.get("summary", {}), strategies),
                "",
                render_autonomous_detail_table(rb.get("results", {}), report.get("fixtures", {}), strategies),
                "",
            ]
        )
    else:
        lines.extend(["本次未提供长会话夹具（autonomous_long_fullstack）。", ""])
    # LLM
    lines.extend(["## 7. LLM / 语义判分", "", render_llm_section_markdown(report), ""])
    errors = report.get("errors") or []
    if errors:
        lines.extend(["## 8. 错误记录", ""])
        for err in errors:
            profile_part = f"[profile={err.get('profile')}] " if err.get("profile") else ""
            lines.append(
                f"- {profile_part}[{err.get('strategy')}/{err.get('fixture')}] "
                f"{err.get('stage')}: 完整堆栈见 report.json 的 errors"
            )
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="autocondense 回放评测器")
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_DIR, help="夹具目录")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="report.json 输出路径")
    parser.add_argument("--report-md", type=Path, default=None, help="markdown 报告路径（默认与 --out 同目录的 report.md）")
    parser.add_argument(
        "--strategies",
        default=DEFAULT_STRATEGIES,
        help="逗号分隔策略：full,tail_5,whole_summary,blob_baseline,autocondense_noprompt,autocondense"
        "（blob_baseline 为可选整块摘要基线，不在默认列表中）",
    )
    parser.add_argument("--tail-turns", type=int, default=5, help="tail_N 的 N（默认 5）")
    parser.add_argument("--top-k", type=int, default=5, help="context_recall 的 top_k")
    parser.add_argument(
        "--usable-tokens",
        type=str,
        default=str(DEFAULT_USABLE_TOKENS),
        help="传给引擎 Config 的可用预算，可逗号分隔多档（如 8000,16000；默认 8000）",
    )
    parser.add_argument(
        "--reserve-tokens",
        type=int,
        default=DEFAULT_RESERVE_TOKENS,
        help=f"保底剩余空间上限；每档实际 reserve=min(此值, usable//5)（默认 {DEFAULT_RESERVE_TOKENS}）",
    )
    parser.add_argument("--long-usable-tokens", type=int, default=DEFAULT_LONG_USABLE_TOKENS, help="长会话真实预算 usable_tokens（默认 160000；仅离线模式使用）")
    parser.add_argument("--long-reserve-tokens", type=int, default=DEFAULT_LONG_RESERVE_TOKENS, help="长会话真实预算 reserve_tokens（默认 20000；仅离线模式使用）")
    parser.add_argument(
        "--llm",
        action="store_true",
        help="启用真实 LLM 模式（摘要任务走 HTTPSummaryRunner + 语义判分；密钥只经环境变量传入）",
    )
    parser.add_argument("--llm-base-url", type=str, default=DEFAULT_LLM_BASE_URL, help=f"OpenAI 兼容 Chat Completions base_url（默认 {DEFAULT_LLM_BASE_URL}）")
    parser.add_argument("--llm-model", type=str, default=DEFAULT_LLM_MODEL, help=f"LLM 模型名（默认 {DEFAULT_LLM_MODEL}）")
    parser.add_argument("--llm-api-key-env", type=str, default=DEFAULT_API_KEY_ENV, help=f"读取 API key 的环境变量名（默认 {DEFAULT_API_KEY_ENV}）")
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=DEFAULT_LLM_TIMEOUT,
        help=f"LLM HTTP 超时秒数（默认 {DEFAULT_LLM_TIMEOUT}；摘要大调用超时可调大；后台摘要任务用）",
    )
    parser.add_argument(
        "--llm-sync-timeout",
        type=float,
        default=DEFAULT_LLM_SYNC_TIMEOUT,
        help=f"硬水位同步摘要（before_turn 回调）单独的超时秒数（默认 {DEFAULT_LLM_SYNC_TIMEOUT:g}；用户在等结果，超时更短）",
    )
    parser.add_argument(
        "--llm-sync-retries",
        type=int,
        default=DEFAULT_LLM_SYNC_RETRIES,
        help=f"硬水位同步摘要单独的重试次数（默认 {DEFAULT_LLM_SYNC_RETRIES}；同步调用默认不重试）",
    )
    parser.add_argument(
        "--llm-max-summary-calls",
        type=int,
        default=DEFAULT_MAX_SUMMARY_CALLS,
        help=f"LLM 摘要任务调用上限（默认 {DEFAULT_MAX_SUMMARY_CALLS}；超限即停止并如实记账）",
    )
    parser.add_argument(
        "--llm-max-judge-calls",
        type=int,
        default=DEFAULT_MAX_JUDGE_CALLS,
        help=f"语义判分调用上限（默认 {DEFAULT_MAX_JUDGE_CALLS}；超限后该探针语义结果记 None）",
    )
    parser.add_argument("--only-fixtures", type=str, default=None, help="可选：只加载指定夹具名（逗号分隔）")
    parser.add_argument(
        "--autonomous-long-only-real-budget",
        action="store_true",
        help="可选：autonomous_long_fullstack 只在 160k 真实预算档回放，不进 8k/16k 自主矩阵（真实 LLM 采样省调用）",
    )
    parser.add_argument("--scope-note", type=str, default="", help="可选：评测范围备注（写入 report.json / report.md）")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    fixtures = load_fixtures(args.fixtures)
    if not fixtures:
        # 终端输出与落盘口径一致：用户目录前缀替换成 ~（display_path）
        print(f"[replay] 未找到夹具: {display_path(str(args.fixtures))}", file=sys.stderr)
        return 1
    if args.only_fixtures:
        wanted = {s.strip() for s in args.only_fixtures.split(",") if s.strip()}
        have = {str(f.get("name")) for f in fixtures}
        missing = sorted(wanted - have)
        if missing:
            print(f"[replay] --only-fixtures 不存在: {missing}", file=sys.stderr)
            return 2
        fixtures = [f for f in fixtures if str(f.get("name")) in wanted]
    strategies = parse_strategies(args.strategies, args.tail_turns)
    try:
        usable_tokens = parse_usable_tokens(args.usable_tokens)
    except ValueError as exc:
        print(f"[replay] --usable-tokens 参数错误: {exc}", file=sys.stderr)
        return 2
    # LLM 模式（--llm）：接口地址与模型用默认值（智谱 glm-5.3-flash）；密钥只经环境变量。
    llm_base_url = args.llm_base_url if args.llm else None
    # LLM 模式下长会话夹具默认只留在离线跑（省真实摘要调用），等价于打开
    # --autonomous-long-only-real-budget；LLM 模式不跑 160k 真实预算档（成本控制）。
    autonomous_long_only = bool(args.autonomous_long_only_real_budget) or bool(args.llm)
    if args.llm and args.long_usable_tokens != DEFAULT_LONG_USABLE_TOKENS:
        print(
            "[replay] LLM 模式不跑长会话真实预算档（成本控制：160k 档只在离线模式跑）；"
            "--long-usable-tokens 已忽略，长会话夹具已从本次评测排除。",
            file=sys.stderr,
        )
    try:
        report = run_replay(
            fixtures,
            strategies=strategies,
            tail_turns=args.tail_turns,
            top_k=args.top_k,
            usable_tokens=usable_tokens,
            reserve_tokens=args.reserve_tokens,
            long_usable_tokens=args.long_usable_tokens,
            long_reserve_tokens=args.long_reserve_tokens,
            llm_base_url=llm_base_url,
            llm_model=args.llm_model,
            llm_api_key_env=args.llm_api_key_env,
            llm_timeout=args.llm_timeout,
            llm_max_summary_calls=args.llm_max_summary_calls,
            llm_max_judge_calls=args.llm_max_judge_calls,
            llm_sync_timeout=args.llm_sync_timeout,
            llm_sync_retries=args.llm_sync_retries,
            scope_note=args.scope_note,
            autonomous_long_only_real_budget=autonomous_long_only,
            judge_strategies=CLI_JUDGE_STRATEGIES,
        )
    except ValueError as exc:
        # 例如 LLM 模式要求 ≥100k 预算档：直接报错退出并说明
        print(f"[replay] {exc}", file=sys.stderr)
        return 2
    # LLM 模式默认写到 report_llm.json / report_llm.md，绝不覆盖离线的 report.json / report.md
    out_path = args.out
    default_md_name = "report.md"
    if args.llm:
        if out_path == DEFAULT_OUT:
            out_path = out_path.with_name("report_llm.json")
        default_md_name = "report_llm.md"
    md_path = args.report_md if args.report_md is not None else (out_path.parent / default_md_name)
    # 仓库公开：report.json 里只写显示值（用户目录前缀替换成 ~），不落本机绝对路径
    report["report_md"] = display_path(str(md_path))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_report_md(report) + "\n", encoding="utf-8")
    print(render_markdown(report))
    wants_engine = any(name in ("autocondense", "autocondense_noprompt") for name, _ in strategies)
    if wants_engine and not report.get("config", {}).get("engine_available"):
        print("\n[replay] autocondense 引擎不可用：已完成基线并记录错误（见 report.json errors）。")
    elif report.get("errors"):
        print(f"\n[replay] 有 {len(report['errors'])} 条运行错误（含可能被跳过的消融策略），完整堆栈见 report.json 的 errors。")
    violations = collect_budget_violations(report)
    if violations:
        print(f"\n[replay] 硬性检查失败：{len(violations)} 个夹具上引擎 view_tokens_total ≥ full_tokens_total（越压越费），已在报告头部单列。")
    print(
        f"\n[replay] 报告已写入 {display_path(str(out_path))}；"
        f"Markdown 报告已写入 {display_path(str(md_path))}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
