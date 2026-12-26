"""轮内水位告急：掩蔽旧工具结果（squeeze）。

规则（对应 docs/架构与逻辑.md §13；完整装配内的工具掩蔽复用同一规则）：
- 仅当 ``context_tokens >= budget_tokens`` 且 ``budget_tokens > 0`` 才动手；
- 当前轮内的旧工具结果也参与掩蔽候选（不只限当前轮之前）；用户消息和当前工作集不动；
- 最近 ``squeeze_keep_tool_turns`` 个工具轮全保；
- 读/检索类工具结果在 ``squeeze_read_exempt_bytes`` 预算内豁免（从新到旧累计）；
- 掩蔽后必须保留消息信封与 tool_call_id / tool_use_id 配对，内容换成带 seg_id 的可见指针；
- 按顺序（旧的先）掩蔽；候选总节省不足可用预算的 ``squeeze_min_savings_ratio`` 就不动，
  直接返回原 view；成功时返回新 View 并在 ``meta["squeeze"]`` 记录统计。
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

from .formats import (
    FMT_ANTHROPIC,
    FMT_GEMINI,
    FMT_OPENAI,
    FMT_OPENAI_RESPONSES,
    detect_fmt,
    normalize_fmt,
    to_canonical,
)
from .segmenter import segment_messages
from .tokens import estimate_messages_tokens, estimate_tokens
from .view import View

_READ_TOOL_TOKENS = {
    "read", "view", "cat", "open", "list", "ls", "find", "grep", "search", "glob",
    "retrieve", "recall", "query", "show", "inspect", "head", "tail", "stat", "tree",
    "get", "fetch",
}
_TOOL_SPLIT_RE = re.compile(r"[^A-Za-z0-9]+|(?<=[a-z])(?=[A-Z])")

POINTER_PREFIX = "[已掩蔽工具结果"


def is_read_search_tool(name: str) -> bool:
    """判断工具名是否属于读文件/检索类。"""
    if not name:
        return False
    tokens = [t.lower() for t in _TOOL_SPLIT_RE.split(str(name)) if t]
    return any(tok in _READ_TOOL_TOKENS for tok in tokens)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
                else:
                    parts.append(str(part.get("content", "")))
        return "".join(parts)
    return str(content)


def make_tool_pointer_text(seg_id: str, turn: int, tool_name: str, original_text: str) -> str:
    """生成可见的工具结果掩蔽指针（含 seg_id 与回取入口）。"""
    name = tool_name or "unknown"
    return (
        f"{POINTER_PREFIX} seg={seg_id} 轮次={turn} 工具={name} 原长={len(original_text)}字符；"
        f'原文可用 context_open_segment("{seg_id}") 取回]'
    )


_pointer_text = make_tool_pointer_text


def _facts_tool_info(
    facts: list[dict], boundaries: list[int] | None = None
) -> tuple[dict[str, dict], list[dict], set[int], int]:
    """从事实层整理工具调用轮信息。

    一个「工具轮」= 一次 assistant 消息发起的一组 tool_call 及其对应结果；
    返回 (tool_call_id → 信息, 无 id 结果信息列表, 所有工具轮编号集合, 当前用户轮号)。

    工具结果带 id 时按 id 回查（``results``）；Gemini 的 functionCall /
    functionResponse 常无 id，无法按 id 回查，逐条记入 ``idless_results``
    （各结果记录自身所在的段与轮，保持事实层顺序），由调用方按「从新到旧」
    的次序与视图里的无 id 结果一一配对。
    """
    segments = segment_messages(facts, boundaries=boundaries)
    current_turn = max((int(s["turn"]) for s in segments), default=0)
    call_names: dict[str, str] = {}
    call_rounds: dict[str, int] = {}
    results: dict[str, dict] = {}
    idless_results: list[dict] = []
    tool_rounds: set[int] = set()
    round_counter = 0
    order = 0
    last_round = 0
    for seg in segments:
        turn = int(seg["turn"])
        for msg in seg.get("messages", []) or []:
            blocks = msg.get("content", []) or []
            calls = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_call"]
            if calls:
                round_counter += 1
                last_round = round_counter
                tool_rounds.add(round_counter)
                for block in calls:
                    cid = str(block.get("id") or "")
                    call_names[cid] = str(block.get("name") or "")
                    call_rounds[cid] = round_counter
            for block in blocks:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                cid = str(block.get("tool_call_id") or "")
                if cid:
                    name = call_names.get(cid) or str(block.get("name") or "")
                    rid = call_rounds.get(cid, last_round)
                    results[cid] = {
                        "seg_id": seg["seg_id"],
                        "turn": turn,
                        "tool_name": name,
                        "order": order,
                        "round": rid,
                    }
                else:
                    # 无 id：不靠 id 回查，记录结果自身所在的段与轮
                    # （= 它前面最近的一次工具调用轮；round 含义与带 id 时一致）
                    idless_results.append(
                        {
                            "seg_id": seg["seg_id"],
                            "turn": turn,
                            "tool_name": str(block.get("name") or ""),
                            "order": order,
                            "round": round_counter,
                        }
                    )
                    rid = round_counter
                if rid:
                    tool_rounds.add(rid)
                order += 1
    return results, idless_results, tool_rounds, current_turn


def _gemini_response_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        # 已掩蔽的 dict 形态（{"content": 指针}）：直接取指针文本，
        # 保证幂等检查（startswith(POINTER_PREFIX)）对 dict 形态同样成立
        content = response.get("content")
        if isinstance(content, str) and content.strip().startswith(POINTER_PREFIX):
            return content
    try:
        return json.dumps(response, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(response)


def _collect_candidates(
    view_messages: list[dict],
    fmt: str,
    tool_info: dict[str, dict],
    current_turn: int,
    idless_infos: list[dict] | None = None,
) -> list[dict]:
    candidates: list[dict] = []
    idless_infos = idless_infos or []
    idless_seen = 0  # 视图里第几个无 id 结果（从旧到新）
    for mi, msg in enumerate(view_messages):
        if not isinstance(msg, dict):
            continue
        if fmt == FMT_OPENAI:
            if msg.get("role") != "tool":
                continue
            cid = str(msg.get("tool_call_id") or "")
            info = tool_info.get(cid) if cid else None
            if cid and not info:
                continue
            text = _content_text(msg.get("content"))
            name = str(msg.get("name") or (info or {}).get("tool_name") or "")
            candidates.append(
                {
                    "kind": "openai",
                    "message_index": mi,
                    "block_index": None,
                    "tool_call_id": cid,
                    "tool_name": name,
                    "seg_id": (info or {}).get("seg_id", ""),
                    "turn": int((info or {}).get("turn", 0)),
                    "round": int((info or {}).get("round", 0)),
                    "order": int((info or {}).get("order", 0)),
                    "text": text,
                    "idless_index": None if cid else idless_seen,
                }
            )
            if not cid:
                idless_seen += 1
        elif fmt == FMT_ANTHROPIC:
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for bi, block in enumerate(content):
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                cid = str(block.get("tool_use_id") or block.get("tool_call_id") or "")
                info = tool_info.get(cid) if cid else None
                if cid and not info:
                    continue
                text = _content_text(block.get("content"))
                name = str((info or {}).get("tool_name") or "")
                candidates.append(
                    {
                        "kind": "anthropic",
                        "message_index": mi,
                        "block_index": bi,
                        "tool_call_id": cid,
                        "tool_name": name,
                        "seg_id": (info or {}).get("seg_id", ""),
                        "turn": int((info or {}).get("turn", 0)),
                        "round": int((info or {}).get("round", 0)),
                        "order": int((info or {}).get("order", 0)),
                        "text": text,
                        "idless_index": None if cid else idless_seen,
                    }
                )
                if not cid:
                    idless_seen += 1
        elif fmt == FMT_GEMINI:
            parts = msg.get("parts")
            if not isinstance(parts, list):
                continue
            for bi, part in enumerate(parts):
                if not isinstance(part, dict) or not isinstance(part.get("functionResponse"), dict):
                    continue
                fr = part["functionResponse"]
                cid = str(fr.get("id") or fr.get("call_id") or "")
                info = tool_info.get(cid) if cid else None
                if cid and not info:
                    continue
                text = _gemini_response_text(fr.get("response"))
                name = str(fr.get("name") or (info or {}).get("tool_name") or "")
                candidates.append(
                    {
                        "kind": "gemini",
                        "message_index": mi,
                        "block_index": bi,
                        "tool_call_id": cid,
                        "tool_name": name,
                        "seg_id": (info or {}).get("seg_id", ""),
                        "turn": int((info or {}).get("turn", 0)),
                        "round": int((info or {}).get("round", 0)),
                        "order": int((info or {}).get("order", 0)),
                        "text": text,
                        "idless_index": None if cid else idless_seen,
                    }
                )
                if not cid:
                    idless_seen += 1
        elif fmt == FMT_OPENAI_RESPONSES:
            if msg.get("type") != "function_call_output":
                continue
            cid = str(msg.get("call_id") or "")
            info = tool_info.get(cid) if cid else None
            if cid and not info:
                continue
            text = _content_text(msg.get("output"))
            name = str((info or {}).get("tool_name") or "")
            candidates.append(
                {
                    "kind": "openai_responses",
                    "message_index": mi,
                    "block_index": None,
                    "tool_call_id": cid,
                    "tool_name": name,
                    "seg_id": (info or {}).get("seg_id", ""),
                    "turn": int((info or {}).get("turn", 0)),
                    "round": int((info or {}).get("round", 0)),
                    "order": int((info or {}).get("order", 0)),
                    "text": text,
                    "idless_index": None if cid else idless_seen,
                }
            )
            if not cid:
                idless_seen += 1

    # 无 id 的候选按「从新到旧」与事实层的无 id 结果一一配对：视图是事实层的
    # 保序子集，且总是保留最近的尾部，所以视图里从最新端往前数第 j 个无 id
    # 结果对应事实层从最新端往前数第 j 个无 id 结果（各自所在的段与轮）。
    if idless_seen:
        m = len(idless_infos)
        for cand in candidates:
            idx = cand.get("idless_index")
            if idx is None:
                continue
            offset = m - idless_seen + idx
            info = idless_infos[offset] if 0 <= offset < m else (idless_infos[-1] if idless_infos else None)
            if info is None:
                cand["no_info"] = True
                continue
            cand["seg_id"] = str(info["seg_id"])
            cand["turn"] = int(info["turn"])
            cand["round"] = int(info.get("round", 0))
            cand["order"] = int(info["order"])
            if not cand.get("tool_name"):
                cand["tool_name"] = str(info.get("tool_name") or "")
    out: list[dict] = []
    for cand in candidates:
        cand.pop("idless_index", None)
        if cand.pop("no_info", False):
            continue  # 无 id 且事实层里找不到对应结果：跳过
        out.append(cand)
    return out


def _no_squeeze_result(view: View, reason: str) -> View:
    """本轮没有新掩蔽。若输入视图带着上一轮的 squeeze 统计（applied=True），
    如实降级成本轮的 ``applied=False / saved_tokens=0``，消息内容原样保留。"""
    meta = view.meta if isinstance(view.meta, dict) else {}
    if not isinstance(meta.get("squeeze"), dict):
        return view
    new_meta = copy.deepcopy(meta)
    new_meta["squeeze"] = {
        "applied": False,
        "masked_count": 0,
        "masked_tool_call_ids": [],
        "masked_seg_ids": [],
        "saved_tokens": 0,
        "reason": reason,
    }
    return View(messages=view.messages, meta=new_meta)


def squeeze_view(
    session_id: str,
    view: View,
    context_tokens: int,
    budget_tokens: int,
    *,
    facts: list[dict],
    config: Any,
    boundaries: list[int] | None = None,
) -> View:
    """执行 squeeze，必要时返回新 View；不满足条件时返回原 view。

    没有新掩蔽且输入视图已带 squeeze 统计时，返回的视图会把统计更新为
    ``applied=False / saved_tokens=0``（消息内容逐字不变），避免宿主重复
    读到上一次的 applied=True 而误以为又掩蔽了一轮。
    """
    try:
        context_tokens_i = int(context_tokens)
        budget_tokens_i = int(budget_tokens)
    except (TypeError, ValueError):
        return view
    if context_tokens_i < budget_tokens_i or budget_tokens_i <= 0:
        return view
    fmt = FMT_OPENAI
    try:
        if isinstance(view.meta, dict) and view.meta.get("fmt"):
            fmt = normalize_fmt(str(view.meta.get("fmt")))
        else:
            fmt = detect_fmt(view.messages)
    except ValueError:
        fmt = detect_fmt(view.messages)
    cjk_coeff = getattr(config, "cjk_tokens_per_char", None)
    ascii_coeff = getattr(config, "ascii_tokens_per_char", None)

    tool_info, idless_infos, tool_rounds, current_turn = _facts_tool_info(facts, boundaries=boundaries)
    if not tool_info and not idless_infos:
        return view
    keep_turns = max(0, int(getattr(config, "squeeze_keep_tool_turns", 3)))
    protected_rounds = set(sorted(tool_rounds)[-keep_turns:]) if keep_turns > 0 and tool_rounds else set()

    candidates = _collect_candidates(view.messages, fmt, tool_info, current_turn, idless_infos)
    if not candidates:
        return _no_squeeze_result(view, "no_candidates")

    # 过滤掉受保护的最近 3 个工具轮、已掩蔽的和不可掩蔽的（当前轮旧工具轮也可掩蔽）
    eligible: list[dict] = []
    for cand in candidates:
        if cand.get("round", 0) in protected_rounds:
            continue
        if cand["text"].strip().startswith(POINTER_PREFIX):
            continue
        eligible.append(cand)
    if not eligible:
        return _no_squeeze_result(view, "all_masked_or_protected")

    # 读/检索类结果在预算内豁免（从新到旧累计字节数）
    exempt_budget = max(0, int(getattr(config, "squeeze_read_exempt_bytes", 65536)))
    used_bytes = 0
    exempt_keys: set[tuple[int, int | None, str]] = set()
    for cand in sorted(eligible, key=lambda c: (-c["turn"], -c["order"])):
        if not is_read_search_tool(cand["tool_name"]):
            continue
        size = len(cand["text"].encode("utf-8"))
        if used_bytes + size <= exempt_budget:
            used_bytes += size
            exempt_keys.add((cand["message_index"], cand["block_index"], cand["tool_call_id"]))
    maskable = [
        c for c in eligible
        if (c["message_index"], c["block_index"], c["tool_call_id"]) not in exempt_keys
    ]
    if not maskable:
        return _no_squeeze_result(view, "all_exempt")

    # 为每个候选生成指针与节省量
    planned: list[dict] = []
    for cand in maskable:
        pointer = _pointer_text(cand["seg_id"], cand["turn"], cand["tool_name"], cand["text"])
        before = estimate_tokens(cand["text"], cjk=cjk_coeff, ascii=ascii_coeff)
        after = estimate_tokens(pointer, cjk=cjk_coeff, ascii=ascii_coeff)
        saving = max(0, before - after)
        cand = dict(cand)
        cand["pointer"] = pointer
        cand["saving"] = saving
        planned.append(cand)
    planned.sort(key=lambda c: (c["turn"], c["order"]))
    total_saving = sum(c["saving"] for c in planned)
    min_saving = float(getattr(config, "squeeze_min_savings_ratio", 0.1)) * budget_tokens_i
    if total_saving <= 0 or total_saving < min_saving:
        return _no_squeeze_result(view, "insufficient_savings")

    # 按顺序掩蔽，直到省够了并压到预算内
    applied: list[dict] = []
    saved = 0
    for cand in planned:
        if cand["saving"] <= 0:
            continue
        applied.append(cand)
        saved += cand["saving"]
        if saved >= min_saving and (context_tokens_i - saved) < budget_tokens_i:
            break
    if not applied:
        return _no_squeeze_result(view, "insufficient_savings")

    new_messages = copy.deepcopy(view.messages)
    for cand in applied:
        mi = cand["message_index"]
        if cand["kind"] == "openai":
            new_messages[mi]["content"] = cand["pointer"]
        elif cand["kind"] == "anthropic":
            block = new_messages[mi]["content"][cand["block_index"]]
            block["content"] = cand["pointer"]
        elif cand["kind"] == "gemini":
            part = new_messages[mi]["parts"][cand["block_index"]]
            fr = part["functionResponse"]
            original = fr.get("response")
            if isinstance(original, dict):
                fr["response"] = {"content": cand["pointer"]}
            else:
                fr["response"] = cand["pointer"]
        elif cand["kind"] == "openai_responses":
            new_messages[mi]["output"] = cand["pointer"]

    new_meta = copy.deepcopy(view.meta) if isinstance(view.meta, dict) else {}
    new_meta["squeeze"] = {
        "applied": True,
        "masked_count": len(applied),
        "masked_tool_call_ids": [c["tool_call_id"] for c in applied],
        "masked_seg_ids": sorted({c["seg_id"] for c in applied}, key=lambda x: (len(x), x)),
        "saved_tokens": int(saved),
        "context_tokens_before": context_tokens_i,
        "context_tokens_after": int(context_tokens_i - saved),
        "budget_tokens": budget_tokens_i,
    }
    try:
        canonical_new = to_canonical(new_messages, fmt)
        new_meta["token_estimate"] = estimate_messages_tokens(
            canonical_new, cjk=cjk_coeff, ascii=ascii_coeff
        )
    except Exception:
        new_meta["token_estimate"] = max(0, int(new_meta.get("token_estimate", 0)) - int(saved))
    return View(messages=new_messages, meta=new_meta)
