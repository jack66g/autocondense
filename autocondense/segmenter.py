"""切段：按真实 user 消息把规范化消息列表切成段。

规则（对应 docs/架构与逻辑.md §2.1 / §2.3）：
- 一条用户消息到下一用户消息之前为一个段；段的编号按用户消息序号生成，
  第一条用户消息是第 1 轮，seg_id 形如 ``s001``。
- 首个用户消息之前的 system / 杂项消息作为前导（preamble），不属于任何段。
- 同一用户轮内可按里程碑边界（``boundaries``，事实层全局消息序号）切成子段：
  第一块沿用 ``s001``，后续 ``s001.2``、``s001.3``……，turn 仍为原用户轮号。
- 段内消息单元区分：user / assistant_text / reasoning / tool_call /
  tool_result / system / other。
"""
from __future__ import annotations

import json
from typing import Any, Iterable

from .formats import message_text


def _json_args(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments if arguments is not None else {}, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(arguments)


def unit_text(unit: dict) -> str:
    """把一个消息单元转成用于摘要/索引/回取的文本（都是原文摘录）。"""
    utype = unit.get("type")
    if utype in ("user", "assistant_text", "reasoning", "system"):
        return str(unit.get("text", ""))
    if utype == "tool_call":
        return f"{unit.get('name', '')}({_json_args(unit.get('arguments'))})"
    if utype == "tool_result":
        return str(unit.get("content", ""))
    if utype == "other":
        text = unit.get("text")
        if text is not None:
            return str(text)
        raw = unit.get("raw")
        if isinstance(raw, str):
            return raw
        try:
            return json.dumps(raw, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(raw)
    return str(unit.get("text", ""))


def _blocks_to_units(blocks: list[dict], *, role: str, seq: int, message_index: int) -> list[dict]:
    units: list[dict] = []
    for raw_block in blocks or []:
        block = raw_block if isinstance(raw_block, dict) else {"type": "text", "text": str(raw_block)}
        btype = block.get("type")
        if btype == "text":
            if role == "assistant":
                utype = "assistant_text"
            elif role == "user":
                utype = "user"
            elif role == "system":
                utype = "system"
            else:
                utype = "assistant_text" if role == "assistant" else "other"
            units.append(
                {
                    "type": utype,
                    "seq": seq,
                    "message_index": message_index,
                    "text": str(block.get("text", "")),
                }
            )
        elif btype == "reasoning":
            units.append(
                {
                    "type": "reasoning",
                    "seq": seq,
                    "message_index": message_index,
                    "text": str(block.get("text", "")),
                }
            )
        elif btype == "tool_call":
            units.append(
                {
                    "type": "tool_call",
                    "seq": seq,
                    "message_index": message_index,
                    "id": str(block.get("id") or ""),
                    "name": str(block.get("name") or ""),
                    "arguments": block.get("arguments"),
                }
            )
        elif btype == "tool_result":
            units.append(
                {
                    "type": "tool_result",
                    "seq": seq,
                    "message_index": message_index,
                    "tool_call_id": str(block.get("tool_call_id") or ""),
                    "name": block.get("name"),
                    "content": str(block.get("content", "")),
                    "is_error": bool(block.get("is_error", False)),
                }
            )
        else:
            units.append(
                {
                    "type": "other",
                    "seq": seq,
                    "message_index": message_index,
                    "raw": block.get("raw", block),
                    "text": str(block.get("text", "")),
                }
            )
    return units


def extract_units(messages: Iterable[dict], start_seq: int = 0) -> list[dict]:
    """把段内规范化消息展开为消息单元。"""
    units: list[dict] = []
    for offset, msg in enumerate(messages):
        role = msg.get("role")
        if role == "system":
            norm_role = "system"
        elif role == "user":
            norm_role = "user"
        elif role == "assistant":
            norm_role = "assistant"
        elif role == "tool":
            norm_role = "tool"
        else:
            norm_role = "other"
        units.extend(
            _blocks_to_units(
                msg.get("content", []) or [],
                role=norm_role,
                seq=start_seq + offset,
                message_index=offset,
            )
        )
    return units


def get_units(segment: dict) -> list[dict]:
    """取段的消息单元；兼容直接构造、只带 messages 的段字典。"""
    units = segment.get("units")
    if isinstance(units, list) and units:
        return units
    messages = segment.get("messages")
    if isinstance(messages, list) and messages:
        return extract_units(messages)
    return []


def segment_raw_text(segment: dict) -> str:
    """段的全部单元文本拼起来（保持出现顺序）。"""
    units = get_units(segment)
    if units:
        return "\n".join(unit_text(u) for u in units if unit_text(u) != "")
    for key in ("raw_text", "text", "user_prompt"):
        val = segment.get(key)
        if isinstance(val, str) and val:
            return val
    messages = segment.get("messages")
    if isinstance(messages, list) and messages:
        from .formats import message_full_text

        return "\n".join(message_full_text(m) for m in messages if isinstance(m, dict))
    return ""


def segment_user_text(segment: dict) -> str:
    """段的用户消息文本拼接（通常只有一条）。"""
    return "\n".join(segment_user_messages(segment))


def segment_user_messages(segment: dict) -> list[str]:
    """段的全部用户消息原文列表（逐字）。"""
    units = get_units(segment)
    if units:
        return [str(u.get("text", "")) for u in units if u.get("type") == "user"]
    msgs = segment.get("user_messages")
    if isinstance(msgs, list) and msgs:
        return [str(m) for m in msgs if str(m) != ""]
    prompt = segment.get("user_prompt")
    if isinstance(prompt, str) and prompt:
        return [prompt]
    messages = segment.get("messages")
    if isinstance(messages, list):
        from .formats import message_text

        out: list[str] = []
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "user":
                out.append(message_text(m))
        return out
    text = segment.get("text") or segment.get("raw_text")
    return [str(text)] if isinstance(text, str) and text else []


def _msg_blocks(msg: Any) -> list:
    if not isinstance(msg, dict):
        return []
    content = msg.get("content")
    return content if isinstance(content, list) else []


def _snap_boundary_forward(msgs: list[dict], start: int, end: int, b: int) -> int | None:
    """边界防切裂吸附：任何边界都不得落在一次工具调用与其结果之间。

    边界 ``b`` 之前已打开、之后才出现结果的 tool_call 会让边界切裂调用/结果对；
    此时把边界后移到该批结果中最后一条之后（可能需要迭代，因为后移后可能又
    切裂下一对）。结果不在 ``[start, end)`` 范围内（无法合法放置）时返回 None，
    表示跳过该边界。
    """
    pos = b
    while True:
        open_ids: set[str] = set()
        for i in range(start, pos):
            for block in _msg_blocks(msgs[i - start]):
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_call":
                    open_ids.add(str(block.get("id") or ""))
                elif btype == "tool_result":
                    open_ids.discard(str(block.get("tool_call_id") or ""))
        if not open_ids:
            return pos
        last_result: int | None = None
        for j in range(pos, end):
            for block in _msg_blocks(msgs[j - start]):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and str(block.get("tool_call_id") or "") in open_ids
                ):
                    last_result = j
        if last_result is None:
            return None
        pos = last_result + 1
        if pos >= end:
            return None


def split_preamble(
    messages: Iterable[dict],
    raw_cache: dict | None = None,
    boundaries: Iterable[int] | None = None,
) -> tuple[list[dict], list[dict]]:
    """把规范化消息列表切分成（前导消息, 段列表）。

    只有“上一条不是 user 消息”的 user 消息才开启新段；连续 user 消息并入
    当前段（都算该段的用户消息，例如宿主注入的上下文消息）。

    ``boundaries``：轮内里程碑边界（事实层全局消息序号），在边界处把同一
    用户轮切成子段：第一块 ``s001``，后续 ``s001.2``、``s001.3``……，turn
    仍为原用户轮号；段的 ``ends_at_boundary`` 标记其是否在里程碑边界收尾。
    ``raw_cache``：可选的段级原始文本缓存（按 seg_id + start_seq/end_seq 判失效）。
    """
    msg_list = list(messages or [])
    preamble: list[dict] = []
    raw_segments: list[dict] = []
    current: dict | None = None
    turn = 0
    prev_role: str | None = None
    for idx, msg in enumerate(msg_list):
        role = msg.get("role") if isinstance(msg, dict) else None
        if role == "user":
            if current is None or prev_role != "user":
                turn += 1
                seg = {
                    "seg_id": f"s{turn:03d}",
                    "turn": turn,
                    "start_seq": idx,
                    "end_seq": idx + 1,
                    "messages": [msg],
                }
                raw_segments.append(seg)
                current = seg
            else:
                current["messages"].append(msg)
                current["end_seq"] = idx + 1
        elif current is None:
            preamble.append(msg)
        else:
            current["messages"].append(msg)
            current["end_seq"] = idx + 1
        prev_role = role

    boundary_set = {int(b) for b in (boundaries or []) if b is not None}
    sorted_boundaries = sorted(boundary_set)
    segments: list[dict] = []
    for raw in raw_segments:
        start = int(raw["start_seq"])
        end = int(raw["end_seq"])
        turn_no = int(raw["turn"])
        cuts: list[int] = []
        seen_cuts: set[int] = set()
        for b in sorted_boundaries:
            if not (start < b < end):
                continue
            snapped = _snap_boundary_forward(raw["messages"], start, end, b)
            if snapped is None or not (start < snapped < end) or snapped in seen_cuts:
                # 无法合法放置（会切裂调用/结果且无处吸附）就跳过该边界
                continue
            seen_cuts.add(snapped)
            cuts.append(snapped)
        points = [start] + sorted(cuts) + [end]
        chunks: list[dict] = []
        for i in range(len(points) - 1):
            c_start = points[i]
            c_end = points[i + 1]
            if c_end <= c_start:
                continue
            if not chunks:
                sid = f"s{turn_no:03d}"
            else:
                sid = f"s{turn_no:03d}.{len(chunks) + 1}"
            chunk_msgs = raw["messages"][c_start - start : c_end - start]
            chunks.append(
                {
                    "seg_id": sid,
                    "turn": turn_no,
                    "start_seq": c_start,
                    "end_seq": c_end,
                    "messages": chunk_msgs,
                    # 吸附后的边界也算里程碑收尾
                    "ends_at_boundary": c_end in boundary_set or c_end in seen_cuts,
                    "parent_turn_start": start,
                }
            )
        # 标记是否有子段切分（供引擎/调试使用）
        for idx_chunk, chunk in enumerate(chunks):
            chunk["subsegment"] = len(chunks) > 1
            chunk["subsegment_index"] = idx_chunk + 1
        segments.extend(chunks)

    for seg in segments:
        seg["units"] = extract_units(seg["messages"], start_seq=seg["start_seq"])
        sid = seg["seg_id"]
        cached = raw_cache.get(sid) if isinstance(raw_cache, dict) else None
        if (
            isinstance(cached, dict)
            and cached.get("start_seq") == seg["start_seq"]
            and cached.get("end_seq") == seg["end_seq"]
        ):
            seg["user_prompt"] = cached.get("user_prompt", "")
            seg["raw_text"] = cached.get("raw_text", "")
            seg["user_messages"] = list(cached.get("user_messages", []))
        else:
            seg["user_prompt"] = segment_user_text(seg)
            seg["raw_text"] = segment_raw_text(seg)
            seg["user_messages"] = segment_user_messages(seg)
            if isinstance(raw_cache, dict):
                raw_cache[sid] = {
                    "start_seq": seg["start_seq"],
                    "end_seq": seg["end_seq"],
                    "user_prompt": seg["user_prompt"],
                    "raw_text": seg["raw_text"],
                    "user_messages": list(seg["user_messages"]),
                }
    return preamble, segments


def segment_messages(messages: Iterable[dict], boundaries: Iterable[int] | None = None) -> list[dict]:
    """只返回段列表（忽略前导消息）。"""
    return split_preamble(messages, boundaries=boundaries)[1]


def segments_from_facts(messages: Iterable[dict], boundaries: Iterable[int] | None = None) -> list[dict]:
    """语义别名：从事实层规范化消息列表重新切段。"""
    return split_preamble(messages, boundaries=boundaries)[1]


def get_prompt_message(messages: Iterable[dict]) -> dict | None:
    """返回最后一条真实 user 消息（当前提示词），没有则返回 None。"""
    last = None
    for msg in messages or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            last = msg
    return last
