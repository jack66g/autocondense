"""提示词分类（规则版，不调模型）。

三类（对应 docs/架构与逻辑.md §11 的 ``prompt_class``）：
- ``continue``：续接。很短、命中短语表、或不含新实体；拿不准按续接处理。
- ``backref``：回指。命中已移出段/旧段的实体或关键词；匹配前先用工作状态
  里的实体表做提示词扩展。
- ``new_topic``：新话题。其余（通常是引入了新实体或明显新的关键词）。
"""
from __future__ import annotations

import re
from typing import Any, Iterable

from .textutil import (
    entities_hit,
    extract_keywords,
    normalize_match,
    specific_entities,
)

PROMPT_CONTINUE = "continue"
PROMPT_BACKREF = "backref"
PROMPT_NEW_TOPIC = "new_topic"

# 明确属于续接的短语（去掉空白与标点后整体匹配）
_CONTINUE_EXACT = {
    "继续", "接着", "继续吧", "请继续", "继续做", "继续改", "继续干", "接着来", "接着做",
    "好", "好的", "好吧", "可以", "可以的", "行", "行吧", "嗯", "嗯嗯", "对", "对的", "是的",
    "下一步", "下一步吧", "开始", "开始吧", "改吧", "动手吧", "就这样", "就这么办", "照旧",
    "按刚才说的来", "按刚才的来", "按之前说的来", "按之前的来", "按这个来", "按说的来",
    "按方案来", "按计划来", "按上次的来", "按原来的来", "按你的来",
    "ok", "okay", "okthanks", "continue", "goon", "goahead", "next", "nextstep",
    "yes", "yep", "sure", "proceed", "doit", "soundsgood", "keepgoing", "carryon",
}

_CONTINUE_PREFIX_RE = re.compile(r"^(继续|接着|下一步|开始|改吧|照旧)")
_CONTINUE_AN_PATTERN_RE = re.compile(r"^按.{0,16}(来|做|改|办|执行|处理)(吧|就行|即可)?$")

_PRONOUN_CUES = re.compile(r"(那个|这个|它|它们|该文件|该函数|该变量|该端口|上面|刚才|之前|前面|前述|同一个|那件事|同样)")

_PUNCT_RE = re.compile(r"[\s，,。.!！?？;；:：、\"'“”‘’()（）\[\]【】<>《》~`\-—_+*/\\|]+")


def _compact(prompt: str) -> str:
    return _PUNCT_RE.sub("", prompt or "").lower()


def is_continue_phrase(prompt: str) -> bool:
    """是否命中续接短语表（整句匹配）或“按……来”模式。"""
    compact = _compact(prompt)
    if not compact:
        return True
    if compact in _CONTINUE_EXACT:
        return True
    if len(compact) <= 5 and _CONTINUE_PREFIX_RE.match(compact):
        return True
    if _CONTINUE_AN_PATTERN_RE.match(compact):
        return True
    return False


def _strong_values(values: Iterable[Any]) -> list[str]:
    """把任意值列表过滤成强实体列表（泛词/项目名不算）。"""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        candidates = specific_entities(text)
        for cand in candidates:
            key = normalize_match(cand)
            if key and key not in seen:
                seen.add(key)
                out.append(cand)
    return out


def _state_entities(state: dict | None) -> list[str]:
    if not isinstance(state, dict):
        return []
    found: list[str] = []
    found.extend(_strong_values(state.get("entities") or []))
    # 目标、取值变化、下一步里也可能有可补全的强实体
    for key in ("goal", "next_step"):
        val = state.get(key)
        if isinstance(val, str) and val:
            found.extend(_strong_values(specific_entities(val)))
    for change in state.get("value_changes") or []:
        if isinstance(change, dict):
            val = change.get("value")
            if val is not None and str(val).strip():
                found.extend(_strong_values([val]))
    # 去重保序
    out: list[str] = []
    seen: set[str] = set()
    for item in found:
        key = normalize_match(item)
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out


def expand_prompt(prompt: str, state: dict | None) -> str:
    """用工作状态里的实体表补全代词和省略。

    仅当提示词包含代词/省略线索时追加状态里的实体、目标与取值，供后续匹配。
    返回值仍是确定性字符串。
    """
    if not prompt or not isinstance(state, dict):
        return prompt or ""
    if not _PRONOUN_CUES.search(prompt):
        return prompt
    extras: list[str] = []
    for item in _state_entities(state):
        if item not in extras:
            extras.append(item)
    goal = state.get("goal")
    if isinstance(goal, str) and goal:
        extras.extend(extract_keywords(goal, top_n=6))
    if not extras:
        return prompt
    return prompt + "\n[扩展] " + " ".join(extras)


def _segment_entities(seg: dict) -> set[str]:
    entities = seg.get("entities")
    if entities is not None:
        strong = _strong_values(entities)
        return {_norm_entity(e) for e in strong}
    text = seg.get("raw_text") or seg.get("user_prompt") or seg.get("text") or ""
    if not text and seg.get("messages"):
        text = "\n".join(str(m.get("content", "")) for m in seg["messages"])
    return {_norm_entity(e) for e in specific_entities(text)}


def _segment_keywords(seg: dict) -> set[str]:
    keywords = seg.get("keywords")
    if keywords is not None:
        return {str(k).lower() for k in keywords if str(k).strip()}
    text = seg.get("raw_text") or seg.get("user_prompt") or seg.get("text") or ""
    return set(extract_keywords(text, top_n=20))


def _norm_entity(entity: str) -> str:
    s = normalize_match(entity)
    while s.startswith("./"):
        s = s[2:]
    return s


def _is_old_segment(seg: dict, current_turn: int | None, tail_turns: int) -> bool:
    if "is_old" in seg:
        return bool(seg.get("is_old"))
    level = seg.get("level")
    if level in ("L3", "L4"):
        return True
    turn = seg.get("turn")
    closed = seg.get("closed")
    if current_turn is not None and turn is not None:
        if closed:
            return (current_turn - int(turn)) >= tail_turns
        if closed is None:
            return (current_turn - int(turn)) >= tail_turns
        return False
    return bool(closed)


def classify_prompt(
    prompt: str,
    *,
    state: dict | None = None,
    segments: Iterable[dict] | None = None,
    previous_levels: dict | None = None,
    current_turn: int | None = None,
    tail_turns: int | None = None,
) -> str:
    """对当前用户提示词分类，返回 ``"continue"`` / ``"backref"`` / ``"new_topic"``。

    参数说明：
    - ``state``：工作状态（可含 entities、goal、value_changes），用于提示词扩展；
    - ``segments``：历史段信息（可含 seg_id、turn、entities、keywords、
      closed、level 等）；若包含当前段会按 ``current_turn`` 排除；
    - ``previous_levels``：上一次视图的 seg_id → 级别映射（用来判断哪些段已移出）；
    - ``current_turn``：当前轮次（第几条用户消息）。
    """
    prompt = prompt or ""
    if not isinstance(prompt, str):
        prompt = str(prompt)
    compact = _compact(prompt)
    if not compact:
        return PROMPT_CONTINUE

    raw_entities = [e for e in specific_entities(prompt) if _norm_entity(e)]
    raw_entity_set = {_norm_entity(e) for e in raw_entities}

    # 很短且不含实体 → 续接
    if len(compact) <= 4 and not raw_entity_set:
        return PROMPT_CONTINUE
    # 整句命中短语表 → 续接
    if is_continue_phrase(prompt):
        return PROMPT_CONTINUE

    seg_list: list[dict] = []
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        turn = seg.get("turn")
        if current_turn is not None and turn is not None and int(turn) >= int(current_turn):
            continue
        copied = dict(seg)
        if previous_levels and copied.get("seg_id") in previous_levels:
            copied.setdefault("level", previous_levels.get(copied.get("seg_id")))
        seg_list.append(copied)

    effective_tail = 5 if tail_turns is None else int(tail_turns)
    old_segs = [s for s in seg_list if _is_old_segment(s, current_turn, effective_tail)]
    known_segs = seg_list

    expanded = expand_prompt(prompt, state)
    q_entities = {_norm_entity(e) for e in specific_entities(expanded)}
    q_keywords = {str(k).lower() for k in extract_keywords(expanded, top_n=20)}

    # 1) 回指：只有强实体命中已移出/旧段才算回指（泛词、项目名不算）。
    #    匹配是路径感知的：不同目录下的同名文件不算命中，路径后缀回指
    #    （src/app.py ↔ backend/src/app.py）与裸文件名回指（app.py ↔ src/app.py）
    #    保留。
    matched_old_entity = False
    for seg in old_segs:
        seg_entities = {_norm_entity(e) for e in _segment_entities(seg)}
        if entities_hit(q_entities, seg_entities):
            matched_old_entity = True
            break
    if matched_old_entity:
        return PROMPT_BACKREF

    # 2) 新话题判定所需：先看是否出现新的强实体（路径感知：提示词实体与
    #    已知实体按 entity_match 判定，路径后缀/裸文件名回指视为已知）
    known_entities: set[str] = {_norm_entity(e) for e in _state_entities(state)}
    known_keywords: set[str] = set()
    for seg in known_segs:
        known_entities |= {_norm_entity(e) for e in _segment_entities(seg)}
        known_keywords |= _segment_keywords(seg)
    for item in _state_entities(state):
        known_keywords |= set(extract_keywords(str(item), top_n=10))
    goal = state.get("goal") if isinstance(state, dict) else None
    if isinstance(goal, str) and goal:
        known_keywords |= set(extract_keywords(goal, top_n=10))

    new_entities = [e for e in raw_entity_set if not entities_hit([e], known_entities)]
    if new_entities:
        return PROMPT_NEW_TOPIC

    # 3) 新话题：明显新的关键词且提示词不是短语
    if len(compact) >= 8:
        novel_keywords = [k for k in q_keywords if k not in known_keywords]
        if len(novel_keywords) >= 2:
            return PROMPT_NEW_TOPIC

    # 4) 其余拿不准的按续接处理
    return PROMPT_CONTINUE


def matched_old_segments(
    prompt: str,
    *,
    state: dict | None = None,
    segments: Iterable[dict] | None = None,
    previous_levels: dict | None = None,
    current_turn: int | None = None,
    tail_turns: int | None = None,
) -> list[dict]:
    """返回强实体命中旧段的列表（供引擎排序取 top K 激活）。"""
    expanded = expand_prompt(prompt or "", state)
    q_entities = {_norm_entity(e) for e in specific_entities(expanded)}
    effective_tail = 5 if tail_turns is None else int(tail_turns)
    hits: list[dict] = []
    for seg in segments or []:
        if not isinstance(seg, dict):
            continue
        turn = seg.get("turn")
        if current_turn is not None and turn is not None and int(turn) >= int(current_turn):
            continue
        copied = dict(seg)
        if previous_levels and copied.get("seg_id") in previous_levels:
            copied.setdefault("level", previous_levels.get(copied.get("seg_id")))
        if not _is_old_segment(copied, current_turn, effective_tail):
            continue
        seg_entities = {_norm_entity(e) for e in _segment_entities(copied)}
        if entities_hit(q_entities, seg_entities):
            hits.append(copied)
    return hits
