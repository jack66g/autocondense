"""段索引：每个段的实体、关键词、文件、函数、主题词与用户请求摘录。

索引是纯派生物，随时可从事实层重建（v1.1.0 起不再依赖按段摘要）。
索引行的标题现算（规则）：该段第一条用户消息的首句；没有用户消息时
取最后一条助手文本的首句。
"""
from __future__ import annotations

import re

from .segmenter import get_units, segment_raw_text, segment_user_messages
from .textutil import (
    extract_entities_detail,
    extract_keywords,
    first_sentence,
    one_line,
    specific_entities_from_detail,
    truncate_substring,
)


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


_TOPIC_DROP_RE = re.compile(r"^\d{1,2}$")


def _topic_keywords(keywords: list[str]) -> list[str]:
    """显示用主题词：剔掉 0–99 的纯整数，其余保持原顺序。

    只影响索引行的「主题」显示（``topic`` 字段与转述里的「主题：」）；
    索引里的 ``keywords`` 列表保持原样——它还参与段关联度打分
    （``keyword_overlap``），动它会改变压缩决策。
    """
    return [k for k in keywords if not _TOPIC_DROP_RE.match(str(k).strip())]


def index_core_sentence(segment: dict) -> str:
    """索引行标题现算：第一条用户消息的首句；没有用户消息取最后一条助手文本首句。"""
    user_msgs = segment.get("user_messages")
    if not isinstance(user_msgs, list) or not user_msgs:
        user_msgs = segment_user_messages(segment)
    for msg in user_msgs:
        core = first_sentence(str(msg), 200)
        if core.strip():
            return core
    units = get_units(segment)
    assistant_texts = [
        str(u.get("text", ""))
        for u in units
        if u.get("type") == "assistant_text" and str(u.get("text", "")).strip()
    ]
    if assistant_texts:
        core = first_sentence(assistant_texts[-1], 200)
        if core.strip():
            return core
    raw = segment.get("raw_text")
    if isinstance(raw, str) and raw.strip():
        return first_sentence(raw, 200)
    return ""


def build_paraphrase(user_prompt: str, keywords: list[str]) -> str:
    """生成一行转述（U2 用）：要了什么、主题如何，加指针由渲染层拼。"""
    core = one_line(first_sentence(user_prompt, 40))
    if not core:
        core = "（无文本）"
    topic_keywords = _topic_keywords(keywords)
    if topic_keywords:
        conclusion = "主题：" + "、".join(topic_keywords[:3])
    else:
        conclusion = "已处理"
    return f"要求：{core}；结果：{truncate_substring(conclusion, 80)}"


def build_segment_index(segment: dict) -> dict:
    """为单个段构建索引条目（不含 last_touched_turn，由引擎状态维护）。"""
    raw = segment.get("raw_text")
    if not isinstance(raw, str):
        raw = segment_raw_text(segment)
    detail = extract_entities_detail(raw)
    user_msgs = segment.get("user_messages")
    if not isinstance(user_msgs, list) or not user_msgs:
        user_msgs = segment_user_messages(segment)
    raw_keywords = extract_keywords(raw, top_n=12)
    keywords = _dedupe(raw_keywords)[:12]

    entities = _dedupe(specific_entities_from_detail(detail))
    files = _dedupe(detail["paths"])
    functions = _dedupe(detail["identifiers"])
    for unit in get_units(segment):
        if unit.get("type") == "tool_call":
            name = str(unit.get("name") or "").strip()
            if name:
                functions.append(name)
    functions = _dedupe(functions)

    core_sentence = index_core_sentence(segment)
    # 转述用的请求摘句：优先第一条用户消息；没有用户消息时取助手结语首句
    para_prompt = str(user_msgs[0]) if user_msgs else core_sentence
    paraphrase = build_paraphrase(para_prompt, keywords)
    return {
        "seg_id": segment["seg_id"],
        "turn": int(segment["turn"]),
        "entities": entities,
        "keywords": keywords,
        "files": files,
        "functions": functions,
        "topic": "、".join(_topic_keywords(keywords)[:4]),
        "core_sentence": core_sentence,
        "paraphrase": one_line(paraphrase),
    }


def index_line(index_entry: dict, user_level: str = "U1", *, compact: bool = False) -> str:
    """把索引条目渲染成冷索引的一行（L3）。

    user_level:
    - ``U1``：保留请求核心句逐字，其余换指针；
    - ``U2``：一行转述加指针；
    - 其余：只给指针。

    ``compact=True``（引擎装配与估算用，docs/架构与逻辑.md §2.2“渲染要省 token”）：指针写成
    ``〔sNNN〕``；``文件：—``/``函数：—`` 为空时整个字段不输出；U2 转述
    去掉重复的“结果：主题：…”（行首已有“主题：”）。保持签名兼容。
    """
    seg_id = str(index_entry.get("seg_id", ""))
    turn = index_entry.get("turn", 0)
    topic = one_line(index_entry.get("topic") or "—") or "—"
    files = ",".join(index_entry.get("files") or []) or "—"
    funcs = ",".join(index_entry.get("functions") or []) or "—"
    files = one_line(files)
    funcs = one_line(funcs)
    if compact:
        # 取回指针写成 〔sNNN〕（工具名只在【索引】块首说明一次），与摘要块
        # “- 文本〔s001〕”同一写法，放在行尾
        ptr = f"〔{seg_id}〕"
        parts = [f"- {seg_id} | 第{turn}轮 | 主题：{topic}"]
        if files and files != "—":
            parts.append(f"文件：{files}")
        if funcs and funcs != "—":
            parts.append(f"函数：{funcs}")
        if user_level == "U1":
            core = one_line(index_entry.get("core_sentence") or "")
            parts.append(f'请求摘句："{core}"')
        elif user_level == "U2":
            para = one_line(index_entry.get("paraphrase") or "")
            # 行首已有“主题：”，去掉转述里重复的“结果：主题：…”部分
            if "；结果：" in para:
                para = para.split("；结果：")[0]
            parts.append(f"转述：{para}")
        else:
            parts.append("见指针")
        return " | ".join(parts) + ptr
    ptr = f'context_open_segment("{seg_id}")'
    if user_level == "U1":
        core = one_line(index_entry.get("core_sentence") or "")
        user_part = f'请求摘句："{core}" …（其余见 {ptr}）'
    elif user_level == "U2":
        para = one_line(index_entry.get("paraphrase") or "")
        user_part = f"转述：{para}（见 {ptr}）"
    else:
        user_part = f"见 {ptr}"
    return f"- {seg_id} | 第{turn}轮 | 主题：{topic} | 文件：{files} | 函数：{funcs} | {user_part}"
