"""视图装配：确定性渲染约束块、事实块、状态块、摘要块、冷索引、暂停任务恢复卡，并按固定顺序拼装。

压缩事件后的视图顺序（v1.1.0，对应 docs/架构与逻辑.md §2.2 视图与渲染顺序）::

    宿主 system 消息（原样保留）
    → 【常驻约束】（合成 user 消息）
    → 【会话事实】（合成 user 消息，有条目时）
    → 【工作状态】（全量状态块，合成 user 消息）
    → 【暂停任务】恢复卡（有暂停/取消任务时，合成 user 消息）
    → 【会话摘要】（摘要块 blob，合成 user 消息）
    → 【索引】（已并入段的索引行 + 用户原话墓碑行，合成 user 消息）
    → 原文尾部（L0 原文段与提示词相关段，按轮序）
    → 当前提示词（原文，恒在末尾）

合成块一律用 user role（对 Anthropic 也合法），序列化固定、不含时间戳。
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

from .formats import make_user_message
from .indexing import index_line

CONSTRAINT_HEADER = "【常驻约束】"
FACTS_HEADER = "【会话事实】"
INDEX_HEADER = "【索引】"
STATE_HEADER = "【工作状态】"
BLOB_HEADER = "【会话摘要】"

# 摘要块条目 kind → 中文标签（渲染顺序即 blob kinds 的展示顺序）
BLOB_KIND_LABELS = {
    "done": "已完成",
    "wip": "进行中",
    "files": "文件/取值",
    "errors": "错误/修复",
    "decisions": "决策/约束",
    "open": "待办/未决",
}


# ---------------------------------------------------------------------------
# 常驻约束块与会话事实块
# ---------------------------------------------------------------------------

def active_constraints(constraints_data: dict) -> list[dict]:
    """返回仍生效的常驻约束条目（不含事实，保持插入顺序）。"""
    items = constraints_data.get("items", []) if isinstance(constraints_data, dict) else []
    return [
        dict(item)
        for item in items
        if isinstance(item, dict) and item.get("active", True) and item.get("kind") != "fact"
    ]


def _filter_by_source(items: list[dict], exclude_seg_ids: set[str] | None) -> list[dict]:
    """按来源段过滤条目（docs/架构与逻辑.md §4 第 3 步：约束与事实只渲染“来源段已不在视图原文里”的条目）。

    ``exclude_seg_ids``：当前仍在视图原文里的段 id 集合——来源段在其中（原文
    可见）的条目不渲染；None 表示不过滤。来源段不存在的条目（如宿主预置）
    视为“不在原文里”，照常渲染。
    """
    if exclude_seg_ids is None:
        return items
    return [x for x in items if str(x.get("seg_id", "")) not in exclude_seg_ids]


def render_constraints_block(constraints_data: dict | list, exclude_seg_ids: set[str] | None = None) -> str | None:
    """渲染常驻约束块；没有生效条目时返回 None。

    ``exclude_seg_ids``：跳过来源段仍在该集合（视图原文可见）里的条目；
    None 表示不过滤（测试/工具用）。
    """
    if isinstance(constraints_data, dict):
        items = active_constraints(constraints_data)
    else:
        items = [
            x
            for x in (constraints_data or [])
            if isinstance(x, dict) and x.get("active", True) and x.get("kind") != "fact"
        ]
    items = _filter_by_source(items, exclude_seg_ids)
    if not items:
        return None
    lines = [CONSTRAINT_HEADER]
    for item in items:
        text = str(item.get("text", ""))
        if text:
            lines.append(f"- {text}")
    if len(lines) == 1:
        return None
    return "\n".join(lines)


def render_facts_block(constraints_data: dict | list, exclude_seg_ids: set[str] | None = None) -> str | None:
    """渲染会话事实块（kind=fact 的逐字用户事实）；没有生效条目时返回 None。

    ``exclude_seg_ids`` 含义同 ``render_constraints_block``。
    """
    if isinstance(constraints_data, dict):
        from .constraints import active_facts

        items = active_facts(constraints_data)
    else:
        items = [
            x
            for x in (constraints_data or [])
            if isinstance(x, dict) and x.get("active", True) and x.get("kind") == "fact"
        ]
    items = _filter_by_source(items, exclude_seg_ids)
    if not items:
        return None
    lines = [FACTS_HEADER]
    for item in items:
        text = str(item.get("text", ""))
        if text:
            lines.append(f"- {text}")
    if len(lines) == 1:
        return None
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 冷索引（已并入段的索引行）
# ---------------------------------------------------------------------------

def render_l3_line(index_entry: dict, age: int, user_summary_age: int = 20, *, compact: bool = False) -> str:
    """按老化年龄选择 U1/U2 渲染一行冷索引（``compact`` 用紧凑指针与字段）。

    U1 = 用户请求核心句逐字，U2 = 转述；``compact=False`` 为旧版逐行取回指针（仅兼容保留）。
    """
    user_level = "U2" if age >= user_summary_age else "U1"
    return index_line(index_entry, user_level, compact=compact)


INDEX_FOOTER_NOTE = "（〔sNNN〕为来源段，可用 context_open_segment(\"sNNN\") 取回原文）"


def render_index_block(lines: Iterable[str], *, compact_note: bool = True) -> str | None:
    """渲染冷索引块。``compact_note``：块首补一行取回说明（样板只写一次）。"""
    items = [str(line) for line in lines if str(line).strip()]
    if not items:
        return None
    if compact_note:
        return INDEX_HEADER + "\n" + INDEX_FOOTER_NOTE + "\n" + "\n".join(items)
    return INDEX_HEADER + "\n" + "\n".join(items)


# ---------------------------------------------------------------------------
# 摘要块（blob）
# ---------------------------------------------------------------------------

BLOB_FOOTER_NOTE = "（〔sNNN〕为来源段，可用 context_open_segment(\"sNNN\") 取回原文）"


def render_blob_block(items: Iterable[dict]) -> tuple[str, int] | None:
    """把摘要块条目渲染成一块（合成 user 消息），返回 ``(文本, 规则条目数)``。

    - 只渲染 ``status == "keep"`` 且 ``archived`` 为假的条目；
    - 取回工具名只在块首说明一次：每条 ``- 文本〔s001〕``，多来源 ``〔s001,s002〕``；
      不逐条重复工具名、不逐条标“规则”（docs/架构与逻辑.md §2.2“渲染要省 token，样板只写一次”）；
    - 渲染顺序按条目 id（即并入顺序，旧→新），条目内按 kind 分组标签。
    """
    rendered: list[str] = []
    last_label: str | None = None
    rule_count = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        if str(item.get("status", "keep")) != "keep":
            continue
        if item.get("archived"):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        kind = str(item.get("kind", ""))
        label = BLOB_KIND_LABELS.get(kind, kind)
        sources = [str(s) for s in (item.get("source_seg_ids") or []) if str(s).strip()]
        origin = str(item.get("origin", ""))
        if label != last_label:
            rendered.append(f"[{label}]")
            last_label = label
        line = f"- {text}"
        if sources:
            line += "〔" + ",".join(sources) + "〕"
        if origin == "rule":
            rule_count += 1
        rendered.append(line)
    if not rendered:
        return None
    return BLOB_HEADER + "\n" + BLOB_FOOTER_NOTE + "\n" + "\n".join(rendered), rule_count


# ---------------------------------------------------------------------------
# 暂停任务恢复卡
# ---------------------------------------------------------------------------

PAUSED_HEADER = "【暂停任务】"


def render_paused_block(paused_tasks: list[dict] | None) -> str | None:
    """渲染暂停/取消任务的恢复卡（合成块【暂停任务】）。"""
    from .textutil import one_line

    tasks = [t for t in (paused_tasks or []) if isinstance(t, dict)]
    if not tasks:
        return None
    lines = [PAUSED_HEADER]
    for task in tasks:
        title = one_line(task.get("title") or task.get("id") or "未命名任务")[:200]
        status = one_line(task.get("status") or "paused")
        lines.append(f"- 任务：{title}（状态：{status}）")
        goal = one_line(task.get("goal") or "")[:200]
        lines.append(f"  目标：{goal or '（未记录）'}")
        progress = [one_line(str(x))[:120] for x in (task.get("progress") or []) if str(x).strip()]
        lines.append("  进度：" + ("；".join(progress[:5]) if progress else "（无）"))
        next_step = one_line(task.get("next_step") or "")[:200]
        lines.append(f"  下一步：{next_step or '（无）'}")
        files = [str(x) for x in (task.get("files") or []) if str(x).strip()]
        lines.append("  关键文件：" + ("、".join(files[:8]) if files else "（无）"))
        values = [
            f"{vc.get('key', '')}={vc.get('value', '')}"
            for vc in (task.get("value_changes") or [])
            if isinstance(vc, dict) and str(vc.get("key", "")).strip()
        ]
        lines.append("  取值：" + ("；".join(values[:8]) if values else "（无）"))
        refs = [str(x) for x in (task.get("seg_refs") or []) if str(x).strip()]
        ptrs = ", ".join(f'{sid}(context_open_segment("{sid}"))' for sid in refs[:8]) if refs else "（无）"
        lines.append("  可回取段：" + ptrs)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 全量装配
# ---------------------------------------------------------------------------

def assemble_full_view(
    *,
    preamble_messages: list[dict] | None = None,
    constraints_text: str | None = None,
    facts_text: str | None = None,
    state_block_text: str | None = None,
    paused_block_text: str | None = None,
    blob_text: str | None = None,
    index_lines: list[str] | None = None,
    l0_segments: list[dict] | None = None,
    current_prompt_message: dict | None = None,
) -> list[dict]:
    """按固定顺序装配完整视图（返回规范化消息列表，docs/架构与逻辑.md §2.2）。

    顺序：system → 约束 → 事实 → 状态 → 暂停卡 → 摘要块 → 索引行
    → 原文尾部（L0 段，调用方按轮序传入）→ 当前提示词。
    """
    view: list[dict] = []

    # 1. 宿主 system 消息：原样保留（只保留 system 角色的前导消息）
    for msg in preamble_messages or []:
        if isinstance(msg, dict) and msg.get("role") == "system":
            view.append(copy.deepcopy(msg))

    # 2. 常驻约束块
    if constraints_text:
        view.append(make_user_message(constraints_text))

    # 3. 会话事实块
    if facts_text:
        view.append(make_user_message(facts_text))

    # 4. 工作状态块
    if state_block_text:
        view.append(make_user_message(state_block_text))

    # 5. 暂停任务恢复卡（保护类，紧跟状态块）
    if paused_block_text:
        view.append(make_user_message(paused_block_text))

    # 6. 摘要块（会话级整块）
    if blob_text:
        view.append(make_user_message(blob_text))

    # 7. 冷索引（已并入段一行 + 用户原话墓碑行）
    index_text = render_index_block(index_lines or [])
    if index_text:
        view.append(make_user_message(index_text))

    # 8. 原文尾部（L0 段：尾部窗口 + 提示词相关段；调用方按轮序传入）
    for seg in l0_segments or []:
        for msg in seg.get("messages", []):
            view.append(copy.deepcopy(msg))

    # 9. 当前用户提示词原文
    if current_prompt_message is not None:
        view.append(copy.deepcopy(current_prompt_message))

    return view
