"""工作状态：结构化字段、增量合并与确定性渲染。

字段（对应 docs/架构与逻辑.md §12.2）：
- goal            目标
- task_progress   任务进度，列表 [{"task": str, "status": str}]
- next_step       下一步
- value_changes   取值变化，列表 [{"key": str, "value": str}]
- open_questions  未决问题，列表 [str]
- entities        实体表（供提示词扩展使用，列表 [str]）

状态只做增量：``merge_delta`` 在原状态上合并，不整篇重写。
各列表字段都有硬上限（超限淘汰最旧的），防止长会话无上限累积拖慢每轮装配。
"""
from __future__ import annotations

import math
from typing import Any

from .tokens import count_cjk_chars, estimate_tokens

# 列表字段的硬上限（模块级常量；超限淘汰最旧的条目，保留最新的）
MAX_OPEN_QUESTIONS = 200
MAX_VALUE_CHANGES = 300
MAX_TASK_PROGRESS = 300
MAX_ENTITIES = 200


def default_state() -> dict:
    """返回空工作状态。"""
    return {
        "goal": "",
        "task_progress": [],
        "next_step": "",
        "value_changes": [],
        "open_questions": [],
        "entities": [],
    }


def _str_list(items: Any) -> list[str]:
    if items is None:
        return []
    if isinstance(items, str):
        items = [items]
    if not isinstance(items, (list, tuple)):
        items = [items]
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item).strip() if item is not None else ""
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _task_list(items: Any) -> list[dict]:
    if items is None:
        return []
    if isinstance(items, dict):
        items = [items]
    if not isinstance(items, (list, tuple)):
        return []
    out: list[dict] = []
    for item in items:
        if isinstance(item, dict):
            task = str(item.get("task", item.get("title", item.get("item", "")))).strip()
            status = str(item.get("status", "")).strip()
            if task or status:
                out.append({"task": task, "status": status})
        elif item is not None:
            s = str(item).strip()
            if s:
                out.append({"task": s, "status": ""})
    return out


def _value_list(items: Any) -> list[dict]:
    if items is None:
        return []
    if isinstance(items, dict):
        items = [{"key": k, "value": v} for k, v in items.items()]
    if not isinstance(items, (list, tuple)):
        return []
    out: list[dict] = []
    for item in items:
        if isinstance(item, dict):
            key = str(item.get("key", item.get("name", ""))).strip()
            value = str(item.get("value", "")).strip()
            if key:
                out.append({"key": key, "value": value})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append({"key": str(item[0]).strip(), "value": str(item[1]).strip()})
    return out


def normalize_state(raw: Any) -> dict:
    """把任意来源的状态规范化为固定字段与类型。"""
    if not isinstance(raw, dict):
        raw = {}
    task_progress = raw.get("task_progress")
    if task_progress is None:
        task_progress = raw.get("tasks")
    value_changes = raw.get("value_changes")
    if value_changes is None:
        value_changes = raw.get("values")
    open_questions = raw.get("open_questions")
    if open_questions is None:
        open_questions = raw.get("questions")
    return {
        "goal": str(raw.get("goal") or "").strip(),
        "task_progress": _task_list(task_progress),
        "next_step": str(raw.get("next_step") or "").strip(),
        "value_changes": _value_list(value_changes),
        "open_questions": _str_list(open_questions),
        "entities": _str_list(raw.get("entities")),
    }


def normalize_delta(raw: Any) -> dict:
    """把状态增量规范化为固定字段（空增量为全空结构）。"""
    return normalize_state(raw)


def _cap_list_head(items: list, cap: int) -> None:
    """就地淘汰列表最旧的条目，使长度不超过 ``cap``（保留最新的尾部）。"""
    overflow = len(items) - cap
    if overflow > 0:
        del items[:overflow]


def merge_delta(prev_state: Any, delta: Any) -> dict:
    """把增量合并进已有状态，返回新的状态副本（不修改入参）。

    各列表字段有硬上限（``MAX_*`` 常量）：超限淘汰最旧的条目；同 key 的
    进度/取值按原位置更新，不新增条目。成员判断用集合，整体 O(每轮增量 + 列表上限)。
    """
    # normalize_state 本身就产出全新的列表/字典结构（字符串不可变），
    # 已是足够深的副本，无需再 deepcopy
    state = normalize_state(prev_state)
    d = normalize_delta(delta)
    if d["goal"]:
        state["goal"] = d["goal"]
    if d["next_step"]:
        state["next_step"] = d["next_step"]
    if d["task_progress"]:
        index = {item["task"].casefold(): idx for idx, item in enumerate(state["task_progress"])}
        for item in d["task_progress"]:
            key = item["task"].casefold()
            idx = index.get(key)
            if idx is None:
                state["task_progress"].append(dict(item))
                index[key] = len(state["task_progress"]) - 1
            else:
                state["task_progress"][idx] = dict(item)
        _cap_list_head(state["task_progress"], MAX_TASK_PROGRESS)
    if d["value_changes"]:
        index = {item["key"].casefold(): idx for idx, item in enumerate(state["value_changes"])}
        for item in d["value_changes"]:
            key = item["key"].casefold()
            idx = index.get(key)
            if idx is None:
                state["value_changes"].append(dict(item))
                index[key] = len(state["value_changes"]) - 1
            else:
                state["value_changes"][idx] = dict(item)
        _cap_list_head(state["value_changes"], MAX_VALUE_CHANGES)
    if d["open_questions"]:
        seen = set(state["open_questions"])
        for q in d["open_questions"]:
            if q not in seen:
                state["open_questions"].append(q)
                seen.add(q)
        _cap_list_head(state["open_questions"], MAX_OPEN_QUESTIONS)
    if d["entities"]:
        seen = set(state["entities"])
        for ent in d["entities"]:
            if ent not in seen:
                state["entities"].append(ent)
                seen.add(ent)
        _cap_list_head(state["entities"], MAX_ENTITIES)
    return state


def format_state_fields(state: Any) -> list[str]:
    """把状态渲染成固定结构的文本行（不含标题），供全量块与测试复用。"""
    st = normalize_state(state)
    lines: list[str] = []
    lines.append("目标：" + (st["goal"] or "（未记录）"))
    lines.append("任务进度：")
    if st["task_progress"]:
        for item in st["task_progress"]:
            lines.append(f"- {item['task']}" + (f"：{item['status']}" if item["status"] else ""))
    else:
        lines.append("- （无）")
    lines.append("下一步：" + (st["next_step"] or "（无）"))
    lines.append("取值变化：")
    if st["value_changes"]:
        for item in st["value_changes"]:
            lines.append(f"- {item['key']}：{item['value']}")
    else:
        lines.append("- （无）")
    lines.append("未决问题：")
    if st["open_questions"]:
        for q in st["open_questions"]:
            lines.append(f"- {q}")
    else:
        lines.append("- （无）")
    return lines


def _entry_line_counts(lines: list[str]) -> tuple[list[int], list[int], list[int]]:
    """每条条目行的（CJK 字符数, 其他字符数, 前缀累计），供 O(1) 区间求和。

    估算口径逐字符线性可加，任意区间条目的精确 token 数可由前缀和 O(1) 组合。
    """
    cjk_counts: list[int] = []
    other_counts: list[int] = []
    prefix_c = [0]
    prefix_o = [0]
    for line in lines:
        c = count_cjk_chars(line)
        o = len(line) - c
        cjk_counts.append(c)
        other_counts.append(o)
        prefix_c.append(prefix_c[-1] + c)
        prefix_o.append(prefix_o[-1] + o)
    return cjk_counts, other_counts, (prefix_c, prefix_o)


def _render_state_limited(
    st: dict,
    max_tokens: int,
    cjk: float | None,
    ascii: float | None,
    keep_recent: bool,
) -> str:
    """确定性裁剪渲染：每条条目的 token 成本只算一次，一次算出保留条数（O(n)）。

    - ``keep_recent=False``（``render_state_block``）：丢最新、保留最旧前缀；
    - ``keep_recent=True``（``keep_recent`` 版本）：丢最旧、保留最新后缀。
    裁剪优先级两者一致：未决问题 → 取值变化 → 任务进度 → 目标折半 →
    下一步折半 → 逐字符截断（至少保留 1 个字符）。
    """
    limit = max(1, int(max_tokens))
    cjk_ratio = 1.0 if cjk is None else float(cjk)
    ascii_ratio = 0.25 if ascii is None else float(ascii)

    def pick(seq: list, k: int) -> list:
        if k <= 0:
            return []
        return seq[:k] if not keep_recent else seq[len(seq) - k :]

    goal = st["goal"]
    next_step = st["next_step"]
    t_lines = [f"- {x['task']}" + (f"：{x['status']}" if x["status"] else "") for x in st["task_progress"]]
    c_lines = [f"- {x['key']}：{x['value']}" for x in st["value_changes"]]
    q_lines = [f"- {q}" for q in st["open_questions"]]
    t_pre = _entry_line_counts(t_lines)[2]
    c_pre = _entry_line_counts(c_lines)[2]
    q_pre = _entry_line_counts(q_lines)[2]

    _fixed_cache: dict[tuple, tuple[int, int, int]] = {}

    def fixed_parts(goal: str, next_step: str, nt: int, nc: int, nq: int) -> tuple[int, int, int]:
        """固定行（标题/标签/占位行）的（CJK 数, 其他数, 行数），按占位行组合缓存。"""
        key = (goal, next_step, nt > 0, nc > 0, nq > 0)
        hit = _fixed_cache.get(key)
        if hit is None:
            lines = [
                "【工作状态】",
                "目标：" + (goal or "（未记录）"),
                "任务进度：",
            ]
            if nt <= 0:
                lines.append("- （无）")
            lines.append("下一步：" + (next_step or "（无）"))
            lines.append("取值变化：")
            if nc <= 0:
                lines.append("- （无）")
            lines.append("未决问题：")
            if nq <= 0:
                lines.append("- （无）")
            c = sum(count_cjk_chars(line) for line in lines)
            o = sum(len(line) for line in lines) - c
            hit = (c, o, len(lines))
            _fixed_cache[key] = hit
        return hit

    def est(nt: int, nc: int, nq: int, goal: str, next_step: str) -> int:
        fc, fo, n_fixed = fixed_parts(goal, next_step, nt, nc, nq)

        def seg(pre: tuple[list[int], list[int]], k: int) -> tuple[int, int]:
            pc, po = pre
            n = len(pc) - 1
            if n <= 0 or k <= 0:
                return 0, 0
            k = min(k, n)
            if not keep_recent:
                return pc[k], po[k]
            return pc[n] - pc[n - k], po[n] - po[n - k]

        tc, to = seg(t_pre, nt)
        cc, co = seg(c_pre, nc)
        qc, qo = seg(q_pre, nq)
        total_c = fc + tc + cc + qc
        total_o = fo + to + co + qo + max(0, n_fixed + nt + nc + nq - 1)  # 换行符
        return int(math.ceil(total_c * cjk_ratio + total_o * ascii_ratio))

    def fit(nt: int, nc: int, nq: int, goal: str, next_step: str) -> bool:
        return est(nt, nc, nq, goal, next_step) <= limit

    def max_fit(pred, n: int) -> int:
        lo, hi = 0, n
        if not pred(0):
            return 0
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if pred(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    nt_full, nc_full, nq_full = len(t_lines), len(c_lines), len(q_lines)
    # fit 的参数顺序是 (nt, nc, nq)：未决问题最优先裁（一次算出保留条数；
    # 放得下就整段保留，与逐条 pop 的口径一致）
    nq = max_fit(lambda k: fit(nt_full, nc_full, k, goal, next_step), nq_full)
    if fit(nt_full, nc_full, nq, goal, next_step):
        # 未决问题裁到 nq 就够了：取值变化/任务进度整段保留
        nc, nt = nc_full, nt_full
    else:
        # 未决问题全丢仍超：裁取值变化
        nc = max_fit(lambda k: fit(nt_full, k, 0, goal, next_step), nc_full)
        if fit(nt_full, nc, 0, goal, next_step):
            nt = nt_full
        else:
            # 取值变化全丢仍超：裁任务进度
            nt = max_fit(lambda k: fit(k, 0, 0, goal, next_step), nt_full)
    # 条目裁完仍超：目标折半 → 下一步折半
    while not fit(0, 0, 0, goal, next_step) and len(goal) > 4:
        goal = goal[: max(4, len(goal) // 2)]
    while not fit(0, 0, 0, goal, next_step) and len(next_step) > 4:
        next_step = next_step[: max(4, len(next_step) // 2)]

    kept_t = pick(t_lines, nt)
    kept_c = pick(c_lines, nc)
    kept_q = pick(q_lines, nq)
    lines = (
        ["【工作状态】", "目标：" + (goal or "（未记录）"), "任务进度："]
        + (kept_t or ["- （无）"])
        + ["下一步：" + (next_step or "（无）"), "取值变化："]
        + (kept_c or ["- （无）"])
        + ["未决问题："]
        + (kept_q or ["- （无）"])
    )
    text = "\n".join(lines)
    if estimate_tokens(text, cjk=cjk, ascii=ascii) > limit:
        # 极端小上限：二分找不超过上限的最长前缀（至少保留 1 个字符）
        lo, hi = 1, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if estimate_tokens(text[:mid], cjk=cjk, ascii=ascii) <= limit:
                lo = mid
            else:
                hi = mid - 1
        text = text[:lo]
    return text


def _render_state_full(st: dict) -> str:
    """无上限的全量渲染（与 ``format_state_fields`` 同一结构）。"""
    t_lines = [f"- {x['task']}" + (f"：{x['status']}" if x["status"] else "") for x in st["task_progress"]]
    c_lines = [f"- {x['key']}：{x['value']}" for x in st["value_changes"]]
    q_lines = [f"- {q}" for q in st["open_questions"]]
    return "\n".join(
        ["【工作状态】", "目标：" + (st["goal"] or "（未记录）"), "任务进度："]
        + (t_lines or ["- （无）"])
        + ["下一步：" + (st["next_step"] or "（无）"), "取值变化："]
        + (c_lines or ["- （无）"])
        + ["未决问题："]
        + (q_lines or ["- （无）"])
    )


def render_state_block(
    state: Any,
    max_tokens: int | None = None,
    cjk: float | None = None,
    ascii: float | None = None,
) -> str:
    """渲染全量工作状态块（``【工作状态】``），超过 max_tokens 时确定性裁剪。

    裁剪丢最新条目、保留最旧前缀；优先级：未决问题 → 取值变化 → 任务进度 →
    目标折半 → 下一步折半 → 逐字符截断。每条条目的 token 成本只算一次、
    一次算出保留条数，总复杂度 O(n)。
    """
    st = normalize_state(state)
    if max_tokens is None:
        return _render_state_full(st)
    return _render_state_limited(st, max_tokens, cjk, ascii, keep_recent=False)


def render_state_block_keep_recent(
    state: Any,
    max_tokens: int,
    cjk: float | None = None,
    ascii: float | None = None,
) -> str:
    """渲染全量工作状态块，超 max_tokens 时优先丢最旧条目（保留最近条目）。

    与 ``render_state_block``（默认丢最新条目）相对：硬水位最后手段阶梯用它按
    比例缩状态块——最近的工作进展通常比旧条目更有价值。裁剪顺序对齐
    ``render_state_block`` 的优先级（未决问题 → 取值变化 → 任务进度），只是改为
    从最旧端丢：questions 队首 → changes 队首 → tasks 队首 → goal 折半 →
    next_step 折半 → 逐字符截断（保证不超过上限）。确定性，无 LLM 也可用。
    """
    st = normalize_state(state)
    return _render_state_limited(st, max_tokens, cjk, ascii, keep_recent=True)


def render_delta_block(turn: int, seg_id: str, delta: Any) -> str:
    """渲染一条状态增量（``【状态增量】``），几行文本、确定性。"""
    d = normalize_delta(delta)
    lines = [f"【状态增量】第{turn}轮（{seg_id}）"]
    if d["goal"]:
        lines.append("目标：" + d["goal"])
    if d["task_progress"]:
        lines.append(
            "任务进度：" + "；".join(
                item["task"] + (f"：{item['status']}" if item["status"] else "")
                for item in d["task_progress"]
            )
        )
    if d["next_step"]:
        lines.append("下一步：" + d["next_step"])
    if d["value_changes"]:
        lines.append("取值变化：" + "；".join(f"{item['key']}：{item['value']}" for item in d["value_changes"]))
    if d["open_questions"]:
        lines.append("未决问题：" + "；".join(d["open_questions"]))
    if len(lines) == 1:
        lines.append("（无更新）")
    return "\n".join(lines)
