"""任务状态、虚拟提示词、打断事件与恢复卡辅助逻辑（纯规则、确定性）。

- 活跃任务来自 task_board 未完成项 + 工作状态，用来在无新用户提示词（自主长跑）时
  构造虚拟查询 active_query。
- 新用户提示词进来时识别 task_event：continue / new_task / redirect / pause /
  cancel / resume / ""。
- 暂停/取消/被取代任务记录进 session 的 task_state；旧段可被压缩成摘要，并由
  【暂停任务】恢复卡保留标题/目标/进度/下一步/文件/取值/可回取段引用。
"""
from __future__ import annotations

import copy
from typing import Any, Iterable

from .textutil import extract_keywords, extract_paths, normalize_match, specific_entities

PAUSE_WORDS = (
    "先停", "停一下", "暂停", "等一下", "等下", "先等等", "先缓", "暂缓",
    "先别做", "先放一放", "先放着", "pause", "hold on", "wait a bit",
)
CANCEL_WORDS = (
    "不做了", "不用做了", "别做了", "取消", "放弃", "算了", "终止", "停止任务",
    "stop", "cancel", "abort", "forget it", "drop it",
)
REDIRECT_CUES = (
    "改成", "改为", "换成", "换个", "换一个", "换任务", "改做", "改方向",
    "换个方向", "换个任务", "重新开始", "instead", "switch to", "change to",
)
REDIRECT_EXPLICIT = (
    "换个任务", "换一个任务", "换个方向", "改做", "改方向", "重新开始",
    "换个话题", "switch task", "new direction",
)
RESUME_CUES = (
    "回到", "回去", "恢复", "继续做", "接着做", "继续刚才", "继续之前",
    "继续那个", "继续上台", "继续任务", "resume", "back to", "continue with",
)

FINISHED_STATUSES = {
    "done", "completed", "complete", "finished", "closed", "resolved",
    "abandoned", "cancelled", "canceled", "dropped", "skipped", "wontfix",
}
PAUSED_STATUSES = {"paused", "interrupted", "suspended", "on_hold", "hold"}


def normalize_status(status: Any) -> str:
    return str(status or "").strip().lower()


def is_finished_status(status: Any) -> bool:
    return normalize_status(status) in FINISHED_STATUSES


def is_paused_status(status: Any) -> bool:
    return normalize_status(status) in PAUSED_STATUSES


def normalize_board(task_board: Any) -> list[dict] | None:
    """规范化 task_board 为 dict 列表；None 表示未提供。"""
    if task_board is None:
        return None
    out: list[dict] = []
    if not isinstance(task_board, (list, tuple)):
        return out
    for item in task_board:
        if not isinstance(item, dict):
            continue
        rec = dict(item)
        rec["id"] = str(item.get("id") or item.get("title") or "")
        rec["title"] = str(item.get("title") or rec["id"])
        rec["status"] = str(item.get("status") or "").strip()
        out.append(rec)
    return out


def board_transitions(prev_board: list[dict] | None, curr_board: list[dict] | None) -> list[dict]:
    """检测任务条目从非完成 → 完成/放弃 的迁移。"""
    if prev_board is None or curr_board is None:
        return []
    prev_map: dict[str, dict] = {}
    for item in prev_board:
        key = str(item.get("id") or item.get("title") or "")
        if key:
            prev_map[key] = item
    out: list[dict] = []
    for item in curr_board:
        key = str(item.get("id") or item.get("title") or "")
        if not key or key not in prev_map:
            continue
        prev_status = prev_map[key].get("status")
        if not is_finished_status(prev_status) and is_finished_status(item.get("status")):
            out.append(dict(item))
    return out


def task_state_default() -> dict:
    return {"active": [], "paused": [], "superseded": []}


def normalize_task_record(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raw = {}
    def _list_str(v: Any) -> list[str]:
        if v is None:
            return []
        if isinstance(v, str):
            v = [v]
        if not isinstance(v, (list, tuple)):
            v = [v]
        out: list[str] = []
        for x in v:
            s = str(x).strip()
            if s and s not in out:
                out.append(s)
        return out

    values = raw.get("value_changes") or raw.get("values") or []
    vc: list[dict] = []
    if isinstance(values, dict):
        values = [{"key": k, "value": v} for k, v in values.items()]
    if isinstance(values, (list, tuple)):
        for v in values:
            if isinstance(v, dict) and str(v.get("key", "")).strip():
                vc.append({"key": str(v.get("key")).strip(), "value": str(v.get("value", "")).strip()})
            elif isinstance(v, (list, tuple)) and len(v) >= 2:
                vc.append({"key": str(v[0]).strip(), "value": str(v[1]).strip()})
    return {
        "id": str(raw.get("id") or raw.get("title") or "").strip(),
        "title": str(raw.get("title") or raw.get("id") or "").strip(),
        "status": str(raw.get("status") or "active").strip(),
        "goal": str(raw.get("goal") or raw.get("description") or raw.get("title") or "").strip(),
        "progress": _list_str(raw.get("progress") or raw.get("task_progress")),
        "next_step": str(raw.get("next_step") or "").strip(),
        "files": _list_str(raw.get("files")),
        "entities": _list_str(raw.get("entities")),
        "value_changes": vc,
        "seg_refs": _list_str(raw.get("seg_refs")),
        "created_turn": int(raw.get("created_turn", 0) or 0),
        "paused_turn": raw.get("paused_turn"),
        "engine_override": bool(raw.get("engine_override", False)),
    }


def normalize_task_state(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raw = {}
    return {
        "active": [normalize_task_record(x) for x in (raw.get("active") or []) if isinstance(x, dict)],
        "paused": [normalize_task_record(x) for x in (raw.get("paused") or []) if isinstance(x, dict)],
        "superseded": [normalize_task_record(x) for x in (raw.get("superseded") or []) if isinstance(x, dict)],
    }


def _record_from_prompt(prompt: str, current_turn: int, status: str = "active") -> dict:
    text = str(prompt or "").strip()
    title = text.split("。")[0].split("\n")[0].strip() or f"任务{current_turn}"
    if len(title) > 80:
        title = title[:80]
    return normalize_task_record(
        {
            "id": f"task-{current_turn}",
            "title": title,
            "status": status,
            "goal": text[:200],
            "created_turn": current_turn,
            "files": extract_paths(text),
            "entities": specific_entities(text),
            "engine_override": True,
        }
    )


def record_from_board_item(item: dict, current_turn: int, state_current: dict | None = None) -> dict:
    rec = normalize_task_record(
        {
            "id": item.get("id") or item.get("title") or "",
            "title": item.get("title") or item.get("id") or "",
            "status": item.get("status") or "active",
            "goal": item.get("goal") or item.get("description") or item.get("title") or "",
            "progress": item.get("progress") or [],
            "next_step": item.get("next_step") or "",
            "files": item.get("files") or [],
            "entities": item.get("entities") or [],
            "value_changes": item.get("value_changes") or [],
            "created_turn": current_turn,
        }
    )
    text = " ".join(x for x in (rec["title"], rec["goal"]) if x)
    rec["files"] = _merge(rec["files"], extract_paths(text))
    rec["entities"] = _merge(rec["entities"], specific_entities(text))
    if isinstance(state_current, dict):
        if not rec["next_step"]:
            rec["next_step"] = str(state_current.get("next_step") or "")
        rec["value_changes"] = _merge_value_changes(rec["value_changes"], state_current.get("value_changes") or [])
    return rec


def _merge(a: list[str], b: Iterable[str]) -> list[str]:
    out = list(a)
    for x in b or []:
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return out


def _merge_value_changes(a: list[dict], b: Iterable[Any]) -> list[dict]:
    out = [dict(x) for x in a]
    keys = {str(x.get("key", "")).casefold() for x in out}
    for item in b or []:
        if isinstance(item, dict) and str(item.get("key", "")).strip():
            k = str(item.get("key")).strip()
            if k.casefold() not in keys:
                out.append({"key": k, "value": str(item.get("value", "")).strip()})
                keys.add(k.casefold())
    return out


def _meaningful_keywords(text: str, top_n: int) -> set[str]:
    out: set[str] = set()
    for kw in extract_keywords(text, top_n=top_n):
        k = str(kw).lower()
        if not k:
            continue
        if any("\u4e00" <= ch <= "\u9fff" for ch in k) or len(k) >= 4:
            out.add(k)
    return out


def _task_keyword_match(task: dict, text: str) -> bool:
    task_text = " ".join(
        [str(task.get("title") or ""), str(task.get("goal") or ""), " ".join(task.get("entities") or []), " ".join(task.get("files") or [])]
    )
    task_kw = _meaningful_keywords(task_text, 16)
    text_kw = _meaningful_keywords(text, 20)
    if not task_kw or not text_kw:
        return False
    return len(task_kw & text_kw) >= 2


def task_matches_prompt(task: dict, prompt: str) -> bool:
    prompt_cf = str(prompt or "").casefold()
    if not prompt_cf.strip():
        return False
    title = str(task.get("title") or "").casefold()
    tid = str(task.get("id") or "").casefold()
    if len(title) >= 2 and title in prompt_cf:
        return True
    if len(tid) >= 2 and tid in prompt_cf:
        return True
    prompt_entities = {normalize_match(e) for e in specific_entities(prompt)}
    prompt_files = {normalize_match(p) for p in extract_paths(prompt)}
    prompt_entities |= prompt_files
    for e in list(task.get("entities") or []) + list(task.get("files") or []):
        ne = normalize_match(e)
        if ne and ne in prompt_entities:
            return True
    if _task_keyword_match(task, prompt):
        return True
    return False


def task_matches_segment(task: dict, seg: dict) -> bool:
    text = str(seg.get("raw_text") or "").casefold()
    if not text:
        return False
    title = str(task.get("title") or "").casefold()
    tid = str(task.get("id") or "").casefold()
    if len(title) >= 2 and title in text:
        return True
    if len(tid) >= 2 and tid in text:
        return True
    for e in list(task.get("entities") or []) + list(task.get("files") or []):
        ne = normalize_match(e)
        if ne and ne in text:
            return True
    if _task_keyword_match(task, text):
        return True
    return False


def update_task_refs(task_state: dict, segments: list[dict]) -> None:
    for bucket in ("active", "paused", "superseded"):
        for task in task_state.get(bucket, []):
            refs: list[str] = []
            matched_segments: list[dict] = []
            for seg in segments:
                if task_matches_segment(task, seg):
                    sid = str(seg["seg_id"])
                    if sid not in refs:
                        refs.append(sid)
                    matched_segments.append(seg)
            # 保留已有引用里仍然有效的段，合并新匹配
            for sid in task.get("seg_refs") or []:
                if sid not in refs and any(str(s["seg_id"]) == sid for s in segments):
                    refs.append(str(sid))
            task["seg_refs"] = refs
            # 从关联段补齐关键文件/实体，便于恢复卡展示
            files = list(task.get("files") or [])
            entities = list(task.get("entities") or [])
            for seg in matched_segments[:6]:
                raw = str(seg.get("raw_text") or "")
                files = _merge(files, extract_paths(raw))
                entities = _merge(entities, specific_entities(raw))
            task["files"] = files[:20]
            task["entities"] = entities[:30]


def reconcile_task_state(
    task_state: dict,
    task_board: list[dict] | None,
    current_turn: int,
    state_current: dict | None = None,
    add_new: bool = True,
    migrations: list[dict] | None = None,
    removed_finished: list[dict] | None = None,
) -> dict:
    """把 host task_board 合并进引擎自己的 task_state（保留 pause/resume 覆盖）。

    ``migrations``：可选输出参数——由任务板（而非引擎事件）引起的桶迁移列表，
    每项 ``{"task": <记录副本>, "from": "active"|"paused", "to": "paused"|"active"}``，
    只记录 active↔paused 且该记录没有 ``engine_override`` 的迁移（§场景 B：
    宿主已切板时，事件识别要能从迁移补出 pause / resume）。``removed_finished``：
    可选输出参数——因任务板标记完成而被移出引擎记录的任务（供调用方把其引用的
    ``partial`` 段收尾为 done）。
    """
    task_state = normalize_task_state(task_state)
    if task_board is None:
        return task_state
    board = normalize_board(task_board) or []
    board_by_id = {str(x.get("id") or x.get("title") or ""): x for x in board}
    known_ids: set[str] = set()
    new_active: list[dict] = []
    new_paused: list[dict] = []
    new_superseded: list[dict] = []
    for bucket, dest in (("active", new_active), ("paused", new_paused), ("superseded", new_superseded)):
        for rec in task_state.get(bucket, []):
            key = str(rec.get("id") or rec.get("title") or "")
            known_ids.add(key)
            item = board_by_id.get(key)
            if item is not None:
                if is_finished_status(item.get("status")):
                    # host 任务已完成/放弃：不再作为活跃/暂停/被取代任务
                    if removed_finished is not None:
                        removed_finished.append(copy.deepcopy(rec))
                    continue
                if not rec.get("engine_override"):
                    p_status = is_paused_status(item.get("status"))
                    if bucket == "active" and p_status:
                        rec["status"] = "paused"
                        rec["paused_turn"] = current_turn
                        new_paused.append(rec)
                        if migrations is not None:
                            migrations.append({"task": copy.deepcopy(rec), "from": "active", "to": "paused"})
                        continue
                    if bucket == "paused" and not p_status:
                        rec["status"] = item.get("status") or "active"
                        rec["paused_turn"] = None
                        new_active.append(rec)
                        if migrations is not None:
                            migrations.append({"task": copy.deepcopy(rec), "from": "paused", "to": "active"})
                        continue
                    rec["status"] = str(item.get("status") or rec.get("status") or "active")
                # 更新标题/目标等展示信息
                if item.get("title"):
                    rec["title"] = str(item.get("title"))
                if item.get("goal") or item.get("description"):
                    rec["goal"] = str(item.get("goal") or item.get("description"))
            dest.append(rec)
    # 新出现在 board 的未完成任务
    if add_new:
        for item in board:
            key = str(item.get("id") or item.get("title") or "")
            if not key or key in known_ids or is_finished_status(item.get("status")):
                continue
            rec = record_from_board_item(item, current_turn, state_current)
            if is_paused_status(item.get("status")):
                rec["status"] = "paused"
                rec["paused_turn"] = current_turn
                new_paused.append(rec)
            else:
                new_active.append(rec)
    return {"active": new_active, "paused": new_paused, "superseded": new_superseded}


def _contains_word(text_cf: str, words: Iterable[str]) -> bool:
    return any(w and w.casefold() in text_cf for w in words)


def detect_task_event(prompt: str, prompt_class: str, task_state: dict) -> str:
    """新用户提示词进来时的任务事件（规则版，不调模型）。"""
    text = str(prompt or "").strip()
    if not text:
        return ""
    cf = text.casefold()
    active = task_state.get("active", [])
    paused = task_state.get("paused", [])
    # 没有真正的活跃/暂停任务（普通多轮会话不传 task_board）：不产生任何 task_event
    if not active and not paused:
        return ""
    if not active:
        # 只有 paused 时仅允许回指/恢复；其他词（暂停/取消/改向/新任务）不生效
        paused_match = any(task_matches_prompt(t, text) for t in paused)
        if paused_match or _contains_word(cf, RESUME_CUES):
            return "resume"
        return ""
    if _contains_word(cf, CANCEL_WORDS):
        return "cancel"
    if _contains_word(cf, PAUSE_WORDS):
        return "pause"
    active_match = any(task_matches_prompt(t, text) for t in active)
    if paused:
        paused_match = any(task_matches_prompt(t, text) for t in paused)
        if paused_match:
            return "resume"
        if not active_match and _contains_word(cf, RESUME_CUES):
            return "resume"
    explicit_redirect = _contains_word(cf, REDIRECT_EXPLICIT)
    if _contains_word(cf, REDIRECT_CUES):
        if explicit_redirect or not active_match:
            return "redirect"
    if active_match:
        return "continue"
    if prompt_class == "new_topic":
        return "new_task"
    return "continue"


def apply_task_event(
    task_state: dict,
    event: str,
    *,
    prompt: str,
    prompt_class: str,
    current_turn: int,
    task_board: list[dict] | None,
    state_current: dict | None,
    segments: list[dict],
) -> dict:
    """根据 task_event 更新 task_state；返回受影响段集合与当前活跃任务。"""
    task_state = normalize_task_state(task_state)
    active = list(task_state["active"])
    paused = list(task_state["paused"])
    superseded = list(task_state["superseded"])
    paused_seg_ids: set[str] = set()
    superseded_seg_ids: set[str] = set()
    resumed_seg_ids: set[str] = set()

    # 普通多轮会话（没有传 task_board）：不创建任务、不触发任何打断/恢复
    if task_board is None:
        return {
            "task_state": task_state,
            "paused_seg_ids": paused_seg_ids,
            "superseded_seg_ids": superseded_seg_ids,
            "resumed_seg_ids": resumed_seg_ids,
            "active_task": dict(active[0]) if active else None,
        }
    board_items = normalize_board(task_board) or []
    board_has_unfinished = any(not is_finished_status(item.get("status")) for item in board_items)
    if not active and not paused and not board_has_unfinished:
        return {
            "task_state": task_state,
            "paused_seg_ids": paused_seg_ids,
            "superseded_seg_ids": superseded_seg_ids,
            "resumed_seg_ids": resumed_seg_ids,
            "active_task": None,
        }

    def seg_ids_for(task: dict) -> set[str]:
        ids: set[str] = set()
        for seg in segments:
            if task_matches_segment(task, seg):
                ids.add(str(seg["seg_id"]))
        for sid in task.get("seg_refs") or []:
            ids.add(str(sid))
        return ids

    if event in ("pause", "cancel", "new_task", "redirect"):
        for rec in active:
            # 用当前工作状态补齐旧任务的下一步/取值（此时状态仍属于旧任务）
            if isinstance(state_current, dict):
                if not rec.get("next_step"):
                    rec["next_step"] = str(state_current.get("next_step") or "")
                rec["value_changes"] = _merge_value_changes(
                    rec.get("value_changes") or [], state_current.get("value_changes") or []
                )
            ids = seg_ids_for(rec)
            if event == "redirect":
                rec["status"] = "superseded"
                rec["paused_turn"] = current_turn
                rec["engine_override"] = True
                superseded.append(rec)
                superseded_seg_ids |= ids
            else:
                rec["status"] = "abandoned" if event == "cancel" else "paused"
                rec["paused_turn"] = current_turn
                rec["engine_override"] = True
                paused.append(rec)
                paused_seg_ids |= ids
        active = []
        if event in ("new_task", "redirect"):
            excluded = {str(r.get("id")) for r in paused + superseded if r.get("id")}
            excluded |= {str(r.get("title")) for r in paused + superseded if r.get("title")}
            board = normalize_board(task_board) or []
            candidates = [
                item
                for item in board
                if not is_finished_status(item.get("status"))
                and not is_paused_status(item.get("status"))
                and str(item.get("id") or item.get("title") or "") not in excluded
                and str(item.get("title") or "") not in excluded
            ]
            # 优先匹配本次提示词的新任务条目；否则若只有一个候选用它；否则用提示词创建
            matching = [item for item in candidates if task_matches_prompt(record_from_board_item(item, current_turn, None), prompt)]
            if matching:
                chosen = matching
            elif len(candidates) == 1:
                chosen = candidates
            elif candidates:
                chosen = candidates[:1]
            else:
                chosen = []
            if chosen:
                for item in chosen:
                    active.append(record_from_board_item(item, current_turn, None))
            elif prompt.strip() and board_items and (event == "redirect" or board_has_unfinished or paused or superseded):
                # host 显式传入 task_board（含未完成项/旧任务被中断），新任务尚未上板时用提示词建活跃任务
                active.append(_record_from_prompt(prompt, current_turn))
    elif event == "resume":
        if paused:
            matching = [r for r in paused if task_matches_prompt(r, prompt)]
            if not matching:
                # 只有“回到刚才/恢复”等泛回指时，恢复最近暂停的任务
                if _contains_word(prompt.casefold(), RESUME_CUES):
                    matching = [max(paused, key=lambda r: int(r.get("paused_turn") or 0))]
            for rec in matching:
                if rec in paused:
                    paused.remove(rec)
                rec["status"] = "active"
                rec["paused_turn"] = None
                rec["engine_override"] = True
                active.insert(0, rec)
                resumed_seg_ids |= seg_ids_for(rec)
    elif event == "continue":
        # 活跃任务链只在已有记录或 task_board 未完成项上延续，不凭 prompt 新建
        pass

    task_state = {"active": active, "paused": paused, "superseded": superseded}
    update_task_refs(task_state, segments)
    # 把当前段关联到活跃任务（若文字/实体匹配）
    active_task = dict(active[0]) if active else None
    return {
        "task_state": task_state,
        "paused_seg_ids": paused_seg_ids,
        "superseded_seg_ids": superseded_seg_ids,
        "resumed_seg_ids": resumed_seg_ids,
        "active_task": active_task,
    }


def build_active_query(task_state: dict, state_current: dict | None, include_state: bool = True) -> str:
    """把活跃任务 + 工作状态拼成虚拟提示词文本。"""
    parts: list[str] = []
    for rec in task_state.get("active", []) if isinstance(task_state, dict) else []:
        for key in ("title", "id", "goal", "next_step"):
            val = str(rec.get(key) or "").strip()
            if val:
                parts.append(val)
        for item in rec.get("progress") or []:
            parts.append(str(item))
        for item in rec.get("files") or []:
            parts.append(str(item))
        for item in rec.get("entities") or []:
            parts.append(str(item))
        for vc in rec.get("value_changes") or []:
            parts.append(f"{vc.get('key', '')}={vc.get('value', '')}")
    if include_state and isinstance(state_current, dict):
        for key in ("goal", "next_step"):
            val = str(state_current.get(key) or "").strip()
            if val:
                parts.append(val)
        for item in state_current.get("entities") or []:
            parts.append(str(item))
        for vc in state_current.get("value_changes") or []:
            if isinstance(vc, dict):
                parts.append(f"{vc.get('key', '')}={vc.get('value', '')}")
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        p = str(p).strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return "\n".join(out)
