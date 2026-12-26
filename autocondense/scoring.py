"""段关联度打分（字面版，不调模型）。

信号与权重初值（对应 docs/架构与逻辑.md §3）：
- 实体命中 0.45（路径/标识符/报错码/任务名精确匹配）
- 待办关联 0.25（任务板未完成项提到该段的文件或实体）
- 关键词重合 0.15（提示词主题词被该段覆盖的比例）
- 文件血缘 0.15（提示词点名的文件该段改过；与实体命中取大、不重复计）
只做字面打分，没有向量相似度（回取也只有 BM25 字面检索）。

续接类提示词不算关联度（返回 0，由引擎继承上一轮保留集）。
"""
from __future__ import annotations

from typing import Any, Iterable

from .classify import PROMPT_CONTINUE, expand_prompt
from .textutil import (
    entities_hit,
    extract_entities_detail,
    extract_keywords,
    keyword_overlap,
    normalize_match,
    specific_entities,
)

WEIGHT_ENTITY = 0.45
WEIGHT_TASK = 0.25
WEIGHT_KEYWORD = 0.15
WEIGHT_FILE = 0.15

_DONE_STATUSES = {"done", "completed", "complete", "finished", "closed", "resolved"}
_ABANDONED_STATUSES = {"abandoned", "canceled", "cancelled", "dropped", "skipped", "wontfix"}
_CLOSED_STATUSES = _DONE_STATUSES | _ABANDONED_STATUSES


def normalize_status(status: Any) -> str:
    """规范化任务状态字符串。"""
    return str(status or "").strip().lower()


def is_closed_status(status: Any) -> bool:
    """完成或放弃都算收尾。"""
    return normalize_status(status) in _CLOSED_STATUSES


def _segment_text(segment: dict) -> str:
    raw = segment.get("raw_text")
    if raw:
        return str(raw)
    if segment.get("text"):
        return str(segment["text"])
    if segment.get("user_prompt"):
        return str(segment["user_prompt"])
    return ""


def _normalize_entity(entity: str) -> str:
    s = normalize_match(entity)
    while s.startswith("./"):
        s = s[2:]
    return s


def _normalize_paths(paths: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        s = normalize_match(p)
        while s.startswith("./"):
            s = s[2:]
        if s:
            out.append(s)
    return out


def _segment_entities(segment: dict) -> list[str]:
    """返回该段的强实体（过滤掉项目名/泛词）。"""
    if "entities" in segment and segment.get("entities") is not None:
        out: list[str] = []
        seen: set[str] = set()
        for ent in segment.get("entities") or []:
            for strong in specific_entities(str(ent)):
                key = strong.lower()
                if strong and key not in seen:
                    seen.add(key)
                    out.append(strong)
        return out
    return specific_entities(_segment_text(segment))


def _segment_files(segment: dict) -> list[str]:
    if "files" in segment and segment.get("files") is not None:
        return [str(f) for f in segment.get("files") or [] if str(f).strip()]
    return extract_entities_detail(_segment_text(segment))["paths"]


def _segment_keywords(segment: dict) -> list[str]:
    if "keywords" in segment and segment.get("keywords") is not None:
        return [str(k) for k in segment.get("keywords") or [] if str(k).strip()]
    return extract_keywords(_segment_text(segment), top_n=20)


def _path_matches(prompt_files: Iterable[str], segment_files: Iterable[str]) -> bool:
    """提示词文件与该段文件是否指同一文件（路径感知）。

    - 全等：命中；
    - 一方是另一方按段对齐的路径后缀：命中（src/app.py ↔ backend/src/app.py；
      也覆盖裸文件名 app.py ↔ src/app.py 的有意设计）；
    - 不同目录下的同名文件（conf/app_a/config.yaml ↔ conf/app_b/config.yaml）
      不再按 basename 判命中——裸文件名对带目录路径的匹配只能经由"裸的一侧
      是另一侧的路径后缀"这条规则，强度与旧行为一致。
    """
    seg_files = _normalize_paths(segment_files)
    if not seg_files:
        return False
    for pf in prompt_files:
        norm = _normalize_paths([pf])
        p = norm[0] if norm else ""
        if not p:
            continue
        for s in seg_files:
            if p == s:
                return True
            if p.endswith("/" + s) or s.endswith("/" + p):
                return True
    return False


def task_board_hit(segment: dict, task_board: list[dict] | None) -> bool:
    """任务板里的未完成项是否提到该段的文件或实体（或该段提到未完成任务）。

    实体来自路径感知的抽取：带目录路径不再额外吐出裸文件名，因此
    conf/app_a/config.yaml 的段不会被提到 conf/app_b/config.yaml 的任务板
    条目误命中；路径后缀回指（src/app.py 子串出现在 backend/src/app.py 里）
    与裸文件名回指保持原行为。
    """
    if not task_board:
        return False
    text = _segment_text(segment)
    seg_norm = text.casefold()
    seg_entities = {_normalize_entity(e) for e in _segment_entities(segment)}
    seg_entities |= set(_normalize_paths(_segment_files(segment)))
    seg_entities.discard("")
    for task in task_board:
        if not isinstance(task, dict):
            continue
        if is_closed_status(task.get("status")):
            continue
        task_id = str(task.get("id") or "").strip()
        title = str(task.get("title") or "").strip()
        desc = str(task.get("description") or "").strip()
        task_text = " ".join(x for x in (task_id, title, desc) if x)
        task_norm = task_text.casefold()
        # 任务提到段的实体/文件
        for ent in seg_entities:
            if ent and ent in task_norm:
                return True
        # 段里提到未完成任务的 id/title
        if task_id and task_id.casefold() in seg_norm:
            return True
        if len(title) >= 2 and title.casefold() in seg_norm:
            return True
    return False


def score_segment(
    prompt: str,
    segment: dict,
    *,
    task_board: list[dict] | None = None,
    state: dict | None = None,
    prompt_class: str = "new_topic",
    expanded_prompt: str | None = None,
) -> dict:
    """计算提示词与一个段的关联度，返回分值与信号明细。

    返回::

        {"score": float, "entity_hit": bool, "file_hit": bool,
         "keyword_overlap": float, "keyword_hits": [str], "task_board_hit": bool}
    """
    empty = {
        "score": 0.0,
        "entity_hit": False,
        "file_hit": False,
        "keyword_overlap": 0.0,
        "keyword_hits": [],
        "task_board_hit": False,
    }
    if prompt_class == PROMPT_CONTINUE:
        return empty
    expanded = expanded_prompt if expanded_prompt is not None else expand_prompt(prompt or "", state)
    prompt_entities = {_normalize_entity(e) for e in specific_entities(expanded)}
    prompt_entities.discard("")
    prompt_files = extract_entities_detail(expanded)["paths"]
    prompt_keywords = extract_keywords(expanded, top_n=20)

    seg_entities = {_normalize_entity(e) for e in _segment_entities(segment)}
    seg_entities.discard("")
    seg_files = _segment_files(segment)
    seg_keywords = _segment_keywords(segment)

    entity_hit = entities_hit(prompt_entities, seg_entities)
    file_hit = _path_matches(prompt_files, seg_files)
    overlap = keyword_overlap(prompt_keywords, seg_keywords)
    keyword_hits = sorted(
        {str(k).lower() for k in prompt_keywords} & {str(k).lower() for k in seg_keywords}
    )
    task_hit = task_board_hit(segment, task_board)

    # 文件血缘与实体命中取大，不重复计
    entity_file_score = max(
        WEIGHT_ENTITY if entity_hit else 0.0,
        WEIGHT_FILE if file_hit else 0.0,
    )
    score = entity_file_score + (WEIGHT_TASK if task_hit else 0.0) + WEIGHT_KEYWORD * overlap
    score = round(min(1.0, max(0.0, score)), 6)
    return {
        "score": score,
        "entity_hit": entity_hit,
        "file_hit": file_hit,
        "keyword_overlap": round(float(overlap), 6),
        "keyword_hits": keyword_hits,
        "task_board_hit": task_hit,
    }


def mentioned_tasks(segment: dict, task_board: list[dict] | None) -> list[dict]:
    """返回段内提到了的任务板条目（按 id 或 title 在段文本中出现）。"""
    if not task_board:
        return []
    text = _segment_text(segment).casefold()
    mentioned: list[dict] = []
    for task in task_board:
        if not isinstance(task, dict):
            continue
        task_id = str(task.get("id") or "").strip()
        title = str(task.get("title") or "").strip()
        hit = False
        if task_id and task_id.casefold() in text:
            hit = True
        if len(title) >= 2 and title.casefold() in text:
            hit = True
        if hit:
            mentioned.append(task)
    return mentioned


def judge_by_task_board(segment: dict, task_board: list[dict] | None) -> str | None:
    """按任务板判定收尾状态；段内没有提到任何任务条目时返回 None（交给规则摘要器）。"""
    mentioned = mentioned_tasks(segment, task_board)
    if not mentioned:
        return None
    closed_count = 0
    for task in mentioned:
        if is_closed_status(task.get("status")):
            closed_count += 1
    if closed_count == len(mentioned):
        return "done"
    if closed_count > 0:
        return "partial"
    return "open"
