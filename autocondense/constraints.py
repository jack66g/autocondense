"""常驻约束块管理：只收逐字原文，append-only，作废只打标记不删原文。

条目录入 ``constraints.json``::

    {"next_id": 3, "items": [
        {"id": "c001", "seg_id": "s001", "turn": 1, "text": "必须用 pnpm",
         "kind": "constraint", "active": true,
         "invalidated_reason": null, "superseded_by": null}
    ]}
"""
from __future__ import annotations

import re
from typing import Any

from .assembler import CONSTRAINT_HEADER
from .textutil import extract_entities_detail, extract_keywords, normalize_match, specific_entities
from .tokens import estimate_tokens


def _has_entity(text: str) -> bool:
    """条目是否带编号/数字/路径/标识符等实体（docs/架构与逻辑.md §5.3“超上限时先藏价值低的”）。"""
    detail = extract_entities_detail(text or "")
    return any(detail.get(k) for k in ("paths", "identifiers", "errors", "numbers"))

_NEG_RE = re.compile(r"(不要|不能|不可以|禁止|别再|不用|勿|不得|never|don't|do not|no longer)", re.I)
_SUPERSEDE_CUE_RE = re.compile(
    r"(改成|改为|换成|改用|别再|不要|不再|而不是|不是.{0,12}而是|推翻|取消|作废|替换|revert|instead|no longer)",
    re.I,
)

VALID_KINDS = ("constraint", "correction", "decision", "fact")

# 约束句里的模板词，不拿来判断“是不是同一件事”
_TEMPLATE_KEYWORDS = {
    "记住", "记得", "必须", "务必", "不要", "不能", "不可", "不可以", "禁止", "别再",
    "应该", "应当", "需要", "要求", "一律", "统一", "决定", "采用", "选择", "改用",
    "改成", "改为", "换成", "而不是", "不是", "使用", "只用", "只能用", "不得", "不许",
    "always", "never", "must", "should", "remember", "instead", "use", "do", "not",
}


def _meaningful(kw: set[str]) -> set[str]:
    return {k for k in kw if k not in _TEMPLATE_KEYWORDS}


def _norm_terms(text: str) -> tuple[set[str], set[str]]:
    entities = {normalize_match(e) for e in specific_entities(text)}
    entities.discard("")
    keywords = {str(k).lower() for k in extract_keywords(text, top_n=12)}
    return entities, keywords


def should_supersede(old_text: str, new_text: str) -> bool:
    """判断新约束是否推翻/替换旧约束（保守启发式）。"""
    if not old_text or not new_text or old_text == new_text:
        return False
    old_entities, old_kw = _norm_terms(old_text)
    new_entities, new_kw = _norm_terms(new_text)
    old_kw = _meaningful(old_kw)
    new_kw = _meaningful(new_kw)
    shared_entities = old_entities & new_entities
    shared_kw = old_kw & new_kw
    neg_changed = bool(_NEG_RE.search(old_text)) != bool(_NEG_RE.search(new_text))
    cue = bool(_SUPERSEDE_CUE_RE.search(new_text))
    min_len = max(1, min(len(old_kw), len(new_kw)))
    ratio = len(shared_kw) / min_len if shared_kw else 0.0
    # 1) 共享实体（如端口号 8080）+ 新句带替换/否定线索
    if shared_entities and (cue or neg_changed):
        return True
    # 2) 新句明确带有“改成/别再/而不是/推翻”等替换线索，且与前句共享主题词
    if shared_kw and cue and (len(shared_kw) >= 1 and (ratio >= 0.3 or len(shared_kw) >= 2)):
        return True
    # 3) 否定极性翻转且主题词高度重合（例如“不要修改 docs 目录”→“可以修改 docs 目录”）
    if neg_changed and len(shared_kw) >= 2 and ratio >= 0.5:
        return True
    return False


def render_active_text(items: list[dict]) -> str:
    """按渲染格式拼接生效约束块（不含 fact 条目），用于 token 上限判断。"""
    active = [x for x in items if x.get("active", True) and x.get("kind") != "fact"]
    if not active:
        return ""
    lines = [CONSTRAINT_HEADER] + [f"- {x.get('text', '')}" for x in active if x.get("text")]
    return "\n".join(lines)


def enforce_constraint_limit(
    constraints_data: dict,
    max_tokens: int,
    cjk: float | None = None,
    ascii: float | None = None,
) -> None:
    """超出上限时把条目标作废（不删原文）：先由后述 supersede 处理，仍超则作废
    价值最低的——先淘汰不带编号/数字/路径/标识符的旧约束，再淘汰带实体的；
    同类内从旧到新（改动保持最小，沿用旧的 FIFO 精神）。"""
    items = constraints_data.setdefault("items", [])
    limit = int(max_tokens)
    while True:
        rendered = render_active_text(items)
        if not rendered or estimate_tokens(rendered, cjk=cjk, ascii=ascii) <= limit:
            break
        candidates = [x for x in items if x.get("active", True)]
        if not candidates:
            break
        victim = None
        victim_key = None
        for plain in (True, False):
            for x in candidates:
                if _has_entity(str(x.get("text", ""))) == (not plain):
                    key = (int(x.get("turn", 0) or 0), str(x.get("id", "")))
                    if victim_key is None or key < victim_key:
                        victim = x
                        victim_key = key
            if victim is not None:
                break
        if victim is None:
            victim = candidates[0]
        victim["active"] = False
        victim["invalidated_reason"] = "over_limit"
def add_constraints(
    constraints_data: dict,
    *,
    seg_id: str,
    turn: int,
    raw_items: Any,
    user_text: str,
    max_tokens: int,
    cjk: float | None = None,
    ascii: float | None = None,
) -> int:
    """把抽取出的约束逐字校验后追加进常驻块，返回新追加条数。

    - 只收 ``text`` 是用户消息原文子串的条目，否则剔除；
    - 重复的生效条目跳过；
    - 被新条目推翻/替换的旧条目标记为 inactive（``superseded``），不删除；
    - 超过 token 上限时继续把最旧的生效条目标记 ``over_limit``，不删除原文。
    """
    items = constraints_data.setdefault("items", [])
    next_id = int(constraints_data.get("next_id", 1))
    added = 0
    raw_list = raw_items if isinstance(raw_items, (list, tuple)) else ([] if raw_items is None else [raw_items])
    for raw in raw_list:
        if isinstance(raw, dict):
            text = str(raw.get("text", raw.get("quote", ""))).strip()
            kind = str(raw.get("kind", "constraint")).strip().lower()
        else:
            text = str(raw).strip()
            kind = "constraint"
        if kind == "fact":
            continue  # 事实走 add_facts，不与约束混流
        if not text or text not in user_text:
            continue
        if kind not in VALID_KINDS:
            kind = "constraint"
        duplicate_active = next((x for x in items if x.get("active", True) and x.get("text") == text), None)
        if duplicate_active is not None:
            # append-only：重复条目照样留下，但标作废，不生效也不删除
            dup_id = f"c{next_id:03d}"
            next_id += 1
            items.append(
                {
                    "id": dup_id,
                    "seg_id": seg_id,
                    "turn": int(turn),
                    "text": text,
                    "kind": kind,
                    "active": False,
                    "invalidated_reason": "duplicate",
                    "superseded_by": None,
                    "duplicate_of": duplicate_active.get("id"),
                }
            )
            continue
        cid = f"c{next_id:03d}"
        next_id += 1
        for old in items:
            if old.get("active", True) and should_supersede(str(old.get("text", "")), text):
                old["active"] = False
                old["invalidated_reason"] = "superseded"
                old["superseded_by"] = cid
        items.append(
            {
                "id": cid,
                "seg_id": seg_id,
                "turn": int(turn),
                "text": text,
                "kind": kind,
                "active": True,
                "invalidated_reason": None,
                "superseded_by": None,
            }
        )
        added += 1
    constraints_data["next_id"] = next_id
    enforce_constraint_limit(constraints_data, max_tokens, cjk=cjk, ascii=ascii)
    return added


def active_facts(constraints_data: dict) -> list[dict]:
    """返回仍生效的事实条目（kind=fact，保持插入顺序）。"""
    items = constraints_data.get("items", []) if isinstance(constraints_data, dict) else []
    return [dict(item) for item in items if isinstance(item, dict) and item.get("active", True) and item.get("kind") == "fact"]


def enforce_facts_limit(
    constraints_data: dict,
    max_tokens: int,
    cjk: float | None = None,
    ascii: float | None = None,
) -> None:
    """事实块超上限时按价值从低到高把条目标作废（不删原文），与约束块同一机制、分开计。

    先淘汰不带编号/数字/路径/标识符的事实，再淘汰带实体的；同类内先淘汰
    ``last_touched_turn`` 最旧（久未被提到）的，再按 ``turn``、id 从旧到新。
    """
    items = constraints_data.setdefault("items", [])
    limit = int(max_tokens)

    def evict_key(x: dict) -> tuple:
        return (
            int(x.get("last_touched_turn", x.get("turn", 0)) or 0),
            int(x.get("turn", 0) or 0),
            str(x.get("id", "")),
        )

    while True:
        facts = [x for x in items if x.get("active", True) and x.get("kind") == "fact"]
        if not facts:
            break
        rendered = "\n".join([f"- {x.get('text', '')}" for x in facts if x.get("text")])
        if not rendered or estimate_tokens(rendered, cjk=cjk, ascii=ascii) <= limit:
            break
        victim = None
        victim_key = None
        for plain in (True, False):  # 先淘汰不带实体的，再淘汰带实体的
            for x in facts:
                if not x.get("active", True):
                    continue
                if _has_entity(str(x.get("text", ""))) == (not plain):
                    key = evict_key(x)
                    if victim_key is None or key < victim_key:
                        victim = x
                        victim_key = key
            if victim is not None:
                break
        if victim is None:
            break
        victim["active"] = False
        victim["invalidated_reason"] = "over_limit"
def add_facts(
    constraints_data: dict,
    *,
    seg_id: str,
    turn: int,
    raw_items: Any,
    user_text: str,
    max_tokens: int,
    cjk: float | None = None,
    ascii: float | None = None,
) -> int:
    """把用户事实（逐字校验）追加进事实块，返回新追加条数。

    与约束同一存储（constraints.json），``kind="fact"`` 分开计上限；
    append-only：超限只作废最旧的条目，不删除原文。供大调用返回的事实
    入块使用；规则路径不产生事实条目。
    """
    items = constraints_data.setdefault("items", [])
    next_id = int(constraints_data.get("next_id", 1))
    added = 0
    raw_list = raw_items if isinstance(raw_items, (list, tuple)) else ([] if raw_items is None else [raw_items])
    for raw in raw_list:
        if isinstance(raw, dict):
            text = str(raw.get("text", raw.get("quote", ""))).strip()
        else:
            text = str(raw).strip()
        if not text or text not in user_text:
            continue  # 事实必须逐字摘自用户消息
        duplicate_active = next(
            (x for x in items if x.get("active", True) and x.get("kind") == "fact" and x.get("text") == text),
            None,
        )
        if duplicate_active is not None:
            continue
        cid = f"c{next_id:03d}"
        next_id += 1
        items.append(
            {
                "id": cid,
                "seg_id": seg_id,
                "turn": int(turn),
                "text": text,
                "kind": "fact",
                "active": True,
                "invalidated_reason": None,
                "superseded_by": None,
                "last_touched_turn": int(turn),
            }
        )
        added += 1
    constraints_data["next_id"] = next_id
    enforce_facts_limit(constraints_data, max_tokens, cjk=cjk, ascii=ascii)
    return added
