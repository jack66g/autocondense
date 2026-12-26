"""摘要生成与校验：RuleSummarizer（离线确定性）与规则并入/兜底辅助。

按段调模型的整段摘要实现已随 v1.1.0 的一次大调用契约退役（由
``autocondense.summary_job.HTTPSummaryRunner`` 取代）；本模块保留：

- ``RuleSummarizer``：收尾判定 / 约束抽取 / 状态增量的规则实现（确定性）；
- ``rule_fold_items`` / ``rule_fold_backfill_item`` / ``rule_fact_clauses``：
  规则并入与失败兜底的条目抽取（docs/架构与逻辑.md §7）；
- ``SummaryRunnerError``：摘要任务执行的错误类别（§8 / §10）。

摘要 schema（不可变，只从原文生成一次）::

    {
      "seg_id": "s001",
      "turn": 1,
      "conclusion": [str],          # 结论要点
      "reusable_details": [str],    # 可复用细节（逐字摘录：标识符/取值/路径/报错）
      "decisions": [str],           # 决策与理由
      "pitfalls": [str],            # 坑、失败尝试、报错
      "user_messages": [str],       # 用户消息全部逐字收录
      "entities": [str],            # 实体
      "keywords": [str],            # 关键词
      "remaining_work": [str],      # 部分收尾段的剩余工作（可空）
    }

``user_messages`` 中的每一条都必须在原段文本里逐字出现；否则校验失败并被剔除。
"""
from __future__ import annotations

import json
import re
from typing import Any

from .scoring import mentioned_tasks, judge_by_task_board
from .indexing import index_core_sentence
from .segmenter import get_units, segment_raw_text, segment_user_messages, segment_user_text
from .state import normalize_delta, normalize_state
from .textutil import (
    extract_entities,
    extract_entities_detail,
    extract_keywords,
    first_sentence,
    one_line,
    split_sentences,
    truncate_substring,
)
from .tokens import estimate_tokens


class SummarizerError(RuntimeError):
    """摘要器调用失败。"""


class SummaryRunnerError(RuntimeError):
    """摘要任务执行失败（宿主 summary_runner 抛出，或引擎包装底层错误）。

    ``kind`` 取值：``timeout`` / ``http`` / ``auth`` / ``quota`` / ``truncated`` /
    ``parse`` / ``bad_response``；引擎按 kind 决定重试与降级路径（docs/架构与逻辑.md §8）——
    ``auth`` 与 ``quota``（额度或余额用尽）都记为“模型不可用”，本会话后续
    直接走规则，不再发请求。

    ``detail`` 是可选的诊断线索（默认空）：解析失败时带原始响应的前一段与
    长度，截断时带 ``finish_reason`` 与长度（docs/架构与逻辑.md §8）。``str(exc)``
    把它压成一行接在消息后面；``detail`` 不参与 ``==`` 比较，宿主与评测只用于排查。
    """

    def __init__(self, kind: str = "http", message: str = "", detail: str = "") -> None:
        self.kind = str(kind or "http")
        if self.kind not in (
            "timeout",
            "http",
            "auth",
            "quota",
            "truncated",
            "parse",
            "bad_response",
        ):
            self.kind = "http"
        self.message = str(message or "")
        self.detail = str(detail or "")
        super().__init__(f"[{self.kind}] {self.message}" if self.message else f"[{self.kind}]")

    def __str__(self) -> str:
        base = f"[{self.kind}] {self.message}" if self.message else f"[{self.kind}]"
        # 压成一行：换行与连续空白折叠，避免多行响应把日志与 last_error 冲乱
        flat = " ".join(self.detail.split())
        return f"{base} | {flat}" if flat else base


# 写作规则里的必需字段（remaining_work 可空，但总是补齐）
SUMMARY_REQUIRED_KEYS = (
    "conclusion",
    "reusable_details",
    "decisions",
    "pitfalls",
    "user_messages",
    "entities",
    "keywords",
)


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, (list, tuple)):
        value = [value]
    out: list[str] = []
    for item in value:
        if item is None:
            continue
        if isinstance(item, dict):
            text = item.get("text")
            if text is None:
                text = item.get("quote", item.get("content", item.get("conclusion", "")))
            s = str(text).strip() if text is not None else ""
        else:
            s = str(item).strip()
        if s and s not in out:
            out.append(s)
    return out


def validate_summary(summary: Any, segment: dict) -> list[str]:
    """校验摘要是否符合 schema 与逐字约束，返回错误列表（空表示通过）。"""
    errors: list[str] = []
    if not isinstance(summary, dict):
        return ["摘要必须是 dict"]
    for key in SUMMARY_REQUIRED_KEYS:
        if key not in summary:
            errors.append(f"缺少字段: {key}")
        elif not isinstance(summary.get(key), list):
            errors.append(f"字段必须是列表: {key}")
    actual_users = segment_user_messages(segment)
    user_source = "\n".join(actual_users) if actual_users else segment_raw_text(segment)
    raw_text = segment_raw_text(segment)
    raw_quotes = summary.get("user_messages") if isinstance(summary.get("user_messages"), list) else []
    for quote in raw_quotes:
        q = str(quote)
        if q not in user_source or q not in raw_text:
            errors.append(f"用户原话不在原文中: {q[:60]}")
    present = {str(q) for q in raw_quotes}
    for msg in actual_users:
        if msg and msg not in present:
            errors.append(f"缺少用户消息原文: {msg[:60]}")
    return errors


def sanitize_summary(
    raw: Any,
    segment: dict,
    max_tokens: int | None = None,
    cjk: float | None = None,
    ascii: float | None = None,
) -> dict:
    """把任意摘要器输出规范化为固定 schema；剔除编造的用户原话并补齐原文。"""
    data = raw if isinstance(raw, dict) else {}

    def pick(*keys: str) -> Any:
        for key in keys:
            if key in data and data[key] is not None:
                return data[key]
        return None

    actual_users = segment_user_messages(segment)
    raw_text = segment_raw_text(segment)
    user_source = "\n".join(actual_users) if actual_users else raw_text

    raw_users = _as_str_list(pick("user_messages", "user_quotes", "user_verbatim", "用户原话", "用户消息"))
    kept_users: list[str] = []
    for quote in raw_users:
        # 只保留原文逐字出现的；编造的直接剔除
        if quote and quote in user_source and quote in raw_text:
            if quote not in kept_users:
                kept_users.append(quote)
    for msg in actual_users:
        if msg and msg not in kept_users:
            kept_users.append(msg)

    summary = {
        "seg_id": str(segment.get("seg_id", data.get("seg_id", ""))),
        "turn": int(segment.get("turn", data.get("turn", 0)) or 0),
        "conclusion": _as_str_list(pick("conclusion", "conclusions", "结论")),
        "reusable_details": _as_str_list(pick("reusable_details", "details", "可复用细节")),
        "decisions": _as_str_list(pick("decisions", "决策")),
        "pitfalls": _as_str_list(pick("pitfalls", "坑")),
        "user_messages": kept_users,
        "entities": _as_str_list(pick("entities", "实体")),
        "keywords": _as_str_list(pick("keywords", "关键词")),
        "remaining_work": _as_str_list(pick("remaining_work", "剩余工作")),
    }
    if not summary["conclusion"]:
        if actual_users:
            summary["conclusion"] = [one_line(first_sentence(actual_users[0], 160))]
        else:
            summary["conclusion"] = [f"第{summary['turn']}轮处理记录"]
    if max_tokens is not None:
        summary = trim_summary(summary, int(max_tokens), cjk=cjk, ascii=ascii)
    return summary


def summary_tokens(summary: dict, cjk: float | None = None, ascii: float | None = None) -> int:
    """摘要的 token 估算（序列化后估算）。"""
    return estimate_tokens(json.dumps(summary, ensure_ascii=False, sort_keys=True), cjk=cjk, ascii=ascii)


def trim_summary(
    summary: dict,
    max_tokens: int,
    cjk: float | None = None,
    ascii: float | None = None,
) -> dict:
    """超体积上限时按“最不重要先裁”顺序 pop 尾部；始终保留 user_messages 原文。

    顺序：keywords → entities → remaining_work → pitfalls → decisions →
    conclusion → reusable_details（排前的细节最后才动）。若只剩 user_messages
    仍超限则停止（允许超过，不删用户原话）。
    """
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in summary.items()}
    trimmable = ["keywords", "entities", "remaining_work", "pitfalls", "decisions", "conclusion", "reusable_details"]
    while summary_tokens(out, cjk=cjk, ascii=ascii) > max_tokens:
        victim = None
        for key in trimmable:
            if out.get(key):
                victim = key
                break
        if victim is None:
            break
        out[victim].pop()
    return out


# ---------------------------------------------------------------------------
# 规则摘要器
# ---------------------------------------------------------------------------

_DECISION_RE = re.compile(
    r"(决定|采用|选用|选择|改为|改成|换成|改用|就用|使用|统一用|统一|而不是|不用|定下来|方案|"
    r"decide|decided|use .{0,20} instead|instead of|switch to)",
    re.I,
)
_PITFALL_RE = re.compile(
    r"(报错|错误|失败|异常|坑|不行|无法|超时|冲突|bug|error|exception|traceback|failed|failure|"
    r"修复|fix|broken|broken)",
    re.I,
)
# 文件/工具输出里的“要求类”句子也进 reusable_details（不依赖用户消息）
# 强要求线索优先于宽线索（默认/要求/规范/约束/保持）排前。
_REQUIREMENT_STRONG_RE = re.compile(
    r"(只查|只读|只写|只做|只保留|唯一|必须|不要|不能|别碰|别改|不写|不碰|不改|直接写入|"
    r"<=|>=|≤|≥|禁止|只能|只允许)",
    re.I,
)
_REQUIREMENT_BROAD_RE = re.compile(r"(默认|要求|规范|约束|保持)", re.I)
_CONSTRAINT_CUE_RE = re.compile(
    r"(必须|不要|不能|不可以|禁止|别再|勿|应该|应当|务必|记住|记得|"
    r"要求(?:你|我们|大家|必须|用|使用|不要|不能|所有|全部|一律|只)|只能用|不许|不得|只许|"
    r"一律|不用|改用|改成|改为|换成|决定|采用|选择|就用|统一|而不是|不是.{0,12}而是|"
    r"别碰|别动|别改|不要动|不用改|不写|不碰|不改|只做|只查|只读|只用|只保留|唯一|直接写入|保持|"
    r"按.{0,20}(?:来|做|改|办|执行|处理)|"
    r"always|never|must|don't|do not|should|remember|instead of|use .{0,20} instead|make sure)",
    re.I,
)
_MAX_CONSTRAINT_SENTENCE = 300
_CORRECTION_RE = re.compile(r"(改成|改为|换成|改用|纠正|错了|别再|应该是|而不是|不是.{0,12}而是|不要再|revert|instead of)", re.I)
_DECISION_KIND_RE = re.compile(r"(决定|采用|选择|就用|统一|定为|方案|结论|decided|decision|use .{0,20} instead)", re.I)
_PENDING_RE = re.compile(r"(未完成|还没完成|尚未完成|待办|todo|pending|remaining work|to be continued)", re.I)
_NEXT_STEP_RE = re.compile(r"(下一步|接下来|然后|待办|todo|next step|next,|还需要|需要继续|继续)", re.I)


def _snippet_around(text: str, markers: list[str], max_len: int = 280) -> str:
    """在 text 中围绕第一个 marker 截取子串（保证仍是原文子串）。"""
    if len(text) <= max_len:
        return text
    pos = -1
    for marker in markers:
        if not marker:
            continue
        idx = text.find(marker)
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    if pos < 0:
        return text[:max_len]
    start = max(0, pos - max_len // 3)
    end = min(len(text), start + max_len)
    start = max(0, end - max_len)
    return text[start:end]


def _decision_sentences(sentences: list[str]) -> list[str]:
    out: list[str] = []
    for sent in sentences:
        if _DECISION_RE.search(sent):
            snip = _snippet_around(sent, ["决定", "采用", "选择", "改为", "改成", "而不是", "instead"])
            if snip and snip not in out:
                out.append(snip)
    return out


def _pitfall_sentences(sentences: list[str]) -> list[str]:
    out: list[str] = []
    for sent in sentences:
        if _PITFALL_RE.search(sent):
            snip = _snippet_around(sent, ["报错", "错误", "失败", "异常", "坑", "Error", "error", "Exception", "Traceback"])
            if snip and snip not in out:
                out.append(snip)
    return out


class RuleSummarizer:
    """离线、确定性的规则摘要器：同一输入永远得到同一输出。"""

    def __init__(self, max_details: int = 20) -> None:
        self.max_details = max(1, int(max_details))

    # -- 摘要 --------------------------------------------------------------
    def summarize_segment(self, segment: dict) -> dict:
        raw = segment_raw_text(segment)
        user_msgs = segment_user_messages(segment)
        units = get_units(segment)
        assistant_texts = [str(u.get("text", "")) for u in units if u.get("type") == "assistant_text" and str(u.get("text", "")).strip()]
        sentences = split_sentences(raw)

        # 结论：优先取最后一条助手文本的首句；否则用户请求首句
        conclusion: list[str] = []
        if assistant_texts:
            last_a = assistant_texts[-1]
            first = first_sentence(last_a, 220)
            if first:
                conclusion.append(first)
        if not conclusion and user_msgs:
            first = first_sentence(user_msgs[-1], 220)
            if first:
                conclusion.append(first)
        if not conclusion:
            conclusion.append(f"第{segment.get('turn', 0)}轮处理记录")

        # 可复用细节：优先收集要求类线索句（强线索在宽线索前），最多 8 条置前；
        # 再收其余含实体/等号/冒号句，补到 max_details（默认 20）条。
        details: list[str] = []
        used_sentences: set[str] = set()
        req_cap = min(8, self.max_details)

        def _requirement_snippet(sent: str, match: re.Match) -> str:
            if len(sent) <= 300:
                return sent.strip()
            cue_start, cue_end = match.start(), match.end()
            start = max(0, cue_start - 100)
            if cue_end > start + 300:
                start = max(0, cue_end - 300)
            start = min(start, len(sent) - 300)
            return sent[start : start + 300].strip()

        def _collect_requirement(pattern: re.Pattern, limit: int) -> None:
            for sent in sentences:
                if len(details) >= limit:
                    break
                if sent in used_sentences:
                    continue
                match = pattern.search(sent)
                if not match:
                    continue
                snip = _requirement_snippet(sent, match)
                used_sentences.add(sent)
                if snip and snip not in details:
                    details.append(snip)

        # 强要求线索在前，宽线索在后，各按原文出现顺序
        _collect_requirement(_REQUIREMENT_STRONG_RE, req_cap)
        _collect_requirement(_REQUIREMENT_BROAD_RE, req_cap)

        for sent in sentences:
            if len(details) >= self.max_details:
                break
            if sent in used_sentences:
                continue
            detail = extract_entities_detail(sent)
            has_entity = any(detail[k] for k in ("paths", "identifiers", "errors", "numbers"))
            if not has_entity and "=" not in sent and "：" not in sent and ":" not in sent:
                continue
            if len(sent) > 300:
                markers = []
                for kind in ("paths", "identifiers", "errors", "numbers"):
                    markers.extend(str(x) for x in detail[kind])
                markers.extend(["=", "：", ":"])
                snip = _snippet_around(sent, markers, max_len=300)
            else:
                snip = sent.strip()
            if snip and snip not in details:
                details.append(snip)

        decisions = _decision_sentences(sentences)[:10]
        pitfalls = _pitfall_sentences(sentences)[:10]

        # 用户消息全部逐字收录（含“ok”“继续”这类短消息）
        user_messages = [str(m) for m in user_msgs]

        entities = extract_entities(raw)
        keywords = extract_keywords(raw, top_n=12)

        remaining: list[str] = []
        if segment.get("close_status") == "partial" or segment.get("task_board"):
            mentioned = mentioned_tasks(segment, segment.get("task_board"))
            for task in mentioned:
                status = str(task.get("status") or "").strip().lower()
                if status and status not in {"done", "completed", "finished", "closed", "abandoned", "cancelled", "canceled", "dropped"}:
                    title = str(task.get("title") or task.get("id") or "").strip()
                    if title and title not in remaining:
                        remaining.append(title)
        if segment.get("close_status") == "partial" and not remaining and assistant_texts:
            for sent in reversed(split_sentences(assistant_texts[-1])):
                if _PENDING_RE.search(sent) or _NEXT_STEP_RE.search(sent):
                    remaining.append(truncate_substring(sent, 200))
                    if remaining:
                        break
        remaining = [one_line(x) for x in remaining][:5]

        return {
            "seg_id": str(segment.get("seg_id", "")),
            "turn": int(segment.get("turn", 0) or 0),
            "conclusion": conclusion,
            "reusable_details": details,
            "decisions": decisions,
            "pitfalls": pitfalls,
            "user_messages": user_messages,
            "entities": entities,
            "keywords": keywords,
            "remaining_work": remaining,
        }

    # -- 收尾判定 ----------------------------------------------------------
    def judge_closed(self, segment: dict, task_board: list[dict] | None = None) -> str:
        if task_board:
            by_board = judge_by_task_board(segment, task_board)
            if by_board is not None:
                return by_board
        units = get_units(segment)
        has_output = any(u.get("type") in ("assistant_text", "tool_call", "tool_result") for u in units)
        if not has_output:
            return "open"
        assistant_texts = [str(u.get("text", "")) for u in units if u.get("type") == "assistant_text" and str(u.get("text", "")).strip()]
        if assistant_texts and _PENDING_RE.search(assistant_texts[-1]):
            return "partial"
        return "done"

    # -- 状态增量 ----------------------------------------------------------
    def state_delta(self, segment: dict, prev_state: dict | None) -> dict:
        prev = normalize_state(prev_state)
        user_msgs = segment_user_messages(segment)
        user_prompt = str(user_msgs[-1]) if user_msgs else str(segment.get("user_prompt") or segment_user_text(segment) or "")
        units = get_units(segment)
        assistant_texts = [str(u.get("text", "")) for u in units if u.get("type") == "assistant_text" and str(u.get("text", "")).strip()]
        delta = {
            "goal": "",
            "task_progress": [],
            "next_step": "",
            "value_changes": [],
            "open_questions": [],
            "entities": [],
        }
        prompt_class = segment.get("prompt_class")
        core = one_line(first_sentence(user_prompt, 160))
        if core and (not prev["goal"] or prompt_class == "new_topic"):
            delta["goal"] = core

        mentioned = mentioned_tasks(segment, segment.get("task_board"))
        if mentioned:
            delta["task_progress"] = [
                {
                    "task": str(t.get("title") or t.get("id") or "").strip(),
                    "status": str(t.get("status") or "").strip(),
                }
                for t in mentioned
                if str(t.get("title") or t.get("id") or "").strip()
            ]

        next_step = ""
        if assistant_texts:
            for sent in reversed(split_sentences(assistant_texts[-1])):
                if _NEXT_STEP_RE.search(sent):
                    next_step = one_line(truncate_substring(sent, 160))
                    break
        if not next_step and segment.get("close_status") == "partial":
            mentioned_unfinished = [
                t for t in mentioned
                if str(t.get("status") or "").strip().lower()
                not in {"done", "completed", "finished", "closed", "abandoned", "cancelled", "canceled", "dropped"}
            ]
            if mentioned_unfinished:
                next_step = "继续：" + str(mentioned_unfinished[0].get("title") or mentioned_unfinished[0].get("id") or "")
            elif assistant_texts:
                for sent in reversed(split_sentences(assistant_texts[-1])):
                    if _PENDING_RE.search(sent):
                        next_step = one_line(truncate_substring(sent, 160))
                        break
        delta["next_step"] = next_step

        delta["value_changes"] = _extract_value_changes(user_prompt, assistant_texts)
        delta["open_questions"] = _extract_open_questions(user_prompt, assistant_texts)
        delta["entities"] = extract_entities(segment_raw_text(segment))[:80]
        return normalize_delta(delta)

    # -- 常驻约束抽取 ------------------------------------------------------
    def extract_constraints(self, segment: dict) -> list[dict]:
        results: list[dict] = []
        seen: set[str] = set()
        for user_msg in segment_user_messages(segment):
            for sent in split_sentences(user_msg):
                raw_sent = sent.strip()
                if not raw_sent or raw_sent in seen:
                    continue
                m = _CONSTRAINT_CUE_RE.search(raw_sent)
                if not m:
                    continue
                text = raw_sent
                if len(text) > _MAX_CONSTRAINT_SENTENCE:
                    # 超长句子只取包含线索词的片段子串（≤300 字），保持逐字
                    cue_start, cue_end = m.start(), m.end()
                    start = max(0, cue_start - 100)
                    if cue_end > start + _MAX_CONSTRAINT_SENTENCE:
                        start = max(0, cue_end - _MAX_CONSTRAINT_SENTENCE)
                    start = min(start, len(raw_sent) - _MAX_CONSTRAINT_SENTENCE)
                    text = raw_sent[start : start + _MAX_CONSTRAINT_SENTENCE].strip()
                    if not _CONSTRAINT_CUE_RE.search(text):
                        text = raw_sent[cue_start : cue_start + _MAX_CONSTRAINT_SENTENCE].strip()
                if not text or text in seen:
                    continue
                # 只收逐字子串
                if text not in user_msg:
                    continue
                if _CORRECTION_RE.search(text):
                    kind = "correction"
                elif _DECISION_KIND_RE.search(text):
                    kind = "decision"
                else:
                    kind = "constraint"
                seen.add(text)
                results.append({"text": text, "kind": kind})
                if len(results) >= 20:
                    return results
        return results


def _extract_value_changes(user_prompt: str, assistant_texts: list[str]) -> list[dict]:
    texts = [user_prompt] + assistant_texts
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(key: str, value: str) -> None:
        key = key.strip().strip("，,。.")
        value = value.strip().strip("，,。.;；\"'`")
        if not key or not value or len(key) > 30 or len(value) > 60:
            return
        pair = (key.casefold(), value)
        if pair in seen:
            return
        seen.add(pair)
        out.append({"key": key, "value": value})

    assign_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]{0,30})\s*=\s*([^\s，,。;；\"'`]{1,60})")
    change_re = re.compile(
        r"(端口号?|端口|path|文件|版本|version|参数|变量|配置|endpoint|timeout|limit|模式|mode|host|url)"
        r"\s*(?:改为|改成|设为|设置为|更新为|调整为|是|为|[:：])\s*([^\s，,。;；]{1,60})",
        re.I,
    )
    port_re = re.compile(r"(?:使用|用|默认|改成|设为)\s*([0-9A-Za-z_./:\\-]{2,60})\s*(?:端口号?|端口)")
    port_val_re = re.compile(r"(端口号?)\s*([0-9]{2,5})\b")
    use_port_re = re.compile(r"(?:使用|用)\s*([0-9]{2,5})\s*端口")
    for text in texts:
        if not text:
            continue
        for m in assign_re.finditer(text):
            add(m.group(1), m.group(2))
            if len(out) >= 10:
                return out
        for m in change_re.finditer(text):
            add(m.group(1), m.group(2))
            if len(out) >= 10:
                return out
        for m in port_re.finditer(text):
            add("端口", m.group(1))
            if len(out) >= 10:
                return out
        for m in port_val_re.finditer(text):
            add("端口", m.group(2))
            if len(out) >= 10:
                return out
        for m in use_port_re.finditer(text):
            add("端口", m.group(1))
            if len(out) >= 10:
                return out
    return out


def _extract_open_questions(user_prompt: str, assistant_texts: list[str]) -> list[str]:
    out: list[str] = []
    marker_re = re.compile(r"(待确认|待定|未决|不确定|需要确认|需要决定|开放问题|open question)", re.I)
    for text in [user_prompt] + assistant_texts:
        if not text:
            continue
        for sent in split_sentences(text):
            s = sent.strip()
            if not s:
                continue
            if s.endswith("?") or s.endswith("？") or marker_re.search(s):
                snip = one_line(truncate_substring(s, 200))
                if snip and snip not in out:
                    out.append(snip)
            if len(out) >= 5:
                return out
    return out


# ---------------------------------------------------------------------------
# 规则并入（blob 条目抽取，v1.1.0）
# ---------------------------------------------------------------------------

# 摘要块条目上限（docs/架构与逻辑.md §5.3）：单条目逐字截断由 blob_item_max_chars 控制，
# 这里限定每段每类最多抽几条，避免超大段把条目撑爆。
_FOLD_MAX_PER_KIND = 6

_DONE_CUE_RE = re.compile(
    r"(已完成|已修复|已更新|已实现|已解决|已写入|已删除|已创建|已配置|已部署|已通过|已合入|"
    r"完成|修复完毕|搞定|通过测试|全部通过|done|fixed|completed|resolved|implemented|passed)",
    re.I,
)
_WIP_CUE_RE = re.compile(
    r"(正在|进行中|尚未|还未|还没|待完成|待办|待处理|继续|下一步|接下来|partial|in progress|todo|wip|pending)",
    re.I,
)
_OPEN_CUE_RE = re.compile(
    r"(待确认|待定|未决|需要确认|需要决定|unresolved|open question)",
    re.I,
)
# 未决补充线索（只用于助手文本；不单独把用户问句当未决）
_OPEN_SOFT_RE = re.compile(r"(不确定|疑问|待办|是否)", re.I)
# 未回答的用户问句（问号结尾/问号+空白）
_QUESTION_RE = re.compile(r"[?？]\s*$")
# 第一人称陈述线索
_FIRST_PERSON_RE = re.compile(
    r"(我|我们|我的|我用|我在|我已经|我这边|本人|I|my|we|our|mine)",
    re.I,
)
# 否定与偏好线索
_NEG_PREFERENCE_RE = re.compile(
    r"(不要|别|不能|不可以|禁止|只能|必须|务必|希望|想要|预算|换成|改成|改为|用不了|"
    r"don't|do not|must|prefer|only|cannot|can't|should)",
    re.I,
)


def _fold_snippet(text: str, max_chars: int) -> str:
    """把一句原文收进条目：超长时按前缀逐字截断（仍是原文子串）。"""
    snippet = text.strip()
    if not snippet:
        return ""
    limit = max(1, int(max_chars))
    if len(snippet) > limit:
        snippet = snippet[:limit].strip()
    return snippet


def _collect_fold_sentences(sentences: list[str], pattern: re.Pattern, max_chars: int, limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for sent in sentences:
        if len(out) >= limit:
            break
        s = sent.strip()
        if not s or s in seen:
            continue
        if pattern.search(s):
            snip = _fold_snippet(s, max_chars)
            if snip and snip not in seen:
                seen.add(s)
                out.append(snip)
    return out


def rule_fact_clauses(user_text: str, max_chars: int = 400) -> list[str]:
    """用户原话里**带信息的子句**抽取（docs/架构与逻辑.md §5.2“事实是短句”，规则并入与失败回填共用）。

    - 先切句、再按逗号/分号/顿号切子句，只收原消息的逐字子串；
    - 收：含编号/数字/路径/标识符的子句，或第一人称陈述，或否定与偏好线索；
    - 不收：纯提问且不带以上信息的子句、无任何线索的纯客套；
    - 去空白、忽略大小写去重；确定性。
    """
    out: list[str] = []
    seen: set[str] = set()
    for msg in split_sentences(str(user_text or "")):
        for clause in _split_clauses(msg):
            s = clause.strip()
            if not s or len(s) < 4:
                continue
            low = "".join(s.split()).casefold()
            if not low or low in seen:
                continue
            detail = extract_entities_detail(s)
            has_entity = any(detail.get(k) for k in ("paths", "identifiers", "errors", "numbers"))
            has_cue = bool(_FIRST_PERSON_RE.search(s)) or bool(_NEG_PREFERENCE_RE.search(s))
            is_question = s.endswith("?") or s.endswith("？")
            if is_question and not has_entity and not has_cue:
                continue  # 纯提问且不带信息：不收
            if not has_entity and not has_cue:
                continue  # 无任何线索的纯客套/寒暄：不收
            snip = _fold_snippet(s, max_chars)
            snip_low = "".join(snip.split()).casefold()
            if snip and snip_low not in seen:
                seen.add(low)
                seen.add(snip_low)
                out.append(snip)
    return out


def _split_clauses(sentence: str) -> list[str]:
    """按逗号/分号/顿号把一句切成子句（返回值都是原句的逐字子串）。"""
    parts: list[str] = []
    buf: list[str] = []
    for ch in str(sentence or ""):
        buf.append(ch)
        if ch in "，,；;、":
            parts.append("".join(buf))
            buf = []
    parts.append("".join(buf))
    return parts


def _most_informative_sentence(texts: list[str], max_chars: int) -> str:
    """取信息量最大的一句：实体/数字最多优先，其次最长；短于 8 个字符不收。"""
    best = ""
    best_key = (-1, 0)
    for text in texts:
        for sent in split_sentences(text):
            s = sent.strip()
            if len(s) < 8:
                continue
            detail = extract_entities_detail(s)
            n_entities = sum(len(detail.get(k) or []) for k in ("paths", "identifiers", "errors", "numbers"))
            key = (n_entities, len(s))
            if key > best_key:
                best_key = key
                best = s
    return _fold_snippet(best, max_chars) if best else ""


def rule_fold_items(
    segment: dict,
    max_chars: int = 400,
    fact_texts: list[str] | None = None,
) -> list[dict]:
    """规则并入的条目抽取：从段原文抽 ``done/wip/files/errors/decisions/open`` 条目。

    - 每条 ``text`` 都是段原文的**逐字子串**（句子级摘录，超长按前缀截断）；
    - ``source_seg_ids`` 固定为本段 ``seg_id``（来源段号）；
    - ``open`` 只收真正没答复的：收尾状态不是 ``done`` 的段里的用户问句，以及
      带未决线索（待确认/待定/未决/需要确认/需要决定/unresolved）的句子；
      已完成段里用户问过的问题不算未决；
    - ``done`` 兜底取助手文本里信息量最大的一句（实体/数字最多、其次最长），
      短于 8 个字符不收，收不到就不建条目；
    - ``files`` 跳过已经作为事实存过的句子（``fact_texts`` 为事实子句列表）；
    - 抽取是确定性的；不调用模型，供“规则并入”路径与失败兜底共用（origin = "rule"）。
    """
    raw = segment_raw_text(segment)
    if not raw.strip():
        return []
    sentences = split_sentences(raw)
    user_msgs = segment_user_messages(segment)
    units = get_units(segment)
    assistant_texts = [
        str(u.get("text", ""))
        for u in units
        if u.get("type") == "assistant_text" and str(u.get("text", "")).strip()
    ]
    close_status = str(segment.get("close_status", "") or "")
    finished = close_status == "done"
    fact_clauses = [str(x) for x in (fact_texts or []) if str(x).strip()]

    def contains_fact(sent: str) -> bool:
        low = "".join(sent.split()).casefold()
        return any(
            "".join(str(f).split()).casefold() in low
            for f in fact_clauses
            if str(f).strip()
        )

    # done：完成句；不足取助手文本里信息量最大的一句（不拿客套凑数）
    done = _collect_fold_sentences(
        split_sentences("\n".join(assistant_texts)) if assistant_texts else [],
        _DONE_CUE_RE,
        max_chars,
        _FOLD_MAX_PER_KIND,
    )
    if not done and assistant_texts:
        snip = _most_informative_sentence(assistant_texts, max_chars)
        if snip:
            done = [snip]
    # wip：进行中/剩余工作句；partial 收尾段必给一条（避免任务没说完就丢）
    wip = _collect_fold_sentences(sentences, _WIP_CUE_RE, max_chars, _FOLD_MAX_PER_KIND)
    if close_status == "partial" and assistant_texts and not wip:
        snip = _most_informative_sentence(assistant_texts[-1:], max_chars)
        if snip:
            wip = [snip]
    # errors：坑/报错句
    errors = _collect_fold_sentences(sentences, _PITFALL_RE, max_chars, _FOLD_MAX_PER_KIND)
    # decisions：决策句
    decisions = _collect_fold_sentences(sentences, _DECISION_RE, max_chars, _FOLD_MAX_PER_KIND)
    # open：只收真正没答复的——
    #  (i) 收尾状态不是 done 的段里的用户问句（按 segment.close_status，取不到按未完成处理）；
    #  (ii) 任意位置带未决线索（待确认/待定/未决/需要确认/需要决定/unresolved）的句子。
    open_items: list[str] = []
    if not finished:
        for msg in user_msgs:
            for sent in split_sentences(msg):
                if len(open_items) >= _FOLD_MAX_PER_KIND:
                    break
                s = sent.strip()
                if not s or s in open_items:
                    continue
                if _QUESTION_RE.search(s) or _OPEN_CUE_RE.search(s):
                    snip = _fold_snippet(s, max_chars)
                    if snip and snip not in open_items:
                        open_items.append(snip)
    for sent in sentences:
        if len(open_items) >= _FOLD_MAX_PER_KIND:
            break
        s = sent.strip()
        if not s or s in open_items:
            continue
        if _OPEN_CUE_RE.search(s) or _OPEN_SOFT_RE.search(s):
            snip = _fold_snippet(s, max_chars)
            if snip and snip not in open_items:
                open_items.append(snip)

    # files：含路径/标识符/取值的关键句；只从**用户文本与助手文本**里抽
    #（docs/架构与逻辑.md §7“规则并入抽什么”：files 收带取值的句子，助手文本或用户文本——
    # 工具输出动辄几百字符，整句收进来会挤爆摘要块预算，把有价值的条目
    # 全部挤成“暂不渲染”）；已经作为事实存过的句子不重复建条目
    used: set[str] = set()
    for bucket in (done, wip, errors, decisions, open_items):
        used.update(bucket)
    files_source: list[str] = []
    for msg in user_msgs:
        files_source.append(str(msg))
    files_source.extend(assistant_texts)
    files: list[str] = []
    for text_block in files_source:
        if len(files) >= _FOLD_MAX_PER_KIND:
            break
        for sent in split_sentences(text_block):
            if len(files) >= _FOLD_MAX_PER_KIND:
                break
            s = sent.strip()
            if not s or s in used:
                continue
            if contains_fact(s):
                continue
            detail = extract_entities_detail(s)
            has_entity = any(detail[k] for k in ("paths", "identifiers", "numbers"))
            if not has_entity and "=" not in s and "：" not in s and ":" not in s:
                continue
            snip = _fold_snippet(s, max_chars)
            if snip and snip not in files:
                used.add(s)
                files.append(snip)

    seg_id = str(segment.get("seg_id", ""))
    out: list[dict] = []
    for kind, bucket in (
        ("done", done),
        ("wip", wip),
        ("files", files),
        ("errors", errors),
        ("decisions", decisions),
        ("open", open_items),
    ):
        for text in bucket:
            if text and text in raw:  # 逐字校验（防御：截断保证子串）
                out.append({"kind": kind, "text": text, "source_seg_ids": [seg_id]})
    return out


def rule_fold_backfill_item(segment: dict, max_chars: int = 400) -> dict:
    """为一个段生成一条兜底规则条目（docs/架构与逻辑.md §7 覆盖检查的补缺入口）。

    模型只写了一半（某段没出现在任何新条目或事实里）时，引擎用本函数补一条
    规则条目：取该段首句（第一条用户消息的首句，没有用户消息取最后一条助手
    文本首句），``origin: "rule"``，带来源段号；收尾状态为 partial/open 的段
    标 ``wip``，否则标 ``done``。确定性、零模型调用。
    """
    seg_id = str(segment.get("seg_id", ""))
    core = index_core_sentence(segment)
    if not core:
        raw = segment_raw_text(segment)
        core = first_sentence(raw, max_chars) if raw else ""
    text = _fold_snippet(core, max_chars)
    close_status = str(segment.get("close_status", "") or "")
    kind = "wip" if close_status in ("partial", "open") else "done"
    return {"kind": kind, "text": text, "source_seg_ids": [seg_id], "origin": "rule"}
