"""压缩引擎：宿主 3 个调用点 + 2 个回取入口。

v1.1.0（算法 + 模型联合压缩）：
- 摘要形态改为一块会话级整块摘要（blob.json），段只有“原文 / 已并入”两态；
- 三种主场景共用同一个压缩计划函数 ``plan_compression``，区别只在有效查询
  （``build_effective_query`` 统一构造）；
- 不配 ``summary_runner`` 时，到软水位由规则在 ``before_turn`` 里就地并入
  （确定性、零模型调用）；配了 ``summary_runner`` 时 ``after_turn`` 到软水位
  生成摘要任务交宿主后台执行（结果处理由 submit_summary_result 接入）。
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from .assembler import (
    assemble_full_view,
    active_constraints,
    render_blob_block,
    render_constraints_block,
    render_facts_block,
    render_l3_line,
    render_paused_block,
)
from .classify import (
    PROMPT_BACKREF,
    PROMPT_CONTINUE,
    PROMPT_NEW_TOPIC,
    classify_prompt,
    matched_old_segments,
)
from .config import Config
from .constraints import add_constraints, add_facts
from .formats import (
    FMT_OPENAI,
    canonical_prefix_length,
    from_canonical,
    make_user_message,
    message_text,
    messages_identical,
    normalize_fmt,
    to_canonical,
)
from .indexing import build_segment_index
from .recall import (
    context_recall_from_facts,
    open_segment_from_facts,
    recall_tool_specs as _recall_tool_specs,
)
from .scoring import (
    judge_by_task_board,
    normalize_status,
    score_segment,
    task_board_hit,
)
from .segmenter import segment_user_messages, split_preamble, unit_text
from .state import (
    merge_delta,
    normalize_delta,
    normalize_state,
    render_delta_block,
    render_state_block,
    render_state_block_keep_recent,
)
from .store import SessionStore, default_blob
from .summary_job import parse_summary_response, validate_summary_result
from .squeeze import POINTER_PREFIX, is_read_search_tool, make_tool_pointer_text, squeeze_view
from .tasks import (
    apply_task_event,
    board_transitions,
    build_active_query,
    detect_task_event,
    is_finished_status,
    normalize_board,
    normalize_task_state,
    reconcile_task_state,
    task_matches_segment,
    task_state_default,
    task_matches_prompt,
    update_task_refs,
)
from .summarize import (
    RuleSummarizer,
    SummaryRunnerError,
    rule_fact_clauses,
    rule_fold_backfill_item,
    rule_fold_items,
)
from .textutil import entities_hit, extract_paths, normalize_match, specific_entities
from .tokens import estimate_message_tokens, estimate_messages_tokens, estimate_tokens
from .view import View

__all__ = ["CondenseEngine", "View", "build_effective_query"]

_STATUS_MAP = {
    "done": "done",
    "completed": "done",
    "complete": "done",
    "finished": "done",
    "closed": "done",
    "partial": "partial",
    "in_progress": "partial",
    "partially_done": "partial",
    "open": "open",
    "todo": "open",
    "doing": "open",
    "pending": "open",
}

# 级别深浅排序（数字越大压得越深）。v1.1.0 起只有 L0（原文）/ L3（已并入，
# 显示索引行）/ L4（已并入，索引行超限不显示）；L2 退役。
_LEVEL_RANK = {"L0": 0, "L3": 1, "L4": 2}

# 摘要任务请求的段原文里，单个工具结果块的最大字符数（超出截断，仍可回取）
_JOB_TOOL_CHARS = 500
# 摘要任务请求里单个段原文的总字符上限
_JOB_SEG_MAX_CHARS = 12000
# 摘要任务请求里 recent_prompts 最多带几条、单条截断长度（docs/架构与逻辑.md §6.2 请求体成本）
_JOB_RECENT_PROMPTS = 5
_JOB_RECENT_PROMPT_CHARS = 80
# 请求体里 existing_items（未被提名的旧条目）只发文本前 80 个字符（§6.2：够模型
# 避免重复即可；不带 id，模型对它们没有任何可输出的东西）
_JOB_ITEM_TEXT_CHARS = 80
# existing_items 的限流（docs/架构与逻辑.md §6.2 请求体成本）：长会话里摘要块有几百
# 条时，把全部未被提名的旧条目随每次请求重发会挤爆 summary_batch_max_tokens——只发
# 最近被提到的一批：条数 ≤ _EXISTING_ITEMS_MAX_COUNT，总 token ≤
# summary_batch_max_tokens × _EXISTING_ITEMS_TOKEN_RATIO（至少保留最新一条）
_EXISTING_ITEMS_MAX_COUNT = 60
_EXISTING_ITEMS_TOKEN_RATIO = 0.2
# 摘要任务的失败批次对半拆到单段为止；单段失败走失败路径（§8）

# 一次大调用的系统提示词（docs/架构与逻辑.md §6.2）：模块级常量，宿主/评测可复用。
# 条目允许浓缩改写（模型相对规则的价值所在），但不得加入段原文没有的信息；
# 事实与约束必须逐字摘自用户消息（算法会机械校验）。
SUMMARY_SYSTEM_PROMPT = (
    "你是会话上下文压缩器。按算法给你的清单把指定段并入会话级摘要块，规则：\n"
    "1. 只处理 plan.segments_to_fold 里列出的段，清单外的段不碰；\n"
    "2. 只输出一个 JSON 对象，不许输出别的文字。响应结构与字段名必须逐字如下：\n"
    "   items：数组，两种元素——\n"
    "   （新条目）id（自拟编号如 n1）、kind（done/wip/files/errors/decisions/open 五选一）、"
    "text（浓缩条目文本，不超过 80 个字符）、source_seg_ids（来源段号数组，必填，从清单里取）、"
    "status（新条目一律 keep）、superseded_by（null）、reason（空字符串）；\n"
    "   （current_items 条目的裁定）只写四个字段：id（current_items 里的 id）、"
    "status（keep/superseded/dropped 三选一）、superseded_by（null 或条目 id）、"
    "reason（不超过 30 个字符）——不要重复 text、kind、source_seg_ids，引擎从已有条目继承；\n"
    "   facts：数组，元素含 text（用户消息的逐字子串）、source_seg_id（来源段号，"
    "必填）、kind（fact/constraint/correction/decision 四选一）；\n"
    "   state_delta：对象，含 goal、task_progress（数组，元素 {\"task\",\"status\"}）、"
    "next_step、value_changes（数组，元素 {\"key\",\"value\"}）、open_questions"
    "（字符串数组）、entities（字符串数组）；\n"
    "   coverage：对象，含 seg_ids（本次覆盖的段号数组）与 complete（布尔）。\n"
    "   缺 id 或缺来源段号的条目与事实会被整条丢弃，等于白写。\n"
    "3. 条目允许浓缩改写，但不得加入段原文没有的信息，不许编造；\n"
    "4. 条目要短而信息密：一条一件事，带具体取值（编号、数字、路径、名字）；"
    "已经答复过的用户提问不写成未决，open 只留给真正没解决的；\n"
    "5. 事实摘带信息的短子句，不摘整条消息，且必须逐字摘自用户消息；\n"
    "6. current_items 是需要你裁定的已有条目，每个都必须给出 keep/superseded/dropped 裁定；"
    "existing_items 是摘要块里已有的其他条目，只供你避免重复，绝不输出它们的任何条目或裁定；"
    "superseded_by 只能指向 current_items 里的 id 或本次新条目的 id，要表达"
    "被已有的其他条目取代就用 dropped，并在 reason 里写明被哪条取代；\n"
    "7. dropped 必须带理由，superseded 必须指向存在的条目；\n"
    "8. coverage.seg_ids 必须覆盖清单里全部段。\n"
    "输出要紧凑：新条目 text 每条不超过 80 个字符、一条一件事；裁定 reason 不超过"
    " 30 个字符；不复述段原文，不照抄示例。\n"
    "响应示例（字段结构示范，内容必须换成清单里真实的段与条目，不要照抄）：\n"
    '{"items":[{"id":"n1","kind":"done","text":"迁移脚本已保存到 scripts/migrate_bcrypt.py",'
    '"source_seg_ids":["s003"],"status":"keep","superseded_by":null,"reason":""},'
    '{"id":"i0002","status":"dropped","superseded_by":null,"reason":"被已有条目 i0003 取代"}],'
    '"facts":[{"text":"表 users 有 4321 条记录",'
    '"source_seg_id":"s002","kind":"fact"}],"state_delta":{"goal":"完成 bcrypt 迁移",'
    '"task_progress":[{"task":"密码迁移","status":"done"}],"next_step":"","value_changes":'
    '[{"key":"限流阈值","value":"50"}],"open_questions":[],"entities":["src/auth/login.py"]},'
    '"coverage":{"seg_ids":["s003"],"complete":true}}'
)


def _norm_fmt(fmt: str) -> str:
    return normalize_fmt(fmt)


def blob_item_dedupe_key(text: str) -> str:
    """摘要块条目去重键（docs/架构与逻辑.md §7）：去掉所有空白并忽略大小写后的文本。

    规则并入与模型结果合并共用：新条目与已有条目键相同时不新增，只把
    来源段号并进旧条目。
    """
    return "".join(str(text or "").split()).casefold()


def find_duplicate_blob_item(blob: dict, text: str) -> dict | None:
    """返回与 ``text`` 去重键相同的已有条目；只认「keep 且未归档」的条目。

    已归档 / 已被取代的条目不渲染（docs/架构与逻辑.md §5.1 / §5.3），把新内容
    并进它们等于把内容丢进不渲染的黑洞——找不到保留中的同键条目就返回 None，
    调用方当新条目入库（docs/架构与逻辑.md §7 去重）。
    """
    key = blob_item_dedupe_key(text)
    if not key:
        return None
    for item in blob.get("items") or []:
        if not isinstance(item, dict):
            continue
        if str(item.get("status", "keep")) != "keep" or item.get("archived"):
            continue
        if blob_item_dedupe_key(str(item.get("text", ""))) == key:
            return item
    return None


def _apply_fact_ingest_meta(meta: dict, fact_ingest_info: dict | None) -> None:
    """把本轮事实层摄入诊断写入 View.meta["fact_ingest"]；正常时不写该键（清掉旧值）。"""
    if isinstance(meta, dict):
        if isinstance(fact_ingest_info, dict) and fact_ingest_info:
            meta["fact_ingest"] = copy.deepcopy(fact_ingest_info)
        else:
            meta.pop("fact_ingest", None)


def _new_seg_state(turn: int) -> dict:
    return {
        "closed": False,
        "close_status": "open",
        "last_touched_turn": int(turn),
        "constraints_extracted": False,
        "delta_applied": False,
        "prompt_class": "",
        "unrelated_streak": 0,
    }


# ---------------------------------------------------------------------------
# 有效查询（三种场景统一入口，docs/架构与逻辑.md §4 第 1 步）
# ---------------------------------------------------------------------------

def build_effective_query(
    prompt_text: str,
    *,
    is_new_prompt_turn: bool,
    prompt_class: str,
    task_state: dict,
    state_current: dict,
) -> tuple[str, str, str]:
    """统一三种场景的有效查询，返回 ``(查询文本, 打分用 prompt_class, 场景)``。

    - 场景 A（新一轮提示词，上一轮任务已完成）：用提示词本身；续接类提示词
      仍以工作状态作轻量虚拟参考（保持 v1.0 行为：续接提示词本身不产生
      强信号，由状态 goal/next_step 参与关联打分）。
    - 场景 B（用户打断未完成的任务）：有活跃任务时，把提示词与任务板上
      活跃任务的标题、目标、下一步、关键文件、实体融合成一条新查询再做
      关联打分。
    - 场景 C（任务没跑完就到阈值，自主长跑）：没有新提示词（轮内续步/空
      提示词），用任务板 + 工作状态构造的虚拟提示词（``build_active_query``）。
    """
    task_state = task_state if isinstance(task_state, dict) else {}
    state_current = state_current if isinstance(state_current, dict) else {}
    active = task_state.get("active") or []
    has_task_records = any(task_state.get(b) for b in ("active", "paused", "superseded"))
    prompt_text = str(prompt_text or "")

    # 场景 C：没有新提示词（轮内续步、自主长跑）
    if not prompt_text.strip() or not is_new_prompt_turn:
        state_for_query = _state_query_without_blocked(task_state, state_current)
        query = build_active_query(task_state, state_for_query, include_state=True)
        return query, PROMPT_NEW_TOPIC, "C"

    # 场景 B：新提示词 + 活跃任务（打断/并行/继续都算）→ 融合查询
    if active:
        task_text = build_active_query({"active": active}, None, include_state=False)
        if task_text.strip():
            query = prompt_text + "\n[活跃任务] " + task_text
            return query, PROMPT_NEW_TOPIC, "B"

    # 场景 A：纯提示词；续接时附工作状态轻量参考
    if prompt_class == PROMPT_CONTINUE:
        light_state = {
            "goal": state_current.get("goal", ""),
            "next_step": state_current.get("next_step", ""),
            "entities": [],
            "value_changes": [],
        }
        query = build_active_query({}, light_state, include_state=True)
        if query.strip():
            return query, PROMPT_NEW_TOPIC, "A"
        return prompt_text, prompt_class, "A"
    return prompt_text, prompt_class, "A"


def _state_query_without_blocked(task_state: dict, state_current: dict) -> dict:
    """场景 C 的状态过滤：被暂停/被取代任务持有的实体与取值不再进入虚拟提示词。"""
    blocked: set[str] = set()
    for rec in list(task_state.get("paused") or []) + list(task_state.get("superseded") or []):
        for item in list(rec.get("entities") or []) + list(rec.get("files") or []):
            ne = normalize_match(item)
            if ne:
                blocked.add(ne)
        for vc in rec.get("value_changes") or []:
            if isinstance(vc, dict) and str(vc.get("value") or "").strip():
                blocked.add(normalize_match(str(vc.get("value"))))
    if not blocked:
        return state_current
    state_for_query = dict(state_current)
    state_for_query["entities"] = [
        e for e in state_current.get("entities") or [] if normalize_match(e) not in blocked
    ]
    state_for_query["value_changes"] = [
        vc
        for vc in state_current.get("value_changes") or []
        if isinstance(vc, dict)
        and normalize_match(str(vc.get("value") or "")) not in blocked
        and normalize_match(str(vc.get("key") or "")) not in blocked
    ]
    return state_for_query


class CondenseEngine:
    """会话上下文压缩引擎。

    典型用法（v1.1.0）::

        engine = CondenseEngine(store_dir, config=None, summary_runner=None)
        view = engine.before_turn(session_id, prompt, messages, task_board=None, usage=None, fmt="openai")
        # 把 view.messages 发给模型
        res = engine.after_turn(session_id, messages, task_board=None, fmt="openai")
        job = res.get("summary_job") or engine.take_summary_job(session_id)
        if job:  # 宿主后台执行后交回结果（结果处理见 docs/架构与逻辑.md §8/§10）
            ...
        view2 = engine.squeeze(session_id, view, context_tokens, budget_tokens)
        hits = engine.context_recall(session_id, query, top_k=5)
        text = engine.context_open_segment(session_id, seg_id)
    """

    def __init__(
        self,
        store_dir: str | Path,
        config: Config | None = None,
        summary_runner: Any = None,
    ) -> None:
        """初始化引擎。

        ``summary_runner``：宿主提供的模型调用回调（入参任务描述 dict，返回
        解析后的 dict），供摘要任务后台执行与硬水位同步调用使用。不传时引擎
        完全离线：到软水位由规则在 ``before_turn`` 里并入（确定性、零模型调用）。
        """
        self.store_dir = Path(store_dir)
        self.config = config if config is not None else Config()
        self.summary_runner = summary_runner
        self._rule_summarizer = RuleSummarizer()
        # 会话级热缓存：事实层、增量 token、段原始文本、索引复用标记
        self._memo: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------
    def _store(self, session_id: str) -> SessionStore:
        return SessionStore(self.store_dir, session_id)

    def _memo_for(self, session_id: str) -> dict:
        return self._memo.setdefault(str(session_id), {})

    def _est_text(self, text: str) -> int:
        return estimate_tokens(
            text,
            cjk=self.config.cjk_tokens_per_char,
            ascii=self.config.ascii_tokens_per_char,
        )

    def _est_msg(self, msg: dict) -> int:
        return estimate_message_tokens(
            msg,
            cjk=self.config.cjk_tokens_per_char,
            ascii=self.config.ascii_tokens_per_char,
        )

    def _est_msgs(self, messages: list[dict]) -> int:
        return estimate_messages_tokens(
            messages,
            cjk=self.config.cjk_tokens_per_char,
            ascii=self.config.ascii_tokens_per_char,
        )

    def _load_cached_json(self, store: SessionStore, memo: dict, name: str, loader):
        """按文件 mtime/size 指纹缓存派生 JSON；文件未变时免去每轮磁盘读取/解析。"""
        docs = memo.setdefault("json_docs", {})
        stats = memo.setdefault("json_stats", {})
        p = store.path(name)
        try:
            st = p.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        if name in docs and stats.get(name) == sig:
            return docs[name]
        obj = loader()
        docs[name] = obj
        stats[name] = sig
        return obj

    def _remember_json(self, store: SessionStore, memo: dict, name: str, obj) -> None:
        """记录刚写入的派生 JSON 与新的文件指纹，避免下轮重读。"""
        p = store.path(name)
        try:
            st = p.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        memo.setdefault("json_docs", {})[name] = obj
        memo.setdefault("json_stats", {})[name] = sig

    def _rebuild_fact_token_prefix(self, memo: dict, facts: list[dict]) -> None:
        prefix = [0]
        total = 0
        for msg in facts:
            total += self._est_msg(msg)
            prefix.append(total)
        memo["fact_token_prefix"] = prefix

    def _ingest_facts_cached(self, store: SessionStore, session_id: str, canonical_in: list[dict]) -> tuple[list[dict], int]:
        """事实层摄入 + 热缓存。

        - 首次：读 facts.jsonl，计算全量 token 前缀和；
        - 热路径：已有 facts 与传入全量消息前缀做身份比较（忽略透传键）短路，
          只追加新尾部，不重读文件、不重建全量 token；
        - 前缀失配诊断写入 ``memo["fact_ingest"]``（供 View.meta 可见性使用）。
        """
        memo = self._memo_for(session_id)
        memo.pop("fact_ingest", None)
        existing = memo.get("facts")
        incoming = list(canonical_in or [])
        if existing is None:
            info: dict = {}
            facts, appended = store.ingest_facts(incoming, info=info)
            self._record_fact_ingest_info(memo, info)
            memo["facts"] = facts
            self._rebuild_fact_token_prefix(memo, facts)
            return facts, appended

        new_items: list[dict] | None = None
        if len(incoming) >= len(existing):
            if canonical_prefix_length(incoming, existing) == len(existing):
                new_items = incoming[len(existing):]
            else:
                # 宿主历史在中途变化（违反只追加）：交给 store 的兼容逻辑处理
                info = {}
                facts2, appended = store.ingest_facts(incoming, info=info)
                self._record_fact_ingest_info(memo, info)
                memo["facts"] = facts2
                self._rebuild_fact_token_prefix(memo, facts2)
                return facts2, appended
        else:
            if canonical_prefix_length(incoming, existing) == len(incoming):
                new_items = []
            else:
                info = {}
                facts2, appended = store.ingest_facts(incoming, info=info)
                self._record_fact_ingest_info(memo, info)
                memo["facts"] = facts2
                self._rebuild_fact_token_prefix(memo, facts2)
                return facts2, appended
        if new_items:
            store.append_facts(new_items)
            existing.extend(new_items)
            prefix = memo.get("fact_token_prefix")
            if not isinstance(prefix, list) or len(prefix) != len(existing) - len(new_items) + 1:
                self._rebuild_fact_token_prefix(memo, existing)
            else:
                total = prefix[-1]
                for msg in new_items:
                    total += self._est_msg(msg)
                    prefix.append(total)
        return existing, len(new_items or [])

    @staticmethod
    def _record_fact_ingest_info(memo: dict, info: dict) -> None:
        """把 store.ingest_facts 的诊断信息记入 memo（前缀失配可见性）。"""
        mismatch = info.get("prefix_mismatch")
        if isinstance(mismatch, dict):
            memo["fact_ingest"] = dict(mismatch)

    def _append_prompt_fact(self, store: SessionStore, session_id: str, prompt_text: str) -> dict:
        """把当前提示词强制追加进事实层（只追加，不改写旧事实），并同步热缓存。"""
        memo = self._memo_for(session_id)
        msg = make_user_message(prompt_text)
        store.append_facts([copy.deepcopy(msg)])
        facts = memo.get("facts")
        if isinstance(facts, list):
            facts.append(copy.deepcopy(msg))
            prefix = memo.get("fact_token_prefix")
            if isinstance(prefix, list) and len(prefix) == len(facts):
                total = prefix[-1] + self._est_msg(msg)
                prefix.append(total)
            else:
                self._rebuild_fact_token_prefix(memo, facts)
        return msg

    def _refresh_index_entries(
        self,
        session_id: str,
        index_data: dict,
        segments: list[dict],
        seg_states: dict,
    ) -> dict:
        """复用未变化段的索引条目；只重建新段（索引是纯派生物，与摘要无关）。"""
        memo = self._memo_for(session_id)
        seg_index = index_data.setdefault("segments", {})
        sigs = memo.setdefault("index_sigs", {})
        for seg in segments:
            sid = seg["seg_id"]
            sig = (int(seg["end_seq"]),)
            entry = seg_index.get(sid)
            reuse = False
            if isinstance(entry, dict):
                if sigs.get(sid) == sig:
                    reuse = True
                elif entry.get("end_seq") == seg["end_seq"]:
                    reuse = True
            if not reuse or not isinstance(entry, dict):
                entry = build_segment_index(seg)
                entry["end_seq"] = int(seg["end_seq"])
                seg_index[sid] = entry
            sigs[sid] = sig
            st = seg_states.get(sid, {})
            entry["last_touched_turn"] = int(st.get("last_touched_turn", seg["turn"]))
            entry["closed"] = bool(st.get("closed", False))
            entry["close_status"] = str(st.get("close_status", "open"))
        return index_data

    def _render_masked_segment_messages(self, seg: dict, mask_positions: set[tuple[int, int]]) -> list[dict]:
        """返回应用了掩蔽指针的段消息副本（保留信封与 tool_call_id 配对）。"""
        messages = copy.deepcopy(seg.get("messages", []))
        seg_id = str(seg.get("seg_id", ""))
        turn = int(seg.get("turn", 0) or 0)
        for mi, bi in sorted(mask_positions):
            try:
                block = messages[mi]["content"][bi]
            except (IndexError, KeyError, TypeError):
                continue
            original = str(block.get("content", ""))
            block["content"] = make_tool_pointer_text(seg_id, turn, str(block.get("name") or ""), original)
        return messages

    def _make_meta(
        self,
        *,
        compression_event: bool,
        prompt_class: str,
        token_estimate: int,
        history_tokens: int,
        levels: dict,
        prefix_stable: bool,
        fmt: str,
        current_turn: int,
        watermark_tokens: int,
        budget_tokens: int,
        constraints_data: dict,
        segment_count: int,
        task_event: str = "",
        active_task: dict | None = None,
    ) -> dict:
        sorted_levels = {k: levels[k] for k in sorted(levels.keys())}
        return {
            "compression_event": bool(compression_event),
            "prompt_class": prompt_class,
            "token_estimate": int(token_estimate),
            "history_tokens": int(history_tokens),
            "levels": sorted_levels,
            "prefix_stable": bool(prefix_stable),
            "fmt": fmt,
            "turn": int(current_turn),
            "budget_tokens": int(budget_tokens),
            "watermark_tokens": int(watermark_tokens),
            "active_constraints": len(active_constraints(constraints_data)),
            "segments": int(segment_count),
            "task_event": task_event,
            "active_task": active_task,
        }

    def _judge_status(self, seg_view: dict, task_board: list[dict] | None) -> str:
        """收尾判定（规则版，确定性；模型收尾判定随按段摘要一起退役）。"""
        if task_board:
            by_board = judge_by_task_board(seg_view, task_board)
            if by_board is not None:
                return by_board
        try:
            res = self._rule_summarizer.judge_closed(seg_view, task_board)
        except Exception:
            return "open"
        if isinstance(res, bool):
            return "done" if res else "open"
        s = normalize_status(res)
        return _STATUS_MAP.get(s, "open")

    def _extract_constraints(self, seg_view: dict) -> list:
        """常驻约束抽取（规则版，逐字校验在 add_constraints 内做）。"""
        return self._rule_summarizer.extract_constraints(seg_view)

    def _state_delta(self, seg_view: dict, prev_state: dict) -> dict:
        """工作状态增量（规则版，确定性）。"""
        raw = self._rule_summarizer.state_delta(seg_view, prev_state)
        return normalize_delta(raw)

    def _decide_levels(
        self,
        segments: list[dict],
        covered: set,
        current_turn: int,
    ) -> dict:
        """定级（v1.1.0）：段只有“原文 L0 / 已并入 L3 / 已并入且索引行不显示 L4”三态。

        - 已并入（seg_id 在 blob 的 covered_seg_ids 里）→ L3；当前轮的已并入
          子段（预算切分产物）同样是 L3（显示索引行，原文不再回来）；
        - 其余一律 L0 原文，是否并入交给压缩计划与 run_downgrade；
        - 冷索引超过上限时最旧的 L3 下沉为 L4（索引行不显示，墓碑行仍保留）。
        """
        levels: dict[str, str] = {}
        for seg in segments:
            sid = seg["seg_id"]
            levels[sid] = "L3" if sid in covered else "L0"
        # 冷索引超过上限：最旧的 L3 下沉为 L4（不入视图，仍可回取）
        l3_sids = [
            s["seg_id"]
            for s in sorted(segments, key=lambda x: (int(x["turn"]), str(x["seg_id"])))
            if levels.get(s["seg_id"]) == "L3"
        ]
        max_lines = max(0, int(self.config.cold_index_max_lines))
        if len(l3_sids) > max_lines:
            for sid in l3_sids[: len(l3_sids) - max_lines]:
                levels[sid] = "L4"
        return levels

    def _select_related_segments(
        self,
        prior_infos: list[dict],
        scores: dict[str, dict],
        backref_hits: set[str],
        prompt_class: str,
    ) -> set[str]:
        """只认强信号（文件、强实体、任务板/活跃任务、强实体回指），按 score 取前 K 段。"""
        if not bool(getattr(self.config, "prompt_aware", True)):
            return set()
        top_k = int(getattr(self.config, "related_top_k", 3))
        if top_k <= 0:
            return set()
        ranked: list[tuple[tuple, str]] = []
        for info in prior_infos:
            sid = str(info.get("seg_id", ""))
            res = scores.get(sid, {})
            strong = bool(
                sid in backref_hits
                or res.get("entity_hit")
                or res.get("file_hit")
                or res.get("task_board_hit")
            )
            # 纯关键词重合只影响 score 排序，不能单独把段保留在 L0
            if not strong:
                continue
            recency = int(info.get("turn", 0) or 0)
            key = (
                float(res.get("score", 0.0)),
                1 if res.get("file_hit") else 0,
                1 if res.get("entity_hit") else 0,
                1 if res.get("task_board_hit") else 0,
                recency,
                1 if sid in backref_hits else 0,
            )
            ranked.append((key, sid))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return {sid for _, sid in ranked[:top_k]}

    @staticmethod
    def _find_last_user(facts: list[dict]) -> tuple[int | None, dict | None]:
        for i in range(len(facts) - 1, -1, -1):
            if facts[i].get("role") == "user":
                return i, facts[i]
        return None, None

    @staticmethod
    def _find_prompt_user(facts: list[dict], prompt_text: str) -> tuple[int | None, dict | None]:
        """定位当前提示词在事实层中的消息：优先取文本逐字相等的最后一条 user 消息。

        尾部带宿主注入 user 消息时（[prompt, injected]），保证提示词定位不漂移到
        注入消息上；提示词为空或不在事实层时退回“最后一条 user 消息”。
        """
        if prompt_text:
            for i in range(len(facts) - 1, -1, -1):
                msg = facts[i]
                if msg.get("role") == "user" and message_text(msg) == prompt_text:
                    return i, msg
        return CondenseEngine._find_last_user(facts)

    @staticmethod
    def _move_prompt_to_tail_end(msgs: list[dict], prompt_msg: dict | None) -> None:
        """装配视图时把提示词消息移到尾部这组 user 消息的最后（原地修改）。

        仅当提示词之后到列表末尾全是 user 消息（尾部宿主注入场景）时才重排，
        避免打乱轮内工具消息与提示词的先后顺序；注入消息原样保留（只调整顺序，
        不改文本与结构）。提示词已是最后一条或不在列表里时不做任何事。
        """
        if prompt_msg is None:
            return
        idx = None
        for i in range(len(msgs) - 1, -1, -1):
            m = msgs[i]
            if m is prompt_msg or messages_identical(m, prompt_msg):
                idx = i
                break
        if idx is None or idx == len(msgs) - 1:
            return
        if all(msgs[j].get("role") == "user" for j in range(idx + 1, len(msgs))):
            msgs.append(msgs.pop(idx))

    @staticmethod
    def _count_prompt_turns(facts: list[dict]) -> int:
        """轻量统计事实层里的用户轮数（与 segmenter 的 turn 编号一致）。"""
        turn = 0
        prev_role: str | None = None
        for msg in facts:
            role = msg.get("role") if isinstance(msg, dict) else None
            if role == "user" and prev_role != "user":
                turn += 1
            prev_role = role
        return turn

    def _auto_boundaries(self, facts: list[dict]) -> list[int]:
        """按 milestone_max_steps 个 tool_call 轮自动切轮内子段（不管有没有任务板）。

        轻量扫描事实层（不构建段对象）：每个用户轮内每数满 max_steps 个工具轮，
        在该轮最后一个工具结果消息之后记一个边界；防切裂吸附由 split_preamble
        统一处理。
        """
        max_steps = int(getattr(self.config, "milestone_max_steps", 12) or 0)
        if max_steps <= 0 or not facts:
            return []
        # 1) 用户轮范围（start, end)：与 segmenter 相同的“上一条不是 user 的 user 开新轮”
        ranges: list[tuple[int, int]] = []
        turn_start: int | None = None
        prev_role: str | None = None
        for idx, msg in enumerate(facts):
            role = msg.get("role") if isinstance(msg, dict) else None
            if role == "user" and prev_role != "user":
                if turn_start is not None:
                    ranges.append((turn_start, idx))
                turn_start = idx
            prev_role = role
        if turn_start is not None:
            ranges.append((turn_start, len(facts)))
        # 2) 每个用户轮内按工具轮计数切边界
        bounds: list[int] = []
        for start, end in ranges:
            rounds = 0
            i = start
            while i < end:
                blocks = facts[i].get("content", []) or []
                has_call = any(isinstance(b, dict) and b.get("type") == "tool_call" for b in blocks)
                if has_call:
                    rounds += 1
                    j = i + 1
                    while j < end:
                        b2 = facts[j].get("content", []) or []
                        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in b2):
                            j += 1
                        else:
                            break
                    if rounds % max_steps == 0 and start < j < end:
                        bounds.append(j)
                    i = j
                else:
                    i += 1
        return sorted(set(bounds))

    @staticmethod
    def _safe_milestone_seq(facts: list[dict]) -> int:
        """记录里程碑边界时的防切裂保护：边界不得落在一次工具调用与其结果之间。

        事实层以悬空 tool_call 结尾（结果尚未到达）时，``seq = len(facts)`` 会切裂
        该调用与将来的结果；此时把边界回移到第一条悬空调用所在消息之前，让调用
        与结果整体落入下一个子段。没有悬空调用时返回 ``len(facts)``。
        """
        seq = len(facts)
        open_ids: set[str] = set()
        for msg in facts:
            for block in msg.get("content", []) or []:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_call":
                    open_ids.add(str(block.get("id") or ""))
                elif btype == "tool_result":
                    open_ids.discard(str(block.get("tool_call_id") or ""))
        if not open_ids:
            return seq
        first_open_msg: int | None = None
        for i, msg in enumerate(facts):
            for block in msg.get("content", []) or []:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_call"
                    and str(block.get("id") or "") in open_ids
                ):
                    first_open_msg = i
                    break
            if first_open_msg is not None:
                break
        return first_open_msg if first_open_msg is not None and first_open_msg > 0 else seq

    def _process_board_milestones(
        self,
        session_data: dict,
        board_norm: list[dict] | None,
        facts: list[dict],
        current_turn: int,
    ) -> None:
        """任务板快照迁移 → 记里程碑边界（before_turn / after_turn 共用）。

        基线取“上一次已处理过的板”（``last_processed_task_board``），与
        before_turn 保存最新板的 ``last_task_board`` 分开存、互不覆盖，避免
        同一份板先后传给 before_turn 与 after_turn 时自己跟自己比而永远测不到
        完成迁移。同一份板重复传入不会重复记；只传给 after_turn、或两处传的板
        不同时，都按各自与基线的差异检测迁移。
        """
        if board_norm is None:
            return
        prev_board = session_data.get("last_processed_task_board")
        transitions = board_transitions(prev_board, board_norm)
        if transitions:
            seq = self._safe_milestone_seq(facts)
            tasks_info = [
                {
                    "id": str(t.get("id") or t.get("title") or ""),
                    "title": str(t.get("title") or t.get("id") or ""),
                    "status": str(t.get("status") or ""),
                }
                for t in transitions
            ]
            milestones = session_data.setdefault("milestones", [])
            merged = False
            for m in milestones:
                if isinstance(m, dict) and int(m.get("seq", -1)) == seq:
                    existing_tasks = m.get("tasks") or []
                    ids = {str(x.get("id") or "") for x in existing_tasks if isinstance(x, dict)}
                    for item in tasks_info:
                        if item["id"] not in ids:
                            existing_tasks.append(item)
                    m["tasks"] = existing_tasks
                    merged = True
                    break
            if not merged:
                milestones.append({"seq": seq, "turn": int(current_turn), "tasks": tasks_info})
        session_data["last_processed_task_board"] = copy.deepcopy(board_norm)

    def _effective_boundaries(
        self,
        facts: list[dict],
        session_data: dict,
        task_board_arg: list[dict] | None = None,
    ) -> list[int]:
        bounds: set[int] = set()
        for m in session_data.get("milestones") or []:
            if isinstance(m, dict) and m.get("seq") is not None:
                try:
                    bounds.add(int(m["seq"]))
                except (TypeError, ValueError):
                    pass
        for b in session_data.get("budget_boundaries") or []:
            try:
                bounds.add(int(b))
            except (TypeError, ValueError):
                pass
        # 自动切分始终生效：有没有任务板都按 milestone_max_steps 个工具轮切一刀
        bounds.update(self._auto_boundaries(facts))
        return sorted(bounds)

    @staticmethod
    def _paused_superseded_seg_sets(task_state: dict) -> tuple[set[str], set[str]]:
        paused: set[str] = set()
        superseded: set[str] = set()
        for rec in task_state.get("paused", []):
            paused.update(str(x) for x in (rec.get("seg_refs") or []))
        for rec in task_state.get("superseded", []):
            superseded.update(str(x) for x in (rec.get("seg_refs") or []))
        return paused, superseded

    @staticmethod
    def _seg_ids_for_task(task: dict, segments: list[dict]) -> set[str]:
        """一个任务引用的段集合：按任务文本/实体匹配 + 已记录的 seg_refs。"""
        ids: set[str] = set()
        for seg in segments or []:
            if task_matches_segment(task, seg):
                ids.add(str(seg["seg_id"]))
        for sid in task.get("seg_refs") or []:
            ids.add(str(sid))
        return ids

    @staticmethod
    def _active_task_summary(task_state: dict) -> dict | None:
        active = task_state.get("active", []) if isinstance(task_state, dict) else []
        if not active:
            return None
        rec = active[0]
        return {k: copy.deepcopy(rec.get(k)) for k in ("id", "title", "status", "goal", "next_step", "files", "entities", "seg_refs")}

    def _build_tool_mask_entries(self, segments: list[dict]) -> tuple[list[dict], set[int], set[tuple[str, int, int]]]:
        """为预算装配整理可掩蔽工具结果：按 tool_call 轮保护最近 N 轮 + 读/检索 64KB 豁免。"""
        entries: list[dict] = []
        call_names: dict[str, str] = {}
        call_rounds: dict[str, int] = {}
        tool_rounds: set[int] = set()
        round_counter = 0
        last_round = 0
        order = 0
        for seg in sorted(segments, key=lambda s: (int(s["turn"]), int(s.get("start_seq", 0)))):
            sid = str(seg["seg_id"])
            turn = int(seg["turn"])
            for mi, msg in enumerate(seg.get("messages", []) or []):
                blocks = msg.get("content", []) or []
                calls = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_call"]
                if calls:
                    round_counter += 1
                    last_round = round_counter
                    tool_rounds.add(round_counter)
                    for b in calls:
                        cid = str(b.get("id") or "")
                        call_names[cid] = str(b.get("name") or "")
                        call_rounds[cid] = round_counter
                for bi, b in enumerate(blocks):
                    if not isinstance(b, dict) or b.get("type") != "tool_result":
                        continue
                    cid = str(b.get("tool_call_id") or "")
                    name = call_names.get(cid) or str(b.get("name") or "")
                    rid = call_rounds.get(cid, last_round)
                    if rid:
                        tool_rounds.add(rid)
                    content = str(b.get("content", ""))
                    if content.strip().startswith("[已掩蔽工具结果"):
                        continue
                    pointer = make_tool_pointer_text(sid, turn, name, content)
                    saving = max(0, self._est_text(content) - self._est_text(pointer))
                    entries.append(
                        {
                            "seg_id": sid,
                            "turn": turn,
                            "mi": mi,
                            "bi": bi,
                            "name": name,
                            "content": content,
                            "order": order,
                            "round": rid,
                            "pointer": pointer,
                            "saving": saving,
                        }
                    )
                    order += 1
        keep = max(0, int(getattr(self.config, "squeeze_keep_tool_turns", 3)))
        protected_rounds = set(sorted(tool_rounds)[-keep:]) if keep > 0 and tool_rounds else set()
        exempt_budget = max(0, int(getattr(self.config, "squeeze_read_exempt_bytes", 65536)))
        used = 0
        exempt_keys: set[tuple[str, int, int]] = set()
        for entry in sorted(entries, key=lambda e: e["order"], reverse=True):
            if entry["round"] in protected_rounds:
                continue
            if not is_read_search_tool(entry["name"]):
                continue
            size = len(entry["content"].encode("utf-8"))
            if used + size <= exempt_budget:
                used += size
                exempt_keys.add((entry["seg_id"], entry["mi"], entry["bi"]))
        return entries, protected_rounds, exempt_keys

    # ------------------------------------------------------------------
    # 摘要块（blob）与规则并入
    # ------------------------------------------------------------------
    def _load_blob(self, store: SessionStore, memo: dict) -> dict:
        return self._load_cached_json(store, memo, "blob.json", store.load_blob)

    def _remember_blob(self, store: SessionStore, memo: dict, blob: dict) -> None:
        store.save_blob(blob)
        self._remember_json(store, memo, "blob.json", blob)

    def _blob_next_item_id(self, blob: dict) -> str:
        max_id = 0
        for item in blob.get("items") or []:
            raw = str(item.get("id") or "")
            if raw.startswith("i") and raw[1:].isdigit():
                max_id = max(max_id, int(raw[1:]))
        return f"i{max_id + 1:04d}"

    def _blob_written_set(self, blob: dict) -> set[str]:
        """已写集合（docs/架构与逻辑.md §2.4）：模型或规则已为该段写出条目/事实。只增不减。"""
        raw = blob.get("written_seg_ids")
        if not isinstance(raw, list):
            raw = [str(x) for x in (blob.get("covered_seg_ids") or [])]
        return {str(x) for x in raw}

    def _blob_renderable_items(self, blob: dict, exclude_seg_ids: set | None = None) -> list[dict]:
        """可渲染条目：keep 且未归档；任一来源段在 ``exclude_seg_ids``（仍在原文）
        里的条目本轮不渲染（docs/架构与逻辑.md §2.4：已写未收起 / 回原文的段，避免与原文重复）。"""
        exclude = {str(x) for x in (exclude_seg_ids or set())}
        out = []
        for item in blob.get("items") or []:
            if not isinstance(item, dict) or str(item.get("status", "keep")) != "keep" or item.get("archived"):
                continue
            if exclude and (set(item.get("source_seg_ids") or []) & exclude):
                continue
            out.append(item)
        return out

    def _blob_render_tokens(self, blob: dict, exclude_seg_ids: set | None = None) -> int:
        # render_blob_block 返回 (文本, 规则条目数) 或 None
        _render = render_blob_block(self._blob_renderable_items(blob, exclude_seg_ids))
        text = _render[0] if _render else ""
        return self._est_text(text)

    def _enforce_blob_budget(self, blob: dict, exclude_seg_ids: set | None = None) -> None:
        """摘要块总量超上限时按价值从低到高把条目标记 ``archived``（暂不渲染，仍保存）。

        顺序（docs/架构与逻辑.md §5.3“超上限时先藏价值低的”）：``wip → done → open → errors →
        files → decisions``——货号、订单号、决策这类取值最后才藏；同类内先藏
        ``last_touched_turn`` 最旧（久未被提到）的，再按 ``born_turn``、id。
        ``exclude_seg_ids``：本轮不渲染的段（已写未收起 / 回原文），按视图口径计预算。
        """
        cap = max(1, int(self.config.blob_budget()))
        kind_order = ("wip", "done", "open", "errors", "files", "decisions")
        exclude = {str(x) for x in (exclude_seg_ids or set())}

        def hide_key(item: dict) -> tuple:
            return (
                int(item.get("last_touched_turn", 0) or 0),
                int(item.get("born_turn", 0) or 0),
                str(item.get("id", "")),
            )

        while self._blob_render_tokens(blob, exclude_seg_ids) > cap:
            victim = None
            victim_key = None
            for kind in kind_order:
                for item in blob.get("items") or []:
                    if (
                        isinstance(item, dict)
                        and str(item.get("status", "keep")) == "keep"
                        and not item.get("archived")
                        and str(item.get("kind", "")) == kind
                        and not (set(item.get("source_seg_ids") or []) & exclude)
                    ):
                        key = hide_key(item)
                        if victim_key is None or key < victim_key:
                            victim = item
                            victim_key = key
            if victim is None:
                break
            victim["archived"] = True

    def _rule_fold_segments(
        self,
        store: SessionStore,
        memo: dict,
        blob: dict,
        seg_ids: list[str],
        segments_by_id: dict[str, dict],
        current_turn: int,
        constraints_data: dict | None = None,
    ) -> list[str]:
        """规则并入：把一批段的内容按规则抽成 blob 条目（origin="rule"）。

        - “已并入”以 ``blob.covered_seg_ids`` 为唯一真相（单向、不可逆）；
        - 条目文本是段原文的逐字子串，带来源段号；
        - 去重（docs/架构与逻辑.md §7）：新条目文本（去空白、忽略大小写）与已有条目相同时不新增，
          只把来源段号并进旧条目；
        - 用户事实（逐字用户原话）进约束存储（kind=fact，``facts_max_tokens`` 单独
          计上限），渲染在约束之后（docs/架构与逻辑.md §5.2：事实不存摘要块）；
        - 并入的段同时加入 ``blob.written_seg_ids``（已写集合，只增不减）；
        - 原子写 blob.json；返回实际并入的段 id（旧→新）。
        """
        folded: list[str] = []
        covered = set(blob.get("covered_seg_ids") or [])
        written = self._blob_written_set(blob)
        changed = False
        facts_changed = False
        for sid in seg_ids:
            if not sid or sid in covered:
                continue
            seg = segments_by_id.get(sid)
            if seg is None:
                continue
            user_msgs = segment_user_messages(seg)
            fact_clauses = rule_fact_clauses("\n".join(user_msgs), max_chars=int(self.config.blob_item_max_chars)) if user_msgs else []
            items = rule_fold_items(seg, max_chars=int(self.config.blob_item_max_chars), fact_texts=fact_clauses)
            for entry in items:
                text = str(entry["text"])
                dup = find_duplicate_blob_item(blob, text)
                if dup is not None:
                    # 去重：来源段号并进旧条目，不新增
                    merged = {str(x) for x in (dup.get("source_seg_ids") or [])}
                    merged.add(sid)
                    dup["source_seg_ids"] = sorted(merged, key=lambda x: (len(x), x))
                    changed = True
                    continue
                item = {
                    "id": self._blob_next_item_id(blob),
                    "kind": str(entry["kind"]),
                    "text": text,
                    "source_seg_ids": [str(x) for x in entry.get("source_seg_ids") or []],
                    "status": "keep",
                    "superseded_by": None,
                    "reason": "",
                    "born_turn": int(seg.get("turn", 0) or 0),
                    "last_touched_turn": int(current_turn),
                    "touched_count": 0,
                    "protected": False,
                    "origin": "rule",
                    "archived": False,
                }
                blob.setdefault("items", []).append(item)
            # 用户事实逐字入约束存储（docs/架构与逻辑.md §5.2“事实是短句”：只存带信息的子句，
            # 不存整条消息——上限只装得下几条整条消息，早期事实会被全部挤掉作废）
            if constraints_data is not None:
                if user_msgs and fact_clauses:
                    user_text = "\n".join(user_msgs)
                    fact_items = [{"text": str(c)} for c in fact_clauses if str(c).strip()]
                    added_facts = add_facts(
                        constraints_data,
                        seg_id=sid,
                        turn=int(seg.get("turn", 0) or 0),
                        raw_items=fact_items,
                        user_text=user_text,
                        max_tokens=int(self.config.facts_max_tokens),
                        cjk=self.config.cjk_tokens_per_char,
                        ascii=self.config.ascii_tokens_per_char,
                    )
                    if added_facts:
                        facts_changed = True
            covered.add(sid)
            written.add(sid)
            blob["covered_seg_ids"] = sorted(covered, key=lambda x: (len(x), x))
            blob["written_seg_ids"] = sorted(written, key=lambda x: (len(x), x))
            blob["version"] = int(blob.get("version", 0)) + 1
            blob["updated_turn"] = int(current_turn)
            changed = True
            folded.append(sid)
        if changed:
            self._enforce_blob_budget(blob)
            self._remember_blob(store, memo, blob)
        if facts_changed and constraints_data is not None:
            store.save_constraints(constraints_data)
            self._remember_json(store, memo, "constraints.json", constraints_data)
        return folded

    def _cover_written_segments(
        self,
        store: SessionStore,
        memo: dict,
        blob: dict,
        seg_ids: list[str],
        current_turn: int,
    ) -> list[str]:
        """把“已写”（模型或规则已写出条目/事实）的段收起（加入 covered_seg_ids）。

        docs/架构与逻辑.md §4 第 8 步“软到硬之间只并入任务已完成且已覆盖的段”：模型结果提交后段
        进入已写集合，真正从视图收起发生在下一次 ``before_turn``——此时不重抽规则
        条目（条目已存在，重抽会与模型条目重复），只做“收起”这个动作并原子落盘。
        返回实际收起的段 id。
        """
        covered = set(blob.get("covered_seg_ids") or [])
        written = self._blob_written_set(blob)
        done: list[str] = []
        for sid in seg_ids:
            if not sid or sid in covered or sid not in written:
                continue
            covered.add(sid)
            done.append(sid)
        if done:
            blob["covered_seg_ids"] = sorted(covered, key=lambda x: (len(x), x))
            blob["written_seg_ids"] = sorted(written, key=lambda x: (len(x), x))
            # 收起只改 covered 状态、不改条目内容与已写集合：不递增 blob.version——
            # 版本是过时校验的基准（docs/架构与逻辑.md §8），批之间正常的收起动作
            # 不能让下一批的结果被当成过时丢弃（否则每批之间都要白调一次模型）
            blob["updated_turn"] = int(current_turn)
            self._enforce_blob_budget(blob)
            self._remember_blob(store, memo, blob)
        return done

    def _backfill_uncovered_segments(
        self,
        store: SessionStore,
        memo: dict,
        blob: dict,
        seg_ids: list[str],
        segments_by_id: dict[str, dict],
        current_turn: int,
        constraints_data: dict | None = None,
    ) -> list[str]:
        """覆盖检查的补缺（docs/架构与逻辑.md §7）：模型只写了一半时，缺的段用规则条目顶上。

        每段用 ``rule_fold_backfill_item`` 补一条 ``origin: "rule"`` 的条目（§7
        去重口径同规则并入），段进入已写集合并记入“待模型重写”清单——不整批作废。
        注意补缺只“写”不“收”（§10：交结果只是写，收起在下一次 ``before_turn``）。
        返回补缺的段 id。
        """
        filled: list[str] = []
        written = self._blob_written_set(blob)
        changed = False
        max_chars = int(self.config.blob_item_max_chars)
        for sid in seg_ids:
            if not sid or sid in written:
                continue
            seg = segments_by_id.get(sid)
            if seg is None:
                continue
            entry = rule_fold_backfill_item(seg, max_chars=max_chars)
            text = str(entry.get("text") or "")
            if text:
                dup = find_duplicate_blob_item(blob, text)
                if dup is not None:
                    merged = {str(x) for x in (dup.get("source_seg_ids") or [])}
                    merged.add(sid)
                    dup["source_seg_ids"] = sorted(merged, key=lambda x: (len(x), x))
                else:
                    blob.setdefault("items", []).append(
                        {
                            "id": self._blob_next_item_id(blob),
                            "kind": str(entry.get("kind") or "done"),
                            "text": text,
                            "source_seg_ids": [str(x) for x in (entry.get("source_seg_ids") or [])],
                            "status": "keep",
                            "superseded_by": None,
                            "reason": "",
                            "born_turn": int(seg.get("turn", 0) or 0),
                            "last_touched_turn": int(current_turn),
                            "touched_count": 0,
                            "protected": False,
                            "origin": "rule",
                            "archived": False,
                        }
                    )
            written.add(sid)
            blob["written_seg_ids"] = sorted(written, key=lambda x: (len(x), x))
            blob["version"] = int(blob.get("version", 0)) + 1
            blob["updated_turn"] = int(current_turn)
            changed = True
            filled.append(sid)
        if changed:
            self._enforce_blob_budget(blob)
            self._remember_blob(store, memo, blob)
        return filled

    def _touch_blob_items(
        self,
        blob: dict,
        related_set: set,
        effective_query: str,
        current_turn: int,
    ) -> bool:
        """“被提到”判定：当前有效查询与条目来源段命中关联，或与条目文本有实体
        交集；命中则更新 ``last_touched_turn`` 与 ``touched_count``。返回是否有更新。"""
        query_entities = {normalize_match(e) for e in specific_entities(effective_query or "")}
        query_entities.discard("")
        touched = False
        for item in blob.get("items") or []:
            if not isinstance(item, dict) or str(item.get("status", "keep")) != "keep":
                continue
            hit = bool(set(item.get("source_seg_ids") or []) & related_set)
            if not hit:
                item_entities = {normalize_match(e) for e in specific_entities(str(item.get("text", "")))}
                item_entities.discard("")
                hit = entities_hit(query_entities, item_entities)
            if hit and int(item.get("last_touched_turn", 0) or 0) < int(current_turn):
                item["last_touched_turn"] = int(current_turn)
                item["touched_count"] = int(item.get("touched_count", 0) or 0) + 1
                touched = True
        return touched

    def _touch_facts(self, constraints_data: dict, effective_query: str, current_turn: int) -> bool:
        """事实条目的“被提到”：当前有效查询与事实文本有实体交集时更新
        ``last_touched_turn``（事实超上限淘汰时久未提到的先淘汰）。返回是否有更新。"""
        query_entities = {normalize_match(e) for e in specific_entities(effective_query or "")}
        query_entities.discard("")
        touched = False
        for item in constraints_data.get("items") or []:
            if not isinstance(item, dict) or item.get("kind") != "fact" or not item.get("active", True):
                continue
            item_entities = {normalize_match(e) for e in specific_entities(str(item.get("text", "")))}
            item_entities.discard("")
            if entities_hit(query_entities, item_entities):
                item["last_touched_turn"] = int(current_turn)
                touched = True
        return touched

    def _blob_nomination(
        self,
        blob: dict,
        current_turn: int,
        task_state: dict,
        constraints_data: dict,
    ) -> tuple[list[dict], list[str]]:
        """算法提名与受保护（docs/架构与逻辑.md §7）。返回 ``(提名清单, 受保护条目 id 列表)``。

        受保护：最近 ``blob_protect_turns`` 轮内被提示词提到过；``kind`` 为
        ``open`` 且对应任务未完成；来源段被活跃或暂停任务引用；文本含有效
        约束的原话。提名：不受保护且距上次被提到 ≥ ``blob_nominate_age`` 轮。
        纯函数：不改写 blob（受保护信息经 ``protected_ids`` 带出）。
        """
        cfg = self.config
        task_state = task_state if isinstance(task_state, dict) else {}
        active_or_paused_refs: set[str] = set()
        unfinished_tasks: list[dict] = []
        for bucket in ("active", "paused"):
            for rec in task_state.get(bucket) or []:
                active_or_paused_refs.update(str(x) for x in (rec.get("seg_refs") or []))
                if bucket == "active":
                    unfinished_tasks.append(rec)
        constraint_texts = [
            str(c.get("text", ""))
            for c in active_constraints(constraints_data)
            if str(c.get("text", "")).strip()
        ]
        nominees: list[dict] = []
        protected_ids: list[str] = []
        for item in blob.get("items") or []:
            if not isinstance(item, dict) or str(item.get("status", "keep")) != "keep":
                continue
            item_id = str(item.get("id") or "")
            last_touched = int(item.get("last_touched_turn", 0) or 0)
            age = max(0, int(current_turn) - last_touched)
            text = str(item.get("text", ""))
            protected = False
            if age < max(0, int(cfg.blob_protect_turns)):
                protected = True  # 最近被提到过
            if not protected and str(item.get("kind", "")) == "open":
                for rec in unfinished_tasks:
                    if task_matches_prompt(rec, text):
                        protected = True  # open 条目对应任务未完成
                        break
            if not protected and set(item.get("source_seg_ids") or []) & active_or_paused_refs:
                protected = True  # 来源段被活跃/暂停任务引用
            if not protected:
                for ctext in constraint_texts:
                    if ctext and ctext in text:
                        protected = True  # 文本含有效约束的原话
                        break
            if protected:
                # 受保护信息只经 protected_ids 带出，不改写 blob 条目——本函数是
                # 压缩计划的一部分，plan_compression 必须是纯函数（同输入同输出、
                # 不改输入），改写条目会让同一输入第二次调用得到不同结果
                protected_ids.append(item_id)
                continue
            if age >= max(0, int(cfg.blob_nominate_age)):
                nominees.append(
                    {
                        "id": item_id,
                        "kind": str(item.get("kind", "")),
                        "text": text,
                        "age_turns": age,
                        "touched_recently": False,
                        "protected": False,
                    }
                )
        return nominees, protected_ids

    # ------------------------------------------------------------------
    # 压缩计划（docs/架构与逻辑.md §4，三种场景共用）
    # ------------------------------------------------------------------
    def plan_compression(
        self,
        *,
        segments: list[dict],
        seg_states: dict,
        blob: dict,
        constraints_data: dict,
        state_current: dict,
        index_data: dict,
        effective_query: str,
        query_class: str,
        scene: str,
        current_turn: int,
        context_tokens: int,
        usable: int,
        soft_target: int,
        hard_target: int,
        backref_hits: set | None = None,
        prompt_aware: bool = True,
        prompt_priority: bool = True,
        task_state: dict | None = None,
        preamble_tokens: int = 0,
    ) -> dict:
        """压缩计划（算法部分）：定压什么、压多少、提名什么。

        输入事实/段/段状态/摘要块/约束/状态/有效查询/水位，输出：
        - ``related_set``：与有效查询强相关的段（保留原文，最多到硬水位）；
        - ``retained_turns`` / ``tail_kept_turns``：预算尾部窗口（docs/架构与逻辑.md §4 第 4 步，从最新往旧
          装到额度用完，最少 ``tail_min_turns`` 轮，``tail_turns``>0 时作为轮数上限）；
        - ``fold_candidates``：待并入集合（不在保留集、未并入，旧→新）；
        - ``soft_fold_candidates``：软到硬之间允许并入的段（任务已完成且已覆盖）；
        - ``stale_seg_ids``：明确陈旧的段（after_turn 任务清单只放这些）；
        - ``nominees`` / ``protected_ids``：算法提名与受保护（§7）。
        不调用模型；同输入同输出。
        """
        cfg = self.config
        seg_states = seg_states if isinstance(seg_states, dict) else {}
        blob = blob if isinstance(blob, dict) else default_blob()
        covered = {str(x) for x in (blob.get("covered_seg_ids") or [])}
        # 已写未收起的段（docs/架构与逻辑.md §2.4）：条目已在 blob、原文仍在视图——条目/约束/事实/
        # 索引行本轮不渲染，避免与原文重复（与回原文同一套排除逻辑）
        written_unc = self._blob_written_set(blob) - covered
        backref_hits = set(backref_hits or ())
        current_turn = int(current_turn)
        usable = max(1, int(usable))
        soft_target = max(1, int(soft_target))
        hard_target = max(1, int(hard_target))

        seg_by_id = {seg["seg_id"]: seg for seg in segments}
        active_sid = None
        for seg in segments:
            if int(seg["turn"]) == current_turn:
                active_sid = seg["seg_id"]  # 当前轮最后一个子段为活跃段

        # ---- 2) 关联度：沿用 classify/score，得到 related_set ----
        seg_raw_by_id = {seg["seg_id"]: seg.get("raw_text", "") for seg in segments}
        prior_infos: list[dict] = []
        for seg in segments:
            sid = seg["seg_id"]
            if sid == active_sid:
                continue
            entry = index_data.get("segments", {}).get(sid)
            if not isinstance(entry, dict):
                continue
            info = dict(entry)
            info["raw_text"] = seg_raw_by_id.get(sid, "")
            info["turn"] = int(seg["turn"])
            prior_infos.append(info)

        scores: dict[str, dict] = {}
        related_set: set[str] = set()
        hit_sids: set[str] = set()
        if prompt_aware:
            scoring_board = None
            if isinstance(task_state, dict) and task_state.get("active"):
                scoring_board = [
                    {"id": r.get("id", ""), "title": r.get("title", ""), "status": r.get("status", "")}
                    for r in task_state.get("active", [])
                ]
            for info in prior_infos:
                sid = info["seg_id"]
                scores[sid] = score_segment(
                    effective_query,
                    info,
                    task_board=scoring_board,
                    state=None,
                    prompt_class=query_class,
                )
                res = scores[sid]
                if res.get("entity_hit") or res.get("file_hit") or res.get("task_board_hit") or sid in backref_hits:
                    hit_sids.add(sid)
            related_set = self._select_related_segments(prior_infos, scores, backref_hits, query_class)

        # ---- 3) 固定块估算：系统消息/提示词、约束与事实、状态块、摘要块、索引行 ----
        # 固定块零开销（docs/架构与逻辑.md §4 第 3 步）：约束与事实只渲染来源段已不在视图原文里的
        # 条目；状态块/摘要块/索引行只在有过并入（或本轮即将并入）之后才计入。
        # 索引行只按“本轮实际收起”的段估算——已并入且没有回原文的段（§4 第 3 步）。
        expect_fold = bool(covered) or float(context_tokens) >= float(soft_target)

        def estimate_fixed_tokens(reactivated: set) -> int:
            """按给定回原文集合估算固定块（docs/架构与逻辑.md §4 第 3 步；回原文在 §4 第 4 步）。

            回原文段的条目、约束、事实、索引行本轮都不渲染（§2.4 渲染规则）。
            先按“无回原文”估一遍（偏保守），第 4 步试放之后按回原文集合重算——
            重算只会让固定块变小，方向安全。纯函数：同输入同输出，确定性不破。
            """
            reactivated = {str(x) for x in reactivated}
            in_view_sids = {
                seg["seg_id"]
                for seg in segments
                if seg["seg_id"] not in covered or seg["seg_id"] in reactivated
            }
            blob_excluded = reactivated | written_unc
            constraints_text = render_constraints_block(constraints_data, exclude_seg_ids=in_view_sids) or ""
            facts_text = render_facts_block(constraints_data, exclude_seg_ids=in_view_sids) or ""
            state_text = ""
            blob_text = ""
            if expect_fold:
                state_text = render_state_block(
                    state_current,
                    None,
                    cjk=cfg.cjk_tokens_per_char,
                    ascii=cfg.ascii_tokens_per_char,
                )
                _blob_render = render_blob_block(self._blob_renderable_items(blob, blob_excluded))
                blob_text = _blob_render[0] if _blob_render else ""
            fixed = (
                int(preamble_tokens)
                + self._est_text(constraints_text)
                + self._est_text(facts_text)
                + self._est_text(state_text)
                + self._est_text(blob_text)
            )
            # 索引行只按“已并入且本轮没有回原文”的段估算；估算用与装配同一套紧凑渲染
            if expect_fold:
                for seg in segments:
                    sid = seg["seg_id"]
                    if sid not in covered or sid in reactivated:
                        continue
                    entry = index_data.get("segments", {}).get(sid)
                    if isinstance(entry, dict):
                        st = seg_states.get(sid, {})
                        age = max(0, current_turn - int(st.get("last_touched_turn", seg["turn"])))
                        fixed += self._est_text(
                            render_l3_line(entry, age, int(cfg.user_summary_age), compact=True)
                        )
            return fixed

        # 第一遍：按“无回原文”估（此时回原文集合还未定，偏保守）
        fixed_tokens = estimate_fixed_tokens(set())

        # ---- 4) 原文保留集合：当前轮与活跃子段；提示词相关段；预算尾部窗口；
        #         回原文（docs/架构与逻辑.md §4 第 4 步）——related_set 里已并入的段，没到硬水位且
        #         预算放得下时按相关度从高到低逐个试放 ----
        use_hard_target = bool(prompt_priority) and bool(prompt_aware) and bool(related_set)
        target = hard_target if use_hard_target else soft_target
        reactivated_ids: list[str] = []
        react_budget = max(0, target - fixed_tokens)
        at_hard = float(context_tokens) >= float(hard_target)
        # 最少尾窗口径与主循环一致（max(0, …)）
        trial_min_tail_turns = max(0, int(cfg.tail_min_turns))
        if not at_hard:
            react_candidates = sorted(
                [sid for sid in related_set if sid in covered],
                key=lambda sid: -float(scores.get(sid, {}).get("score", 0.0)),
            )
            for sid in react_candidates:
                seg = seg_by_id.get(sid)
                if seg is None:
                    continue
                seg_tokens = self._est_msgs(seg.get("messages", []) or [])
                # 固定块 + 未收起的相关段原文 + 回原文段 + 最少尾部轮数 ≤ target 才放。
                # related_set 里没被回原文且未收起的相关段会以原文出现在最终视图
                # （§4 第 4 步），判定必须把它们扣掉——否则高估可用预算、回原文放多、
                # 视图超 target，之后只能靠降级并入无关旧段补缺。已收起的相关段
                # 不回原文时渲染的是索引行，已计入固定块，不按原文重复扣。
                related_kept_tokens = 0
                for other in related_set:
                    if other == sid or other in reactivated_ids or other in covered:
                        continue
                    other_seg = seg_by_id.get(other)
                    if other_seg is not None:
                        related_kept_tokens += self._est_msgs(other_seg.get("messages", []) or [])
                min_tail_tokens = 0
                if trial_min_tail_turns > 0:
                    prior_turn_list = sorted({int(s["turn"]) for s in segments})
                    for turn_id in prior_turn_list[-trial_min_tail_turns:]:
                        if turn_id == current_turn:
                            continue
                        for s2 in segments:
                            if int(s2["turn"]) == turn_id and s2["seg_id"] not in covered:
                                min_tail_tokens += self._est_msgs(s2.get("messages", []) or [])
                if react_budget - seg_tokens - related_kept_tokens - min_tail_tokens < 0:
                    continue
                reactivated_ids.append(sid)
                react_budget -= seg_tokens

        # 回原文集合定下后按其重算固定块（docs/架构与逻辑.md §4 第 4 步：回原文段的条目、约束、
        # 事实、索引行本轮都不渲染）。重算只会让固定块变小、尾窗预算变大，
        # 方向安全；估算与确定性不受影响（estimate_fixed_tokens 纯函数）。
        if reactivated_ids:
            fixed_tokens = estimate_fixed_tokens(set(reactivated_ids))

        related_tokens = 0
        for sid in related_set:
            seg = seg_by_id.get(sid)
            if seg is not None and sid not in reactivated_ids:
                related_tokens += self._est_msgs(seg.get("messages", []) or [])
        tail_budget = max(0, target - fixed_tokens - related_tokens)

        def turn_segments(turn: int) -> list[dict]:
            return [s for s in segments if int(s["turn"]) == turn]

        all_turns = sorted({int(s["turn"]) for s in segments})
        retained_turns: set[int] = {current_turn} if any(int(s["turn"]) == current_turn for s in segments) else set()
        # 预算尾部窗口：从最新往旧装，直到额度用完；最少 tail_min_turns 轮
        # （预算再紧也保留）；tail_turns>0 时作为轮数上限
        tail_kept = 0
        min_turns = max(0, int(cfg.tail_min_turns))
        for turn in reversed(all_turns):
            if turn == current_turn:
                continue
            segs = turn_segments(turn)
            live = [s for s in segs if s["seg_id"] not in covered]
            if not live:
                continue  # 整轮已并入：不占尾窗名额
            if int(cfg.tail_turns) > 0 and tail_kept >= int(cfg.tail_turns):
                break  # 轮数上限
            turn_tokens = sum(self._est_msgs(s.get("messages", []) or []) for s in live)
            if tail_kept >= min_turns and turn_tokens > tail_budget:
                break  # 额度用完（最少轮数已保住）
            retained_turns.add(turn)
            tail_kept += 1
            tail_budget -= turn_tokens
            if tail_budget <= 0:
                break

        # ---- 5) 待并入集合：不在保留集合里、且未并入，旧到新 ----
        fold_candidates: list[str] = []
        for seg in sorted(segments, key=lambda x: (int(x["turn"]), int(x.get("start_seq", 0)))):
            sid = seg["seg_id"]
            if sid in covered:
                continue
            if int(seg["turn"]) in retained_turns or sid in related_set:
                continue
            fold_candidates.append(sid)

        # 软到硬之间允许并入的段：任务已完成且已覆盖（closed=done 且不被活跃/暂停任务引用）
        active_or_paused_refs: set[str] = set()
        if isinstance(task_state, dict):
            for bucket in ("active", "paused"):
                for rec in task_state.get(bucket) or []:
                    active_or_paused_refs.update(str(x) for x in (rec.get("seg_refs") or []))
        soft_fold_candidates: list[str] = []
        for sid in fold_candidates:
            st = seg_states.get(sid, {})
            if bool(st.get("closed", False)) and str(st.get("close_status", "open")) == "done":
                if sid not in active_or_paused_refs:
                    soft_fold_candidates.append(sid)

        # ---- 明确陈旧（after_turn 任务清单，docs/架构与逻辑.md §4 第 7 步修订口径）：不在预算尾部
        #      窗口内（fold_candidates 的前提）、已收尾、不在与刚结束的有效查询相关
        #      的集合里——不要求“连续无关”（一个任务干到底的会话每轮都是“继续”，
        #      原设计永远攒不出后台任务，每次到硬水位都得等同步调用）。写摘要不改变
        #      视图（已写未收起的段其条目不渲染，相关的段以后还能回原文），提前写
        #      没有副作用。已写的段不进任务清单（模型/规则已写出条目）。
        stale_seg_ids: list[str] = []
        written_all = written_unc | (self._blob_written_set(blob) & covered)
        for sid in fold_candidates:
            st = seg_states.get(sid, {})
            if not bool(st.get("closed", False)):
                continue
            if sid in written_all:
                continue
            stale_seg_ids.append(sid)

        # ---- 7) 算法提名与受保护 ----
        nominees, protected_ids = self._blob_nomination(
            blob, current_turn, task_state or {}, constraints_data
        )

        pressure = round(float(context_tokens) / float(usable), 6) if usable else 0.0
        return {
            "scene": scene,
            "effective_query": effective_query,
            "query_class": query_class,
            "scores": scores,
            "hit_sids": hit_sids,
            "related_set": related_set,
            "covered": covered,
            "reactivated_ids": reactivated_ids,
            "retained_turns": retained_turns,
            "tail_kept_turns": tail_kept,
            "fold_candidates": fold_candidates,
            "soft_fold_candidates": soft_fold_candidates,
            "stale_seg_ids": stale_seg_ids,
            "nominees": nominees,
            "protected_ids": protected_ids,
            "fixed_tokens": int(fixed_tokens),
            "related_tokens": int(related_tokens),
            "target": int(target),
            "use_hard_target": bool(use_hard_target),
            "pressure": pressure,
            "job_reason": "soft_watermark",
        }

    # ------------------------------------------------------------------
    # 摘要任务（docs/架构与逻辑.md §6.1 / §14.1：同一会话同时只有一条活动任务）
    # ------------------------------------------------------------------
    @staticmethod
    def _job_segment_text(seg: dict) -> str:
        """把段原文转成任务请求用的文本：用户/助手文本逐字，工具输出按上限截断。

        预算内的单元逐字保留；超预算的单元按剩余预算截断（保留前缀）而不是整条
        丢弃——丢弃会让请求体里该段没有正文，模型无正文可摘，白费一次调用
        （docs/架构与逻辑.md §6.2）。
        """
        lines: list[str] = []
        total = 0
        for unit in seg.get("units", []) or []:
            utype = unit.get("type")
            if utype == "reasoning":
                continue
            if utype == "tool_result":
                content = str(unit.get("content", ""))
                if len(content) > _JOB_TOOL_CHARS:
                    content = content[:_JOB_TOOL_CHARS] + f"…（截断，原长 {len(content)}）"
                line = f"[工具结果 {unit.get('name') or unit.get('tool_call_id') or ''}] " + content
            else:
                line = unit_text(unit)
            if not line:
                continue
            remaining = _JOB_SEG_MAX_CHARS - total
            if remaining <= 0:
                break
            if len(line) > remaining:
                line = line[:remaining]
            lines.append(line)
            total += len(line) + 1
        return "\n".join(lines)

    @staticmethod
    def _recent_prompts(
        facts: list[dict],
        limit: int = _JOB_RECENT_PROMPTS,
        max_chars: int = _JOB_RECENT_PROMPT_CHARS,
    ) -> list[str]:
        """事实层里最近几条真实用户提示词（去重保序，旧→新；docs/架构与逻辑.md §6.2 请求体成本：
        每条截到 80 个字符、最多 5 条）。"""
        seen: list[str] = []
        for msg in facts or []:
            if isinstance(msg, dict) and msg.get("role") == "user":
                text = message_text(msg).strip()
                if text and text not in seen:
                    seen.append(text)
        return [t[: max(1, int(max_chars))] for t in seen[-max(1, int(limit)) :]]

    def _split_job_batches(self, seg_ids: list[str], segments_by_id: dict[str, dict]) -> list[list[str]]:
        """按 ``summary_batch_max_tokens`` 简单切批（细化的失败重试不在此层）。"""
        max_tokens = max(1, int(self.config.summary_batch_max_tokens))
        batches: list[list[str]] = []
        cur: list[str] = []
        cur_tokens = 0
        for sid in seg_ids:
            seg = segments_by_id.get(sid)
            tokens = self._est_text(self._job_segment_text(seg)) if seg else 0
            if cur and cur_tokens + tokens > max_tokens:
                batches.append(cur)
                cur, cur_tokens = [], 0
            cur.append(sid)
            cur_tokens += tokens
        if cur:
            batches.append(cur)
        return batches

    def _build_request_user(
        self,
        *,
        batch_ids: list[str],
        segments_by_id: dict[str, dict],
        blob: dict,
        facts: list[dict],
        current_turn: int,
        task_state: dict,
        nominees: list[dict] | None = None,
        reason: str = "soft_watermark",
        pressure: float = 0.0,
    ) -> dict:
        """构造一次大调用的 ``request.user``（docs/架构与逻辑.md §6.2 契约 + 请求体成本规则）。

        - ``current_items``：只放被提名的旧条目（带 id / kind / 全文 / 来源段），
          语义是“需要模型裁定的条目”——从请求结构上保证模型没有可回显的东西：
          未被提名的旧条目不给 id；
        - ``existing_items``：其余旧条目，只有 ``kind`` 与 ``text``（前 80 个字符），
          不带 id——语义是“摘要块里已有的条目，只供避免重复，不要对它们输出
          任何内容”（docs/架构与逻辑.md §6.2：整块全文随每次任务重发太贵）；
          并按 §6.2 限流：只发最近被提到的一批（条数与总 token 双上限），否则
          长会话里这部分会把 summary_batch_max_tokens 挤爆；
        - ``recent_prompts``：每条截到 80 个字符、最多 5 条；
        - 提名清单只随第 0 批发送（提名是 blob 级的，一次任务只在第一批裁定）：
          非第 0 批的 ``current_items`` 为空。
        """
        nominee_ids = {str(n.get("id") or "") for n in (nominees or [])}
        current_items: list[dict] = []
        existing_all: list[tuple[int, int, dict]] = []  # (last_touched_turn, 创建顺序, 条目)
        for order, item in enumerate(self._blob_renderable_items(blob)):
            iid = str(item.get("id") or "")
            text = str(item.get("text") or "")
            kind = str(item.get("kind") or "")
            if iid in nominee_ids:
                current_items.append(
                    {
                        "id": iid,
                        "kind": kind,
                        "text": text,
                        "source_seg_ids": [str(x) for x in (item.get("source_seg_ids") or [])],
                    }
                )
            else:
                # 前 80 个字符（[:80]，docs/架构与逻辑.md §6.2：够模型避免重复即可；
                # 不带 id——模型对已有条目没有任何要输出的内容）
                existing_all.append(
                    (
                        int(item.get("last_touched_turn", 0) or 0),
                        order,
                        {"kind": kind, "text": text[:_JOB_ITEM_TEXT_CHARS]},
                    )
                )
        # existing_items 限流（docs/架构与逻辑.md §6.2）：先按 last_touched_turn 新→旧、
        # 再按创建顺序新→旧排序；逐条累计 token，超过总 token 上限即停；被提名的
        # 条目不受影响（仍全文进 current_items）。引擎自己的去重
        # （find_duplicate_blob_item）不看这个清单，限流不会让重复条目入库。
        max_existing_tokens = max(1, int(int(self.config.summary_batch_max_tokens) * _EXISTING_ITEMS_TOKEN_RATIO))
        used_tokens = 0
        existing_items: list[dict] = []
        for _last_touched, order, entry in sorted(existing_all, key=lambda x: (-x[0], -x[1])):
            if len(existing_items) >= _EXISTING_ITEMS_MAX_COUNT:
                break
            cost = self._est_text(json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            if existing_items and used_tokens + cost > max_existing_tokens:
                break  # 超限即停；至少保留最新一条
            existing_items.append({"kind": entry["kind"], "text": entry["text"]})
            used_tokens += cost
        return {
            "plan": {
                "reason": str(reason),
                "pressure": pressure,
                "segments_to_fold": list(batch_ids),
                "nominees": [
                    {
                        "id": str(n.get("id") or ""),
                        "kind": str(n.get("kind") or ""),
                        "text": str(n.get("text") or ""),
                        "age_turns": int(n.get("age_turns", 0) or 0),
                        "touched_recently": bool(n.get("touched_recently", False)),
                        "protected": bool(n.get("protected", False)),
                    }
                    for n in (nominees or [])
                ],
                "recent_prompts": self._recent_prompts(facts),
                "active_tasks": [
                    {"title": str(r.get("title") or ""), "status": str(r.get("status") or "")}
                    for r in (task_state.get("active") or [])
                ],
            },
            "current_items": current_items,
            "existing_items": existing_items,
            "segments": [
                {
                    "seg_id": sid,
                    "turn": int(segments_by_id[sid].get("turn", 0) or 0),
                    "user_messages": [str(m) for m in segment_user_messages(segments_by_id[sid])],
                    "text": self._job_segment_text(segments_by_id[sid]),
                }
                for sid in batch_ids
            ],
        }

    def _make_job_dict(
        self,
        *,
        job_id: str,
        batches: list[list[str]],
        batch_index: int,
        segments_by_id: dict[str, dict],
        blob: dict,
        facts: list[dict],
        current_turn: int,
        task_state: dict,
        nominees: list[dict] | None,
        protected_ids: list[str],
        reason: str,
        pressure: float,
        base_blob_version: int,
        created_turn: int,
    ) -> dict:
        """组装任务 dict（docs/架构与逻辑.md §6.1 / §14.1 的 summary_job.json 文档）。不落盘。"""
        batch_ids = list(batches[int(batch_index)])
        # 提名清单只随第 0 批发送；后续批不再带 nominees（裁定只在第一批处理）
        batch_nominees = list(nominees or []) if int(batch_index) == 0 else []
        request_user = self._build_request_user(
            batch_ids=batch_ids,
            segments_by_id=segments_by_id,
            blob=blob,
            facts=facts,
            current_turn=current_turn,
            task_state=task_state,
            nominees=batch_nominees,
            reason=reason,
            pressure=pressure,
        )
        return {
            "job_id": job_id,
            "state": "pending",
            "request": {
                "system": SUMMARY_SYSTEM_PROMPT,
                "user": json.dumps(request_user, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            },
            "context": {
                "seg_ids": list(batch_ids),
                "base_blob_version": int(base_blob_version),
                "nominee_ids": [str(n.get("id") or "") for n in batch_nominees],
                "protected_ids": [str(x) for x in (protected_ids or [])],
                "reason": str(reason),
            },
            # batches：完整批次清单，供 submit_summary_result 推进后续批与失败拆批
            "batches": [list(b) for b in batches],
            "batch": {"index": int(batch_index), "total": len(batches)},
            # 本批落盘时对应的 blob 版本（过时校验基准；初始 = 任务创建时的版本）
            "last_batch_blob_version": int(base_blob_version),
            # 任务创建时已写的段（docs/架构与逻辑.md §6.1 已写集合快照）：崩溃恢复用它区分“本批新写
            # 出的段”与创建前就写过的段（升级任务的全部段都在快照里，不触发恢复）
            "pre_written_seg_ids": [],
            "created_turn": int(created_turn),
            "attempts": 0,
            "last_error": "",
        }

    def _build_summary_job(
        self,
        store: SessionStore,
        memo: dict,
        session_data: dict,
        *,
        plan: dict,
        segments_by_id: dict[str, dict],
        blob: dict,
        facts: list[dict],
        current_turn: int,
        task_state: dict,
        context_tokens: int = 0,
    ) -> dict | None:
        """构造一条摘要任务（docs/架构与逻辑.md §6.1 契约）并原子写 summary_job.json。

        - 同一会话同时只有一条活动任务；已有 pending 任务时不新建；
        - 任务节流（§4 第 7 步）：陈旧段原文合计 ≥ ``summary_min_job_tokens``
          （默认 0 = 自动 max(500, 可用预算 × 8%)），或压力已逼近硬水位
          （context_tokens ≥ 可用预算 × (hard_threshold − 0.05)）才发任务；
        - 一次压缩按 ``summary_batch_max_tokens`` 拆批，本次只发出第 0 批，
          后续批次由结果处理方（submit_summary_result）接续发出；
        - “待模型重写”清单里的段并入任务清单（升级任务，至多一次，不受节流）。
        """
        pending = store.load_summary_job()
        if pending is not None and str(pending.get("state", "")) == "pending":
            return None  # 已有活动任务
        seg_ids = [sid for sid in (plan.get("stale_seg_ids") or []) if sid in segments_by_id]
        # 升级任务（docs/架构与逻辑.md §8 失败路径）：上一轮规则兜底的段随本次任务重发，至多一次
        rewrite_pending = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
        upgrade_now = bool(rewrite_pending) and not bool(session_data.get("summary_upgrade_used", False))
        if upgrade_now:
            for sid in rewrite_pending:
                if sid in segments_by_id and sid not in seg_ids:
                    seg_ids.append(sid)
        if not seg_ids:
            return None
        # 任务节流（升级任务不受节流：失败兜底的内容要尽快重写，docs/架构与逻辑.md §8）
        if not upgrade_now:
            usable_budget_now = max(1, int(self.config.usable_budget()))
            min_job_tokens = int(self.config.summary_min_job_tokens or 0)
            if min_job_tokens <= 0:
                min_job_tokens = max(500, int(usable_budget_now * 0.08))
            stale_tokens = sum(
                self._est_text(self._job_segment_text(segments_by_id[sid]))
                for sid in seg_ids
                if sid in segments_by_id
            )
            pressure_ok = float(context_tokens) >= float(usable_budget_now) * (
                float(self.config.hard_threshold) - 0.05
            )
            if stale_tokens < min_job_tokens and not pressure_ok:
                return None
        batches = self._split_job_batches(seg_ids, segments_by_id)
        nominees = list(plan.get("nominees") or [])
        seq = int(session_data.get("summary_job_seq", 0) or 0) + 1
        session_data["summary_job_seq"] = seq
        job = self._make_job_dict(
            job_id=f"j-{seq:06d}",
            batches=batches,
            batch_index=0,
            segments_by_id=segments_by_id,
            blob=blob,
            facts=facts,
            current_turn=current_turn,
            task_state=task_state,
            nominees=nominees,
            protected_ids=[str(x) for x in (plan.get("protected_ids") or [])],
            reason=str(plan.get("job_reason", "soft_watermark")),
            pressure=float(plan.get("pressure", 0.0) or 0.0),
            base_blob_version=int(blob.get("version", 0)),
            created_turn=int(current_turn),
        )
        job["pre_written_seg_ids"] = sorted(self._blob_written_set(blob), key=lambda x: (len(x), x))
        # 升级任务已经发出：清掉待重写清单并记“至多一次”已用掉
        if rewrite_pending:
            session_data["rewrite_pending_seg_ids"] = []
            session_data["summary_upgrade_used"] = True
        store.save_summary_job(job)
        return job

    def take_summary_job(self, session_id: str) -> dict | None:
        """取当前待执行的摘要任务（宿主后台执行）；没有待执行任务时返回 None。

        任务在结果提交（submit_summary_result）前保持 pending，重复取到的是
        同一条任务；同一会话同时只有一条活动任务。
        取之前先做崩溃恢复检查（§8）：blob.json 已写而任务状态没写时，按
        blob.json 的已写集合重建剩余批次（已全部写完则推进/完结任务）。
        """
        store = self._store(session_id)
        memo = self._memo_for(session_id)
        job = store.load_summary_job()
        if job is None or str(job.get("state", "")) != "pending":
            return None
        blob = self._load_blob(store, memo)
        session_data = self._load_cached_json(store, memo, "session.json", store.load_session)
        if not isinstance(session_data, dict):
            session_data = {}
        session_snap = json.dumps(session_data, ensure_ascii=False, sort_keys=True, default=str)
        job = self._recover_summary_job(store, memo, session_data, blob, job)
        # session.json 只在崩溃恢复确实改动了会话数据时才写（docs/架构与逻辑.md §6.1），
        # 不随每次取任务无条件落盘
        if json.dumps(session_data, ensure_ascii=False, sort_keys=True, default=str) != session_snap:
            store.save_session(session_data)
        self._remember_json(store, memo, "session.json", session_data)
        job = store.load_summary_job()
        if job is not None and str(job.get("state", "")) == "pending":
            return copy.deepcopy(job)
        return None

    # ------------------------------------------------------------------
    # 摘要任务：结果提交（docs/架构与逻辑.md §7 / §8 / §10）
    # ------------------------------------------------------------------
    @staticmethod
    def _failure_kind_from_error(error: Any) -> str:
        """从宿主传来的 error 里解析失败类别（SummaryRunnerError 的 str 形如
        ``[kind] message``）；解析不出按 http，result=None 且无信息按 timeout。"""
        text = str(error or "").strip()
        if not text:
            return "timeout"
        m = re.match(r"^\[(\w+)\]", text)
        if m and m.group(1) in ("timeout", "http", "auth", "quota", "truncated", "parse", "bad_response"):
            return m.group(1)
        return "http"

    def _load_job_segments(self, store: SessionStore, memo: dict, session_data: dict) -> dict[str, dict]:
        """从事实层重建段对象（submit 摘要结果时没有宿主 messages 入参）。

        任务里的段在生成任务时已存在于事实层；段 id 是稳定键（sNNN[.k]）。
        """
        facts = store.read_facts()
        boundaries = self._effective_boundaries(facts, session_data, None)
        _p, segments = split_preamble(
            facts,
            raw_cache=memo.setdefault("seg_raw_cache", {}),
            boundaries=boundaries,
        )
        return {seg["seg_id"]: seg for seg in segments}

    def _persist_summary_state(
        self,
        store: SessionStore,
        memo: dict,
        session_data: dict,
        constraints_data: dict | None,
        state_data: dict | None,
        state_changed: bool,
        constraints_changed: bool,
    ) -> None:
        """摘要提交路径的派生物落盘：session.json 随提交写入（待重写清单可能变化），
        constraints.json 与 state.json 只在确有变化时写。调用方保证在
        save_summary_job 之前调用（docs/架构与逻辑.md §8：任务状态最后写）。"""
        store.save_session(session_data)
        self._remember_json(store, memo, "session.json", session_data)
        if constraints_changed and constraints_data is not None:
            store.save_constraints(constraints_data)
            self._remember_json(store, memo, "constraints.json", constraints_data)
        if state_changed and state_data is not None:
            store.save_state(state_data)
            self._remember_json(store, memo, "state.json", state_data)

    def _merge_validated_result(
        self,
        store: SessionStore,
        memo: dict,
        blob: dict,
        parsed: dict,
        nominee_ids: list[str],
        segments_by_id: dict[str, dict],
        current_turn: int,
        constraints_data: dict,
        state_data: dict,
    ) -> tuple[list[str], bool, list[str]]:
        """把验收通过的结果合并进摘要块（docs/架构与逻辑.md §7）。

        返回 ``(模型覆盖段, 工作状态是否变化, 合并阶段问题清单)``。

        - 新条目分配 blob 自己的 id（iNNNN），``origin: "llm"``，来源段只含本批段
          （validate 已校验）；去重：与已有条目相同（去空白、忽略大小写）不新增，
          来源段并进旧条目；
        - 提名裁定落地：``dropped`` 验收后删除；``superseded`` 保留但不渲染；
          ``keep`` 原样，且视为被提到（``last_touched_turn`` 刷新为当前轮——模型
          重新看过并确认保留，否则下一轮又满足提名年龄、同一批老条目被反复提名，
          docs/架构与逻辑.md §7）；引擎补的默认 keep（``defaulted``）不算；
        - ``superseded_by`` 不落悬空指针（docs/架构与逻辑.md §5.1）：指向本批新
          条目临时 id 的改写成 blob 自己的条目 id；全部落地后再校验一次，目标
          已不存在（如指向本批另一条被 dropped 的裁定）就改回 keep 并记入问题清单；
        - 没被提名的旧条目原样保留（引擎不依赖模型重写）；
        - 事实走 ``add_facts``（validate 已逐字校验，add_facts 再校验一次）；
        - ``state_delta`` 经 ``normalize_delta`` 规范化后 ``merge_delta`` 进工作状态。
        """
        covered = set(blob.get("covered_seg_ids") or [])
        written = self._blob_written_set(blob)
        touched_sids: set[str] = set()
        nominee_set = {str(x) for x in (nominee_ids or [])}
        merge_issues: list[str] = []

        # 1) 提名裁定落地（id 是 blob 旧条目）
        by_id = {str(it.get("id") or ""): it for it in (blob.get("items") or []) if isinstance(it, dict)}
        for entry in parsed.get("items") or []:
            iid = str(entry.get("id") or "")
            if iid not in nominee_set:
                continue
            status = str(entry.get("status") or "keep")
            old = by_id.get(iid)
            if old is None:
                continue  # 旧条目已不存在（先前被删），裁定落空
            if status == "dropped":
                blob["items"].remove(old)
                by_id.pop(iid, None)
            elif status == "superseded":
                old["status"] = "superseded"
                old["superseded_by"] = entry.get("superseded_by")
                old["reason"] = str(entry.get("reason") or "")
            elif status == "keep" and not entry.get("defaulted"):
                # 模型给出 keep 裁定：视为被提到（刷新提名年龄基准，§7）
                old["last_touched_turn"] = int(current_turn)
            # 引擎补的默认 keep（defaulted）：模型没看过，原样保留、不刷新

        # 2) 新条目（模型起的临时 id）：去重后分配 blob id；记录 临时 id → blob id 映射，
        #    供裁定里指向本批新条目的 superseded_by 改写（B8：临时 id 合并后不存在）
        id_map: dict[str, str] = {}
        for entry in parsed.get("items") or []:
            iid = str(entry.get("id") or "")
            if iid in nominee_set:
                continue  # 裁定已在第 1 步落地
            text = str(entry.get("text") or "")
            src = [str(x) for x in (entry.get("source_seg_ids") or [])]
            if not text or not src:
                continue
            dup = find_duplicate_blob_item(blob, text)
            if dup is not None:
                merged = {str(x) for x in (dup.get("source_seg_ids") or [])}
                merged.update(src)
                dup["source_seg_ids"] = sorted(merged, key=lambda x: (len(x), x))
                id_map[iid] = str(dup.get("id") or "")
            else:
                item = {
                    "id": self._blob_next_item_id(blob),
                    "kind": str(entry.get("kind") or "done"),
                    "text": text,
                    "source_seg_ids": src,
                    "status": "keep",
                    "superseded_by": None,
                    "reason": "",
                    "born_turn": int(current_turn),
                    "last_touched_turn": int(current_turn),
                    "touched_count": 0,
                    "protected": False,
                    "origin": "llm",
                    "archived": False,
                }
                blob.setdefault("items", []).append(item)
                by_id[item["id"]] = item
                id_map[iid] = item["id"]
            touched_sids.update(src)

        # 2.5) 裁定指向本批新条目临时 id 的：改写成 blob 自己的条目 id
        for it in blob.get("items") or []:
            if not isinstance(it, dict) or str(it.get("status", "")) != "superseded":
                continue
            target = it.get("superseded_by")
            if target is not None and str(target) in id_map:
                it["superseded_by"] = id_map[str(target)]

        # 2.6) 悬空指针兜底（docs/架构与逻辑.md §5.1）：superseded_by 必须指向 blob 里
        #      真实存在的条目 id——目标是本批另一条被 dropped 的裁定（已删除）或任何
        #      不存在的 id 时，改回 keep 并记入问题清单
        existing_ids = {str(it.get("id") or "") for it in (blob.get("items") or []) if isinstance(it, dict)}
        for it in blob.get("items") or []:
            if not isinstance(it, dict) or str(it.get("status", "")) != "superseded":
                continue
            target = str(it.get("superseded_by") or "")
            own_id = str(it.get("id") or "")
            if not target or target not in existing_ids or target == own_id:
                merge_issues.append(f"条目 {own_id} 的 superseded_by 指向不存在的条目，已改回 keep")
                it["status"] = "keep"
                it["superseded_by"] = None

        # 3) 用户事实（逐字）进约束存储（docs/架构与逻辑.md §5.2：事实不存摘要块）
        constraints_changed = False
        facts_by_seg: dict[str, list[dict]] = {}
        for fact in parsed.get("facts") or []:
            sid = str(fact.get("source_seg_id") or "")
            if sid:
                facts_by_seg.setdefault(sid, []).append({"text": str(fact.get("text") or "")})
        for sid, items in facts_by_seg.items():
            seg = segments_by_id.get(sid)
            user_text = "\n".join(segment_user_messages(seg)) if seg else ""
            added = add_facts(
                constraints_data,
                seg_id=sid,
                turn=int(seg.get("turn", 0) or 0) if seg else int(current_turn),
                raw_items=items,
                user_text=user_text,
                max_tokens=int(self.config.facts_max_tokens),
                cjk=self.config.cjk_tokens_per_char,
                ascii=self.config.ascii_tokens_per_char,
            )
            if added:
                constraints_changed = True

        # 4) 工作状态增量：规范化后合并（带版本历史）
        state_changed = False
        delta = parsed.get("state_delta") or {}
        if any(str(delta.get(k) or "") for k in ("goal", "next_step")) or any(
            delta.get(k) for k in ("task_progress", "value_changes", "open_questions", "entities")
        ):
            norm = normalize_delta(delta)
            state_data["current"] = merge_delta(state_data["current"], norm)
            state_data["version"] = int(state_data.get("version", 0)) + 1
            state_data.setdefault("history", []).append(
                {
                    "version": int(state_data["version"]),
                    "turn": int(current_turn),
                    "seg_id": ",".join(sorted(touched_sids)),
                    "delta": norm,
                    "state": copy.deepcopy(state_data["current"]),
                    "origin": "summary_job",
                }
            )
            state_changed = True

        # 5) 已写集合（docs/架构与逻辑.md §2.4 只增不减）：模型覆盖的段全部记入（收起留给下一次 before_turn）
        model_covered = [str(x) for x in (parsed.get("covered_seg_ids") or [])]
        written.update(model_covered)
        touched_sids.update(model_covered)
        if touched_sids:
            blob["written_seg_ids"] = sorted(written, key=lambda x: (len(x), x))
            blob["version"] = int(blob.get("version", 0)) + 1
            blob["updated_turn"] = int(current_turn)
        if touched_sids or constraints_changed or state_changed:
            self._enforce_blob_budget(blob)
            self._remember_blob(store, memo, blob)
        return model_covered, state_changed, merge_issues

    def _advance_or_rebuild_job(
        self,
        job: dict,
        *,
        store: SessionStore,
        memo: dict,
        session_data: dict,
        blob: dict,
        new_batches: list[list[str]] | None,
        next_index: int,
        base_blob_version: int,
    ) -> dict:
        """推进到下一批（或重建当前批），返回可直接落盘的新任务 dict。

        重建请求体按当前 blob / 事实层现算（docs/架构与逻辑.md §6.2）；提名清单仍随
        第 0 批发送（提名是 blob 级的，裁定只在任务的第 0 批处理——拆批重建时把原
        任务的提名清单带到重建后的第 0 批，后续批不带，条目现值从 blob 取）。
        ``pre_written_seg_ids`` 原样保留：升级任务（重写已写段的段）对半拆批后，
        批内段仍全部在快照里，崩溃恢复不会把“本批需新写”误判成“本批已完成”
        而空转收尾（docs/架构与逻辑.md §6.1 已写集合快照）。
        """
        context = job.get("context") or {}
        old_batches = [list(b) for b in (job.get("batches") or [context.get("seg_ids") or []])]
        attempts = int(job.get("attempts", 0) or 0)
        # 从 blob 现值重建提名条目（id / kind / text；age 等展示字段不再准确，置 0）。
        # 条目已不存在（先前裁定已删除）的不再提名
        nominee_ids = [str(x) for x in (context.get("nominee_ids") or [])]
        blob_by_id = {str(it.get("id") or ""): it for it in (blob.get("items") or []) if isinstance(it, dict)}
        nominees: list[dict] = []
        for nid in nominee_ids:
            old_item = blob_by_id.get(nid)
            if old_item is None:
                continue
            nominees.append(
                {
                    "id": nid,
                    "kind": str(old_item.get("kind", "")),
                    "text": str(old_item.get("text", "")),
                    "age_turns": 0,
                    "touched_recently": False,
                    "protected": False,
                }
            )
        rebuilt = self._make_job_dict(
            job_id=str(job.get("job_id") or ""),
            batches=new_batches if new_batches is not None else old_batches,
            batch_index=int(next_index),
            segments_by_id=self._load_job_segments(store, memo, session_data),
            blob=blob,
            facts=store.read_facts(),
            current_turn=int(job.get("created_turn", 0) or 0),
            task_state=normalize_task_state(session_data.get("task_state")),
            nominees=nominees,
            protected_ids=[str(x) for x in (context.get("protected_ids") or [])],
            reason=str(context.get("reason") or "soft_watermark"),
            pressure=0.0,
            base_blob_version=int(base_blob_version),
            created_turn=int(job.get("created_turn", 0) or 0),
        )
        rebuilt["attempts"] = attempts + 1
        rebuilt["last_error"] = str(job.get("last_error") or "")
        rebuilt["pre_written_seg_ids"] = [str(x) for x in (job.get("pre_written_seg_ids") or [])]
        return rebuilt

    def submit_summary_result(
        self,
        session_id: str,
        job_id: str,
        result=None,
        error: str = "",
    ) -> dict:
        """宿主交回摘要任务结果（docs/架构与逻辑.md §10）。返回记账 dict：

        ``state``：``done`` 最后一批已落盘 / ``pending`` 本批已落盘且还有后续批
        （或失败批次已对半拆开等待重试）/ ``failed`` 本批走完失败路径、规则已兜底 /
        ``ignored`` 过时或重复提交 / ``unavailable`` 模型已标记不可用、直接走了规则；
        ``reason``：失败类别（成功为空串）；另有 ``batch_index`` / ``batch_total`` /
        ``partial`` / ``written_seg_ids`` / ``uncovered_seg_ids`` / ``issues`` /
        ``ignored_rulings``（本批被忽略的“非本批提名条目”裁定条数，宿主与评测据此
        判断模型是否还在回显，docs/架构与逻辑.md §6.3 / §7）。
        失败类别为 auth / quota 的提交**第一次**就返回 ``unavailable``（同时标记本
        会话模型不可用），不用等到下一次提交；旧批结果的重复提交返回
        ``ignored`` + ``reason="stale_batch"``（docs/架构与逻辑.md §8）。

        流程（§10）：校验 job_id 与 state → 过时校验（base blob 版本）→ 解析 →
        验收 → 合并 → 落盘。落盘顺序（§8 崩溃行）：blob.json → constraints.json
        （事实）→ state.json → summary_job.json（任务状态最后写）。交结果只是
        “写”（段进入已写集合），真正收起发生在下一次 ``before_turn``。
        """
        store = self._store(session_id)
        memo = self._memo_for(session_id)
        session_data = self._load_cached_json(store, memo, "session.json", store.load_session)
        if not isinstance(session_data, dict):
            session_data = {}

        def _ret(
            state: str,
            reason: str = "",
            batch_index: int = 0,
            batch_total: int = 1,
            partial: bool = False,
            written_seg_ids: list[str] | None = None,
            uncovered_seg_ids: list[str] | None = None,
            issues: list[str] | None = None,
            ignored_rulings: int = 0,
        ) -> dict:
            return {
                "state": state,
                "reason": reason,
                "batch_index": int(batch_index),
                "batch_total": int(batch_total),
                "partial": bool(partial),
                "written_seg_ids": [str(x) for x in (written_seg_ids or [])],
                "uncovered_seg_ids": [str(x) for x in (uncovered_seg_ids or [])],
                "issues": [str(x) for x in (issues or [])],
                "ignored_rulings": int(ignored_rulings),
            }

        job = store.load_summary_job()
        if job is None or str(job.get("job_id") or "") != str(job_id or ""):
            return _ret("ignored")
        if str(job.get("state", "")) != "pending":
            return _ret("ignored")  # 重复提交（按 job_id 幂等，docs/架构与逻辑.md §8）

        context = job.get("context") or {}
        seg_ids = [str(x) for x in (context.get("seg_ids") or [])]
        batches = job.get("batches") or [seg_ids]
        batch_index = int((job.get("batch") or {}).get("index", 0) or 0)
        batch_total = int((job.get("batch") or {}).get("total", len(batches)) or len(batches))
        # 过时校验（docs/架构与逻辑.md §8）：结果对应的摘要块版本已变 → 丢弃这次结果（返回
        # ignored），同时把任务按当前摘要块版本重建（只留仍未写的段；一段不剩
        # 就结掉）——过时的任务不能一直挂着：同一时刻只有一个任务，挂着就等于
        # 新任务永远发不出来。宿主下一次 take_summary_job 拿到重建后的任务。
        blob = self._load_blob(store, memo)
        expected_version = int(job.get("last_batch_blob_version", context.get("base_blob_version", 0)) or 0)
        if int(blob.get("version", 0) or 0) != expected_version:
            self._recover_summary_job(store, memo, session_data, blob, job, force_rebase=True)
            store.save_session(session_data)
            self._remember_json(store, memo, "session.json", session_data)
            return _ret("ignored", batch_index=batch_index, batch_total=batch_total)

        current_turn = int(job.get("created_turn", 0) or 0)
        segments_by_id = self._load_job_segments(store, memo, session_data)
        constraints_data = self._load_cached_json(store, memo, "constraints.json", store.load_constraints)
        state_data = self._load_cached_json(store, memo, "state.json", store.load_state)
        if not isinstance(state_data.get("current"), dict):
            state_data["current"] = normalize_state(None)
        state_data.setdefault("version", 0)
        state_data.setdefault("history", [])
        written_before = self._blob_written_set(blob)

        def _split_and_retry(reason: str) -> dict:
            """失败批次对半拆开重试（docs/架构与逻辑.md §8：截断 / 解析失败 / 整批未覆盖）；
            只有一段时无法再拆，交给失败路径。"""
            if len(seg_ids) > 1:
                mid = max(1, len(seg_ids) // 2)
                new_batches = [list(b) for b in batches]
                new_batches[batch_index: batch_index + 1] = [seg_ids[:mid], seg_ids[mid:]]
                rebuilt = self._advance_or_rebuild_job(
                    job,
                    store=store,
                    memo=memo,
                    session_data=session_data,
                    blob=blob,
                    new_batches=new_batches,
                    next_index=batch_index,
                    base_blob_version=expected_version,
                )
                rebuilt["last_error"] = f"{reason}: {str(job.get('last_error') or '')}"[:200]
                # 派生物先落盘、任务状态最后写（docs/架构与逻辑.md §8 崩溃行：
                # blob → 约束与事实 → 状态 → summary_job.json）
                self._persist_summary_state(store, memo, session_data, None, None, False, False)
                store.save_summary_job(rebuilt)
                return _ret(
                    "pending",
                    reason=reason,
                    batch_index=batch_index,
                    batch_total=len(new_batches),
                )
            return None

        def _fail_path(reason: str, unavailable: bool) -> dict:
            """失败路径（docs/架构与逻辑.md §8）：这一批段用规则并入并记入“待模型重写”清单。"""
            rewrite_pending = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
            # 规则并入内部按序原子写 blob.json 与 constraints.json（事实）
            folded = self._rule_fold_segments(
                store, memo, blob, seg_ids, segments_by_id, current_turn, constraints_data=constraints_data
            )
            for sid in seg_ids:
                if sid not in rewrite_pending:
                    rewrite_pending.append(sid)
            session_data["rewrite_pending_seg_ids"] = rewrite_pending
            failed_job = dict(job)
            failed_job["state"] = "failed"
            failed_job["last_error"] = f"[{reason}] rule fallback applied"[:200]
            failed_job["attempts"] = int(job.get("attempts", 0) or 0) + 1
            # 派生物（session/约束/状态）先写，任务状态最后写（docs/架构与逻辑.md §8 崩溃行）
            self._persist_summary_state(store, memo, session_data, constraints_data, state_data, False, False)
            store.save_summary_job(failed_job)
            return _ret(
                "unavailable" if unavailable else "failed",
                reason=reason,
                batch_index=batch_index,
                batch_total=batch_total,
                written_seg_ids=folded,
            )

        # ---- 失败提交：result 为 None 或 error 非空（docs/架构与逻辑.md §10）----
        if result is None or str(error or "").strip():
            kind = self._failure_kind_from_error(error)
            # auth / quota 一律返回 unavailable（docs/架构与逻辑.md §10：unavailable =
            # 模型已标记不可用、直接走了规则）——第一次遇到就返回，不用等下一次提交
            unavailable = bool(str(session_data.get("model_unavailable") or "")) or kind in ("auth", "quota")
            if kind in ("auth", "quota"):
                # 本会话记为模型不可用：之后 after_turn 不再生成任务、before_turn
                # 不再同步调用，直接走规则（docs/架构与逻辑.md §8）
                session_data["model_unavailable"] = kind
            if kind in ("truncated", "parse"):
                retry = _split_and_retry(kind)
                if retry is not None:
                    return retry
            return _fail_path(kind, unavailable)

        # ---- 正常提交：解析 → 验收 → 合并 ----
        try:
            parsed = parse_summary_response(result)
        except SummaryRunnerError:
            retry = _split_and_retry("parse")
            if retry is not None:
                return retry
            return _fail_path("parse", False)

        # ---- 旧批的重复提交（docs/架构与逻辑.md §8「同一任务结果被提交两次 → 第二次忽略」）----
        # 结果引用的段号集合（coverage.seg_ids ∪ items[].source_seg_ids ∪
        # facts[].source_seg_id）与本批没有交集、却与已完成的前面各批有交集 →
        # 这是旧批结果的重放（宿主重试把已成功批的结果又交了一遍）：忽略之，
        # 任务保持 pending、批索引不变、不走规则兜底。结果没引用任何段的空结果
        # 仍按 empty_coverage 路径处理；部分重叠本批的按现有路径处理。
        def _referenced_seg_ids(doc: dict) -> set[str]:
            refs: set[str] = set()
            for entry in doc.get("items") or []:
                if isinstance(entry, dict):
                    refs.update(str(x) for x in (entry.get("source_seg_ids") or []) if str(x))
            for fact in doc.get("facts") or []:
                if isinstance(fact, dict):
                    sid = str(fact.get("source_seg_id") or "")
                    if sid:
                        refs.add(sid)
            cov = doc.get("coverage")
            if isinstance(cov, dict):
                for x in cov.get("seg_ids") or []:
                    s = str(x)
                    if s:
                        refs.add(s)
            return refs

        refs_now = _referenced_seg_ids(parsed)
        earlier_sids: set[str] = set()
        for b in batches[:max(0, batch_index)]:
            earlier_sids.update(str(x) for x in (b or []))
        if refs_now and not (refs_now & set(seg_ids)) and (refs_now & earlier_sids):
            return _ret("ignored", reason="stale_batch", batch_index=batch_index, batch_total=batch_total)

        validated, issues = validate_summary_result(
            job,
            parsed,
            segments=[segments_by_id[sid] for sid in seg_ids if sid in segments_by_id],
            blob_item_max_chars=int(self.config.blob_item_max_chars),
        )
        ignored_rulings = int(validated.get("ignored_rulings") or 0)
        uncovered = [str(x) for x in (validated.get("uncovered_seg_ids") or [])]
        model_covered = [str(x) for x in (validated.get("covered_seg_ids") or [])]
        if not model_covered:
            # 整批一个段都没覆盖：同“截断”，拆批重试（docs/架构与逻辑.md §8）；单段走失败路径
            retry = _split_and_retry("empty_coverage")
            if retry is not None:
                return retry
            return _fail_path("empty_coverage", False)

        model_covered, state_changed, merge_issues = self._merge_validated_result(
            store, memo, blob, validated,
            nominee_ids=[str(x) for x in (context.get("nominee_ids") or [])],
            segments_by_id=segments_by_id,
            current_turn=current_turn,
            constraints_data=constraints_data,
            state_data=state_data,
        )
        issues = issues + merge_issues
        # 覆盖检查补缺（docs/架构与逻辑.md §7）：缺的段用规则条目顶上并标记待重写——不整批作废
        partial = False
        backfilled: list[str] = []
        if uncovered:
            backfilled = self._backfill_uncovered_segments(
                store, memo, blob, uncovered, segments_by_id, current_turn, constraints_data=constraints_data
            )
            rewrite_pending = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
            for sid in uncovered:
                if sid not in rewrite_pending:
                    rewrite_pending.append(sid)
            session_data["rewrite_pending_seg_ids"] = rewrite_pending
            partial = True

        written_now = sorted((self._blob_written_set(blob) - written_before), key=lambda x: (len(x), x))
        # blob.json 已由合并 / 补缺原子写盘；接下来按 §8 崩溃行的顺序落盘：
        # blob → constraints.json（事实）→ state.json → summary_job.json（任务状态最后写，
        # 重启后“已并入”以 blob.json 为准，条目在而事实丢的崩溃窗口不存在）
        constraints_changed = bool(backfilled) or bool(validated.get("facts"))
        # ---- 批次推进 ----
        # 任一模型结果成功（本批已合并，返回 done / 推进批次的成功状态）：硬水位同步
        # 调用的连续失败熔断计数清零（docs/架构与逻辑.md §8），随下方
        # _persist_summary_state 写入 session.json。失败 / ignored 提交不动计数。
        self._clear_sync_fail_streak(session_data)
        if batch_index + 1 < batch_total:
            rebuilt = self._advance_or_rebuild_job(
                job,
                store=store,
                memo=memo,
                session_data=session_data,
                blob=blob,
                new_batches=None,
                next_index=batch_index + 1,
                base_blob_version=int(blob.get("version", 0)),
            )
            self._persist_summary_state(store, memo, session_data, constraints_data, state_data, state_changed, constraints_changed)
            store.save_summary_job(rebuilt)
            return _ret(
                "pending",
                batch_index=batch_index + 1,
                batch_total=batch_total,
                partial=partial,
                written_seg_ids=written_now,
                uncovered_seg_ids=backfilled,
                issues=issues,
                ignored_rulings=ignored_rulings,
            )
        done_job = dict(job)
        done_job["state"] = "done"
        done_job["attempts"] = int(job.get("attempts", 0) or 0) + 1
        self._persist_summary_state(store, memo, session_data, constraints_data, state_data, state_changed, constraints_changed)
        store.save_summary_job(done_job)
        return _ret(
            "done",
            batch_index=batch_index,
            batch_total=batch_total,
            partial=partial,
            written_seg_ids=written_now,
            uncovered_seg_ids=backfilled,
            issues=issues,
            ignored_rulings=ignored_rulings,
        )

    def _recover_summary_job(
        self,
        store: SessionStore,
        memo: dict,
        session_data: dict,
        blob: dict,
        job: dict,
        force_rebase: bool = False,
    ) -> dict:
        """崩溃恢复（docs/架构与逻辑.md §8“写摘要块与写任务状态之间进程崩溃”）与兜底收尾。

        先原子写 blob.json 再写任务状态的顺序意味着：重启后 blob 的已写集合可能
        领先于任务记录——已并入以 blob.json 为准（written_seg_ids）：当前批需要
        新写的段（创建时未写过、现在已写）全部落盘时推进/完结任务；只写了一半时
        剩余段重建当前批（任务重新发出）。before_turn 的规则兜底写掉了任务清单里
        的段时同样由这里收尾（规则已经顶上，不再等模型）。
        ``force_rebase``：过时结果提交（结果对应的摘要块版本已变）时使用——无论
        本批有没有段被写出，任务都按当前摘要块版本重建（只留仍未写的段），保证
        宿主下一次提交不再被过时校验拒绝、新任务也能发出来。
        升级任务的全部段都在 ``pre_written_seg_ids`` 快照里，不受恢复影响。
        """
        if str(job.get("state", "")) != "pending":
            return job
        context = job.get("context") or {}
        seg_ids = [str(x) for x in (context.get("seg_ids") or [])]
        if not seg_ids:
            return job
        written = self._blob_written_set(blob)
        pre_written = {str(x) for x in (job.get("pre_written_seg_ids") or [])}
        pending_new = [sid for sid in seg_ids if sid not in pre_written]
        if not pending_new and not force_rebase:
            return job  # 升级任务（重写已写过的段）：不受恢复影响
        newly_done = [sid for sid in pending_new if sid in written]
        if not newly_done and not force_rebase:
            return job  # 本批还没有任何段写出：一切照旧
        remaining = [sid for sid in pending_new if sid not in written]
        batch_index = int((job.get("batch") or {}).get("index", 0) or 0)
        batch_total = int((job.get("batch") or {}).get("total", 1) or 1)
        blob_version = int(blob.get("version", 0) or 0)
        new_batches: list[list[str]] | None = None
        next_index = batch_index
        if not remaining:
            if batch_index + 1 < batch_total:
                next_index = batch_index + 1
            elif force_rebase and not pending_new:
                # 升级任务（重写已写过的段）：只把基准版本对齐当前摘要块，任务保留
                rebased = dict(job)
                rebased["last_batch_blob_version"] = blob_version
                store.save_summary_job(rebased)
                return rebased
            else:
                done_job = dict(job)
                done_job["state"] = "done"
                store.save_summary_job(done_job)
                return done_job
        else:
            new_batches = [list(b) for b in (job.get("batches") or [seg_ids])]
            new_batches[batch_index: batch_index + 1] = [remaining]
        rebuilt = self._advance_or_rebuild_job(
            job,
            store=store,
            memo=memo,
            session_data=session_data,
            blob=blob,
            new_batches=new_batches,
            next_index=next_index,
            base_blob_version=blob_version,
        )
        rebuilt["last_error"] = str(job.get("last_error") or "")
        rebuilt["pre_written_seg_ids"] = sorted(written, key=lambda x: (len(x), x))
        store.save_summary_job(rebuilt)
        return rebuilt

    @staticmethod
    def _bump_sync_fail_streak(session_data: dict) -> int:
        """硬水位同步调用失败：连续失败计数 +1（docs/架构与逻辑.md §8）。

        计数随 session.json 落盘，崩溃 / 重启后延续；auth / quota 已走「模型不可用」
        （之后不再同步调用），不计入。任一模型结果成功时清零（``_clear_sync_fail_streak``）。
        """
        streak = int(session_data.get("sync_fail_streak") or 0) + 1
        session_data["sync_fail_streak"] = streak
        return streak

    @staticmethod
    def _clear_sync_fail_streak(session_data: dict) -> None:
        """任一模型结果成功（同步调用成功，或后台任务提交 done / 推进批次）：计数清零。"""
        session_data["sync_fail_streak"] = 0

    def _try_sync_summary(
        self,
        *,
        runner: Any,
        store: SessionStore,
        memo: dict,
        session_data: dict,
        blob: dict,
        constraints_data: dict,
        state_data: dict,
        facts: list[dict],
        task_state: dict,
        segments_by_id: dict[str, dict],
        candidate_segs: list[dict],
        levels: dict,
        covered_ids: set,
        reactivated_ids: set,
        active_sid: str | None,
        current_turn: int,
        usable: int,
        hard_target: int,
        context_tokens: int,
        nominees: list[dict],
        protected_ids: list[str],
        seg_view_tokens_fn,
        seg_index_line_tokens_fn,
        rebuild_fn,
        view_tokens_fn,
        reason: str = "hard_watermark_sync",
    ) -> tuple[bool, str]:
        """硬水位同步调用（docs/架构与逻辑.md §4 第 8 步 / §6.1 / §8 / §10）。

        当场构造任务、同步调一次 ``runner``、当场写（合并 + 部分覆盖补缺）当场收起；
        候选按调用方给定的旧→新顺序装批，与后台任务同样受 ``summary_batch_max_tokens``
        约束——加入下一段会超就停，装不下的候选不进同步批：同步调用成功且视图仍超
        硬水位时由规则并入兜底并记入“待模型重写”，视图已回硬线以内时保持原文。
        选段收益按候选段在视图里的实际渲染占用（工具结果掩蔽之后）估，不按段原文。
        合并阶段抛出非 ``SummaryRunnerError`` 的异常时恢复调用前快照（内存与磁盘
        一致地回到调用前，docs/架构与逻辑.md §8）。同步调用是引擎直接调 runner，
        不经 summary_job.json（不干扰后台任务）。

        返回 ``(是否发起过同步调用, 失败类别)``：失败类别 ``""`` 表示成功且已压够；
        ``no_candidates`` 表示没有可同步压的候选（未发起调用）；``timeout`` / ``http``
        / ``auth`` / ``quota`` / ``truncated`` / ``parse`` / ``bad_response`` 为调用
        失败类别（发起过即为真——失败时用户同样等了这一次，§11）；auth / quota 同时
        把本会话记为模型不可用（写 session_data，落盘由调用方负责）；``internal_error``
        为合并阶段内部错误（已恢复快照）。成功清零、失败加一（auth / quota 除外）地
        维护会话的连续失败熔断计数 ``sync_fail_streak``（§8）；是否熔断由调用方在发起
        前判断。
        """
        max_batch_tokens = max(1, int(self.config.summary_batch_max_tokens))
        pressure = round(float(context_tokens) / max(1, usable), 6)

        def _sync_batch_tokens(sids: list[str]) -> int:
            """同步调用请求体（request.user 序列化后）的 token 估算——
            与后台批用同一口径约束（docs/架构与逻辑.md §8）。"""
            request_user = self._build_request_user(
                batch_ids=list(sids),
                segments_by_id=segments_by_id,
                blob=blob,
                facts=facts,
                current_turn=current_turn,
                task_state=task_state,
                nominees=list(nominees or []),
                reason=reason,
                pressure=pressure,
            )
            return self._est_text(json.dumps(request_user, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

        sync_seg_ids: list[str] = []
        unfitted_seg_ids: list[str] = []  # 因批次上限装不下的候选（成功后规则并入兜底，§8）
        excess = max(0, int(view_tokens_fn()) - int(hard_target))
        gained = 0
        for seg in candidate_segs:
            sid = str(seg["seg_id"])
            if sid == active_sid or sid in covered_ids or sid in reactivated_ids:
                continue
            if levels.get(sid) != "L0":
                continue
            # 同步调用与后台任务一样受 summary_batch_max_tokens 约束（docs/架构与逻辑.md
            # §8）：保持调用方给定的选段顺序，装到上限为止——加入下一段会超就停，
            # 装不下的候选不再进同步批（同步调用成功后由规则并入兜底并记入待模型重写）
            if sync_seg_ids and _sync_batch_tokens(sync_seg_ids + [sid]) > max_batch_tokens:
                unfitted_seg_ids.append(sid)
                gained += max(0, seg_view_tokens_fn(seg) - seg_index_line_tokens_fn(sid))
                if gained >= excess:
                    break
                continue
            sync_seg_ids.append(sid)
            # 按“视图里的实际占用 − 收起后换来的索引行”估省出来的量
            #（docs/架构与逻辑.md §8：掩蔽之后的大小说，不按段原文——掩蔽过的段原文很大、
            # 视图里只剩指针，按原文估会选少了）
            gained += max(0, seg_view_tokens_fn(seg) - seg_index_line_tokens_fn(sid))
            if gained >= excess:
                break
        if not sync_seg_ids:
            # 没有可同步压的候选（掩蔽后都只剩指针等）：本轮模型路径解决不了，
            # 调用方按规则兜底并在 fallback_reason 写明
            return False, "no_candidates"

        sync_job = self._make_job_dict(
            job_id="sync-hard-watermark",
            batches=[sync_seg_ids],
            batch_index=0,
            segments_by_id=segments_by_id,
            blob=blob,
            facts=facts,
            current_turn=current_turn,
            task_state=task_state,
            nominees=list(nominees or []),
            protected_ids=[str(x) for x in (protected_ids or [])],
            reason=reason,
            pressure=pressure,
            base_blob_version=int(blob.get("version", 0)),
            created_turn=current_turn,
        )
        # 合并阶段快照（docs/架构与逻辑.md §8）：合并 / 补缺 / 收起 / 规则并入会
        # 就地改 blob、约束、状态、视图级别与待重写清单——抛出非
        # SummaryRunnerError 的异常时恢复快照再走规则兜底，不让半成品
        # 泄漏到内存与磁盘
        blob_snap = copy.deepcopy(blob)
        constraints_snap = copy.deepcopy(constraints_data)
        state_snap = copy.deepcopy(state_data)
        levels_snap = dict(levels)
        covered_snap = set(covered_ids)
        rewrite_snap = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
        try:
            answer = runner(sync_job)
            parsed_sync = parse_summary_response(answer)
            validated_sync, _issues_sync = validate_summary_result(
                sync_job,
                parsed_sync,
                segments=[segments_by_id[s] for s in sync_seg_ids if s in segments_by_id],
                blob_item_max_chars=int(self.config.blob_item_max_chars),
            )
            sync_covered = [str(x) for x in (validated_sync.get("covered_seg_ids") or [])]
            if not sync_covered:
                raise SummaryRunnerError(
                    "bad_response",
                    "同步调用整批未覆盖",
                    detail=(
                        f"finish_reason={getattr(runner, 'last_finish_reason', '') or 'none'}，"
                        f"原始长度={len(answer) if isinstance(answer, str) else 0}"
                    ),
                )
            model_covered_sync, _state_changed_sync, _merge_issues_sync = self._merge_validated_result(
                store,
                memo,
                blob,
                validated_sync,
                nominee_ids=[str(n.get("id") or "") for n in (nominees or [])],
                segments_by_id=segments_by_id,
                current_turn=current_turn,
                constraints_data=constraints_data,
                state_data=state_data,
            )
            uncovered_sync = [str(x) for x in (validated_sync.get("uncovered_seg_ids") or [])]
            if uncovered_sync:
                # 部分覆盖：缺的段规则补缺并记入“待模型重写”（docs/架构与逻辑.md §7）
                self._backfill_uncovered_segments(
                    store, memo, blob, uncovered_sync, segments_by_id, current_turn,
                    constraints_data=constraints_data,
                )
                rewrite_pending = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
                for s2 in uncovered_sync:
                    if s2 not in rewrite_pending:
                        rewrite_pending.append(s2)
                session_data["rewrite_pending_seg_ids"] = rewrite_pending
            # 当场收起（docs/架构与逻辑.md §6.1 同步调用例外：当场写、当场收）
            folded_now = self._cover_written_segments(
                store, memo, blob, sorted(set(model_covered_sync) | set(uncovered_sync)), current_turn
            )
            for s3 in folded_now:
                covered_ids.add(s3)
                levels[s3] = "L3"
            if folded_now:
                rebuild_fn()
            folded_unfit: list[str] = []
            if unfitted_seg_ids and view_tokens_fn() > hard_target:
                # 装不进同步批的段：只有视图仍超硬目标时才规则并入兜底并记入
                # “待模型重写”清单（docs/架构与逻辑.md §8，规则顶上的段等下一次
                # 升级任务重写）；视图已回硬线以内时保持原文——不并入、不记待
                # 重写（§4 第 8 步：同步批已把视图压回硬线内就不做多压）
                folded_unfit = self._rule_fold_segments(
                    store, memo, blob, unfitted_seg_ids, segments_by_id, current_turn,
                    constraints_data=constraints_data,
                )
                for s4 in folded_unfit:
                    covered_ids.add(s4)
                    levels[s4] = "L3"
                if folded_unfit:
                    rebuild_fn()
                rewrite_pending = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
                for s5 in unfitted_seg_ids:
                    if s5 not in rewrite_pending:
                        rewrite_pending.append(s5)
                session_data["rewrite_pending_seg_ids"] = rewrite_pending
            fallback = ""
            if view_tokens_fn() > hard_target or folded_unfit:
                # 同步调用成功但没压够（或为装不下的段走了规则并入）：后面
                # enforce 的规则兜底把剩余未写段并入（fold_one 的保护已随发起解除）
                fallback = "insufficient_after_sync"
            store.save_state(state_data)
            self._remember_json(store, memo, "state.json", state_data)
            # 模型结果成功写入（含成功但没压够的 insufficient_after_sync）：熔断计数清零
            # （docs/架构与逻辑.md §8）。session_data 由调用方本轮尾部的
            # save_session_state() 落盘（同步块之后没有别的覆盖点）。
            self._clear_sync_fail_streak(session_data)
            return True, fallback
        except SummaryRunnerError as exc:
            if exc.kind in ("auth", "quota"):
                # 同步调用遇到鉴权 / 额度失败：与 submit_summary_result
                # 的失败路径一致（docs/架构与逻辑.md §8）——记为本会话
                # 模型不可用，之后 after_turn 不再生成任务、before_turn
                # 不再同步调用。session_data 由调用方本轮尾部的
                # save_session_state() 落盘（同步块之后没有别的覆盖点）。
                session_data["model_unavailable"] = exc.kind
            else:
                # 其余失败类别（timeout / http / truncated / parse / bad_response）计入
                # 连续失败熔断计数（docs/架构与逻辑.md §8）：连续失败达到
                # summary_sync_max_fail_streak 后本会话不再发起同步调用
                self._bump_sync_fail_streak(session_data)
            return True, exc.kind
        except Exception as exc:  # noqa: BLE001 - 合并阶段的内部错误：恢复快照后走规则兜底
            # 摘要块可能被改了一半：先恢复快照（内存与磁盘一致地回到调用前），
            # 再让调用方的 enforce_hard_watermark 按规则兜底。异常类型与消息
            # 截断后记入 session.json 的 last_error，不静默吞掉（docs/架构与逻辑.md §8）
            blob.clear()
            blob.update(blob_snap)
            constraints_data.clear()
            constraints_data.update(constraints_snap)
            state_data.clear()
            state_data.update(state_snap)
            levels.clear()
            levels.update(levels_snap)
            covered_ids.clear()
            covered_ids.update(covered_snap)
            session_data["rewrite_pending_seg_ids"] = list(rewrite_snap)
            rebuild_fn()
            self._remember_blob(store, memo, blob)
            store.save_constraints(constraints_data)
            self._remember_json(store, memo, "constraints.json", constraints_data)
            store.save_state(state_data)
            self._remember_json(store, memo, "state.json", state_data)
            session_data["last_error"] = f"internal_error: {type(exc).__name__}: {exc}"[:200]
            # 内部错误同样计入连续失败熔断计数（docs/架构与逻辑.md §8）
            self._bump_sync_fail_streak(session_data)
            return True, "internal_error"

    def _budget_split_point(
        self,
        facts: list[dict],
        active_seg: dict,
        prompt_seq: int | None,
        keep_rounds: int,
    ) -> int | None:
        """硬水位兜底的切分点：活跃段内“完整工具轮之后”的位置。

        约束：
        - 绝不切裂一次工具调用与其结果（边界只落在完整轮之后）；
        - 当前用户提示词永远留在活跃段（边界必须在提示词消息之后）；
        - 活跃段保留最近 ``keep_rounds`` 个工具轮不动；
        - 取满足条件的最新边界（把尽量多的旧内容切出去参与降级）。
        找不到安全切点返回 None。
        """
        msgs = active_seg.get("messages", []) or []
        start = int(active_seg.get("start_seq", 0))
        end = int(active_seg.get("end_seq", start))
        if not msgs or end <= start:
            return None
        keep = max(0, int(keep_rounds))
        min_seq = start + 1
        if prompt_seq is not None:
            min_seq = max(min_seq, int(prompt_seq) + 1)
        # 数一遍工具轮：(轮起点, 轮结束后的边界下标)（段内相对下标）
        rounds: list[tuple[int, int]] = []
        i = 0
        n = len(msgs)
        while i < n:
            blocks = msgs[i].get("content", []) or []
            if any(isinstance(b, dict) and b.get("type") == "tool_call" for b in blocks):
                j = i + 1
                while j < n:
                    b2 = msgs[j].get("content", []) or []
                    if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in b2):
                        j += 1
                    else:
                        break
                rounds.append((i, j))
                i = j
            else:
                i += 1
        if not rounds:
            return None
        eligible = rounds[: max(0, len(rounds) - keep)]
        for _r_start, r_boundary in reversed(eligible):
            seq = start + r_boundary
            if min_seq <= seq < end:
                return seq
        return None

    def _tombstone_line(self, seg: dict, max_chars: int) -> str:
        """L4 逐出段的用户原话墓碑行：逐字摘句（前缀截断）+ 回取指针。

        段里没有非空用户消息（例如自主长跑的轮内子段）时返回空串，不出墓碑行。
        """
        seg_id = str(seg.get("seg_id", ""))
        turn = int(seg.get("turn", 0) or 0)
        limit = max(0, int(max_chars))
        for text in segment_user_messages(seg):
            excerpt = str(text).strip()
            if not excerpt:
                continue
            if limit:
                excerpt = excerpt[:limit].strip()
            if not excerpt:
                continue
            return f'#{seg_id} [第{turn}轮] 用户：{excerpt}（context_open_segment("{seg_id}")）'
        return ""

    def _tombstone_max_tokens(self, usable: int) -> int:
        """墓碑行总 token 上限；配置 0 表示自动 = min(800, 可用预算的 10%)。

        自动值带下限（约 2-3 行墓碑 = 160 token）：“逐出 ≠ 删除”——L4 段的
        用户原话墓碑行是保留项，超小预算下也不能只剩一行或归零；真到硬水位
        放不下时由 enforce_hard_watermark 按最旧先丢兜底。
        """
        configured = int(getattr(self.config, "l4_user_lines_max_tokens", 0) or 0)
        if configured > 0:
            return configured
        return max(160, min(800, int(int(usable) * 0.1)))

    def _l4_demotion_saving(
        self,
        seg: dict,
        index_data: dict,
        seg_states: dict,
        current_turn: int,
    ) -> int:
        """L3 → L4 的预计节省量：索引行 token − 墓碑行 token（无墓碑行时即索引行）。

        节省 ≤ 0 说明降到 L4 反而更大（或不变），降级循环应跳过该段——候选被
        逐个消耗或跳过，循环自然终止，不会死循环。
        """
        sid = str(seg.get("seg_id", ""))
        entry = index_data.get("segments", {}).get(sid, {})
        st = seg_states.get(sid, {})
        age = max(0, int(current_turn) - int(st.get("last_touched_turn", seg.get("turn", 0) or 0)))
        # 与实际装配同一套紧凑渲染（docs/架构与逻辑.md §2.2“渲染要省 token”）：
        # 紧凑索引行短于墓碑行时逐出反而让视图变大，节省按紧凑行估算才是真节省
        line = render_l3_line(entry, age, int(self.config.user_summary_age), compact=True)
        line_tok = self._est_text(line)
        max_chars = max(0, int(getattr(self.config, "l4_user_excerpt_chars", 120)))
        tomb = self._tombstone_line(seg, max_chars)
        tomb_tok = self._est_text(tomb) if tomb else 0
        return line_tok - tomb_tok

    def _hard_breach_reason(
        self,
        segments: list[dict],
        mask_plan: dict[str, set[tuple[int, int]]],
        hard_target: int,
    ) -> str:
        """超硬水位的原因归类：单个工具结果就比预算大，还是可压缩内容已耗尽。"""
        for seg in segments:
            sid = str(seg.get("seg_id", ""))
            for mi, msg in enumerate(seg.get("messages", []) or []):
                for bi, block in enumerate(msg.get("content", []) or []):
                    if not isinstance(block, dict) or block.get("type") != "tool_result":
                        continue
                    content = str(block.get("content", ""))
                    if content.strip().startswith(POINTER_PREFIX):
                        continue
                    if (mi, bi) in mask_plan.get(sid, set()):
                        continue
                    if self._est_text(content) > hard_target:
                        return "single_tool_result_exceeds_budget"
        return "insufficient_downgrade_capacity"

    def _apply_budget_breach_meta(self, meta: dict, usable: int, reason: str = "") -> None:
        """视图仍超硬水位时在 meta 里显式标记 ``budget_breach``（不静默）；回到水位内则清除。"""
        if not isinstance(meta, dict):
            return
        try:
            hard = max(1, int(int(usable) * float(self.config.hard_threshold)))
        except Exception:
            hard = None
        toks = meta.get("token_estimate")
        if hard is not None and isinstance(toks, int) and toks > hard:
            breach = meta.get("budget_breach")
            if not isinstance(breach, dict):
                breach = {
                    "reason": reason or "carried_over_view_above_hard_watermark",
                }
            breach.setdefault("token_estimate", int(toks))
            breach.setdefault("budget", int(usable))
            breach.setdefault("hard_target", hard)
            if reason:
                breach["reason"] = reason
            meta["budget_breach"] = breach
        else:
            meta.pop("budget_breach", None)

    def _apply_summary_meta(
        self,
        meta: dict,
        blob: dict,
        folded_seg_ids: list[str],
        store: SessionStore,
        *,
        sync_call: bool = False,
        fallback_reason: str = "",
        scene: str = "",
        reactivated_seg_ids: set | None = None,
    ) -> None:
        """把摘要块状态写入 View.meta["summary"]（docs/架构与逻辑.md §11）。

        - ``folded_seg_ids``：本轮实际收起的段（已并入且没有回原文）；
        - ``reactivated_seg_ids``：本轮回原文的段（到最终视图仍保持原文的）；
        - ``scene``：压缩场景 A/B/C（取自 plan）；
        - ``rule_item_count``：视图口径的规则条目数（排除回原文段与 archived）。
        """
        if not isinstance(meta, dict):
            return
        reactivated = {str(x) for x in (reactivated_seg_ids or set())}
        origins = {str(item.get("origin", "")) for item in self._blob_renderable_items(blob)}
        if not origins or origins == {"rule"}:
            source = "rule"
        elif origins == {"llm"}:
            source = "llm"
        else:
            source = "mixed"
        rule_item_count = len(
            [
                it
                for it in self._blob_renderable_items(blob)
                if str(it.get("origin", "")) == "rule"
                and not (set(it.get("source_seg_ids") or []) & reactivated)
            ]
        )
        pending_job = False
        try:
            job = store.load_summary_job()
            pending_job = bool(job) and str(job.get("state", "")) == "pending"
        except Exception:
            pending_job = False
        meta["summary"] = {
            "blob_version": int(blob.get("version", 0) or 0),
            "blob_source": source,
            "folded_seg_ids": sorted({str(x) for x in (folded_seg_ids or [])}),
            "reactivated_seg_ids": sorted(reactivated),
            "pending_job": bool(pending_job),
            "sync_call": bool(sync_call),
            "fallback_reason": str(fallback_reason or ""),
            "scene": str(scene or ""),
            "rule_item_count": int(rule_item_count),
        }

    @staticmethod
    def _clip_tool_result_content(content: str, keep_head: int, keep_tail: int, seg_id: str) -> str:
        """大体积工具结果掐中间留头尾（只改块内容，不动信封与 tool_call_id 配对）。

        内容本身已很小（掐了也没省）时原样返回。
        """
        keep_head = max(0, int(keep_head))
        keep_tail = max(0, int(keep_tail))
        total_keep = keep_head + keep_tail
        if len(content) <= total_keep + 64:
            return content
        head = content[:keep_head]
        tail = content[len(content) - keep_tail :] if keep_tail > 0 else ""
        omitted = len(content) - total_keep
        marker = (
            f"\n[中间已省略 {omitted} 字符；"
            f'原文可用 context_open_segment("{seg_id}") 取回]\n'
        )
        return head + marker + tail

    def _plan_tail_clip(
        self,
        entries: list[dict],
        *,
        excluded_keys: set[tuple[str, int, int]],
        protected_rounds: set[int],
        over_tokens: int,
    ) -> tuple[dict[str, dict[tuple[int, int], str]], int]:
        """规划尾部原文掐中（硬水位阶梯 d 级）：旧→新逐个掐到预计省够超出量为止。

        - 只处理仍显示原文（未掩蔽，由调用方过滤）且不属于最近保护工具轮的结果；
        - 本级解除 ``squeeze_read_exempt_bytes`` 的读/检索豁免：调用方传空
          ``excluded_keys``，豁免集中的大体积结果同样参与掐中；
        - 绝不拆开 调用/结果 配对：只替换 tool_result 块的 content 文本。
        返回 (seg_id → {(mi, bi): 掐中后文本}, 预计节省 token)。
        """
        min_bytes = max(1, int(getattr(self.config, "hard_relief_tail_squeeze_min_bytes", 512)))
        keep_head = max(1, int(getattr(self.config, "hard_relief_tail_squeeze_head_bytes", 600)))
        keep_tail = max(0, int(getattr(self.config, "hard_relief_tail_squeeze_tail_bytes", 200)))
        plan: dict[str, dict[tuple[int, int], str]] = {}
        saved = 0
        for entry in sorted(entries, key=lambda e: (int(e["turn"]), int(e["order"]))):
            if saved >= max(0, int(over_tokens)):
                break
            sid = str(entry["seg_id"])
            key = (sid, int(entry["mi"]), int(entry["bi"]))
            if key in excluded_keys or int(entry["round"]) in protected_rounds:
                continue
            content = str(entry.get("content", ""))
            if content.strip().startswith(POINTER_PREFIX):
                continue
            if len(content.encode("utf-8")) < min_bytes:
                continue
            clipped = self._clip_tool_result_content(content, keep_head, keep_tail, sid)
            gain = self._est_text(content) - self._est_text(clipped)
            if gain <= 0:
                continue
            plan.setdefault(sid, {})[(int(entry["mi"]), int(entry["bi"]))] = clipped
            saved += gain
        return plan, saved

    # ------------------------------------------------------------------
    # ① before_turn
    # ------------------------------------------------------------------
    def before_turn(
        self,
        session_id: str,
        prompt: str,
        messages: list[dict],
        task_board: list[dict] | None = None,
        usage: dict | None = None,
        fmt: str = FMT_OPENAI,
        summary_runner: Any = None,
    ) -> View:
        """每轮（或轮内自主长跑续步）构造模型上下文视图。

        摘要的模型调用只发生在硬水位且任务未写完时：引擎按已完成已写的段收起
        后仍超硬水位、且有未写的段要压，才通过 ``summary_runner`` **同步**调一次
        模型当场写、当场收起（``meta["summary"]["sync_call"] = True``）；不传
        ``summary_runner``（或调用失败、模型不可用、同步调用连续失败达到
        ``summary_sync_max_fail_streak`` 的熔断状态，docs/架构与逻辑.md §8）则走
        规则兜底并在 ``meta["summary"]["fallback_reason"]`` 写明原因。其余情况
        （后台摘要任务、软到硬之间的收起）零模型调用。
        """
        fmt = _norm_fmt(fmt)
        prompt_text = "" if prompt is None else str(prompt)
        store = self._store(session_id)

        canonical_in = to_canonical(messages or [], fmt)
        prompt_appended = False
        if prompt_text:
            # 提示词已出现在尾部连续 user 消息里时不再追加重复副本；
            # 注入消息原样保留（视图装配阶段把提示词排到这组消息的最后）。
            run_start = len(canonical_in)
            while run_start > 0 and canonical_in[run_start - 1].get("role") == "user":
                run_start -= 1
            prompt_in_trailing_run = any(
                message_text(m) == prompt_text for m in canonical_in[run_start:]
            )
            if not prompt_in_trailing_run:
                last_user_text = None
                for m in reversed(canonical_in):
                    if m.get("role") == "user":
                        last_user_text = message_text(m)
                        break
                if last_user_text != prompt_text:
                    canonical_in.append(make_user_message(prompt_text))
                    prompt_appended = True

        facts, _appended = self._ingest_facts_cached(store, session_id, canonical_in)
        memo = self._memo_for(session_id)
        fact_ingest_info = memo.get("fact_ingest")
        # 安全网：提示词非空时，事实层必须还留得住提示词——它应是事实层尾部
        # 连续 user 消息之一（含“最后一条 user 消息”本身，轮内续步场景）。
        # 不是（例如被“永不缩短”分支挡掉）就强制追加进事实层（只追加，不改写旧
        # 事实），绝不静默丢提示词，也不抛异常打断宿主。
        if prompt_text:
            facts_run_start = len(facts)
            while facts_run_start > 0 and facts[facts_run_start - 1].get("role") == "user":
                facts_run_start -= 1
            prompt_in_facts_tail = any(
                message_text(m) == prompt_text for m in facts[facts_run_start:]
            )
            _fu_idx, facts_last_user = self._find_last_user(facts)
            last_user_is_prompt = facts_last_user is not None and message_text(facts_last_user) == prompt_text
            if not (prompt_in_facts_tail or last_user_is_prompt):
                self._append_prompt_fact(store, session_id, prompt_text)
                forced: dict = dict(fact_ingest_info) if isinstance(fact_ingest_info, dict) else {}
                forced["status"] = "prompt_forced_after_mismatch"
                fact_ingest_info = forced
        session_data = self._load_cached_json(store, memo, "session.json", store.load_session)
        if not isinstance(session_data, dict):
            session_data = {}
        session_data.setdefault("milestones", [])
        session_data.setdefault("last_task_board", None)
        session_data.setdefault("last_processed_task_board", None)
        session_data.setdefault("budget_boundaries", [])
        session_data.setdefault("task_state", task_state_default())
        session_data.setdefault("last_prompt_turn", 0)
        session_data.setdefault("current_prompt_seq", None)

        board_norm = normalize_board(task_board)
        # 任务板快照迁移 → 记里程碑边界：before_turn 首次看到新板时就记（边界落在
        # 上一条消息之后，最精确）；与 after_turn 共用同一处理函数与同一基线。
        self._process_board_milestones(
            session_data,
            board_norm,
            facts,
            current_turn=self._count_prompt_turns(facts),
        )
        boundaries = self._effective_boundaries(facts, session_data, task_board)
        preamble, segments = split_preamble(
            facts,
            raw_cache=memo.setdefault("seg_raw_cache", {}),
            boundaries=boundaries,
        )
        current_turn = int(segments[-1]["turn"]) if segments else int(session_data.get("last_prompt_turn", 0) or 0)
        prompt_seq, prompt_msg = self._find_prompt_user(facts, prompt_text)
        if prompt_msg is None and prompt_text:
            prompt_msg = make_user_message(prompt_text)

        seg_states = self._load_cached_json(store, memo, "segments.json", store.load_segments)
        blob = self._load_blob(store, memo)
        constraints_data = self._load_cached_json(store, memo, "constraints.json", store.load_constraints)
        state_data = self._load_cached_json(store, memo, "state.json", store.load_state)
        index_data = self._load_cached_json(store, memo, "index.json", store.load_index)
        prev = self._load_cached_json(store, memo, "last_view.json", store.load_last_view)
        prev_messages = prev.get("messages", []) if isinstance(prev, dict) else []
        prev_meta = prev.get("meta", {}) if isinstance(prev, dict) else {}
        prev_levels = dict(prev_meta.get("levels") or {})
        prev_state_version = int(prev.get("state_version_shown", 0)) if isinstance(prev, dict) else 0
        prev_usable = bool(prev) and prev.get("fmt") == fmt and isinstance(prev_messages, list)
        prev_covered = int(prev.get("covered_seq", 0)) if isinstance(prev, dict) else 0
        prev_prompt_seq = session_data.get("current_prompt_seq")
        prev_prompt_turn = int(session_data.get("last_prompt_turn", 0) or 0)

        is_new_prompt_turn = False
        if prompt_text and prompt_msg is not None:
            if prompt_appended or prev is None or prev_prompt_seq is None:
                is_new_prompt_turn = True
            elif prompt_seq is not None and prompt_seq > int(prev_prompt_seq):
                is_new_prompt_turn = True

        # 段状态初始化（里程碑边界收尾在 after_turn 统一处理）
        for seg in segments:
            sid = seg["seg_id"]
            if sid not in seg_states:
                seg_states[sid] = _new_seg_state(int(seg["turn"]))

        index_data = self._refresh_index_entries(session_id, index_data, segments, seg_states)
        state_current = normalize_state(state_data.get("current"))
        task_state = normalize_task_state(session_data.get("task_state"))

        current_turn_segments = [s for s in segments if int(s["turn"]) == current_turn]
        active_sid = current_turn_segments[-1]["seg_id"] if current_turn_segments else None
        # 轮内子段压缩标记（自主长跑的常态）：当前轮存在已收尾的非活跃子段。
        # 滞后目标与追加漂移的硬水位兜底只在自主长跑语义下生效，
        # 普通多轮会话行为保持不变。
        intra_turn_compression = any(
            int(seg["turn"]) == current_turn
            and seg["seg_id"] != active_sid
            and bool(seg_states.get(seg["seg_id"], {}).get("closed", False))
            for seg in segments
        )
        seg_raw_by_id = {seg["seg_id"]: seg.get("raw_text", "") for seg in segments}
        prior_infos: list[dict] = []
        for seg in segments:
            sid = seg["seg_id"]
            if sid == active_sid:
                continue
            entry = index_data.get("segments", {}).get(sid)
            if not isinstance(entry, dict):
                continue
            info = dict(entry)
            info["raw_text"] = seg_raw_by_id.get(sid, "")
            info["turn"] = int(seg["turn"])
            prior_infos.append(info)
        classify_infos = [info for info in prior_infos if int(info.get("turn", 0)) < current_turn]

        prompt_aware = bool(getattr(self.config, "prompt_aware", True))
        if not prompt_aware:
            prompt_class = PROMPT_CONTINUE
        elif is_new_prompt_turn:
            prompt_class = classify_prompt(
                prompt_text,
                state=state_current,
                segments=classify_infos,
                previous_levels=prev_levels if prev else None,
                current_turn=current_turn,
                tail_turns=self.config.tail_turns,
            )
        else:
            prompt_class = PROMPT_CONTINUE

        # ---- 任务状态：先用同步前的任务状态做提示词事件识别（场景 B 补强：
        #      “宿主已切板”与“宿主没切板、靠提示词用词”两种接法结果一致），
        #      再同步任务板并记录由任务板引起的桶迁移；最终事件取
        #      “提示词识别出的 cancel/redirect/new_task > 提示词识别出的
        #      pause/resume > 任务板迁移对应的事件”。----
        board_has_unfinished = any(
            not is_finished_status(item.get("status")) for item in (board_norm or [])
        )
        has_active_paused = bool(task_state.get("active") or task_state.get("paused"))
        # 只有 host 显式传入 task_board 且其中有未完成项，或已有引擎记录的 active/paused 任务，
        # 才走打断/恢复逻辑；普通多轮会话（无 task_board）不产生 task_event、不改 task_state。
        allow_task_events = (
            prompt_aware
            and is_new_prompt_turn
            and board_norm is not None
            and (board_has_unfinished or has_active_paused)
        )
        prompt_event = ""
        if allow_task_events:
            prompt_event = detect_task_event(prompt_text, prompt_class, task_state)
        task_event = ""
        resumed_seg_ids: set[str] = set()
        migrations: list[dict] = []
        removed_finished: list[dict] = []
        if board_norm is not None:
            task_state = reconcile_task_state(
                task_state,
                board_norm,
                current_turn,
                state_current,
                add_new=False,
                migrations=migrations,
                removed_finished=removed_finished,
            )
        # 任务板引起的桶迁移对应的事件（宿主已切板、提示词没有明说时兜出事件）
        board_event = ""
        if any(m.get("from") == "active" and m.get("to") == "paused" for m in migrations):
            board_event = "pause"
        elif any(m.get("from") == "paused" and m.get("to") == "active" for m in migrations):
            board_event = "resume"
        # 最终事件：提示词识别出的事件（cancel/redirect/new_task/pause/resume/
        # continue）优先，任务板迁移对应的事件只在提示词没识别出事件时兜底——
        # 两种接法（宿主已切板 / 靠提示词用词）结果一致
        task_event = prompt_event if prompt_event else board_event
        # 板子已完成的任务被移出时：把它引用的仍为 partial 的段标成 done
        #（被其他活跃或暂停任务引用的除外）
        if removed_finished:
            still_refs: set[str] = set()
            for bucket in ("active", "paused"):
                for rec in task_state.get(bucket) or []:
                    still_refs.update(str(x) for x in (rec.get("seg_refs") or []))
            for rec in removed_finished:
                for sid in rec.get("seg_refs") or []:
                    st = seg_states.get(str(sid))
                    if (
                        st is not None
                        and str(st.get("close_status", "")) == "partial"
                        and str(sid) not in still_refs
                    ):
                        # 板子已完成的任务被移出：它引用的仍为 partial 的段收尾为 done
                        st["closed"] = True
                        st["close_status"] = "done"
        if task_event:
            applied = apply_task_event(
                task_state,
                task_event,
                prompt=prompt_text,
                prompt_class=prompt_class,
                current_turn=current_turn,
                task_board=task_board,
                state_current=state_current,
                segments=segments,
            )
            task_state = applied["task_state"]
            resumed_seg_ids = set(applied.get("resumed_seg_ids") or ())
            # 板迁移已经把暂停任务挪回活跃（宿主已切板）时，apply_task_event 在
            # paused 桶里找不到它——恢复段集合由迁移记录补算（刷新相关段的
            # last_touched_turn / unrelated_streak，与“没切板”的接法一致）
            if task_event == "resume":
                for m in migrations:
                    if m.get("from") == "paused" and m.get("to") == "active":
                        resumed_seg_ids |= self._seg_ids_for_task(m.get("task") or {}, segments)
        if board_norm is not None:
            task_state = reconcile_task_state(task_state, board_norm, current_turn, state_current, add_new=True)
        update_task_refs(task_state, segments)
        paused_seg_ids, superseded_seg_ids = self._paused_superseded_seg_sets(task_state)
        for sid in paused_seg_ids | superseded_seg_ids:
            st = seg_states.get(sid)
            if st is not None and not st.get("closed"):
                st["closed"] = True
                st["close_status"] = "partial"
        for sid in resumed_seg_ids:
            st = seg_states.get(sid)
            if st is not None:
                st["last_touched_turn"] = current_turn
                st["unrelated_streak"] = 0

        # ---- 有效查询（三种场景统一）与回指命中 ----
        backref_hits: set[str] = set()
        if prompt_aware and prompt_class == PROMPT_BACKREF:
            for hit in matched_old_segments(
                prompt_text,
                state=None,
                segments=classify_infos,
                previous_levels=prev_levels if prev else None,
                current_turn=current_turn,
                tail_turns=self.config.tail_turns,
            ):
                if hit.get("seg_id"):
                    backref_hits.add(str(hit["seg_id"]))
        effective_query, query_class, scene = build_effective_query(
            prompt_text,
            is_new_prompt_turn=is_new_prompt_turn,
            prompt_class=prompt_class,
            task_state=task_state,
            state_current=state_current,
        )

        target_sid = active_sid or (segments[-1]["seg_id"] if segments else None)
        if target_sid and target_sid in seg_states:
            seg_states[target_sid]["prompt_class"] = prompt_class
        active_task_summary = self._active_task_summary(task_state)
        paused_block_text = render_paused_block(task_state.get("paused"))
        paused_card_event = task_event in ("new_task", "redirect", "pause", "cancel")

        # ---- 水位 ----
        prefix = memo.get("fact_token_prefix")
        if not isinstance(prefix, list) or len(prefix) != len(facts) + 1:
            self._rebuild_fact_token_prefix(memo, facts)
            prefix = memo["fact_token_prefix"]
        history_tokens = int(prefix[-1])
        context_tokens: int | None = None
        # 宿主是否显式传入用量信号（区别于引擎自估）：以“成功解析出 context_tokens”
        # 为准——传了但解析失败（非法类型/字符串等）视同未显式传入，不挡引擎的超硬
        # 自救。只有显式传入且可解析的 context_tokens 才算“宿主给了低水位信号”，
        # 超硬水位的视图才允许被沿用；未显式传入时以引擎自估与追加后实估为准，
        # 超标视图必须转全量压缩拉回水位
        if isinstance(usage, dict) and usage.get("context_tokens") is not None:
            try:
                context_tokens = int(usage["context_tokens"])
            except (TypeError, ValueError):
                context_tokens = None
        explicit_usage = context_tokens is not None
        if context_tokens is None:
            if prev_usable:
                covered = max(0, min(prev_covered, len(facts)))
                prev_view_tokens = prev_meta.get("token_estimate")
                if not isinstance(prev_view_tokens, int):
                    prev_view_tokens = self._est_msgs(prev_messages)
                context_tokens = int(prev_view_tokens) + int(prefix[-1] - prefix[covered])
            else:
                context_tokens = history_tokens
        usable = self.config.usable_budget()
        ratio = float(context_tokens) / max(1, usable)
        over = (
            ratio >= float(self.config.soft_threshold)
            or (usable - context_tokens) < int(self.config.reserve_tokens)
            or ratio >= float(self.config.hard_threshold)
        )

        # ---- 压缩计划（算法部分；增量/noop 路径只读不改） ----
        soft_target = max(
            1,
            min(usable - int(self.config.reserve_tokens), int(usable * float(self.config.soft_threshold))),
        )
        hard_target = max(1, int(usable * float(self.config.hard_threshold)))
        preamble_tokens = self._est_msgs(preamble)
        if prompt_msg is not None:
            preamble_tokens += self._est_msg(prompt_msg)
        preamble_tokens += self._est_text(paused_block_text or "")
        plan = self.plan_compression(
            segments=segments,
            seg_states=seg_states,
            blob=blob,
            constraints_data=constraints_data,
            state_current=state_current,
            index_data=index_data,
            effective_query=effective_query,
            query_class=query_class,
            scene=scene,
            current_turn=current_turn,
            context_tokens=int(context_tokens),
            usable=usable,
            soft_target=soft_target,
            hard_target=hard_target,
            backref_hits=backref_hits,
            prompt_aware=prompt_aware,
            prompt_priority=bool(getattr(self.config, "prompt_priority", True)),
            task_state=task_state,
            preamble_tokens=preamble_tokens,
        )
        related_set = set(plan.get("related_set") or ())
        scores = dict(plan.get("scores") or {})
        hit_sids = set(plan.get("hit_sids") or ())
        backref_hits = backref_hits & related_set if backref_hits else set()
        # meta.summary 的 scene（docs/架构与逻辑.md §11）：视图沿用（noop/增量）时延续上一轮的场景——
        # 同一提示词的重复调用会把场景判成 C（轮内续步），刷新会破坏 meta 幂等；
        # 只在新提示词轮（或上一视图没有记录）才用本轮 plan 的场景
        prev_scene = ""
        if isinstance(prev_meta, dict):
            prev_scene = str((prev_meta.get("summary", {}) or {}).get("scene") or "")
        view_scene = scene if (is_new_prompt_turn or not prev_scene) else prev_scene

        # 回原文（docs/架构与逻辑.md §4 第 4 步）：以 plan 的预算试放结果为准，落地到本轮回原文集合。
        # 回原文段：unrelated_streak 清零、last_touched_turn 刷新、条目/约束/事实/索引行本轮不渲染。
        reactivated_ids = set(plan.get("reactivated_ids") or ())
        covered_now = {str(x) for x in (blob.get("covered_seg_ids") or [])}
        reactivated_ids = {sid for sid in reactivated_ids if sid in covered_now and sid in related_set}
        prev_reactivated: set[str] = set()
        if isinstance(prev_meta, dict):
            prev_reactivated = {
                str(x) for x in (prev_meta.get("summary", {}) or {}).get("reactivated_seg_ids") or []
            }
        # 同一提示词的重复调用（幂等语义）：不重新做回原文试放——重复调用时
        # is_new_prompt_turn 翻转为 False、有效查询从提示词变为含全部历史实体的
        # 状态查询，重放会得到不同的回原文集合，打破“同输入同视图”。保持上一轮
        # 的回原文集合（视图与上一轮一致）；预算变化由 run_downgrade 的撤销兜底。
        repeat_same_prompt = (
            prev_usable
            and bool(prompt_text)
            and prompt_seq is not None
            and prev_prompt_seq is not None
            and int(prompt_seq) == int(prev_prompt_seq)
        )
        if repeat_same_prompt:
            reactivated_ids = {sid for sid in prev_reactivated if sid in covered_now}
        if reactivated_ids:
            for sid in reactivated_ids:
                st = seg_states.get(sid)
                if st is not None:
                    st["unrelated_streak"] = 0
                    if current_turn > int(st.get("last_touched_turn", 0)):
                        st["last_touched_turn"] = current_turn

        # ---- streak 与“被提到”更新（沿用强信号口径） ----
        if prompt_aware:
            for info in prior_infos:
                sid = info["seg_id"]
                st = seg_states.get(sid)
                if st is None:
                    continue
                if sid in hit_sids:
                    st["unrelated_streak"] = 0
                elif prompt_class == PROMPT_NEW_TOPIC and is_new_prompt_turn:
                    st["unrelated_streak"] = int(st.get("unrelated_streak", 0) or 0) + 1
            for sid in related_set:
                st = seg_states.get(sid)
                if st is not None and current_turn > int(st.get("last_touched_turn", 0)):
                    st["last_touched_turn"] = current_turn
                    entry = index_data.get("segments", {}).get(sid)
                    if isinstance(entry, dict):
                        entry["last_touched_turn"] = current_turn
            # 摘要块条目“被提到”判定（docs/架构与逻辑.md §7）：命中则刷新 last_touched_turn
            if self._touch_blob_items(blob, related_set, effective_query, current_turn):
                self._remember_blob(store, memo, blob)
            # 事实条目“被提到”判定（A-2 修复 1b）：当前有效查询与事实文本有实体
            # 交集时更新 last_touched_turn——事实超上限淘汰时久未提到的先淘汰
            #（docs/架构与逻辑.md §5.3“超上限时先藏价值低的”：货号、订单号这类取值最后才藏）
            if self._touch_facts(constraints_data, effective_query, current_turn):
                store.save_constraints(constraints_data)
                self._remember_json(store, memo, "constraints.json", constraints_data)

        compression_event = False
        mode = "full"
        delta_records: list[dict] = []
        new_facts: list[dict] = []
        raw_between: list[dict] = []
        append_prompt = False
        # 状态增量通知只在有过并入之后渲染（docs/架构与逻辑.md §4 第 3 步零开销）：没有并入时，
        # 增量通知不进视图，也不据此触发全量装配
        has_folded_ever = bool(blob.get("covered_seg_ids"))

        if prev_usable and not over:
            covered = max(0, min(prev_covered, len(facts)))
            new_facts = facts[covered:]
            if new_facts:
                prompt_at_end = (
                    prompt_msg is not None
                    and prompt_seq is not None
                    and prompt_seq >= covered
                    and facts[-1].get("role") == "user"
                    and facts[-1] == prompt_msg
                )
                if prompt_at_end:
                    raw_between = new_facts[:-1]
                    append_prompt = True
                else:
                    raw_between = new_facts
                    append_prompt = False
            if has_folded_ever:
                delta_records = [
                    rec for rec in state_data.get("history", []) if int(rec.get("version", 0)) > prev_state_version
                ]
                delta_records.sort(key=lambda r: int(r.get("version", 0)))
            if not new_facts and not delta_records:
                mode = "noop"
            elif not new_facts and delta_records:
                mode = "full"
                compression_event = True
            else:
                mode = "incremental"
        elif prev_usable and over:
            mode = "full"
            compression_event = True
        elif over:
            mode = "full"
            compression_event = True
        else:
            mode = "full"
            compression_event = False

        # 回原文（docs/架构与逻辑.md §4 第 4 步）必须走完整装配：上一视图没有本轮回原文段的原文，
        # 增量/noop 直接返回上一视图装不进新回原文段。收回方向（上一轮回原文、
        # 本轮 plan 不再回原文）不强制当轮收回——沿用视图时回原文段仍是原文，
        # 推迟到下一次完整装配按索引行收起（§2.4“再陈旧时直接按索引行收起”），
        # 也避免同一输入重复调用（prompt_class 会变为 CONTINUE、plan 不再回原文）
        # 时打破视图幂等。
        if reactivated_ids - prev_reactivated:
            if mode in ("noop", "incremental"):
                mode = "full"

        def save_session_state() -> None:
            session_data.update(
                {
                    "fmt": fmt,
                    "turn": current_turn,
                    "segments": len(segments),
                    "milestones": session_data.get("milestones", []),
                    "last_task_board": session_data.get("last_task_board"),
                    "task_state": task_state,
                    "last_prompt_turn": current_turn if is_new_prompt_turn else (prev_prompt_turn or current_turn),
                    "current_prompt_seq": prompt_seq,
                }
            )
            if board_norm is not None:
                session_data["last_task_board"] = board_norm
            store.save_session(session_data)
            self._remember_json(store, memo, "session.json", session_data)

        if mode == "incremental":
            new_view_canon: list[dict] = list(prev_messages)
            appended_msgs: list[dict] = []
            for m in raw_between:
                appended_msgs.append(m)
            # 状态增量通知只在有过并入之后追加（docs/架构与逻辑.md §4 第 3 步：没有任何段被并入时，
            # 视图 = 系统消息 + 原文 + 当前提示词，零额外开销）
            if blob.get("covered_seg_ids"):
                for rec in delta_records:
                    appended_msgs.append(
                        make_user_message(
                            render_delta_block(int(rec.get("turn", 0)), str(rec.get("seg_id", "")), rec.get("delta") or {})
                        )
                    )
            if paused_block_text and paused_card_event:
                appended_msgs.append(make_user_message(paused_block_text))
            elif paused_block_text:
                prev_has_card = any(
                    m.get("role") == "user" and "【暂停任务】" in message_text(m) for m in prev_messages
                )
                if not prev_has_card:
                    appended_msgs.append(make_user_message(paused_block_text))
            if append_prompt and prompt_msg is not None:
                appended_msgs.append(prompt_msg)
            new_view_canon.extend(appended_msgs)
            # 提示词在尾部注入 user 消息之后到达时，装配阶段把它排到最后
            # （仅限有明确提示词的轮次；空提示词的轮内续步不重排）
            if not append_prompt:
                self._move_prompt_to_tail_end(new_view_canon, prompt_msg if prompt_text else None)
            levels = dict(prev_levels)
            for seg in segments:
                sid = seg["seg_id"]
                if sid not in prev_levels:
                    levels[sid] = "L0"
            # 增量路径不改变任何段的收起状态（docs/架构与逻辑.md §2.4）：
            # 增量视图 = 上一视图消息 + 追加，上一视图里还在原文的段拿不掉原文，
            # 此处收起没有 token 收益；blob.covered_seg_ids 新收的段（后台任务写完后
            # 由下一次 full 装配收起）在 levels 里保持原级——levels 标 L3/L4 的段其原文
            # 必须真的不在视图里，原文还在视图里的段必须标 L0（covered_seg_ids 是唯一
            # 收起真相，meta 不能说谎）。收起状态的刷新统一留给 full 装配。
            # 回原文段在视图里是原文（上一轮装配的结果），levels 保持 L0。
            for rid in reactivated_ids:
                levels[rid] = "L0"
            prefix_stable = bool(appended_msgs)
            prev_tokens = prev_meta.get("token_estimate")
            if isinstance(prev_tokens, int):
                new_tokens = int(prev_tokens) + sum(self._est_msg(m) for m in appended_msgs)
            else:
                new_tokens = self._est_msgs(new_view_canon)
            hard_target = max(1, int(usable * float(self.config.hard_threshold)))
            if (
                new_tokens > hard_target
                and new_view_canon
                and (intra_turn_compression or is_new_prompt_turn or not explicit_usage)
            ):
                # 追加后的实际视图估算已顶破硬水位（估算漂移）：不再追加，转全量
                # 压缩，把水位拉回来（估算命中硬水位不该被静默放过）。新提示词轮、
                # 自主长跑轮内续步（含首个里程碑之前、还没有子段的续步）与宿主未
                # 显式传 usage 的场景都转全量；只有宿主显式传入低 usage 时才允许
                # 沿用超硬水位的视图（显式低用量是宿主的明确信号，视图原样保留，
                # 不额外触发压缩，meta 标注 carried_over_view_above_hard_watermark）。
                mode = "full"
                compression_event = True
            else:
                meta = self._make_meta(
                    compression_event=False,
                    prompt_class=prompt_class,
                    token_estimate=new_tokens,
                    history_tokens=history_tokens,
                    levels=levels,
                    prefix_stable=prefix_stable,
                    fmt=fmt,
                    current_turn=current_turn,
                    watermark_tokens=context_tokens,
                    budget_tokens=usable,
                    constraints_data=constraints_data,
                    segment_count=len(segments),
                    task_event=task_event,
                    active_task=active_task_summary,
                )
                _apply_fact_ingest_meta(meta, fact_ingest_info)
                self._apply_budget_breach_meta(meta, usable)
                # 增量沿用视图：回原文状态与上一轮一致（新增回原文已转 full），
                # meta 按视图真实状态延续上一轮的回原文集合与场景
                self._apply_summary_meta(
                    meta, blob, [], store, scene=view_scene, reactivated_seg_ids=prev_reactivated
                )
                meta["summary"]["partial"] = bool(session_data.get("rewrite_pending_seg_ids"))
                meta.pop("dropped_user_excerpts", None)
                state_version_shown = int(state_data.get("version", 0))
                last_view_obj = {
                    "fmt": fmt,
                    "messages": new_view_canon,
                    "meta": meta,
                    "covered_seq": len(facts),
                    "state_version_shown": state_version_shown,
                }
                store.save_last_view(last_view_obj)
                self._remember_json(store, memo, "last_view.json", last_view_obj)
                state_data["shown_version"] = state_version_shown
                store.save_state(state_data)
                self._remember_json(store, memo, "state.json", state_data)
                store.save_segments(seg_states)
                self._remember_json(store, memo, "segments.json", seg_states)
                store.save_index(index_data)
                self._remember_json(store, memo, "index.json", index_data)
                save_session_state()
                return View(messages=from_canonical(new_view_canon, fmt), meta=meta)

        if mode == "noop":
            _noop_tokens = prev_meta.get("token_estimate") if isinstance(prev_meta, dict) else None
            if (
                isinstance(_noop_tokens, int)
                and _noop_tokens > max(1, int(usable * float(self.config.hard_threshold)))
                and prev_messages
                and (intra_turn_compression or is_new_prompt_turn or not explicit_usage)
            ):
                # 沿用的视图已顶破硬水位（估算漂移遗留）：转全量压缩拉回水位。
                # 新提示词轮、自主长跑轮内续步（含首个里程碑之前的续步）与宿主
                # 未显式传 usage 的场景都转；只有宿主显式传入低 usage 时才沿用
                # 视图。未触硬水位时行为不变。
                mode = "full"
                compression_event = True
        if mode == "noop":
            if isinstance(prev_meta, dict) and prev_meta:
                meta = copy.deepcopy(prev_meta)
                meta.update(
                    {
                        "compression_event": False,
                        "prefix_stable": False,
                        "history_tokens": history_tokens,
                        "watermark_tokens": context_tokens,
                        "budget_tokens": usable,
                        "fmt": fmt,
                        "turn": current_turn,
                        "segments": len(segments),
                        "active_constraints": len(active_constraints(constraints_data)),
                        # noop 轮也用本轮的识别结果刷新与本轮相关的字段，
                        # 避免延续上一轮的 task_event / active_task；
                        # prompt_class 仅在新提示词轮刷新（否则重复调用会破坏幂等）
                        "prompt_class": prompt_class if is_new_prompt_turn else meta.get("prompt_class", prompt_class),
                        "task_event": task_event,
                        "active_task": active_task_summary,
                    }
                )
            else:
                meta = self._make_meta(
                    compression_event=False,
                    prompt_class=prompt_class,
                    token_estimate=self._est_msgs(prev_messages),
                    history_tokens=history_tokens,
                    levels=dict(prev_levels),
                    prefix_stable=False,
                    fmt=fmt,
                    current_turn=current_turn,
                    watermark_tokens=context_tokens,
                    budget_tokens=usable,
                    constraints_data=constraints_data,
                    segment_count=len(segments),
                    task_event=task_event,
                    active_task=active_task_summary,
                )
            _apply_fact_ingest_meta(meta, fact_ingest_info)
            self._apply_budget_breach_meta(meta, usable)
            # noop 沿用上一视图：回原文状态与上一轮一致，meta 按视图真实状态
            # 延续回原文集合与场景
            self._apply_summary_meta(meta, blob, [], store, scene=view_scene, reactivated_seg_ids=prev_reactivated)
            meta["summary"]["partial"] = bool(session_data.get("rewrite_pending_seg_ids"))
            meta.pop("dropped_user_excerpts", None)
            store.save_segments(seg_states)
            self._remember_json(store, memo, "segments.json", seg_states)
            store.save_index(index_data)
            self._remember_json(store, memo, "index.json", index_data)
            save_session_state()
            return View(messages=from_canonical(prev_messages, fmt), meta=meta)

        # ---------- full assembly (initial / compression event) ----------
        covered_ids = {str(x) for x in (blob.get("covered_seg_ids") or [])}
        covered_ids_initial = set(covered_ids)
        levels = self._decide_levels(segments, covered_ids, current_turn)
        # 回原文（docs/架构与逻辑.md §4 第 4 步）：plan 已按预算试放（reactivated_ids，上面已按
        # covered ∩ related 过滤落地），build_full 里回原文段按 L0 原文、按原顺序
        # 位置渲染，其条目/约束/事实/索引行本轮不渲染。
        state_has_content = bool(int(state_data.get("version", 0)) > 0) or any(
            state_current.get(k) for k in ("goal", "task_progress", "next_step", "value_changes", "open_questions")
        )
        state_block_text = (
            render_state_block(
                state_current,
                self.config.state_max_tokens,
                cjk=self.config.cjk_tokens_per_char,
                ascii=self.config.ascii_tokens_per_char,
            )
            if (compression_event or state_has_content or paused_block_text)
            else None
        )

        mask_plan: dict[str, set[tuple[int, int]]] = {}
        all_tool_entries, protected_tool_rounds, exempt_tool_keys = self._build_tool_mask_entries(segments)

        # ---- 硬水位最后手段阶梯的渲染旋钮（默认全部关闭：未触硬水位输出不变）----
        relief_index_keep_lines: int | None = None
        relief_state_text: str | None = None
        relief_constraints_text: str | None = None
        relief_clip_plan: dict[str, dict[tuple[int, int], str]] = {}

        def render_l0_seg(seg: dict) -> dict:
            sid = seg.get("seg_id")
            masked = mask_plan.get(sid) or set()
            clipped = relief_clip_plan.get(sid) or {}
            if not masked and not clipped:
                return seg
            messages = (
                self._render_masked_segment_messages(seg, masked)
                if masked
                else copy.deepcopy(seg.get("messages", []))
            )
            # 硬水位阶梯 d 级的尾部掐中：替换 tool_result 块内容（信封与配对不动）
            for (mi, bi), text in clipped.items():
                try:
                    block = messages[mi]["content"][bi]
                except (IndexError, KeyError, TypeError):
                    continue
                block["content"] = text
            return {**seg, "messages": messages}

        # L4 逐出段的用户原话墓碑行：硬水位兜底的最后阶段可把最旧的行丢掉（记录）
        l4_tombstone_dropped: set[str] = set()
        tombstone_force_dropped: list[str] = []
        tomb_cap = self._tombstone_max_tokens(usable)

        def compute_tombstones(levels_map: dict) -> list[tuple[str, str]]:
            """L4 段的墓碑行（最旧→最新）；总 token 超上限时最旧的行先不显示。"""
            entries: list[tuple[str, str]] = []
            max_chars = max(0, int(getattr(self.config, "l4_user_excerpt_chars", 120)))
            for seg in sorted(segments, key=lambda x: (int(x["turn"]), int(x.get("start_seq", 0)))):
                sid = seg["seg_id"]
                if levels_map.get(sid, "L0") != "L4" or sid in l4_tombstone_dropped:
                    continue
                line = self._tombstone_line(seg, max_chars)
                if line:
                    entries.append((sid, line))
            kept: list[tuple[str, str]] = []
            used = 0
            for sid_line in reversed(entries):
                cost = self._est_text(sid_line[1])
                if used + cost > tomb_cap:
                    # 从新到旧累计，装不下就连同一行更旧的都不再显示（最旧先丢）
                    break
                used += cost
                kept.append(sid_line)
            kept.reverse()
            return kept

        constraints_text_rendered: str | None = None  # 当前装配用的约束块文本（供硬水位阶梯比较）

        def build_full(levels_map: dict) -> tuple[list[dict], list[str], int]:
            nonlocal constraints_text_rendered
            index_lines_local: list[str] = []
            l0_msgs: list[dict] = []
            prompt_seq_in_l0 = False
            has_folded = bool(covered_ids)
            # 回原文段本轮按 L0 原文渲染（docs/架构与逻辑.md §2.4）
            for rid in reactivated_ids:
                levels_map[rid] = "L0"
            l0_sid_set = {
                seg["seg_id"]
                for seg in segments
                if levels_map.get(seg["seg_id"], "L0") == "L0"
            }
            # 摘要块每次装配现算（规则并入会改变 blob，不能缓存旧文本）；
            # 回原文段与“已写但未收起”段的条目本轮不渲染（docs/架构与逻辑.md §2.4：已在原文里，避免重复）
            _view_excluded = reactivated_ids | (self._blob_written_set(blob) - set(covered_ids))
            _blob_view_items = self._blob_renderable_items(blob, _view_excluded)
            _blob_render = render_blob_block(_blob_view_items) if has_folded else None
            blob_text_local = _blob_render[0] if _blob_render else None
            # 固定块零开销（docs/架构与逻辑.md §4 第 3 步）：约束与事实只渲染“来源段已不在视图原文里”
            # 的条目；状态块、摘要块、索引行只在有过并入之后才渲染。没有任何段被
            # 并入时视图 = 系统消息 + 原文 + 当前提示词，零额外开销。
            constraints_text_local = render_constraints_block(constraints_data, exclude_seg_ids=l0_sid_set)
            facts_text_local = render_facts_block(constraints_data, exclude_seg_ids=l0_sid_set)
            state_text_local = state_block_text if has_folded else None
            constraints_text_rendered = constraints_text_local if relief_constraints_text is None else relief_constraints_text
            for seg in sorted(segments, key=lambda x: (int(x["turn"]), int(x.get("start_seq", 0)))):
                sid = seg["seg_id"]
                level = levels_map.get(sid, "L0")
                st = seg_states.get(sid, {})
                age = max(0, current_turn - int(st.get("last_touched_turn", seg["turn"])))
                if level == "L3":
                    index_entry = index_data.get("segments", {}).get(
                        sid,
                        {"seg_id": sid, "turn": seg["turn"], "core_sentence": "", "paraphrase": ""},
                    )
                    index_lines_local.append(
                        render_l3_line(
                            index_entry,
                            age,
                            int(self.config.user_summary_age),
                            compact=True,
                        )
                    )
                elif level == "L0":
                    rendered = render_l0_seg(seg)
                    start_seq = int(seg.get("start_seq", 0))
                    for offset, m in enumerate(rendered.get("messages", [])):
                        seq = start_seq + offset
                        if prompt_seq is not None and seq == prompt_seq:
                            prompt_seq_in_l0 = True
                        l0_msgs.append(m)
            # L4 用户原话墓碑行追加在冷索引之后（每段一行逐字摘句 + 回取指针）
            for _sid, line in compute_tombstones(levels_map):
                index_lines_local.append(line)
            # 硬水位阶梯 a 级：冷索引只保留最近若干行（墓碑行在列表尾部，天然优先保留）
            index_lines_eff = index_lines_local
            if relief_index_keep_lines is not None:
                keep_lines_eff = max(0, int(relief_index_keep_lines))
                if len(index_lines_eff) > keep_lines_eff:
                    index_lines_eff = index_lines_eff[-keep_lines_eff:]
            # 尾部带宿主注入 user 消息时，把提示词排到这组尾部 user 消息的最后
            # （仅限有明确提示词的轮次；空提示词的轮内续步不重排）
            self._move_prompt_to_tail_end(l0_msgs, prompt_msg if prompt_text else None)
            view_local = assemble_full_view(
                preamble_messages=preamble,
                constraints_text=(
                    constraints_text_local if relief_constraints_text is None else relief_constraints_text
                ),
                facts_text=facts_text_local,
                state_block_text=(
                    state_text_local if relief_state_text is None else relief_state_text
                ),
                paused_block_text=paused_block_text,
                blob_text=blob_text_local,
                index_lines=index_lines_eff,
                l0_segments=[{"messages": l0_msgs}] if l0_msgs else None,
                current_prompt_message=prompt_msg if (prompt_msg is not None and not prompt_seq_in_l0) else None,
            )
            return view_local, index_lines_local, self._est_msgs(view_local)

        view_canon, index_lines, view_tokens = build_full(levels)
        seg_by_id = {seg["seg_id"]: seg for seg in segments}

        def rebuild() -> None:
            nonlocal view_canon, index_lines, view_tokens
            view_canon, index_lines, view_tokens = build_full(levels)

        def rendered_l0_sids() -> set[str]:
            return {
                seg["seg_id"]
                for seg in segments
                if levels.get(seg["seg_id"], "L0") == "L0"
            }

        def maskable_tool_entries(break_exempt: bool = False) -> list[dict]:
            """所有处于 L0 的段（含当前轮旧工具与相关段）的旧工具结果都可掩蔽。

            ``break_exempt=True``：硬水位兜底模式——读/检索豁免不再保护（豁免是
            尽力而为，不能以突破硬水位为代价）；候选仍按旧→新排序，当前这一步
            刚取回的结果自然排在最后、尽量最后动。最近工具轮仍然保护。
            """
            raw_sids = rendered_l0_sids()
            out: list[dict] = []
            for entry in all_tool_entries:
                sid = entry["seg_id"]
                if sid not in raw_sids:
                    continue
                if entry["round"] in protected_tool_rounds:
                    continue
                if entry["saving"] <= 0:
                    continue
                key = (sid, entry["mi"], entry["bi"])
                if key in exempt_tool_keys and not break_exempt:
                    continue
                if (entry["mi"], entry["bi"]) in mask_plan.get(sid, set()):
                    continue
                out.append(entry)
            out.sort(key=lambda e: (int(e["turn"]), int(e["order"])))
            return out

        mask_step_done = False

        def seg_view_tokens_of(seg: dict) -> int:
            """段在当前视图里的实际渲染占用（工具结果掩蔽 / 掐中之后）。"""
            return self._est_msgs(render_l0_seg(seg).get("messages", []) or [])

        def seg_index_line_tokens_of(sid: str) -> int:
            """段收起后换来的紧凑索引行 token（与装配同一套渲染）。"""
            entry = index_data.get("segments", {}).get(sid)
            if not isinstance(entry, dict):
                return 0
            st = seg_states.get(sid, {})
            age = max(0, current_turn - int(st.get("last_touched_turn", 0) or 0))
            return self._est_text(render_l3_line(entry, age, int(self.config.user_summary_age), compact=True))

        def run_downgrade(
            target: int,
            break_exempt: bool = False,
            evict_gate: int | None = None,
            fold_gate: int | None = None,
            fold_finished_only: bool = False,
            fold_related: bool = False,
            fold_covered_only: bool = False,
        ) -> None:
            """按固定优先级压到目标（v1.1.0）：
            工具掩蔽 → 并入最旧 L0（先无关后相关）→ 最后 L3→L4 逐出。

            ``evict_gate``：L3→L4 逐出单独的门槛；``fold_gate``：并入单独的门槛
            （并入是不可逆动作，目标高于软目标时只并入到软目标附近）；
            ``fold_finished_only``：只并入“任务已完成且已覆盖”的段（软到硬之间
            的水位目标策略，docs/架构与逻辑.md §4 第 8 步——任务没完成的段继续留原文，视图停在
            软硬之间是设计行为）；``fold_related``：允许并入提示词相关段（轮内
            子段的滞后目标场景用——自主长跑的已收尾子段按虚拟提示词定压什么）；
            ``fold_covered_only``：只并入条目已写出的段（配 summary_runner 且未到
            硬水位时用，§4 第 8 步——软到硬之间的并入交给后台摘要任务，规则
            在这里不能把任务清单里的陈旧段提前吃掉）。
            """
            nonlocal mask_step_done, reactivated_ids
            evict_gate_eff = max(1, int(evict_gate)) if evict_gate is not None else max(1, int(target))
            fold_gate_eff = max(1, int(fold_gate)) if fold_gate is not None else max(1, int(target))
            min_mask_saving = max(0.0, float(getattr(self.config, "squeeze_min_savings_ratio", 0.1))) * max(1, target)
            active_or_paused_refs: set[str] = set()
            for bucket in ("active", "paused"):
                for rec in task_state.get(bucket) or []:
                    active_or_paused_refs.update(str(x) for x in (rec.get("seg_refs") or []))
            written_ids = self._blob_written_set(blob)
            # 预算尾窗的下限保护（docs/架构与逻辑.md §4 第 4 步）：最近的 tail_min_turns 个“历史轮”原文不参与
            # 并入，除非并入门槛已到硬水位（硬水位兜底允许把最后几轮也并进去）。
            # 当前轮不计入下限——当前轮的活跃子段本身受保护，而已收尾子段是自主
            # 长跑（单用户轮）唯一的并入素材，不能被“最近 N 轮”整轮挡住。
            prior_turn_ids = sorted({int(s["turn"]) for s in segments if int(s["turn"]) < current_turn})
            min_turns = max(1, int(getattr(self.config, "tail_min_turns", 2) or 0))
            recent_floor_turns = (
                set(prior_turn_ids[-min(len(prior_turn_ids), min_turns):]) if prior_turn_ids else set()
            )
            floor_may_fold = fold_gate_eff >= hard_target

            def foldable(seg: dict) -> bool:
                sid = seg["seg_id"]
                if sid == active_sid or sid in covered_ids:
                    return False
                if sid in related_set and not (floor_may_fold or fold_related):
                    return False
                if levels.get(sid) != "L0":
                    return False
                if int(seg["turn"]) in recent_floor_turns and not floor_may_fold:
                    return False  # 预算尾窗最少轮数保护
                if fold_finished_only:
                    st = seg_states.get(sid, {})
                    if not (bool(st.get("closed", False)) and str(st.get("close_status", "open")) == "done"):
                        return False
                    if sid in active_or_paused_refs:
                        return False
                if fold_covered_only:
                    # 只收起“已写”的段（docs/架构与逻辑.md §4 第 8 步 / §2.4 已写与已收起是两个集合）：
                    # 摘要任务已经为该段写出条目（written_seg_ids），这里只做“收起”；
                    # 模型还没写出的段留给后台任务/硬水位同步调用，规则不提前吃掉
                    if sid not in written_ids:
                        return False
                return True

            def fold_one(candidates: list[dict], cover_only: bool = False) -> bool:
                """并入一个候选段，刷新级别与视图；并入成功返回 True。

                ``cover_only``：段条目已由摘要任务写出（written），只做“收起”
                （covered_seg_ids），不重抽规则条目（避免与模型条目重复）。
                配了 ``summary_runner`` 且模型可用时，未写的段在**本轮的硬水位
                同步调用发生之前**不在这里规则并入（docs/架构与逻辑.md §4 第 8 步：先给模型机会）；
                同步调用一旦发起（成功、部分覆盖、失败都算），保护解除——剩下
                需要压的未写段按规则并入兜底（§8：规则模式能压到硬线以内的地方，
                模型模式也必须能），记入“待模型重写”清单并在 fallback_reason
                写 ``insufficient_after_sync``。
                """
                nonlocal _summary_fallback
                if not candidates:
                    return False
                seg = candidates[0]
                sid = seg["seg_id"]
                if (
                    not cover_only
                    and not offline_rule_fold
                    and hard_runner is not None
                    and not model_unavailable
                    and not _summary_sync_call
                    and not _summary_fallback
                ):
                    if sid not in written_ids:
                        return False
                if cover_only:
                    folded_now = self._cover_written_segments(store, memo, blob, [sid], current_turn)
                else:
                    folded_now = self._rule_fold_segments(
                        store, memo, blob, [sid], seg_by_id, current_turn, constraints_data=constraints_data
                    )
                if not folded_now:
                    return False
                covered_ids.add(sid)
                levels[sid] = "L3"
                # 模型没能写、这里规则顶上的段：记入待模型重写清单（升级任务
                # 至多一次），fallback_reason 标明是同步调用之后仍不够
                if not cover_only and sid not in written_ids and (not offline_rule_fold and hard_runner is not None and not model_unavailable):
                    if _summary_fallback in ("", "no_runner"):
                        _summary_fallback = "insufficient_after_sync"
                    rewrite_pending = [str(x) for x in (session_data.get("rewrite_pending_seg_ids") or [])]
                    if sid not in rewrite_pending:
                        rewrite_pending.append(sid)
                    session_data["rewrite_pending_seg_ids"] = rewrite_pending
                rebuild()
                return True

            # 循环门槛取“目标与并入门槛的较小者”：目标高于软目标（提示词相关段
            # 保留原文到硬水位）时，无关段的并入仍按软目标门槛进行
            loop_gate = min(max(1, int(target)), fold_gate_eff)
            while view_tokens > loop_gate:
                # 0) 第一顺位：撤销回原文（docs/架构与逻辑.md §4 第 4 步）——装配后仍超硬目标时，
                #    把回原文段换回索引行（零模型调用、省得最多，比并入新段便宜）；
                #    相关度最低的先撤（与 plan 试放顺序相反）。撤出的段不再计入
                #    meta 的 reactivated_seg_ids；其段状态不回滚（本轮确实被提到过）。
                if reactivated_ids and view_tokens > hard_target:
                    undo_sid = min(
                        reactivated_ids,
                        key=lambda s: (
                            float(scores.get(s, {}).get("score", 0.0)),
                            int(seg_by_id.get(s, {}).get("turn", 0) or 0),
                            s,
                        ),
                    )
                    reactivated_ids.discard(undo_sid)
                    levels[undo_sid] = "L3"
                    rebuild()
                    continue

                # a) 掩蔽旧工具结果（所有 L0 都可；最近工具轮在候选层保护；
                #    普通模式还受读/检索豁免与最小节省保护，兜底模式豁免让位；
                #    只在视图仍高于本档目标时施压，达标即停）
                if not mask_step_done:
                    if view_tokens <= target:
                        mask_step_done = True
                    else:
                        candidates = maskable_tool_entries(break_exempt)
                        total_saving = sum(int(entry["saving"]) for entry in candidates)
                        if not candidates or (not break_exempt and total_saving < min_mask_saving):
                            mask_step_done = True
                        else:
                            excess = view_tokens - target
                            selected: list[dict] = []
                            saved = 0
                            for entry in candidates:
                                selected.append(entry)
                                saved += int(entry["saving"])
                                if saved >= excess and (break_exempt or saved >= min_mask_saving):
                                    break
                            if selected and saved > 0:
                                for entry in selected:
                                    mask_plan.setdefault(entry["seg_id"], set()).add((entry["mi"], entry["bi"]))
                                rebuild()
                                continue
                            mask_step_done = True

                # b) 并入最旧的无关已收尾 L0（先预算尾窗之外、再尾窗之内；
                #    同为窗口外时连续无关 streak 更高的先并入——R4 连击加速降级）
                if view_tokens > fold_gate_eff:
                    unrelated = [
                        seg
                        for seg in segments
                        if seg["seg_id"] not in related_set and foldable(seg)
                    ]
                    if unrelated:
                        retained_turns = plan.get("retained_turns", set())
                        unrelated.sort(
                            key=lambda seg: (
                                0 if int(seg["turn"]) not in retained_turns else 1,
                                -int(seg_states.get(seg["seg_id"], {}).get("unrelated_streak", 0) or 0),
                                int(seg["turn"]),
                                int(seg.get("start_seq", 0)),
                            )
                        )
                        if fold_one(unrelated, cover_only=fold_covered_only):
                            continue

                # c) 并入无关的未收尾 L0（旧→新；硬水位兜底时才需要）
                if view_tokens > fold_gate_eff and not fold_finished_only:
                    unclosed = sorted(
                        [
                            seg
                            for seg in segments
                            if seg["seg_id"] not in related_set
                            and seg["seg_id"] not in covered_ids
                            and seg["seg_id"] != active_sid
                            and levels.get(seg["seg_id"]) == "L0"
                            and not foldable(seg)
                        ],
                        key=lambda seg: (int(seg["turn"]), int(seg.get("start_seq", 0))),
                    )
                    if unclosed and fold_one(unclosed, cover_only=fold_covered_only):
                        continue

                # d) 并入相关 L0（按相关度低到高、旧到新；仅硬水位兜底或轮内滞后目标）
                if view_tokens > fold_gate_eff and (floor_may_fold or fold_related):
                    rel_l0 = sorted(
                        [
                            seg
                            for seg in segments
                            if seg["seg_id"] in related_set
                            and seg["seg_id"] != active_sid
                            and levels.get(seg["seg_id"]) == "L0"
                            and (not fold_finished_only or foldable(seg))
                        ],
                        key=lambda seg: (
                            float(scores.get(seg["seg_id"], {}).get("score", 0.0)),
                            int(seg["turn"]),
                            int(seg.get("start_seq", 0)),
                        ),
                    )
                    if rel_l0 and fold_one(rel_l0, cover_only=fold_covered_only):
                        continue

                # e) 最后才 L3 → L4（最旧先）。节省量按“索引行 token − 墓碑行 token”
                #    计：墓碑行不比索引行省的段跳过（降了反而更大）；候选被逐个消耗
                #    或跳过，循环自然终止，不会死循环。
                l3_sids = sorted(
                    [
                        seg
                        for seg in segments
                        if seg["seg_id"] != active_sid and levels.get(seg["seg_id"]) == "L3"
                    ],
                    key=lambda seg: (int(seg["turn"]), int(seg.get("start_seq", 0))),
                )
                demoted_l4 = False
                if view_tokens > evict_gate_eff:
                    for seg in l3_sids:
                        if self._l4_demotion_saving(seg, index_data, seg_states, current_turn) > 0:
                            levels[seg["seg_id"]] = "L4"
                            demoted_l4 = True
                            break
                if demoted_l4:
                    rebuild()
                    continue
                break

        use_hard_target = bool(getattr(self.config, "prompt_priority", True)) and bool(related_set) and bool(
            getattr(self.config, "prompt_aware", True)
        )
        # 并入时机与目标（docs/架构与逻辑.md §4 第 7–8 步）：
        # - 不配 summary_runner 的离线模式：到软水位就在 before_turn 里按规则并入
        #   （提示词已知，保持 v1.0 的“压缩发生在下一条提示词到来时”）；
        # - 配了 summary_runner：软到硬之间的并入交给后台摘要任务，before_turn
        #   只并入“任务已完成且已覆盖”的段；硬水位不够时走规则兜底（sync 回调
        #   由 submit_summary_result / 同步路径接入，见 §10）。
        # - 到硬水位：不够就继续并入（解除 finished-only 限制，目标=硬水位）。
        # 硬水位同步调用状态（docs/架构与逻辑.md §4 第 8 步 / §6.1 / §10）：
        # ``hard_runner``：同步调用优先用 before_turn 传入的 summary_runner，没传
        # 则用构造时的；都没有走规则。``_summary_fallback``："" 表示模型成功（或
        # 本轮没有需要模型写的段），否则写失败类别（auth/quota/timeout/http/
        # truncated/parse/bad_response/empty_coverage/no_runner）。
        hard_runner = summary_runner if summary_runner is not None else self.summary_runner
        model_unavailable = str(session_data.get("model_unavailable") or "")
        # 连续失败熔断（docs/架构与逻辑.md §8）：同步调用连续失败达到
        # summary_sync_max_fail_streak（0 = 关闭）后，本会话到硬水位不再发起同步调用
        # （不让用户反复陪等一次注定失败的调用），直接走规则兜底；任一模型结果成功
        # （同步调用成功，或后台任务提交 done / 推进批次）即清零恢复。熔断期间后台
        # 任务照常生成与执行（它们不让用户等，且成功一次就解除熔断）。
        sync_streak_limit = int(getattr(self.config, "summary_sync_max_fail_streak", 3) or 0)
        sync_circuit_open = (
            sync_streak_limit > 0
            and int(session_data.get("sync_fail_streak") or 0) >= sync_streak_limit
        )
        _summary_sync_call = False
        _summary_fallback = ""
        offline_rule_fold = self.summary_runner is None
        at_hard_entry = view_tokens > hard_target or float(context_tokens) >= float(self.config.hard_threshold) * max(1, usable)
        # 软到硬之间只并入“任务已完成且已覆盖”的段（docs/架构与逻辑.md §4 第 8 步）；已在硬水位
        # （或装配中顶到硬水位，由 enforce_hard_watermark 兜底）时解除限制。
        fold_finished = not at_hard_entry
        if intra_turn_compression:
            hysteresis = max(0.0, min(1.0, float(getattr(self.config, "compress_hysteresis", 0.75))))
            assemble_target = max(1, int(soft_target * hysteresis))
            if offline_rule_fold:
                run_downgrade(
                    assemble_target,
                    evict_gate=hard_target,
                    fold_gate=assemble_target,
                    fold_finished_only=fold_finished,
                    fold_related=True,
                )
            else:
                run_downgrade(
                    assemble_target,
                    evict_gate=hard_target,
                    fold_gate=assemble_target,
                    fold_finished_only=True,
                    fold_related=True,
                    fold_covered_only=bool(fold_finished),
                )
        else:
            assemble_target = hard_target if use_hard_target else soft_target
            # L3→L4 逐出（索引行不显示）是硬水位附近的最后手段（docs/架构与逻辑.md §4 第 8 步：
            # 软到硬之间视图停在软硬之间是设计行为），软目标下不逐出
            if offline_rule_fold:
                run_downgrade(
                    assemble_target,
                    evict_gate=hard_target,
                    fold_gate=soft_target,
                    fold_finished_only=fold_finished,
                )
            else:
                run_downgrade(
                    assemble_target,
                    evict_gate=hard_target,
                    fold_gate=soft_target,
                    fold_finished_only=True,
                    fold_covered_only=bool(fold_finished),
                )

        # ---- 硬水位同步调用（docs/架构与逻辑.md §4 第 8 步 / §6.1 / §10）：按已完成已写的段收起后
        #      仍超硬水位、且有未写的段要压 → 当场构造任务、同步调一次
        #      summary_runner、当场写当场收（meta sync_call=True，发起过即为真——
        #      失败时用户同样等了这一次）；调用失败或模型不可用走规则兜底
        #      （enforce_hard_watermark）并在 fallback_reason 写明。
        #      选段、批次上限、调用、合并、快照恢复与记账都在 _try_sync_summary 里。
        if view_tokens > hard_target:
            if hard_runner is None or model_unavailable:
                # 没传 runner / 模型已标记不可用（auth/quota）：直接走规则兜底
                _summary_fallback = model_unavailable or "no_runner"
            elif sync_circuit_open:
                # 连续失败熔断（docs/架构与逻辑.md §8）：不再发起同步调用（没有发起
                # 就没有等待，sync_call 保持假），直接走规则兜底并记明原因
                _summary_fallback = "sync_fail_streak"
            else:
                written_pre = self._blob_written_set(blob)
                candidate_segs = sorted(
                    (
                        seg
                        for seg in segments
                        if seg["seg_id"] != active_sid
                        and seg["seg_id"] not in covered_ids
                        and seg["seg_id"] not in reactivated_ids
                        and levels.get(seg["seg_id"]) == "L0"
                        and seg["seg_id"] not in written_pre
                    ),
                    key=lambda x: (int(x["turn"]), int(x.get("start_seq", 0))),
                )
                synced, fb = self._try_sync_summary(
                    runner=hard_runner,
                    store=store,
                    memo=memo,
                    session_data=session_data,
                    blob=blob,
                    constraints_data=constraints_data,
                    state_data=state_data,
                    facts=facts,
                    task_state=task_state,
                    segments_by_id=seg_by_id,
                    candidate_segs=candidate_segs,
                    levels=levels,
                    covered_ids=covered_ids,
                    reactivated_ids=reactivated_ids,
                    active_sid=active_sid,
                    current_turn=current_turn,
                    usable=usable,
                    hard_target=hard_target,
                    context_tokens=context_tokens,
                    nominees=list(plan.get("nominees") or []),
                    protected_ids=[str(x) for x in (plan.get("protected_ids") or [])],
                    seg_view_tokens_fn=seg_view_tokens_of,
                    seg_index_line_tokens_fn=seg_index_line_tokens_of,
                    rebuild_fn=rebuild,
                    view_tokens_fn=lambda: view_tokens,
                )
                _summary_sync_call = synced
                _summary_fallback = fb
        # ---- I3 硬水位兜底：常规降级用尽仍超硬水位时，把活跃段在安全轮边界切开 ----
        # 切下来的部分作为已收尾子段走正常的收尾/摘要/索引流程，然后照常参与降级。
        # 只在仍超硬水位时介入；普通会话（未触发）的行为与不经过这段完全一致。
        breach_reason = ""

        def finalize_budget_split_heads(new_segments: list[dict], split_from_seq: int) -> None:
            """预算切分产生的已收尾子段：关闭（并入交给规则并入按预算进行）。

            只对本次切分从原活跃段切出的子段收尾（``start_seq`` 落在切分前活跃段
            范围内、且不是切分后的活跃尾巴）：更早轮次的旧段与这次切分无关，
            任务没做完的旧段不能被改标成已完成——否则软到硬之间“只并入已完成
            已覆盖的段”会把它提前并入，违反 §4 第 8 步“任务没完成的段继续留原文”。
            """
            for seg in new_segments[:-1]:
                if int(seg.get("start_seq", 0)) < split_from_seq:
                    continue
                sid = seg["seg_id"]
                st = seg_states.setdefault(sid, _new_seg_state(int(seg["turn"])))
                if not st.get("closed"):
                    st["closed"] = True
                    st["close_status"] = "done"

        def enforce_hard_watermark() -> None:
            nonlocal segments, levels, view_canon, index_lines, view_tokens
            nonlocal all_tool_entries, protected_tool_rounds, exempt_tool_keys, mask_step_done
            nonlocal index_data, active_sid, seg_by_id
            nonlocal _summary_sync_call, _summary_fallback
            guard = 0
            keep_rounds = max(0, int(getattr(self.config, "budget_split_keep_rounds", 2)))
            while view_tokens > hard_target and guard < 64:
                guard += 1
                active_seg = segments[-1] if segments else None
                if active_seg is None:
                    break
                split_seq = self._budget_split_point(facts, active_seg, prompt_seq, keep_rounds)
                if split_seq is None:
                    if keep_rounds > 0:
                        # 保留轮本身就把视图顶破硬水位时，少保留一轮再试（保轮数是
                        # 尽力而为；单个工具轮不比预算大就不允许突破硬水位）
                        keep_rounds -= 1
                        continue
                    break
                budget_bounds = session_data.setdefault("budget_boundaries", [])
                appended_boundary = False
                if split_seq not in budget_bounds:
                    budget_bounds.append(int(split_seq))
                    budget_bounds.sort()
                    appended_boundary = True
                old_active_start = int(active_seg.get("start_seq", 0))
                _pre2, new_segments = split_preamble(
                    facts,
                    raw_cache=memo.setdefault("seg_raw_cache", {}),
                    boundaries=self._effective_boundaries(facts, session_data, task_board),
                )
                for seg in new_segments:
                    seg_states.setdefault(seg["seg_id"], _new_seg_state(int(seg["turn"])))
                new_active = new_segments[-1] if new_segments else None
                if new_active is None or int(new_active.get("start_seq", 0)) <= old_active_start:
                    # 边界被吸附/丢弃，活跃段没有前移：回退这次的边界追加再退出，
                    # 避免死循环——切分失败不留残边界，内存与落盘的
                    # budget_boundaries 都不能多出一条没生效的 seq
                    if appended_boundary:
                        budget_bounds.remove(int(split_seq))
                    break
                segments = new_segments
                # 活跃段是切分后的新尾巴；旧 active_sid 指向的段已收尾，
                # 不更新会让降级把活跃尾巴当旧段压掉
                active_sid = segments[-1]["seg_id"] if segments else active_sid
                seg_by_id = {seg["seg_id"]: seg for seg in segments}
                all_tool_entries, protected_tool_rounds, exempt_tool_keys = self._build_tool_mask_entries(segments)
                finalize_budget_split_heads(segments, old_active_start)
                index_data = self._refresh_index_entries(session_id, index_data, segments, seg_states)
                levels = self._decide_levels(segments, covered_ids, current_turn)
                # 预算切分出新的已收尾子段后、规则并入之前，先给模型一次同步机会
                # （docs/架构与逻辑.md §4 第 8 步）：本轮尚未发起过同步调用、模型可用
                # 且连续失败熔断未触发时，对新切出的「未写、已收尾、非活跃」子段发起
                # 一次（同样受批次上限约束）——成功则写入并当场收起；没装下、成功但
                # 没压够或调用失败的，走后面的规则兜底并在 fallback_reason 记明。
                # 每次 before_turn 至多一次同步调用：早调用点已发起过就不再调；
                # 早调用点记下的 no_candidates 也随本次真实发起被最终结果覆盖；
                # 熔断开着时切分后的模型机会同样跳过（fallback_reason 记
                # sync_fail_streak，与早调用点同一原因）。
                if hard_runner is not None and not model_unavailable and not _summary_sync_call:
                    written_now = self._blob_written_set(blob)
                    split_child_segs = sorted(
                        (
                            seg
                            for seg in segments[:-1]
                            if int(seg.get("start_seq", 0)) >= old_active_start
                            and seg["seg_id"] not in covered_ids
                            and seg["seg_id"] not in reactivated_ids
                            and levels.get(seg["seg_id"]) == "L0"
                            and seg["seg_id"] not in written_now
                            and bool(seg_states.get(seg["seg_id"], {}).get("closed", False))
                        ),
                        key=lambda x: (int(x["turn"]), int(x.get("start_seq", 0))),
                    )
                    if split_child_segs:
                        if sync_circuit_open:
                            # 连续失败熔断（docs/架构与逻辑.md §8）：切分后的模型机会
                            # 同样跳过（没有发起就没有等待，sync_call 保持假），直接
                            # 规则兜底并记明原因
                            _summary_fallback = "sync_fail_streak"
                        else:
                            synced_split, fb_split = self._try_sync_summary(
                                runner=hard_runner,
                                store=store,
                                memo=memo,
                                session_data=session_data,
                                blob=blob,
                                constraints_data=constraints_data,
                                state_data=state_data,
                                facts=facts,
                                task_state=task_state,
                                segments_by_id=seg_by_id,
                                candidate_segs=split_child_segs,
                                levels=levels,
                                covered_ids=covered_ids,
                                reactivated_ids=reactivated_ids,
                                active_sid=active_sid,
                                current_turn=current_turn,
                                usable=usable,
                                hard_target=hard_target,
                                context_tokens=context_tokens,
                                nominees=list(plan.get("nominees") or []),
                                protected_ids=[str(x) for x in (plan.get("protected_ids") or [])],
                                seg_view_tokens_fn=seg_view_tokens_of,
                                seg_index_line_tokens_fn=seg_index_line_tokens_of,
                                rebuild_fn=rebuild,
                                view_tokens_fn=lambda: view_tokens,
                            )
                            _summary_sync_call = synced_split
                            _summary_fallback = fb_split
                mask_step_done = False
                # 硬水位：不够就继续并入（解除 finished-only 限制，docs/架构与逻辑.md §4 第 8 步）
                run_downgrade(hard_target, fold_gate=hard_target, fold_finished_only=False)
            if view_tokens > hard_target:
                # I4：读/检索豁免不再挡硬水位（旧的先掩，最新结果尽量最后动）。
                # 豁免让位掩蔽不受 mask_step_done 门控约束：前面各档的掩蔽在“豁免
                # 仍生效”的前提下可能早已把非豁免候选耗尽并置位，这里必须以
                # break_exempt 重跑一遍掩蔽——被豁免的大体积读/检索结果先走可逆的
                # 指针掩蔽，而不是直接上并入整段 / 掐中留头尾这些更重的手段
                mask_step_done = False
                run_downgrade(hard_target, break_exempt=True)
            if view_tokens > hard_target:
                # 最后被丢弃的内容：L4 用户原话墓碑行（最旧先丢），并在 meta 写明
                while view_tokens > hard_target:
                    victim = None
                    for sid, _line in compute_tombstones(levels):
                        if sid not in l4_tombstone_dropped:
                            victim = sid
                            break
                    if victim is None:
                        break
                    l4_tombstone_dropped.add(victim)
                    tombstone_force_dropped.append(victim)
                    rebuild()

        # ---- I5 硬水位最后手段阶梯：常规降级 + 既有兜底之后仍超硬水位时，按代价
        # 从低到高逐级施压（(a) 冷索引裁行 → (b) 状态块按比例缩 → (d) 尾部原文
        # 掐中留头尾 → (e) 约束块 FIFO 下调），每级之后重新估算，达标即停；
        # 每次施压记录进 meta["hard_relief"]。未触硬水位时任何一级都不介入，
        # 输出与不经过这段完全一致。只动视图渲染参数，不动事实层。
        hard_relief_steps: list[dict] = []

        def apply_hard_relief_ladder() -> None:
            nonlocal relief_index_keep_lines, relief_state_text
            nonlocal relief_constraints_text, relief_clip_plan
            nonlocal view_canon, index_lines, view_tokens

            # (a) 冷索引只保留最近若干行（墓碑行在列表尾部，天然随行保留）
            if view_tokens > hard_target:
                keep = max(0, int(getattr(self.config, "hard_relief_cold_index_keep_lines", 12)))
                if keep < len(index_lines):
                    before = view_tokens
                    relief_index_keep_lines = keep
                    rebuild()
                    hard_relief_steps.append(
                        {
                            "level": "cold_index_trim",
                            "saved_tokens": int(before - view_tokens),
                            "keep_lines": keep,
                        }
                    )

            # (b) 状态块只保留最近条目：按剩余超出量等额收缩（目标 = 当前块 − 超出量）
            if view_tokens > hard_target:
                eff_state = relief_state_text if relief_state_text is not None else state_block_text
                if eff_state:
                    target = max(0, self._est_text(eff_state) - (view_tokens - hard_target))
                    relief_state_text = (
                        render_state_block_keep_recent(
                            state_current,
                            target,
                            cjk=self.config.cjk_tokens_per_char,
                            ascii=self.config.ascii_tokens_per_char,
                        )
                        if target > 0
                        else ""
                    )
                    if str(relief_state_text or "") != str(state_block_text or ""):
                        before = view_tokens
                        rebuild()
                        hard_relief_steps.append(
                            {
                                "level": "state_block_shrink",
                                "saved_tokens": int(before - view_tokens),
                                "target_tokens": int(target),
                            }
                        )
                    else:
                        relief_state_text = None

            # (c) 归档细节行去掉：随 L2 归档块退役（v1.1.0 起没有该渲染层级）

            # (d) 尾部原文 squeeze：解除 squeeze_read_exempt_bytes 的读/检索豁免，
            #     未掩蔽的大体积工具结果掐中间留头尾（保配对）。两段施压：先掐
            #     最近保护工具轮之外的（含豁免结果）；仍超再按旧→新掐较旧的保护轮，
            #     最新一个工具轮（当前这一步刚取回的结果）永远不动——单条就比预算大
            #     的极端场景交给 (f) 的 budget_breach。
            if view_tokens > hard_target:
                l0_sids = rendered_l0_sids()
                candidates = [
                    entry
                    for entry in all_tool_entries
                    if entry["seg_id"] in l0_sids
                    and (entry["seg_id"], entry["mi"], entry["bi"]) not in mask_plan.get(entry["seg_id"], set())
                ]
                newest_round = max(protected_tool_rounds) if protected_tool_rounds else 0
                passes: list[tuple[str, set[int]]] = [
                    ("tail_squeeze", protected_tool_rounds),
                ]
                if newest_round > 0:
                    # 第二段：连较旧的保护轮也掐，但最新一个工具轮（当前这一步刚取回
                    # 的结果）仍不动——单条就比预算大的结果交给 (f) 的 budget_breach
                    passes.append(("tail_squeeze_recent_rounds", {newest_round}))
                for level_name, protected_set in passes:
                    if view_tokens <= hard_target:
                        break
                    # 每条目只规划一次：两遍施压共用同一批候选，第二遍要把第一遍
                    # 已进 relief_clip_plan 的条目排除（重复规划只会用相同内容
                    # 覆盖同一键，白算一遍收益）
                    planned_keys = {
                        (sid, mi, bi)
                        for sid, blocks in relief_clip_plan.items()
                        for (mi, bi) in blocks.keys()
                    }
                    plan, _planned_saved = self._plan_tail_clip(
                        candidates,
                        excluded_keys=planned_keys,
                        protected_rounds=protected_set,
                        over_tokens=view_tokens - hard_target,
                    )
                    if not plan:
                        continue
                    before = view_tokens
                    relief_clip_plan = {**relief_clip_plan, **plan}
                    rebuild()
                    hard_relief_steps.append(
                        {
                            "level": level_name,
                            "saved_tokens": int(before - view_tokens),
                            "clipped_blocks": sum(len(v) for v in plan.values()),
                        }
                    )

            # (e) 约束块上限按 FIFO（最旧先出）下调，但保留最近 N 轮内的约束
            # （只动当前装配实际渲染的条目：来源段已并入的才在视图里）
            if view_tokens > hard_target:
                l0_now = {
                    seg["seg_id"]
                    for seg in segments
                    if levels.get(seg["seg_id"], "L0") == "L0"
                }
                items = [
                    x
                    for x in active_constraints(constraints_data)
                    if str(x.get("seg_id", "")) not in l0_now
                ]
                eff_text = constraints_text_rendered
                if items and eff_text:
                    target = max(0, self._est_text(eff_text) - (view_tokens - hard_target))
                    keep_recent = max(0, int(getattr(self.config, "hard_relief_constraints_keep_recent_turns", 2)))
                    cutoff = current_turn - keep_recent + 1 if keep_recent > 0 else current_turn + 1
                    droppable = [x for x in items if int(x.get("turn", 0) or 0) < cutoff]
                    dropped_ids: set[str] = set()
                    for item in droppable:  # 插入序即旧→新：最旧先出
                        kept_now = [
                            x for x in items if str(x.get("id", "")) not in dropped_ids
                        ]
                        if self._est_text(render_constraints_block(kept_now) or "") <= target:
                            break
                        dropped_ids.add(str(item.get("id", "")))
                    new_text = render_constraints_block(
                        [x for x in items if str(x.get("id", "")) not in dropped_ids]
                    )
                    if str(new_text or "") != str(eff_text or ""):
                        before = view_tokens
                        relief_constraints_text = new_text or ""
                        rebuild()
                        hard_relief_steps.append(
                            {
                                "level": "constraints_fifo",
                                "saved_tokens": int(before - view_tokens),
                                "dropped_constraints": len(dropped_ids),
                            }
                        )
                    elif dropped_ids:
                        relief_constraints_text = None

        if view_tokens > hard_target:
            enforce_hard_watermark()
        if view_tokens > hard_target:
            apply_hard_relief_ladder()
        if view_tokens > hard_target:
            breach_reason = self._hard_breach_reason(segments, mask_plan, hard_target)
            if hard_relief_steps and breach_reason != "single_tool_result_exceeds_budget":
                # 阶梯用尽仍超：剩下的基本都是系统消息/当前提示词等放不下的固定内容
                breach_reason = "insufficient_downgrade_capacity_after_hard_relief"

        meta = self._make_meta(
            compression_event=compression_event,
            prompt_class=prompt_class,
            token_estimate=view_tokens,
            history_tokens=history_tokens,
            levels=levels,
            prefix_stable=False,
            fmt=fmt,
            current_turn=current_turn,
            watermark_tokens=context_tokens,
            budget_tokens=usable,
            constraints_data=constraints_data,
            segment_count=len(segments),
            task_event=task_event,
            active_task=active_task_summary,
        )
        _apply_fact_ingest_meta(meta, fact_ingest_info)
        self._apply_budget_breach_meta(meta, usable, reason=breach_reason)
        if tombstone_force_dropped:
            # 硬水位兜底里被丢弃的 L4 用户原话墓碑行（最旧先丢），meta 写明不静默
            meta["dropped_user_excerpts"] = list(dict.fromkeys(tombstone_force_dropped))
        if hard_relief_steps:
            # 最后手段阶梯：用了哪些级、各省了多少 token（不静默）
            meta["hard_relief"] = {
                "levels": hard_relief_steps,
                "saved_tokens": int(sum(int(step.get("saved_tokens", 0) or 0) for step in hard_relief_steps)),
            }
        # 摘要块 meta（docs/架构与逻辑.md §11）；sync_call / fallback_reason 由硬水位同步调用块赋值。
        # 场景沿用 view_scene（与增量/noop 路径同一口径）：同一输入重复调用（重试/
        # 幂等重放）时第二次 is_new_prompt_turn=False、plan 场景会判成 C，若按 plan
        # 的场景写 meta 就破坏“不配模型时同样输入永远得到同样输出”（§1 底线）
        folded_this_turn = sorted((covered_ids - covered_ids_initial) - set(reactivated_ids))
        self._apply_summary_meta(
            meta,
            blob,
            folded_this_turn,
            store,
            sync_call=_summary_sync_call,
            fallback_reason=_summary_fallback,
            scene=view_scene,
            reactivated_seg_ids=reactivated_ids,
        )
        # partial：会话里有“待模型重写”的段（模型只写了一半、规则补过缺）时为真
        meta["summary"]["partial"] = bool(session_data.get("rewrite_pending_seg_ids"))
        state_version_shown = int(state_data.get("version", 0))
        last_view_obj = {
            "fmt": fmt,
            "messages": view_canon,
            "meta": meta,
            "covered_seq": len(facts),
            "state_version_shown": state_version_shown,
        }
        store.save_last_view(last_view_obj)
        self._remember_json(store, memo, "last_view.json", last_view_obj)
        state_data["shown_version"] = state_version_shown
        store.save_state(state_data)
        self._remember_json(store, memo, "state.json", state_data)
        store.save_segments(seg_states)
        self._remember_json(store, memo, "segments.json", seg_states)
        store.save_index(index_data)
        self._remember_json(store, memo, "index.json", index_data)
        save_session_state()
        return View(messages=from_canonical(view_canon, fmt), meta=meta)

    # ------------------------------------------------------------------
    # ② after_turn
    # ------------------------------------------------------------------
    def after_turn(
        self,
        session_id: str,
        messages: list[dict],
        task_board: list[dict] | None = None,
        fmt: str = FMT_OPENAI,
    ) -> dict:
        """一轮（或轮内里程碑步骤）结束后调用：收尾、约束、状态、索引与任务状态。

        v1.1.0：按段摘要生成取消；并入统一发生在下一次 before_turn（离线规则
        并入）或后台摘要任务（配 summary_runner 时到软水位生成任务，任务记录
        经 ``result["summary_job"]`` 与 ``take_summary_job`` 交给宿主）。
        """
        fmt = _norm_fmt(fmt)
        store = self._store(session_id)
        canonical = to_canonical(messages or [], fmt)
        facts, _appended = self._ingest_facts_cached(store, session_id, canonical)
        memo = self._memo_for(session_id)
        session_data = self._load_cached_json(store, memo, "session.json", store.load_session)
        if not isinstance(session_data, dict):
            session_data = {}
        session_data.setdefault("milestones", [])
        session_data.setdefault("last_task_board", None)
        session_data.setdefault("last_processed_task_board", None)
        session_data.setdefault("budget_boundaries", [])
        session_data.setdefault("task_state", task_state_default())

        board_norm = normalize_board(task_board)
        raw_segments = split_preamble(facts)[1]
        current_turn = int(raw_segments[-1]["turn"]) if raw_segments else 0

        # 任务板快照迁移 → 记里程碑边界（与 before_turn 共用同一处理函数与同一基线）
        self._process_board_milestones(session_data, board_norm, facts, current_turn)

        boundaries = self._effective_boundaries(facts, session_data, task_board)
        _preamble, segments = split_preamble(
            facts,
            raw_cache=memo.setdefault("seg_raw_cache", {}),
            boundaries=boundaries,
        )
        if segments:
            current_turn = int(segments[-1]["turn"])

        seg_states = self._load_cached_json(store, memo, "segments.json", store.load_segments)
        blob = self._load_blob(store, memo)
        constraints_data = self._load_cached_json(store, memo, "constraints.json", store.load_constraints)
        state_data = self._load_cached_json(store, memo, "state.json", store.load_state)
        index_data = self._load_cached_json(store, memo, "index.json", store.load_index)
        if not isinstance(state_data.get("current"), dict):
            state_data["current"] = normalize_state(None)
        state_data["current"] = normalize_state(state_data.get("current"))
        state_data.setdefault("version", 0)
        state_data.setdefault("history", [])
        state_current = state_data["current"]

        result: dict[str, Any] = {
            "folded": [],
            "closed": [],
            "constraints_added": 0,
            "state_version": int(state_data.get("version", 0)),
            "turn": current_turn,
            "seg_id": segments[-1]["seg_id"] if segments else "",
            "summary_job": None,
        }

        for seg in segments:
            sid = seg["seg_id"]
            if sid not in seg_states:
                seg_states[sid] = _new_seg_state(int(seg["turn"]))

        task_state = normalize_task_state(session_data.get("task_state"))
        if board_norm is not None:
            task_state = reconcile_task_state(task_state, board_norm, current_turn, state_current, add_new=True)
        update_task_refs(task_state, segments)
        paused_seg_ids, superseded_seg_ids = self._paused_superseded_seg_sets(task_state)

        # 1) 收尾判定（里程碑边界、暂停/被取代任务段、普通收尾）
        last_msg = facts[-1] if facts else None
        last_is_tool = False
        last_pending_call = False
        if isinstance(last_msg, dict):
            lblocks = last_msg.get("content", []) or []
            if last_msg.get("role") == "tool" or any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in lblocks
            ):
                last_is_tool = True
            if last_msg.get("role") == "assistant" and any(
                isinstance(b, dict) and b.get("type") == "tool_call" for b in lblocks
            ):
                last_pending_call = True

        for seg in segments:
            sid = seg["seg_id"]
            st = seg_states[sid]
            if st.get("closed"):
                continue
            if sid in paused_seg_ids or sid in superseded_seg_ids:
                st["closed"] = True
                st["close_status"] = "partial"
                result["closed"].append(sid)
                continue
            if seg.get("ends_at_boundary"):
                st["closed"] = True
                st["close_status"] = "done"
                result["closed"].append(sid)
                continue
            if seg is segments[-1] and (last_is_tool or last_pending_call):
                # 工具调用/结果刚追加，用户轮/自主长跑尚未结束
                st["close_status"] = "open"
                continue
            seg_view = dict(seg)
            seg_view["task_board"] = task_board
            status = self._judge_status(seg_view, task_board)
            if status in ("done", "partial"):
                st["closed"] = True
                st["close_status"] = status
                result["closed"].append(sid)
            else:
                st["close_status"] = "open"

        # 2) 按段摘要生成已取消（v1.1.0）：并入发生在下一次 before_turn 的规则
        #    并入或后台摘要任务；此处只保留收尾状态供压缩计划使用。

        # 3) 常驻约束抽取（逐字校验，每段只抽一次；子段无用户消息则为空）
        for seg in segments:
            sid = seg["seg_id"]
            st = seg_states[sid]
            if st.get("constraints_extracted"):
                continue
            seg_view = dict(seg)
            seg_view["task_board"] = task_board
            raw_constraints = self._extract_constraints(seg_view)
            user_text = "\n".join(segment_user_messages(seg))
            added = add_constraints(
                constraints_data,
                seg_id=sid,
                turn=int(seg["turn"]),
                raw_items=raw_constraints,
                user_text=user_text,
                max_tokens=int(self.config.constraint_max_tokens),
                cjk=self.config.cjk_tokens_per_char,
                ascii=self.config.ascii_tokens_per_char,
            )
            result["constraints_added"] += added
            st["constraints_extracted"] = True

        # 4) 工作状态增量：每段只应用一次，带版本历史
        state_changed = False
        for seg in segments:
            sid = seg["seg_id"]
            st = seg_states[sid]
            if st.get("delta_applied"):
                continue
            seg_view = dict(seg)
            seg_view["task_board"] = task_board
            seg_view["close_status"] = str(st.get("close_status", "open"))
            seg_view["prompt_class"] = str(st.get("prompt_class", ""))
            delta = self._state_delta(seg_view, state_data["current"])
            new_state = merge_delta(state_data["current"], delta)
            version = int(state_data.get("version", 0)) + 1
            state_data["current"] = new_state
            state_data["version"] = version
            state_data.setdefault("history", []).append(
                {
                    "version": version,
                    "turn": int(seg["turn"]),
                    "seg_id": sid,
                    "delta": delta,
                    "state": copy.deepcopy(new_state),
                }
            )
            st["delta_applied"] = True
            state_changed = True

        # 5) 索引更新（未变化旧段复用，仅重建新段）
        index_data = self._refresh_index_entries(session_id, index_data, segments, seg_states)

        # 工具调用碰到的文件（刷新更早段 last_touched_turn，top K）
        if segments:
            current_seg = segments[-1]
            tool_texts = [
                unit_text(u)
                for u in current_seg.get("units", [])
                if u.get("type") in ("tool_call", "tool_result")
            ]
            touched_files = {normalize_match(p) for p in extract_paths("\n".join(tool_texts))}
            touched_files.discard("")
            top_k = max(0, int(getattr(self.config, "related_top_k", 3)))
            if touched_files:
                matched: list[dict] = []
                for seg in segments:
                    sid = seg["seg_id"]
                    if int(seg["turn"]) >= current_turn:
                        continue
                    entry = index_data["segments"].get(sid, {})
                    seg_files = {normalize_match(f) for f in entry.get("files", [])}
                    seg_files.discard("")
                    if touched_files & seg_files:
                        matched.append(seg)
                matched.sort(key=lambda s: (int(s["turn"]), int(s.get("start_seq", 0))), reverse=True)
                for seg in matched[:top_k]:
                    sid = seg["seg_id"]
                    st = seg_states[sid]
                    entry = index_data["segments"].get(sid, {})
                    if current_turn > int(st.get("last_touched_turn", 0)):
                        st["last_touched_turn"] = current_turn
                        entry["last_touched_turn"] = current_turn

        # 任务板未完成项关联的段刷新 last_touched_turn（只保护最相关的 top K 段）
        if task_board:
            top_k = max(0, int(getattr(self.config, "related_top_k", 3)))
            hit_segs: list[dict] = []
            for seg in segments:
                sid = seg["seg_id"]
                entry = index_data["segments"].get(sid, {})
                if task_board_hit(entry, task_board):
                    hit_segs.append(seg)
            hit_segs.sort(key=lambda s: (int(s["turn"]), int(s.get("start_seq", 0))), reverse=True)
            for seg in hit_segs[:top_k]:
                sid = seg["seg_id"]
                entry = index_data["segments"].get(sid, {})
                st = seg_states[sid]
                if current_turn > int(st.get("last_touched_turn", 0)):
                    st["last_touched_turn"] = current_turn
                    entry["last_touched_turn"] = current_turn

        update_task_refs(task_state, segments)

        # 6) 摘要任务生成：配了 summary_runner 且到软水位时，把“明确陈旧”
        #    的段打包成一条大调用任务交宿主后台执行；不配模型时什么都不做
        #    （规则并入留给下一次 before_turn，那时提示词已知）。
        #    模型已标记不可用（auth/quota，docs/架构与逻辑.md §8）时不再生成任务，后续全走规则。
        #    任务节流（§4 第 7 步）：陈旧段非空，且 (a) 陈旧段原文合计 ≥
        #    summary_min_job_tokens（默认 0 = 自动 max(500, 可用预算 × 8%)），或
        #    (b) context_tokens ≥ 可用预算 × (hard_threshold − 0.05)；已有 pending
        #    任务时不新建。
        summary_job = None
        if self.summary_runner is not None and not str(session_data.get("model_unavailable") or ""):
            usable = self.config.usable_budget()
            soft_target = max(
                1,
                min(usable - int(self.config.reserve_tokens), int(usable * float(self.config.soft_threshold))),
            )
            hard_target = max(1, int(usable * float(self.config.hard_threshold)))
            # 水位估算沿用 before_turn 的回退口径：上次视图估算 + 新事实增量
            prev = self._load_cached_json(store, memo, "last_view.json", store.load_last_view)
            prev_covered_seq = int(prev.get("covered_seq", 0)) if isinstance(prev, dict) else 0
            prev_view_tokens = prev.get("meta", {}).get("token_estimate") if isinstance(prev, dict) else None
            prefix = memo.get("fact_token_prefix")
            if not isinstance(prefix, list) or len(prefix) != len(facts) + 1:
                self._rebuild_fact_token_prefix(memo, facts)
                prefix = memo["fact_token_prefix"]
            if isinstance(prev_view_tokens, int) and prev_covered_seq <= len(facts):
                est_tokens = int(prev_view_tokens) + int(prefix[-1] - prefix[prev_covered_seq])
            else:
                est_tokens = int(prefix[-1])
            ratio = float(est_tokens) / max(1, usable)
            if (
                ratio >= float(self.config.soft_threshold)
                or (usable - est_tokens) < int(self.config.reserve_tokens)
                or ratio >= float(self.config.hard_threshold)
            ):
                # 刚结束的这轮的有效查询：最后一条真实用户提示词；空提示词（自主
                # 长跑续步）用任务板 + 工作状态构造虚拟查询
                last_prompt_text = ""
                for msg in reversed(facts):
                    if isinstance(msg, dict) and msg.get("role") == "user":
                        last_prompt_text = message_text(msg)
                        break
                last_prompt_class = classify_prompt(
                    last_prompt_text,
                    state=state_current,
                    segments=[dict(index_data["segments"].get(s["seg_id"], {})) for s in segments if int(s["turn"]) < current_turn],
                    current_turn=current_turn,
                    tail_turns=self.config.tail_turns,
                )
                job_query, job_query_class, job_scene = build_effective_query(
                    last_prompt_text,
                    is_new_prompt_turn=bool(last_prompt_text.strip()),
                    prompt_class=last_prompt_class,
                    task_state=task_state,
                    state_current=state_current,
                )
                job_plan = self.plan_compression(
                    segments=segments,
                    seg_states=seg_states,
                    blob=blob,
                    constraints_data=constraints_data,
                    state_current=state_current,
                    index_data=index_data,
                    effective_query=job_query,
                    query_class=job_query_class,
                    scene=job_scene,
                    current_turn=current_turn,
                    context_tokens=est_tokens,
                    usable=usable,
                    soft_target=soft_target,
                    hard_target=hard_target,
                    prompt_aware=bool(getattr(self.config, "prompt_aware", True)),
                    prompt_priority=bool(getattr(self.config, "prompt_priority", True)),
                    task_state=task_state,
                    preamble_tokens=0,
                )
                seg_by_id_job = {seg["seg_id"]: seg for seg in segments}
                summary_job = self._build_summary_job(
                    store,
                    memo,
                    session_data,
                    plan=job_plan,
                    segments_by_id=seg_by_id_job,
                    blob=blob,
                    facts=facts,
                    current_turn=current_turn,
                    task_state=task_state,
                    context_tokens=int(est_tokens),
                )
                if summary_job is not None:
                    result["summary_job"] = summary_job

        # 保存派生物
        store.save_segments(seg_states)
        self._remember_json(store, memo, "segments.json", seg_states)
        store.save_index(index_data)
        self._remember_json(store, memo, "index.json", index_data)
        store.save_constraints(constraints_data)
        self._remember_json(store, memo, "constraints.json", constraints_data)
        if state_changed:
            store.save_state(state_data)
            self._remember_json(store, memo, "state.json", state_data)
        session_data.update(
            {
                "fmt": fmt,
                "turn": current_turn,
                "segments": len(segments),
                "milestones": session_data.get("milestones", []),
                "last_task_board": session_data.get("last_task_board"),
                "task_state": task_state,
            }
        )
        store.save_session(session_data)
        self._remember_json(store, memo, "session.json", session_data)
        result["state_version"] = int(state_data.get("version", 0))
        return result

    # ------------------------------------------------------------------
    # ③ squeeze
    # ------------------------------------------------------------------
    def squeeze(
        self,
        session_id: str,
        view: View,
        context_tokens: int,
        budget_tokens: int,
    ) -> View:
        """轮内水位告急时掩蔽旧工具结果；不满足条件返回原 view。"""
        store = self._store(session_id)
        facts = store.read_facts()
        try:
            session_data = store.load_session()
        except Exception:
            session_data = {}
        boundaries = self._effective_boundaries(facts, session_data if isinstance(session_data, dict) else {}, None)
        return squeeze_view(
            session_id,
            view,
            context_tokens,
            budget_tokens,
            facts=facts,
            config=self.config,
            boundaries=boundaries,
        )

    # ------------------------------------------------------------------
    # 回取
    # ------------------------------------------------------------------
    def context_recall(self, session_id: str, query: str, top_k: int = 5) -> list[dict]:
        """基于本地存档全文做字面检索（BM25），返回片段列表。"""
        store = self._store(session_id)
        facts = store.read_facts()
        try:
            session_data = store.load_session()
        except Exception:
            session_data = {}
        boundaries = self._effective_boundaries(facts, session_data if isinstance(session_data, dict) else {}, None)
        return context_recall_from_facts(facts, query, top_k=top_k, boundaries=boundaries)

    def context_open_segment(self, session_id: str, seg_id: str) -> str:
        """返回指定段（含子段）的全文（所有消息文本）。"""
        store = self._store(session_id)
        facts = store.read_facts()
        try:
            session_data = store.load_session()
        except Exception:
            session_data = {}
        boundaries = self._effective_boundaries(facts, session_data if isinstance(session_data, dict) else {}, None)
        return open_segment_from_facts(facts, seg_id, boundaries=boundaries)

    def recall_tool_specs(self) -> list[dict]:
        """返回两个回取工具的 OpenAI function-calling 风格 schema。"""
        return _recall_tool_specs()
