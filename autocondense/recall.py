"""原文回取：本地存档的字面检索（自实现 BM25）与整段打开。

- ``context_recall(session_id, query, top_k)``：返回按分排序的片段，
  每项含 seg_id、turn、text（命中片段）、score。
- BM25 主通道之外有一条"报错意图侧通道"：查询含报错意图词时，把报错
  密度最高的工具结果片段和精确 token 的精确命中片段作为补充片段追加
  在结果尾部（不挤掉 BM25 命中）；查询不含报错意图词时完全不启用。
- ``context_open_segment(session_id, seg_id)``：返回该段全文（所有消息文本）。
- ``recall_tool_specs()``：两个回取工具的 OpenAI function-calling 风格 schema。
"""
from __future__ import annotations

import copy
import math
import re

from .segmenter import segment_messages, unit_text
from .textutil import extract_entities_detail, specific_entities, tokenize_search

BM25_K1 = 1.5
BM25_B = 0.75
CHUNK_SIZE = 500       # 超长单元文本按 ~500 字窗口切块
CHUNK_OVERLAP = 100    # 相邻窗口重叠 ~100 字，避免跨边界的词漏召回
SNIPPET_MAX_LEN = 700  # 返回片段的最大字符数（含命中词附近上下文）


def _window_texts(text: str) -> list[str]:
    """把超长文本切成带重叠的窗口（≤CHUNK_SIZE）；短文本原样返回。"""
    n = len(text)
    if n <= CHUNK_SIZE:
        return [text]
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
    windows: list[str] = []
    start = 0
    while start < n:
        end = min(n, start + CHUNK_SIZE)
        windows.append(text[start:end])
        if end >= n:
            break
        start += step
    return windows


def _build_chunks(facts: list[dict], boundaries: list[int] | None = None) -> list[dict]:
    """把事实层按消息单元切成检索块；超长单元再按重叠窗口切块。"""
    segments = segment_messages(facts, boundaries=boundaries)
    chunks: list[dict] = []
    order = 0
    for seg in segments:
        seg_id = seg["seg_id"]
        turn = int(seg["turn"])
        for unit in seg.get("units", []):
            text = unit_text(unit)
            if not text or not text.strip():
                continue
            for window in _window_texts(text):
                tokens = tokenize_search(window)
                if not tokens:
                    continue
                counts: dict[str, int] = {}
                for tok in tokens:
                    counts[tok] = counts.get(tok, 0) + 1
                chunks.append(
                    {
                        "seg_id": seg_id,
                        "turn": turn,
                        "order": order,
                        "type": unit.get("type", ""),
                        "text": window,
                        "tokens": counts,
                        "length": len(tokens),
                    }
                )
                order += 1
    return chunks


def _query_token_weights(query: str, q_tokens: list[str]) -> dict[str, float]:
    """简化 BM25F：查询里的强实体 token 权重 ×2，其他 1.0。"""
    weights = {tok: 1.0 for tok in q_tokens}
    for entity in specific_entities(query):
        for tok in tokenize_search(entity):
            if tok in weights:
                weights[tok] = 2.0
    return weights


def _make_snippet(text: str, query: str, max_len: int = SNIPPET_MAX_LEN) -> str:
    """截取命中位置附近的原文片段（保证片段里能看到查询词/命中词）。"""
    if len(text) <= max_len:
        return text
    q = (query or "").strip().casefold()
    text_cf = text.casefold()
    pos = text_cf.find(q) if q else -1
    match_len = len(q) if pos >= 0 else 0
    if pos < 0:
        # 用查询里最长的词/强实体找位置（优先强实体）
        candidates: list[str] = []
        for entity in specific_entities(query):
            candidates.extend(tokenize_search(entity))
        candidates.extend(tokenize_search(query))
        seen: set[str] = set()
        ordered: list[str] = []
        for tok in sorted(candidates, key=len, reverse=True):
            if tok and tok not in seen:
                seen.add(tok)
                ordered.append(tok)
        for tok in ordered:
            idx = text_cf.find(tok)
            if idx >= 0:
                pos = idx
                match_len = len(tok)
                break
    if pos < 0:
        return text[:max_len]
    # 把命中位置放在窗口中部（留足上下文）
    left_pad = min(max_len // 2, max(0, pos))
    start = max(0, pos - left_pad)
    end = min(len(text), start + max_len)
    start = max(0, end - max_len)
    # 确保命中词完整落在窗口内
    if pos + match_len > end:
        end = min(len(text), pos + match_len)
        start = max(0, end - max_len)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end] + suffix


# ---------------------------------------------------------------------------
# 报错意图侧通道（确定性补充通道）
#
# 背景：中文问题问英文报错时，查询分词与英文块零重叠 → BM25 得 0 分被排除，
# top_k 被逐词复述问题的中文句占满。此通道只在 BM25 结果之后"追加"补充片段，
# 不参与、也不改变主通道的打分与排序；查询不含报错意图词时完全不启用，
# 保证这类查询的回取结果与旧实现逐条一致。
# ---------------------------------------------------------------------------

# 查询含这些词（casefold 后子串匹配）即认为有"找报错"意图。
# 英文 fail 覆盖 failed/failure，error 覆盖 errors，assert 覆盖 assertion。
_ERROR_INTENT_WORDS: tuple[str, ...] = (
    # 中文
    "报错", "错误", "出错", "异常", "断言", "失败", "崩溃", "挂了", "故障",
    "抛出", "跑不过", "过不了", "红字", "报障",
    # 英文
    "traceback", "error", "exception", "assert", "fail", "crash", "panic",
    "fatal", "segfault", "unhandled", "stack trace",
)

# 工具结果块（tool_result）里的报错模式与权重，按权重降序排列；
# 表序第一个命中的模式即该块的"次选锚点"（异常类名优先，见下）。
_ERROR_PATTERN_TABLE: tuple[tuple[str, float], ...] = (
    ("traceback (most recent call last)", 3.0),
    ("segmentation fault", 3.0),
    ("core dumped", 3.0),
    ("assertionerror", 2.5),
    ("fatal error", 2.5),
    ("npm err", 2.5),
    ("traceback", 2.0),
    ("exception", 2.0),
    ("panic:", 2.0),
    ("stack trace", 2.0),
    ("unhandled", 2.0),
    ("failed", 1.5),
    ("failure", 1.5),
    ("exit code", 1.5),
    ("exit status", 1.5),
    ("error", 1.0),
    ("assert", 1.0),
    ("errno", 1.0),
    ("错误", 1.0),
    ("异常", 1.0),
    ("失败", 1.0),
)

# 异常类名（FooError / FooException），作为额外密度加成与首选片段锚点
_RE_EXC_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)\b")

SIDE_CHANNEL_MAX_SNIPPETS = 2  # 每条侧通道最多追加的补充片段数


def _query_has_error_intent(query: str) -> bool:
    """查询是否含报错意图词（大小写不敏感的子串匹配，确定性）。"""
    q = str(query).casefold()
    return any(word in q for word in _ERROR_INTENT_WORDS)


def _error_pattern_density(text: str) -> tuple[float, str]:
    """按报错模式密度给文本打分，返回 (密度分, 片段锚点词)。

    密度分 = 命中模式权重之和 + 异常类名加成（每个去重类名 +1.0，封顶 +3.0），
    再按块长归一（除以 ``1 + 块长/CHUNK_SIZE``），避免超长块仅凭篇幅占优。
    锚点词 = 最长的异常类名（len 相同比名字符串），否则取表序（权重降序）
    第一个命中的模式；两者都无则返回 (0.0, "")。
    """
    cf = text.casefold()
    weight = 0.0
    anchor = ""
    for pattern, w in _ERROR_PATTERN_TABLE:
        idx = cf.find(pattern)
        if idx >= 0:
            weight += w
            if not anchor:
                anchor = text[idx : idx + len(pattern)]
    names: list[str] = []
    for m in _RE_EXC_NAME.finditer(text):
        name = m.group(0)
        if name not in names:
            names.append(name)
    if names:
        weight += min(3.0, float(len(names)))
        anchor = max(names, key=lambda nm: (len(nm), nm))
    if weight <= 0.0:
        return 0.0, ""
    return weight / (1.0 + len(text) / float(CHUNK_SIZE)), anchor


def _error_density_supplements(
    chunks: list[dict], taken_keys: set[tuple[str, str]]
) -> list[dict]:
    """报错密度侧通道：取密度最高的 ≤2 个 tool_result 块作为补充片段。

    同一段（seg_id）最多补 1 条；与已有命中 (seg_id, text) 重复的跳过。
    """
    candidates: list[tuple[float, int, dict, str]] = []
    for c in chunks:
        if c.get("type") != "tool_result":
            continue
        density, anchor = _error_pattern_density(c["text"])
        if density > 0.0 and anchor:
            candidates.append((density, c["order"], c, anchor))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    out: list[dict] = []
    used_segs: set[str] = set()
    keys = set(taken_keys)
    for density, _order, c, anchor in candidates:
        if len(out) >= SIDE_CHANNEL_MAX_SNIPPETS:
            break
        if c["seg_id"] in used_segs:
            continue
        snippet = _make_snippet(c["text"], anchor)
        key = (c["seg_id"], snippet)
        if key in keys:
            continue
        keys.add(key)
        used_segs.add(c["seg_id"])
        out.append(
            {
                "seg_id": c["seg_id"],
                "turn": c["turn"],
                "text": snippet,
                "score": round(float(density), 6),
            }
        )
    return out


def _precise_query_tokens(query: str) -> list[str]:
    """查询里的精确 token：版本号/错误码/端口号等数字、路径与文件名、
    异常名/错误码类实体、snake/camel/dotted 标识符。

    来自 extract_entities_detail 的 paths/errors/numbers/identifiers 四类，
    仅供精确 token 侧通道使用；不含这类 token 的查询不会触发该通道。
    """
    detail = extract_entities_detail(query)
    out: list[str] = []
    seen: set[str] = set()
    for kind in ("numbers", "errors", "paths", "identifiers"):
        for item in detail.get(kind, []):
            low = item.lower()
            if len(item) >= 2 and low not in seen:
                seen.add(low)
                out.append(item)
    return out


def _contains_exact_token(text_cf: str, token_cf: str) -> bool:
    """整词精确匹配：token 前后不能是字母/数字/下划线/点。

    例如查询 token ``8080`` 不会误配 ``18080``，``app.py`` 不会误配
    ``myapp.py``/``app.py.bak``；中文字符不算边界（"端口8080"可命中）。
    """
    pattern = (
        r"(?<![A-Za-z0-9_.])" + re.escape(token_cf) + r"(?![A-Za-z0-9_.])"
    )
    return re.search(pattern, text_cf) is not None


def _exact_token_supplements(
    chunks: list[dict],
    query: str,
    existing: list[dict],
    taken_keys: set[tuple[str, str]],
) -> list[dict]:
    """精确 token 侧通道：查询里的版本号/错误码/端口号/文件名等在事实层
    整词匹配，把 BM25 漏掉的精确命中块补在结果尾部（≤2 条）。

    已被现有命中片段覆盖的 token 不再补充；按"命中的不同 token 数"降序、
    文档顺序升序排序；同段最多补 1 条；与已有 (seg_id, text) 重复的跳过。
    """
    tokens = _precise_query_tokens(query)
    if not tokens:
        return []
    existing_cf = [h["text"].casefold() for h in existing]
    active: list[str] = []
    for token in tokens:
        token_cf = token.casefold()
        if any(token_cf in text_cf for text_cf in existing_cf):
            continue  # 现有命中已覆盖该 token，无需补充
        active.append(token_cf)
    if not active:
        return []
    candidates: list[tuple[int, int, dict, str]] = []
    for c in chunks:
        text_cf = c["text"].casefold()
        hits = [t for t in active if _contains_exact_token(text_cf, t)]
        if hits:
            candidates.append((len(hits), c["order"], c, max(hits, key=len)))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    out: list[dict] = []
    used_segs: set[str] = set()
    keys = set(taken_keys)
    for n_hits, _order, c, marker in candidates:
        if len(out) >= SIDE_CHANNEL_MAX_SNIPPETS:
            break
        if c["seg_id"] in used_segs:
            continue
        snippet = _make_snippet(c["text"], marker)
        key = (c["seg_id"], snippet)
        if key in keys:
            continue
        keys.add(key)
        used_segs.add(c["seg_id"])
        out.append(
            {
                "seg_id": c["seg_id"],
                "turn": c["turn"],
                "text": snippet,
                "score": round(float(n_hits), 6),
            }
        )
    return out


def _side_channel_supplements(
    chunks: list[dict], existing: list[dict], query: str
) -> list[dict]:
    """报错意图侧通道总入口：返回追加在 BM25 结果之后的补充片段（≤4 条）。

    仅当查询含报错意图词时启用；不含意图词的查询返回 []，从而保证其
    回取结果与旧实现逐条一致。先跑报错密度通道（≤2 条），再跑精确
    token 通道（≤2 条），全程去重、确定性。
    """
    if not _query_has_error_intent(query):
        return []
    existing_keys = {(h["seg_id"], h["text"]) for h in existing}
    supplements = _error_density_supplements(chunks, existing_keys)
    all_keys = existing_keys | {(s["seg_id"], s["text"]) for s in supplements}
    supplements.extend(_exact_token_supplements(chunks, query, existing, all_keys))
    return supplements


def context_recall_from_facts(
    facts: list[dict],
    query: str,
    top_k: int = 5,
    boundaries: list[int] | None = None,
    *,
    enable_side_channels: bool = True,
) -> list[dict]:
    """在事实层上做 BM25 字面检索，返回 [{"seg_id","turn","text","score"}]。

    BM25 主通道的打分与排序不受影响；当查询含报错意图词（报错/错误/
    异常/失败/error/exception 等）时，另走"报错意图侧通道"，把报错密度
    最高的工具结果片段与精确 token（版本号/错误码/端口号/文件名等）的
    精确命中片段作为补充片段追加在结果尾部（合计 ≤4 条），不挤掉已有
    命中。查询不含报错意图词时两通道均不启用，结果与旧实现逐条一致；
    ``enable_side_channels=False`` 可显式关闭侧通道（仅 BM25 主通道）。
    """
    if not query or not str(query).strip():
        return []
    try:
        k = int(top_k)
    except (TypeError, ValueError):
        k = 5
    if k <= 0:
        return []
    q_tokens = tokenize_search(query)
    if not q_tokens:
        return []
    chunks = _build_chunks(facts, boundaries=boundaries)
    if not chunks:
        return []
    n = len(chunks)
    avgdl = sum(c["length"] for c in chunks) / max(1, n)
    # 文档频率
    df: dict[str, int] = {}
    for c in chunks:
        for tok in c["tokens"]:
            df[tok] = df.get(tok, 0) + 1
    query_cf = str(query).strip().casefold()
    weights = _query_token_weights(str(query), q_tokens)
    scored: list[dict] = []
    for c in chunks:
        dl = c["length"]
        score = 0.0
        for tok in q_tokens:
            tf = c["tokens"].get(tok, 0)
            if not tf:
                continue
            doc_freq = df.get(tok, 0)
            idf = math.log((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
            denom = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / max(1e-9, avgdl))
            score += weights.get(tok, 1.0) * idf * (tf * (BM25_K1 + 1)) / denom
        if score <= 0:
            continue
        text_cf = c["text"].casefold()
        # 整串精确命中加权（中文短句、英文短语、标识符）
        if len(query_cf) >= 2 and query_cf in text_cf:
            score += 3.0
        elif any(len(t) >= 4 and t in text_cf for t in q_tokens):
            score += 0.5
        # 工具结果/助手正文通常承载答案，略微加权（1.3 使短 tool_call 不再压住答案）
        if c.get("type") in ("tool_result", "assistant_text"):
            score *= 1.3
        scored.append(
            {
                "seg_id": c["seg_id"],
                "turn": c["turn"],
                "text": _make_snippet(c["text"], str(query)),
                "score": round(float(score), 6),
                "_order": c["order"],
            }
        )
    scored.sort(key=lambda x: (-x["score"], x["turn"], x["seg_id"], x["_order"]))
    # 按 (seg_id, text) 去重（同段不同 unit/窗口都保留），同段最多 2 条避免占满 top_k
    out: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()
    per_seg: dict[str, int] = {}
    for item in scored:
        pair = (item["seg_id"], item["text"])
        if pair in seen_pairs:
            continue
        if per_seg.get(item["seg_id"], 0) >= 2:
            continue
        seen_pairs.add(pair)
        per_seg[item["seg_id"]] = per_seg.get(item["seg_id"], 0) + 1
        out.append({"seg_id": item["seg_id"], "turn": item["turn"], "text": item["text"], "score": item["score"]})
        if len(out) >= k:
            break
    # 报错意图侧通道：补充片段只追加在 BM25 结果之后，不挤掉已有命中
    if enable_side_channels:
        out.extend(_side_channel_supplements(chunks, out, str(query)))
    return out


def open_segment_from_facts(facts: list[dict], seg_id: str, boundaries: list[int] | None = None) -> str:
    """返回指定段（含子段）的全文，包含所有消息单元文本。"""
    segments = segment_messages(facts, boundaries=boundaries)
    for seg in segments:
        if seg["seg_id"] == seg_id:
            lines = [f"【{seg['seg_id']} · 第{seg['turn']}轮】"]
            for unit in seg.get("units", []):
                utype = unit.get("type")
                text = unit_text(unit)
                if utype == "user":
                    lines.append("[user] " + text)
                elif utype == "assistant_text":
                    lines.append("[assistant] " + text)
                elif utype == "reasoning":
                    lines.append("[reasoning] " + text)
                elif utype == "tool_call":
                    lines.append(f"[tool_call {unit.get('name', '')} id={unit.get('id', '')}] " + text)
                elif utype == "tool_result":
                    lines.append(
                        f"[tool_result {unit.get('name') or ''} id={unit.get('tool_call_id', '')}] " + text
                    )
                elif utype == "system":
                    lines.append("[system] " + text)
                else:
                    lines.append("[other] " + text)
            return "\n".join(lines)
    raise KeyError(f"段不存在: {seg_id}")


def recall_tool_specs() -> list[dict]:
    """两个回取工具的 OpenAI function-calling 风格 schema。"""
    return copy.deepcopy(
        [
            {
                "name": "context_recall",
                "description": (
                    "在本地完整会话存档中按关键词/标识符/路径做字面检索，返回相关原文片段"
                    "（带段号和轮次）。当压缩摘要里缺少某个旧细节、需要核对早先的取值、"
                    "报错、路径或用户原话时调用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "检索词：中文关键词、英文词、文件路径、标识符、报错码或任务名",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "最多返回的片段数，默认 5",
                            "default": 5,
                            "minimum": 1,
                            "maximum": 20,
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
            {
                "name": "context_open_segment",
                "description": (
                    "打开某个段（seg_id，如 s001）的完整原文，包含该段所有用户消息、"
                    "助手文本、工具调用与工具结果。当需要查看被摘要或索引替代的旧段全文时调用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "seg_id": {
                            "type": "string",
                            "description": "段编号，形如 s001（可在摘要指针或冷索引行里找到）",
                        }
                    },
                    "required": ["seg_id"],
                    "additionalProperties": False,
                },
            },
        ]
    )
