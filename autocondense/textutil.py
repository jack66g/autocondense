"""文本工具：分句、实体抽取、关键词、检索分词。

全部为纯标准库、确定性实现，不依赖模型。
"""
from __future__ import annotations

import bisect
import re
from functools import lru_cache
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# CJK 判定与分句
# ---------------------------------------------------------------------------

def is_cjk_char(ch: str) -> bool:
    """是否为 CJK 表意文字。"""
    code = ord(ch)
    return (0x3400 <= code <= 0x4DBF) or (0x4E00 <= code <= 0x9FFF) or (0xF900 <= code <= 0xFAFF)


_SENT_END = set("。！？!?；;\n")
_CLOSERS = set("”’」』）)】]\"'")


def split_sentences(text: Any) -> list[str]:
    """把文本切成句子/行，返回值都是原文的连续子串（只去掉首尾空白）。

    保留句末标点，便于“逐字摘录”校验。
    """
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    if not text.strip():
        return []
    sentences: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf.append(ch)
        if ch in _SENT_END:
            # 把紧随其后的引号/括号并入本句
            while i + 1 < n and text[i + 1] in _CLOSERS:
                i += 1
                buf.append(text[i])
            piece = "".join(buf).strip()
            if piece:
                sentences.append(piece)
            buf = []
        i += 1
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)
    return sentences


def first_sentence(text: Any, max_chars: int | None = None) -> str:
    """取第一句（原文子串）；可选截断到 max_chars 个字符，截断后仍是子串。"""
    sents = split_sentences(text)
    if not sents:
        return ""
    sent = sents[0]
    if max_chars is not None and len(sent) > max_chars:
        sent = sent[:max_chars]
    return sent


def truncate_substring(text: Any, max_chars: int) -> str:
    """截取前缀，保证返回值是原文子串。"""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    if max_chars < 0:
        return ""
    return text[:max_chars]


def one_line(text: Any) -> str:
    """把换行/连续空白折叠成单个空格（用于索引行等单行展示）。"""
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


# ---------------------------------------------------------------------------
# 实体抽取
# ---------------------------------------------------------------------------

_PATH_EXTENSIONS = (
    "py|pyi|js|jsx|ts|tsx|mjs|cjs|json|jsonl|md|markdown|toml|yaml|yml|ini|cfg|conf|"
    "txt|log|sh|bash|zsh|bat|ps1|c|cc|cpp|cxx|h|hh|hpp|cs|go|rs|java|kt|kts|rb|php|"
    "sql|html|htm|css|scss|less|xml|csv|tsv|env|lock|proto|graphql|vue|svelte|ipynb"
)

# 旧实现为正则 ``(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[\\/])+[\w.\-]+``，在长串无分隔符的
# 字母数字上（base64、压缩 JS、长哈希）有平方级回溯（2 万字符即 1.7s），已改为
# 线性扫描的 _find_path_spans，匹配结果与旧正则完全一致（有差分测试保证）。


def _is_path_seg_char(ch: str) -> bool:
    r"""等价于旧正则字符类 ``[\w.\-]``（\w 即 Unicode 字母数字或下划线）。"""
    return ch == "." or ch == "-" or ch == "_" or ch.isalnum()


def _is_path_sep_char(ch: str) -> bool:
    return ch == "/" or ch == "\\"


def _find_path_spans(text: str) -> list[tuple[int, int]]:
    r"""线性时间找出与旧路径正则 ``finditer`` 完全一致的匹配区间。

    路径结构 = ``[盘符] 段/ 段[/段]{0,} 段``（至少两段、段间必须有分隔符、
    结尾分隔符不进匹配、连续分隔符断开匹配）。实现：先把文本线性切分成
    ``[\w.\-]`` 连续段（run），匹配只可能从 run 起点或盘符处开始，每个失败
    尝试 O(1)，成功后跳到匹配末尾，整体 O(n)。
    与旧正则对齐的细节：
    - 可选盘符前缀为 ASCII 字母 + ``:`` + 分隔符；同一位置先试带盘符再试不带；
    - 盘符起点可以出现在一个 run 的中间（如 ``xC:/a/b`` 匹配出 ``C:/a/b``）；
    - ``(?:段/)+`` 贪婪到最多，末段失败时回退为"少一对 + 末段=被弃对的段"，
      只剩一对且末段失败则整个起点失败（如 ``a/``、``C:/a`` 无匹配）；
    - ``a//b`` 无匹配、``a/b//c/d`` 匹配 ``a/b`` 与 ``c/d``。
    """
    n = len(text)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if _is_path_seg_char(text[i]):
            j = i + 1
            while j < n and _is_path_seg_char(text[j]):
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    if not runs:
        return []
    run_start_idx = {s: k for k, (s, _) in enumerate(runs)}

    def count_pairs(k: int) -> tuple[int, int]:
        """从 runs[k] 起数连续的 (段, 分隔符) 对，返回 (对数, 最后一对段的终点)。"""
        pairs = 0
        last_end = -1
        while k < len(runs):
            e = runs[k][1]
            if e >= n or not _is_path_sep_char(text[e]):
                break
            pairs += 1
            last_end = e
            if k + 1 < len(runs) and runs[k + 1][0] == e + 1:
                k += 1
            else:
                break
        return pairs, last_end

    def try_from(k: int, start: int) -> tuple[int, int] | None:
        pairs, last_end = count_pairs(k)
        if pairs == 0:
            return None
        f_k = run_start_idx.get(last_end + 1)
        if f_k is not None:
            # 末段 = 紧邻的下一个 run
            return (start, runs[f_k][1])
        if pairs >= 2:
            # 回退：吞掉最后一对，末段即该对的段（结尾分隔符不进匹配）
            return (start, last_end)
        return None

    def is_drive_at(i: int) -> bool:
        return (
            i + 2 < n
            and text[i].isascii()
            and text[i].isalpha()
            and text[i + 1] == ":"
            and _is_path_sep_char(text[i + 2])
        )

    spans: list[tuple[int, int]] = []
    consumed = 0
    for k, (s, e) in enumerate(runs):
        if s < consumed:
            continue
        # 位置 s：先试带盘符，再试不带
        m = None
        if is_drive_at(s):
            k0 = run_start_idx.get(s + 3)
            if k0 is not None:
                m = try_from(k0, s)
        if m is None:
            m = try_from(k, s)
        if m is not None:
            spans.append(m)
            consumed = m[1]
            continue
        # run 内部的盘符起点（如 xC:/a/b 里的 C:）；其余 run 内部位置不可能匹配
        for i in range(s + 1, e):
            if not is_drive_at(i):
                continue
            k0 = run_start_idx.get(i + 3)
            if k0 is None:
                continue
            m = try_from(k0, i)
            if m is not None:
                spans.append(m)
                consumed = m[1]
                break
    return spans


_RE_FILENAME = re.compile(r"(?<![\w/\\])([\w\-]+\.(?:" + _PATH_EXTENSIONS + r"))(?![\w])", re.I)
_RE_DOTTED = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_RE_SNAKE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
_RE_CAMEL = re.compile(r"\b[A-Za-z]*[a-z][A-Z][A-Za-z0-9]*\b|\b[A-Z]{2,}[a-z]+[A-Za-z0-9]*\b")
_RE_PASCAL = re.compile(r"\b[A-Z][a-z][A-Za-z0-9]{2,}\b")
_RE_CAPS = re.compile(r"\b[A-Z]{2,}[0-9]*\b")
_RE_TASK_ID = re.compile(r"\b(?:task|issue|ticket|jira|bug)[-_]?\d+\b|\bT-\d+\b|#\d+\b", re.I)
_RE_CODE_TOKEN = re.compile(r"\b[A-Za-z]{1,2}[-_]?\d{2,}\b")
_RE_ERROR_CODE = re.compile(r"\b(?:ERR|ERROR|E|WARN|WARNING)[-_]?\d{2,}\b|\b[A-Z]{2,8}-\d{2,}\b")
_RE_EXCEPTION = re.compile(r"\b[A-Z][A-Za-z0-9]*(?:Error|Exception)\b")
_RE_BACKTICK = re.compile(r"`([^`\n]{1,200})`")
_RE_NUMBER = re.compile(r"(?<![\w.])(?:0x[0-9A-Fa-f]+|\d+\.\d+(?:\.\d+)*|\d{2,})(?![\w.])")
_RE_IDENT_TOKEN = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b")

_COMMON_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "will", "would", "could",
    "should", "there", "their", "they", "them", "then", "than", "what", "when", "where",
    "which", "while", "about", "after", "before", "into", "over", "under", "please",
    "check", "file", "files", "user", "users", "error", "errors", "true", "false", "none",
    "null", "yes", "not", "you", "your", "are", "was", "were", "has", "had", "can", "all",
    "any", "but", "not", "use", "used", "using", "make", "made", "more", "most", "some",
    "such", "only", "also", "just", "like", "need", "want", "here", "there", "now", "new",
    "old", "next", "step", "steps", "run", "test", "tests", "code", "docs", "doc", "readme",
    "output", "input", "result", "results", "message", "messages", "context", "prompt",
    "token", "tokens", "view", "summary", "task", "todo", "doing", "done", "ok", "okay",
}


def normalize_match(text: Any) -> str:
    """实体/文件匹配用的规范化：统一斜杠、小写。"""
    if text is None:
        return ""
    s = str(text).strip().replace("\\", "/")
    s = re.sub(r"/+", "/", s)
    return s.lower()


def entity_match(a_norm: str, b_norm: str) -> bool:
    """路径感知的实体等价判断（入参为 normalize_match 后的小写形式）。

    语义：
    - 完全相等：同一实体；
    - 两侧都带目录：不同目录下的同名路径不是同一实体
      （conf/app_a/config.yaml ≠ conf/app_b/config.yaml），但保留
      "一方是另一方按段对齐的后缀"的回指（src/app.py ↔ backend/src/app.py）；
    - 一侧是裸文件名、另一侧带目录：按文件名回指（app.py ↔ src/app.py，
      设计上有意允许，保护不变弱）；
    - 其余不相等即不同实体。
    """
    if not a_norm or not b_norm:
        return False
    if a_norm == b_norm:
        return True
    a_path = "/" in a_norm
    b_path = "/" in b_norm
    if a_path and b_path:
        return a_norm.endswith("/" + b_norm) or b_norm.endswith("/" + a_norm)
    if a_path != b_path:
        full, bare = (a_norm, b_norm) if a_path else (b_norm, a_norm)
        return full.endswith("/" + bare)
    return False


def entities_hit(left: Iterable[str], right: Iterable[str]) -> bool:
    """两批规范化实体之间是否存在路径感知的命中（任一对 entity_match 即命中）。

    统一供 score_segment 的 entity_hit、task_board_hit、classify 的回指判定、
    已知实体集合与 matched_old_segments 使用，替代裸集合交集。
    """
    left_list = [e for e in left if e]
    if not left_list:
        return False
    right_list = [e for e in right if e]
    if not right_list:
        return False
    right_set = set(right_list)
    for a in left_list:
        if a in right_set:
            return True
        for b in right_list:
            if entity_match(a, b):
                return True
    return False


def _clean_entity(raw: str) -> str:
    return raw.strip().strip("`'\"").rstrip(".,;:)）]】}》")


def extract_entities_detail(text: Any) -> dict[str, list[str]]:
    """从原文抽取实体，按类别返回列表（保持首次出现顺序、去重）。

    类别：paths（路径/文件名）、identifiers（标识符/类名/函数名/任务号）、
    errors（错误码/异常名）、numbers（两位以上数字、版本号、小数、十六进制）。
    """
    if text is None:
        return {"paths": [], "identifiers": [], "errors": [], "numbers": []}
    if not isinstance(text, str):
        text = str(text)
    found: list[tuple[int, str, str]] = []

    def add(start: int, raw: str, kind: str) -> None:
        item = _clean_entity(raw)
        if not item:
            return
        found.append((start, item, kind))

    path_spans = _find_path_spans(text)
    # 带目录路径的 basename 区间：其中的“带点裸文件名”不再作为独立实体吐出，
    # 避免不同目录下的同名文件（conf/app_a/config.yaml vs conf/app_b/config.yaml）
    # 通过裸文件名 config.yaml 被当成相关；目录名等其余子串保持现状。
    base_spans: list[tuple[int, int]] = []
    for ps, pe in path_spans:
        add(ps, text[ps:pe], "paths")
        chunk = text[ps:pe]
        cut = max(chunk.rfind("/"), chunk.rfind("\\"))
        base_spans.append((ps + cut + 1, pe))
    base_starts = [s for s, _ in base_spans]

    def in_path_basename(span: tuple[int, int]) -> bool:
        if not base_spans:
            return False
        idx = bisect.bisect_right(base_starts, span[0]) - 1
        if idx < 0:
            return False
        bs, be = base_spans[idx]
        return bs <= span[0] and span[1] <= be

    for m in _RE_FILENAME.finditer(text):
        add(m.start(), m.group(1), "paths")
    for m in _RE_BACKTICK.finditer(text):
        span = m.group(1).strip()
        if not span:
            continue
        # 反引号内如果是路径，归入 paths；否则整段或其中的标识符归入 identifiers
        if re.search(r"[\\/]", span) and re.search(r"\.\w+", span):
            add(m.start(), span, "paths")
            continue
        for tok in _RE_IDENT_TOKEN.findall(span) or [span]:
            if len(tok) >= 1 and not tok.isdigit():
                add(m.start(), tok, "identifiers")
            elif tok.isdigit() and len(tok) >= 2:
                add(m.start(), tok, "numbers")
    for m in _RE_ERROR_CODE.finditer(text):
        add(m.start(), m.group(0), "errors")
    for m in _RE_EXCEPTION.finditer(text):
        add(m.start(), m.group(0), "errors")
    for m in _RE_TASK_ID.finditer(text):
        add(m.start(), m.group(0), "identifiers")
    for m in _RE_DOTTED.finditer(text):
        if "." in m.group(0) and in_path_basename((m.start(), m.end())):
            continue  # 带目录路径里的裸文件名不单独作为实体
        add(m.start(), m.group(0), "identifiers")
    for m in _RE_SNAKE.finditer(text):
        add(m.start(), m.group(0), "identifiers")
    for m in _RE_CAMEL.finditer(text):
        add(m.start(), m.group(0), "identifiers")
    for m in _RE_PASCAL.finditer(text):
        tok = m.group(0)
        if tok.lower() not in _COMMON_WORDS and not tok.isdigit():
            add(m.start(), tok, "identifiers")
    for m in _RE_CAPS.finditer(text):
        tok = m.group(0)
        if len(tok) >= 2 and tok.lower() not in _COMMON_WORDS:
            add(m.start(), tok, "identifiers")
    for m in _RE_CODE_TOKEN.finditer(text):
        add(m.start(), m.group(0), "identifiers")
    for m in _RE_NUMBER.finditer(text):
        if "." in m.group(0) and in_path_basename((m.start(), m.end())):
            continue  # 带目录路径里的裸文件名不单独作为实体
        add(m.start(), m.group(0), "numbers")

    # 按出现位置排序并去重（按原文大小写去重）
    found.sort(key=lambda x: (x[0], x[1]))
    detail: dict[str, list[str]] = {"paths": [], "identifiers": [], "errors": [], "numbers": []}
    seen: set[str] = set()
    for _, item, kind in found:
        key = kind + "\x00" + item
        if key in seen:
            continue
        seen.add(key)
        detail[kind].append(item)
    return detail


def extract_entities(text: Any) -> list[str]:
    """抽取实体并返回一个去重后的有序列表。"""
    detail = extract_entities_detail(text)
    out: list[str] = []
    seen: set[str] = set()
    for kind in ("paths", "identifiers", "errors", "numbers"):
        for item in detail[kind]:
            if item not in seen:
                seen.add(item)
                out.append(item)
    return out


def extract_paths(text: Any) -> list[str]:
    """只抽取路径/文件名。"""
    return extract_entities_detail(text)["paths"]


_RE_ACRONYM_ONLY = re.compile(r"^[A-Z]{2,}$")
# 项目名/常见泛词：即使被反引号包住也不算强实体
_WEAK_ENTITY_WORDS = {
    "autocondense", "sme", "zcode", "codex", "claude", "readme", "todo", "api",
    "json", "yaml", "http", "https", "openai", "anthropic", "python", "rust",
    "javascript", "typescript", "agent", "agents", "context", "prompt",
}


def specific_entities_from_detail(detail: dict[str, list[str]]) -> list[str]:
    """从已抽好的实体明细里筛出强实体（避免重复跑正则）。"""
    out: list[str] = []
    seen: set[str] = set()
    for kind in ("paths", "errors", "identifiers", "numbers"):
        for item in detail.get(kind, []):
            if kind == "identifiers":
                if _RE_ACRONYM_ONLY.match(item):
                    continue
                if item.lower() in _COMMON_WORDS or item.lower() in _WEAK_ENTITY_WORDS:
                    continue
                if "," in item or item.startswith("http"):
                    continue
            if item and item not in seen:
                seen.add(item)
                out.append(item)
    return out


@lru_cache(maxsize=4096)
def _specific_entities_cached(text: str) -> tuple[str, ...]:
    return tuple(specific_entities_from_detail(extract_entities_detail(text)))


def specific_entities(text: Any) -> list[str]:
    """抽取“强实体”，用于关联度与回指匹配，排除项目名/泛词。

    强实体包括：路径/文件名、带下划线/驼峰/点的标识符、报错码/异常名、
    数字/端口/代码 token；纯大写缩写（如 SME、README、TODO）、项目名和
    常见英文词不算强实体，避免泛词让大量旧段被误判为相关。
    对短文本（标识符/摘要实体等）做 LRU 缓存，减少重复正则开销。
    """
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return []
    if len(text) <= 400:
        return list(_specific_entities_cached(text))
    return specific_entities_from_detail(extract_entities_detail(text))


# ---------------------------------------------------------------------------
# 分词与关键词
# ---------------------------------------------------------------------------

_EN_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of", "to", "in", "on",
    "at", "by", "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it",
    "its", "this", "that", "these", "those", "i", "you", "we", "they", "he", "she", "him",
    "her", "them", "my", "your", "our", "their", "me", "us", "do", "does", "did", "done",
    "have", "has", "had", "can", "could", "should", "would", "will", "shall", "may", "might",
    "must", "not", "no", "yes", "ok", "okay", "so", "just", "please", "let", "lets", "get",
    "got", "make", "made", "use", "used", "using", "need", "needs", "now", "next", "then",
    "there", "here", "what", "which", "who", "whom", "how", "why", "when", "where", "about",
    "into", "over", "under", "after", "before", "up", "down", "out", "off", "all", "any",
    "some", "more", "most", "very", "too", "also", "only", "like", "one", "two", "again",
    "still", "already", "because", "while", "during", "through", "per", "via", "vs",
}

_ZH_STOP_BIGRAMS = {
    "我们", "你们", "他们", "这个", "那个", "这些", "那些", "这样", "那样", "这里", "那里",
    "什么", "怎么", "怎样", "为什么", "可以", "需要", "应该", "已经", "还是", "就是", "不是",
    "没有", "如果", "或者", "以及", "并且", "但是", "不过", "然后", "现在", "之前", "之后",
    "一下", "一个", "一些", "一点", "的话", "时候", "时间", "问题", "东西", "事情", "因为",
    "所以", "而且", "另外", "接着", "继续", "好的", "好吧", "对的", "是的", "帮我", "请帮",
    "如何", "是否", "能否", "有没有", "是不是", "还有", "关于", "通过", "使用", "进行", "把",
}

_ZH_STOP_CHARS = set("的了是在我你他她它们这那不和与或就都也很还吗呢吧啊呀哦嗯把被给对向着过地得")


def tokenize_search(text: Any) -> list[str]:
    """检索用分词：英文/标识符整词 + 子词，中文单字 + 二元组。

    去重并保持首次出现顺序，供 BM25 使用。
    """
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    tokens: list[str] = []
    seen: set[str] = set()

    def emit(tok: str) -> None:
        tok = tok.strip().lower()
        if not tok:
            return
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if is_cjk_char(ch):
            j = i
            while j < n and is_cjk_char(text[j]):
                j += 1
            run = text[i:j]
            for c in run:
                if c not in _ZH_STOP_CHARS:
                    emit(c)
            for k in range(len(run) - 1):
                bg = run[k : k + 2]
                if bg not in _ZH_STOP_BIGRAMS:
                    emit(bg)
            if 2 <= len(run) <= 8:
                emit(run)
            i = j
        elif ch.isalnum() or ch in "_-":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_-."):
                j += 1
            word = text[i:j].strip("._-")
            if word:
                emit(word)
                # 标识符子词（foo_bar / a.b / task-3）
                for part in re.split(r"[._\-/\\]+", word):
                    if len(part) >= 2:
                        emit(part)
                # 驼峰子词
                for part in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", word):
                    if len(part) >= 2:
                        emit(part)
            i = j
        else:
            i += 1
    return tokens


def extract_keywords(text: Any, top_n: int = 12) -> list[str]:
    """提取主题关键词，按出现频次降序、首次出现位置升序排列（确定性）。"""
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    counts: dict[str, int] = {}
    first_pos: dict[str, int] = {}
    order = 0

    def add(tok: str) -> None:
        nonlocal order
        tok = tok.strip().lower()
        if not tok:
            return
        if tok in _EN_STOPWORDS or tok in _ZH_STOP_BIGRAMS or tok in _ZH_STOP_CHARS:
            return
        if len(tok) < 2 and not tok.isdigit():
            return
        if tok not in counts:
            counts[tok] = 0
            first_pos[tok] = order
        counts[tok] += 1
        order += 1

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if is_cjk_char(ch):
            j = i
            while j < n and is_cjk_char(text[j]):
                j += 1
            run = text[i:j]
            if len(run) == 1:
                add(run)
            else:
                for k in range(len(run) - 1):
                    add(run[k : k + 2])
            i = j
        elif ch.isalnum() or ch == "_":
            j = i
            while j < n and (text[j].isalnum() or text[j] in "_-"):
                j += 1
            word = text[i:j].lower()
            if word and word not in _EN_STOPWORDS:
                add(word)
                for part in re.split(r"[_\-]+", word):
                    if part and part != word:
                        add(part)
            i = j
        else:
            i += 1
    ranked = sorted(counts.keys(), key=lambda t: (-counts[t], first_pos[t], t))
    return ranked[:top_n]


def keyword_overlap(query_keywords: Iterable[str], segment_keywords: Iterable[str]) -> float:
    """关键词重合度：提示词关键词被该段覆盖的比例，0..1。"""
    q = {str(k).lower() for k in query_keywords if str(k).strip()}
    if not q:
        return 0.0
    s = {str(k).lower() for k in segment_keywords if str(k).strip()}
    if not s:
        return 0.0
    return len(q & s) / len(q)
