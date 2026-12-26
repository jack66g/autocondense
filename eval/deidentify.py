"""评测夹具个人信息脱敏（公开仓库推送前使用）。

职责与边界（凭证类脱敏仍由 ``eval.extract_fixtures`` 的 redaction 负责，本模块不重复）：

- 清除真实用户痕迹：
  - 用户目录路径（``C:\\Users\\<真实用户名>``、MSYS ``/c/Users/<真实用户名>``、
    ``file:///C:/Users/<真实用户名>`` 及大小写/正反斜杠变体）→ 同构的 ``…/dev`` 占位；
  - 独立出现的真实用户名（含 URL 编码形式、``\\uXXXX`` 字面转义形式、UTF-8 字节被
    其他编码误解的乱码变体，以及拉丁字母用户名的大小写变体——Windows 路径不区分
    大小写）→ ``dev``；
  - 其他本机绝对路径里用户专属的一级目录名 → ``workdir-<4位十六进制>`` 通用名
    （``Users`` / ``Windows`` / ``Program Files`` / ``Zcode`` 等通用目录与产品目录保留）；
- 会话 ID（``sess_…``）与子智能体 ID（``agent_…``）→ 格式相同的确定性伪值：
  保留前缀与分隔符位置、长度不变，字母数字位用 ``sha256(盐 + 原值)`` 的十六进制流填充；
  同一文件内前后一致，重跑稳定，跨夹具一致；被截断的 ID 前缀沿用其完整 ID 的伪值前缀。
- ``role=system`` 的宿主系统提示词消息与宿主注入的 ``role=user`` 上下文提示词消息，
  内容整体替换为中性占位（占位前缀已加入 ``extract_fixtures.HOST_INJECTED_USER_PREFIXES``，
  轮切分结果不受影响）。
- 邮箱 → ``user@example.com``，手机号 → ``13800000000``，内网 IP → ``10.0.0.x``；
  loopback 地址（127.0.0.1 等）与工具调用 ID（``call_…``/``toolu_…``）不做替换。

确定性约定：所有伪值都是原值的纯函数（固定盐 + sha256），映射表不落盘。
本模块的代码、注释与返回值都不包含真实用户名 / 真实会话 ID / 真实子智能体 ID；
扫描与替换函数只返回类别计数。真实用户名在运行时从环境推导（``USERNAME`` 环境变量
或 ``getpass.getuser()``；若用户名是 dev/user/test 等通用词则不做任何替换）。

只依赖标准库。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from typing import Any, Callable

# token 估算与 CJK 判定与引擎（autocondense.tokens）口径一致。
try:
    from eval.common import estimate_tokens, is_cjk  # type: ignore
except ImportError:  # pragma: no cover - 兼容脚本直接运行
    from common import estimate_tokens, is_cjk  # type: ignore

# 用户专属一级目录名的通用化占位前缀（workdir-<4位十六进制>）。
WORKDIR_PREFIX = "workdir-"


def _is_generic_segment(seg: str) -> bool:
    """判断路径一级目录是否为通用名（白名单 / 已是本模块生成的 workdir 占位）。"""
    low = seg.lower()
    return low in GENERIC_FIRST_SEGMENTS or low.startswith(WORKDIR_PREFIX)


# 固定盐：让伪值与原值之间的映射在重跑/跨夹具时保持一致。盐本身不是机密。
DEID_SALT = "autocondense-fixture-deidentification-v1"

# ---------------------------------------------------------------------------
# 等长占位（length-preserving placeholder）
#
# 宿主系统提示词 / 宿主注入上下文消息替换为「说明头 + 中性填充文本」：
# - 说明头放句首，token 计入预算；原文太短放不下时退级到更短的说明头；
# - 填充文本由两类中性句子循环拼成，CJK / 非 CJK 字符配比按原文本的字符比例，
#   使 estimate_tokens(新文本) 与原文本一致（±0，远小于 ±2% 容差）；
# - 折行按原文本的段数近似（分段数 = 原换行段数，预算不足时收缩）；
# - 全程确定性：同样输入永远得到同样输出，不含任何真实信息、路径、ID。
# ---------------------------------------------------------------------------

# role=system 消息（宿主系统提示词）与宿主注入 role=user 消息的说明头（按序退级）。
_DEID_HEADER_FULL_ZH = {
    "system": "[宿主系统提示词已脱敏；以下为保持长度的占位文本]",
    "host": "[宿主注入的上下文提示词已脱敏；以下为保持长度的占位文本]",
}
_DEID_HEADER_FULL_EN = {
    "system": "[host system prompt redacted; length-preserving placeholder follows]",
    "host": "[host context redacted; length-preserving placeholder follows]",
}
_DEID_HEADER_SHORT_ZH = "[已脱敏占位]"
_DEID_HEADER_SHORT_EN = "[redacted placeholder]"

# 填充用的中性句子（中文句纯 CJK，英文句纯 ASCII，循环拼成填充文本）。
_ZH_FILLER_SENTENCE = "占位文本用于保持长度与版面一致不含任何真实信息"
_EN_FILLER_SENTENCE = " placeholder text keeps the same length and layout without any real information "

# 等长填充目标在原 token 量上抬升的比例：补偿「用户名 → dev」等文本替换
# 在工具输出/参数（非宿主消息）里造成的 token 损失，尽量把夹具整体 token
# 保持在原值的 ±1% 内；单条消息的抬升不超过 ±2% 容差。
_LENGTH_PAD_FACTOR = 1.02

# 宿主注入消息脱敏后的开头集合（供轮切分继续识别为宿主注入）。
DEIDENTIFIED_HOST_CONTENT_PREFIXES = (
    _DEID_HEADER_FULL_ZH["host"],
    _DEID_HEADER_FULL_EN["host"],
    _DEID_HEADER_SHORT_ZH,
    _DEID_HEADER_SHORT_EN,
)
# role=system 消息脱敏后的开头集合。
DEIDENTIFIED_SYSTEM_CONTENT_PREFIXES = (
    _DEID_HEADER_FULL_ZH["system"],
    _DEID_HEADER_FULL_EN["system"],
    _DEID_HEADER_SHORT_ZH,
    _DEID_HEADER_SHORT_EN,
)

# 用户名的通用词：这些名字本身不是个人信息，不参与替换也不参与扫描。
GENERIC_USERNAME_NAMES = {"dev", "user", "test", "admin", "administrator", "you", "owner", "home"}

# 其他本机绝对路径里保留不替换的一级目录名（系统目录 / 产品安装目录 / 示例占位；
# dev 是用户目录脱敏后的占位目录名，同样保留）。
GENERIC_FIRST_SEGMENTS = {
    "users",
    "dev",
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "zcode",
    "appdata",
    "you",
    "...",
}

# 用户目录路径：<盘符>:\Users\<用户名>（含正反斜杠与大小写变体、file:/// URI 内嵌形式）。
_USER_DIR_WIN_TAIL = r"[a-zA-Z]:[\\/]+[uU][sS][eE][rR][sS][\\/]+"
# MSYS 风格：/c/Users/<用户名>。
_USER_DIR_MSYS_TAIL = r"/[a-zA-Z]/[uU][sS][eE][rR][sS][\\/]+"

# 会话/子智能体 ID 令牌：前缀 sess_ / agent_，尾段为字母数字与 _-；
# 前缀前不能是单词字符（避免 subagent_ 里的 agent_ 被误认），尾段至少 4 位。
_ID_TOKEN_RE = re.compile(r"(?<!\w)((?:sess_|agent_)[0-9A-Za-z_-]{4,})")
# 工具调用 ID（不含个人信息，扫描手机号/内网 IP 前先遮蔽，避免误报）。
_CALL_TOKEN_RE = re.compile(r"(?<!\w)(?:call|toolu)_[0-9A-Za-z]+")

# 其他本机绝对路径（Windows 盘符样式）的一级目录名。
# 前瞻字母负向断言避免把 http://127.0.0.1 这类 URL 的 "p://" 误判成盘符路径。
_OTHER_PATH_RE = re.compile(
    r"(?i)(?<![a-zA-Z])([a-zA-Z]:[\\/]+)([^\s\"'，。；）】」\\/:*?<>|]+)"
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_PRIVATE_IP_RE = re.compile(
    r"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![\d.])"
)

# 扫描/替换统计的固定类别（含计数恒为 0 的类别，保证输出结构稳定）。
STAT_CATEGORIES = (
    "user_dir_path",
    "username_standalone",
    "username_encoded",
    "username_mojibake",
    "username_truncated_prefix",
    "session_id",
    "agent_id",
    "local_project_dir",
    "email",
    "phone",
    "private_ip",
    "system_prompt_message",
    "host_context_message",
)


def runtime_username() -> str:
    """从运行环境推导真实用户名；推导不到或名字是通用词时返回空串。"""
    name = os.environ.get("USERNAME") or ""
    if not name:
        try:
            import getpass

            name = getpass.getuser()
        except Exception:
            name = ""
    if not name or name.lower() in GENERIC_USERNAME_NAMES:
        return ""
    return name


def _hash_hex(source: str, n: int) -> str:
    """取 sha256(盐+源串) 的十六进制流，长度不足时续哈希。"""
    digest = hashlib.sha256((DEID_SALT + "\x00" + source).encode("utf-8")).hexdigest()
    while len(digest) < n:
        digest += hashlib.sha256((DEID_SALT + "\x01" + digest).encode("utf-8")).hexdigest()
    return digest[:n]


def _pseudo_id(token: str) -> str:
    """把一个完整 ID 令牌替换成同长度的确定性伪值。

    保留前缀（sess_ / agent_，各 5 字符）与分隔符位置，其余字母数字位用
    哈希十六进制流填充，保证伪值仍是同前缀、同长度的同格式 ID。
    """
    hexs = _hash_hex(token, len(token))
    out: list[str] = []
    hi = 0
    for pos, ch in enumerate(token):
        if ch in "_-" or pos < 5:
            out.append(ch)
        else:
            out.append(hexs[hi])
            hi += 1
    return "".join(out)


def _pseudo_id_for(token: str, known_ids: set[str]) -> str:
    """结合文档内完整 ID 集合给出伪值；被截断的前缀沿用完整 ID 的伪值前缀。"""
    longer = [
        k
        for k in known_ids
        if k != token and len(k) > len(token) and k.startswith(token)
    ]
    if longer:
        # 取最短的完整 ID（确定性），其伪值前缀即该截断 ID 的伪值。
        source = min(longer, key=lambda k: (len(k), k))
        return _pseudo_id(source)[: len(token)]
    return _pseudo_id(token)


def _is_id_like(token: str, known_ids: set[str]) -> bool:
    """判断一个 sess_/agent_ 令牌是否应视为真实 ID。

    规则：尾段含数字（真实 ID 是十六进制）即视为 ID；或它是文档内某个更长完整 ID
    的前缀（截断造成）。纯英文单词（如 agent_type）不含数字、也不构成前缀，跳过。
    """
    for k in known_ids:
        if k != token and len(k) > len(token) and k.startswith(token):
            return True
    return any(ch.isdigit() for ch in token)


def _username_variants(name: str) -> list[tuple[str, str]]:
    """构造用户名的变体列表：(匹配串, 替换值)。不含用户名原文本身。

    ``\\uXXXX`` 转义变体（json.dumps 的 ``ensure_ascii=True`` 等序列化形态）把每个
    非 ASCII 字符写成字面转义；十六进制小写 / 大写各认一种（同一份序列化输出里通常
    是同一种风格，逐字符混合大小写不枚举）。ASCII 字符保持字面。
    """
    variants: list[tuple[str, str]] = []
    seen: set[str] = {name}

    def add(needle: str, repl: str) -> None:
        if needle and needle not in seen and all(ch.isprintable() for ch in needle):
            seen.add(needle)
            variants.append((needle, repl))

    # URL 编码（utf-8 / gbk，百分号大小写两种）。
    for enc in ("utf-8", "gbk"):
        try:
            raw = name.encode(enc)
        except (UnicodeEncodeError, LookupError):
            continue
        pct = "".join("%{:02X}".format(b) for b in raw)
        add(pct, "dev")
        add(pct.lower(), "dev")
    # \uXXXX 字面转义（十六进制小写 / 大写各一种；只转义非 ASCII 字符）。
    if any(ord(ch) > 0x7F for ch in name):
        for fmt in ("\\u{:04x}", "\\u{:04X}"):
            add(
                "".join(fmt.format(ord(ch)) if ord(ch) > 0x7F else ch for ch in name),
                "dev",
            )
    # 编码错乱变体：UTF-8 字节被其他中文编码误解；末尾的分隔符可能被吞进乱码。
    for enc in ("gbk", "big5", "cp932"):
        for tail in ("", "\\", "/"):
            try:
                moji = (name + tail).encode("utf-8").decode(enc)
            except (UnicodeDecodeError, UnicodeEncodeError, LookupError):
                continue
            add(moji, "dev" + tail if tail else "dev")
    return variants


def _user_dir_patterns(name: str) -> list[tuple[re.Pattern[str], str]]:
    """用户目录路径规则：[(正则, 占位目录名)]。只替换末尾的用户名，保留前缀写法。

    大小写不敏感：Windows 路径不区分大小写，用户名含拉丁字母时 ``John`` / ``JOHN`` /
    ``john`` 都要认；纯中文等无大小写形态的名字不受 ``IGNORECASE`` 影响，行为不变。
    """
    esc = re.escape(name)
    return [
        # C:\Users\<用户名>、C:/Users/<用户名>（含 file:///C:/Users/<用户名> 内嵌形式）
        (re.compile("(" + _USER_DIR_WIN_TAIL + ")" + esc, re.IGNORECASE), r"\1dev"),
        # /c/Users/<用户名>
        (re.compile("(" + _USER_DIR_MSYS_TAIL + ")" + esc, re.IGNORECASE), r"\1dev"),
    ]


def _strip_user_dir_paths(text: str, name: str) -> str:
    """扫描计数用：把用户目录路径里的用户名部分剥掉，避免名字重复计数。"""
    for pattern, _repl in _user_dir_patterns(name):
        text = pattern.sub(r"\1", text)
    return text


# 截断标记的开头（与 eval.extract_fixtures.TRUNCATION_MARKER 的首段一致）。
_TRUNCATION_MARKER_HEAD = "…[已截断"


def _truncated_username_patterns(name: str) -> list[tuple[re.Pattern[str], str]]:
    """「用户名前缀被截断标记切断」的残余规则：[(正则, 替换串)]，长前缀优先。

    夹具抽取时按字符数截断长文本，可能把 ``Users`` 分隔符后的用户名从中间切开，
    只留下名字的前 k 个字（k < len(name)）并紧跟截断标记；完整用户名的规则够不到
    这些半截前缀。规则与防误伤边界：

    - **k = len(name)-1 .. 2，任意位置**：仅当前缀**紧跟截断标记开头**（``…[已截断``）
      才替换——截断必然把字符串切在标记紧前，前缀紧邻标记是泄漏特征。单字前缀
      （k=1）不启用这一位置：普通词的末字恰好同音同字、又恰好落在截断点前的情形
      无法与被切断的用户名区分，为不误伤而放弃（该情形若同时紧跟 ``Users`` 分隔符
      则由下一条规则覆盖）。
    - **k = len(name)-1 .. 1，紧跟 ``Users`` 分隔符**（Windows / MSYS / file URI 形式）：
      该位置在路径里只能是用户名槽位，其后不是用户名的第 k+1 个字（典型是截断标记
      或其他非用户名字符）即视为被切断的前缀，替换为占位用户名 ``dev``。单字前缀在
      此处是安全的（分隔符后不存在普通词）。
    - 完整用户名由前置规则先行替换，这里只处理残余前缀；替换为 ``dev``，保留
      ``Users`` 分隔符原样。
    - 与完整用户名规则一致按大小写不敏感匹配（Windows 路径不区分大小写）。
    """
    patterns: list[tuple[re.Pattern[str], str]] = []
    # 任意位置 + 紧跟截断标记开头：k = len-1 .. 2
    for k in range(len(name) - 1, 1, -1):
        prefix = name[:k]
        patterns.append(
            (
                re.compile(
                    re.escape(prefix) + "(?=" + re.escape(_TRUNCATION_MARKER_HEAD) + ")",
                    re.IGNORECASE,
                ),
                "dev",
            )
        )
    # 紧跟 Users 分隔符：k = len-1 .. 1，其后不是用户名的第 k+1 个字
    user_dir_alt = "(?:" + _USER_DIR_WIN_TAIL + "|" + _USER_DIR_MSYS_TAIL + ")"
    for k in range(len(name) - 1, 0, -1):
        prefix = name[:k]
        next_char = name[k]
        patterns.append(
            (
                re.compile(
                    "(" + user_dir_alt + ")"
                    + re.escape(prefix)
                    + "(?!" + re.escape(next_char) + ")",
                    re.IGNORECASE,
                ),
                r"\1dev",
            )
        )
    return patterns


def _is_escape_variant(needle: str) -> bool:
    """编码类变体（URL 百分号编码 / \\uXXXX 字面转义），统计归 username_encoded。"""
    return needle.startswith(("%", "\\u"))


def _apply_username_variants(text: str, name: str, stats: dict[str, int]) -> str:
    """替换乱码变体与 URL 编码 / \\uXXXX 转义变体（用户名原文由调用方先行替换）。"""
    for needle, repl in _username_variants(name):
        if _is_escape_variant(needle):
            n = text.count(needle)
            if n:
                stats["username_encoded"] += n
                text = text.replace(needle, repl)
            continue
        tail = repl[len("dev"):]
        if not tail:
            n = text.count(needle)
            if n:
                stats["username_mojibake"] += n
                text = text.replace(needle, repl)
            continue
        # 吞掉分隔符的乱码变体：若后文紧跟同一分隔符则不再补回，保持路径分隔符不翻倍；
        # 后面没有字符（字符串末尾）时补回分隔符——前瞻写成「有下一个字符（含换行）
        # 或位于末尾」，否则句尾的乱码变体会漏过（`.` 不匹配换行，同样会漏）。
        pattern = re.compile(re.escape(needle) + r"(?=(.|\n)|$)")

        def _sub(match: re.Match[str], _tail: str = tail, _repl: str = repl) -> str:
            nxt = match.group(1)
            if nxt is None:
                return _repl  # 字符串末尾：补回被吞掉的分隔符
            return "dev" if nxt == _tail else _repl

        out, n = pattern.subn(_sub, text)
        if n:
            stats["username_mojibake"] += n
            text = out
    return text


# ---------------------------------------------------------------------------
# 文本级扫描与替换
# ---------------------------------------------------------------------------

def scan_text(
    text: str,
    *,
    username: str | None = None,
    known_ids: set[str] | None = None,
    exclude_ids: set[str] | None = None,
) -> dict[str, int]:
    """扫描一段文本里的个人信息，返回各类别命中计数（不含任何真实值）。

    ``exclude_ids`` 用于脱敏后的复查：脱敏产生的伪值与真实 ID 同前缀同格式、
    无法从内容上区分，调用方把已知的伪值集合传进来即可把它们排除在计数外，
    只统计「与脱敏前相同的真实 ID」这类残留。
    """
    stats = {cat: 0 for cat in STAT_CATEGORIES}
    if not isinstance(text, str) or not text:
        return stats
    name = runtime_username() if username is None else username
    ids = known_ids if known_ids is not None else set(_ID_TOKEN_RE.findall(text))
    excluded = exclude_ids if exclude_ids is not None else set()

    if name:
        for pattern, _repl in _user_dir_patterns(name):
            stats["user_dir_path"] += len(pattern.findall(text))
        stripped = _strip_user_dir_paths(text, name)
        # 独立用户名与用户目录路径规则同口径：大小写不敏感（Windows 路径不区分大小写）。
        stats["username_standalone"] += len(
            re.compile(re.escape(name), re.IGNORECASE).findall(stripped)
        )
        for needle, _repl in _username_variants(name):
            cat = (
                "username_encoded"
                if _is_escape_variant(needle)
                else "username_mojibake"
            )
            stats[cat] += stripped.count(needle)
        # 截断前缀规则按与 deidentify_text 相同的顺序逐条替换计数
        # （长前缀优先；同一位置的长/短前缀不得重复计数）。
        work = stripped
        for pattern, repl in _truncated_username_patterns(name):
            work, n = pattern.subn(repl, work)
            stats["username_truncated_prefix"] += n

    for token in _ID_TOKEN_RE.findall(text):
        if token in excluded:
            continue
        if not _is_id_like(token, ids):
            continue
        cat = "session_id" if token.startswith("sess_") else "agent_id"
        stats[cat] += 1

    for _prefix, seg in _OTHER_PATH_RE.findall(text):
        if not _is_generic_segment(seg):
            stats["local_project_dir"] += 1

    stats["email"] += len(_EMAIL_RE.findall(text))
    masked = _CALL_TOKEN_RE.sub("", text)
    if ids:
        masked = _ID_TOKEN_RE.sub("", masked)
    stats["phone"] += len(_PHONE_RE.findall(masked))
    stats["private_ip"] += len(_PRIVATE_IP_RE.findall(masked))
    return stats


def deidentify_text(
    text: str,
    *,
    username: str | None = None,
    known_ids: set[str] | None = None,
) -> tuple[str, dict[str, int]]:
    """对一段文本做个人信息脱敏，返回 (新文本, 各类别替换计数)。"""
    stats = {cat: 0 for cat in STAT_CATEGORIES}
    if not isinstance(text, str):
        return text, stats
    if not text:
        return text, stats
    name = runtime_username() if username is None else username
    ids = known_ids if known_ids is not None else set(_ID_TOKEN_RE.findall(text))

    out = text
    if name:
        for pattern, repl in _user_dir_patterns(name):
            out, n = pattern.subn(repl, out)
            stats["user_dir_path"] += n
        # 独立用户名：与用户目录路径同口径，大小写不敏感替换（John/JOHN/john 都替换；
        # 占位值 dev 再过一遍不会再次命中，幂等）。
        out, n = re.compile(re.escape(name), re.IGNORECASE).subn("dev", out)
        if n:
            stats["username_standalone"] += n
        out = _apply_username_variants(out, name, stats)
        # 用户名前缀被截断标记切断的残余（完整用户名已在上一步替换）。
        for pattern, repl in _truncated_username_patterns(name):
            out, n = pattern.subn(repl, out)
            if n:
                stats["username_truncated_prefix"] += n

    # 会话/子智能体 ID：单个令牌一次替换，sess_ 与 agent_ 分开计数。
    def _id_sub(match: re.Match[str]) -> str:
        token = match.group(1)
        if not _is_id_like(token, ids):
            return token
        cat = "session_id" if token.startswith("sess_") else "agent_id"
        stats[cat] += 1
        return _pseudo_id_for(token, ids)

    out = _ID_TOKEN_RE.sub(_id_sub, out)

    # 其他本机绝对路径里用户专属的一级目录名 → workdir-<4 位十六进制>。
    def _seg_sub(match: re.Match[str]) -> str:
        prefix, seg = match.group(1), match.group(2)
        if _is_generic_segment(seg):
            return match.group(0)
        stats["local_project_dir"] += 1
        return prefix + WORKDIR_PREFIX + _hash_hex(seg, 4)

    out = _OTHER_PATH_RE.sub(_seg_sub, out)

    # 邮箱 / 手机号 / 内网 IP。手机号与内网 IP 替换前，先用哨兵保护工具调用 ID
    # 与会话 ID（它们的十六进制尾段里可能恰好嵌着手机号样式的数字），替换后还原。
    emails = _EMAIL_RE.findall(out)
    if emails:
        stats["email"] += len(emails)
        out = _EMAIL_RE.sub("user@example.com", out)
    sentinels: dict[str, str] = {}

    def _protect(match: re.Match[str]) -> str:
        key = f"\x00{len(sentinels)}\x00"
        sentinels[key] = match.group(0)
        return key

    work = _CALL_TOKEN_RE.sub(_protect, out)
    if ids:
        work = _ID_TOKEN_RE.sub(_protect, work)
    phones = _PHONE_RE.findall(work)
    if phones:
        stats["phone"] += len(phones)
        work = _PHONE_RE.sub("13800000000", work)
    ips = _PRIVATE_IP_RE.findall(work)
    if ips:
        stats["private_ip"] += len(ips)

        def _ip_sub(match: re.Match[str]) -> str:
            last = int(match.group(0).rsplit(".", 1)[1]) % 254 + 1
            return f"10.0.0.{last}"

        work = _PRIVATE_IP_RE.sub(_ip_sub, work)
    if sentinels:
        for key, val in sentinels.items():
            work = work.replace(key, val)
    out = work
    return out, stats


# ---------------------------------------------------------------------------
# 等长占位生成
# ---------------------------------------------------------------------------

def _unrounded_tokens(text: str) -> float:
    """未取整的 token 量：CJK×1 + 其他×0.25（与 estimate_tokens 同口径）。"""
    cjk = sum(1 for ch in text if is_cjk(ch))
    other = len(text) - cjk
    return cjk + other * 0.25


def _class_counts(text: str) -> tuple[int, int]:
    """返回 (CJK 字符数, 非 CJK 字符数)。"""
    cjk = sum(1 for ch in text if is_cjk(ch))
    return cjk, len(text) - cjk


def _pick_header(kind: str, target_tokens: int) -> str:
    """按 token 预算挑选说明头：全量中文 → 全量英文 → 短中文 → 短英文 → 空。

    条件：说明头自身的未取整 token 量不超过原文 token 量（保证还能塞进填充文本，
    使总 token 与原文一致）。全放不下时返回空串（纯填充，仍保持等长）。
    """
    candidates = (
        _DEID_HEADER_FULL_ZH[kind],
        _DEID_HEADER_FULL_EN[kind],
        _DEID_HEADER_SHORT_ZH,
        _DEID_HEADER_SHORT_EN,
    )
    for header in candidates:
        if _unrounded_tokens(header) <= target_tokens:
            return header
    return ""


def _filler_stream_char(pos: int) -> str:
    """从「中文句 + 英文句」循环流里取第 pos 个字符（确定性）。"""
    cycle = len(_ZH_FILLER_SENTENCE) + len(_EN_FILLER_SENTENCE)
    k = pos % cycle
    if k < len(_ZH_FILLER_SENTENCE):
        return _ZH_FILLER_SENTENCE[k]
    return _EN_FILLER_SENTENCE[k - len(_ZH_FILLER_SENTENCE)]


def _build_filler(cjk: int, other: int, segments: int, seed: int) -> str:
    """构造恰好含 cjk 个 CJK 字符与 other 个非 CJK 字符的填充文本。

    - 字符从「中文句 + 英文句」循环流里按需取（保序，相当于句子循环拼成）；
    - 换行计入非 CJK 字符，输出近似 segments 段（预算不足时收缩段数）；
    - seed 只决定循环流的起始偏移，保证不同输入的填充不同观感、同输入同输出。
    """
    newlines = max(segments - 1, 0)
    if other < newlines:
        newlines = other
    body_other = other - newlines
    if cjk <= 0 and body_other <= 0:
        return "\n" * newlines
    # 循环流起始偏移：由 seed 决定（确定性）。
    cycle = len(_ZH_FILLER_SENTENCE) + len(_EN_FILLER_SENTENCE)
    pos = seed % cycle
    out: list[str] = []
    ci = ai = 0
    guard = 0
    limit = (cjk + body_other) * (cycle + 2) + 64
    while (ci < cjk or ai < body_other) and guard < limit:
        ch = _filler_stream_char(pos)
        pos += 1
        guard += 1
        if is_cjk(ch):
            if ci < cjk:
                out.append(ch)
                ci += 1
        else:
            if ai < body_other:
                out.append(ch)
                ai += 1
    body = "".join(out)
    if newlines <= 0:
        return body
    # 均匀切成 segments 段，段间补换行（换行已计入 other 预算）。
    parts: list[str] = []
    idx = 0
    length = len(body)
    for i in range(newlines + 1):
        take = length // (newlines + 1) + (1 if i < length % (newlines + 1) else 0)
        parts.append(body[idx : idx + take])
        idx += take
    return "\n".join(parts)


def length_preserving_placeholder(
    text: str, kind: str = "host", *, target_tokens: int | None = None
) -> str:
    """把宿主提示词 / 注入上下文文本替换成「说明头 + 中性填充」的等长占位文本。

    保证 ``estimate_tokens(返回值) == target``（缺省为 ``estimate_tokens(text)``；
    传入 ``target_tokens`` 时以它为准，用于补偿文本级脱敏先行造成的 token 差）。
    说明头的 token 计入预算，放不下时按序退级到更短的说明头；填充的 CJK / 非 CJK
    字符配比按原文字符比例，分段数近似原文换行段数。全程确定性。
    """
    if not isinstance(text, str) or not text:
        return text
    target = estimate_tokens(text) if target_tokens is None else target_tokens
    header = _pick_header(kind, target)
    cur = _unrounded_tokens(header)
    if cur > target:  # 理论上不会发生（_pick_header 已保证），防御一下
        header = ""
        cur = 0.0
    c0, a0 = _class_counts(text)
    total_chars = c0 + a0
    # 填充的未取整 token 预算 f ∈ (max(0, target-1-cur), target-cur]；
    # 按 CJK 占比 r 折算字符数：af = f*(1-r)/(0.25+0.75*r)，cf = f - 0.25*af。
    ratio = c0 / total_chars if total_chars else 0.0
    af = int(round((target - cur) * (1.0 - ratio) / (0.25 + 0.75 * ratio)))
    af = max(af, 0)
    cf = max(int(round((target - cur) - 0.25 * af)), 0)
    # 微调循环：cf±1 等于 ±1 token，af±1 等于 ∓0.25 token，收敛到 estimate_tokens == target。
    # 最终 token = ceil(hC + cf + 0.25*(hA + af))（换行已计入 af，见 _build_filler）。
    hc, ha = _class_counts(header)

    def _est(cf_: int, af_: int) -> int:
        return int(-(-((hc + cf_) * 1.0 + (ha + af_) * 0.25) // 1))

    for _ in range(200):
        est = _est(cf, af)
        if est == target:
            break
        if est < target:
            cf += 1
        elif cf > 0:
            cf -= 1
        elif af > 0:
            af -= 1
        else:
            break
    seed_source = "%s|%d|%d|%d" % (kind, len(text), c0, a0)
    seed = int(hashlib.sha256(seed_source.encode("utf-8")).hexdigest()[:8], 16)
    filler = _build_filler(cf, af, text.count("\n") + 1, seed)
    return header + filler


# ---------------------------------------------------------------------------
# 结构级（fixture / 消息列表）扫描与替换
# ---------------------------------------------------------------------------

def _merge_stats(base: dict[str, int], extra: dict[str, int]) -> None:
    for key, val in extra.items():
        base[key] = base.get(key, 0) + val


def _iter_logical_strings(node: Any, path: str = ""):
    """深度优先产出结构里的「逻辑字符串」（含 dict 键名）。

    与 ``_iter_struct_texts`` 的参数串特例保持同构：能解析为 JSON 的工具参数串
    产出其解码后的内层字符串（而不是原始转义形式），保证扫描与替换看到同样的内容。
    """
    if isinstance(node, str):
        if path.endswith(".arguments") or path.endswith(".input"):
            stripped = node.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(node)
                except (ValueError, TypeError):
                    parsed = None
                if parsed is not None:
                    yield from _iter_logical_strings(parsed, path + "<json>")
                    return
        yield node
    elif isinstance(node, list):
        for i, item in enumerate(node):
            yield from _iter_logical_strings(item, f"{path}[{i}]")
    elif isinstance(node, dict):
        for key, item in node.items():
            if isinstance(key, str):
                yield key
            yield from _iter_logical_strings(item, f"{path}.{key}")


def _collect_known_ids(root: Any) -> set[str]:
    known: set[str] = set()
    for s in _iter_logical_strings(root):
        known.update(_ID_TOKEN_RE.findall(s))
    return known


def _identity_str(s: str) -> str:
    return s


# 工具参数 JSON 的序列化设置（与 eval.extract_fixtures 写参数时的设置一致，
# 保证解码→处理→再编码不改变原文件的字节格式）。
_ARGS_DUMP_KW: dict = {"ensure_ascii": False, "separators": (",", ":")}


def _iter_struct_texts(node: Any, transform: Callable[[str], str], path: str = ""):
    """遍历结构里的「逻辑字符串」并产出 transform 后的结果。

    与普通字符串遍历的区别：``messages[].tool_calls[].function.arguments``（以及
    ``toolCalls[].input``）是「字符串里套 JSON」，内层的 ``\\n`` ``\\"`` 还是转义形式；
    这里对能解析为 JSON 的参数串先解码，对内层字符串做 transform，再按抽取器
    写参数时的序列化设置重新编码，避免转义形式挡住正则判断、也避免格式漂移。
    不能解析为 JSON 的参数串按普通字符串整体 transform（不做解码再编码）。
    """
    if isinstance(node, str):
        if path.endswith(".arguments") or path.endswith(".input"):
            stripped = node.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(node)
                except (ValueError, TypeError):
                    parsed = None
                if parsed is not None:
                    return json.dumps(
                        _iter_struct_texts(parsed, transform, path + "<json>"), **_ARGS_DUMP_KW
                    )
        return transform(node)
    if isinstance(node, list):
        return [
            _iter_struct_texts(item, transform, f"{path}[{i}]") for i, item in enumerate(node)
        ]
    if isinstance(node, dict):
        out: dict = {}
        for key, item in node.items():
            key_out = transform(key) if isinstance(key, str) else key
            out[key_out] = _iter_struct_texts(item, transform, f"{path}.{key}")
        return out
    return node


def _count_host_messages(
    root: Any,
    host_injected_pred: Callable[[Any], bool] | None,
    stats: dict[str, int],
) -> None:
    """统计 role=system 与宿主注入 role=user 消息条数（只计数，不改动内容）。"""
    messages = root.get("messages") if isinstance(root, dict) else None
    if not isinstance(messages, list):
        return
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "system":
            stats["system_prompt_message"] += 1
        elif (
            msg.get("role") == "user"
            and host_injected_pred is not None
            and host_injected_pred(msg)
        ):
            stats["host_context_message"] += 1


def scan_fixture(
    fixture: Any,
    *,
    host_injected_pred: Callable[[Any], bool] | None = None,
    username: str | None = None,
    exclude_ids: set[str] | None = None,
) -> dict[str, int]:
    """扫描整个夹具对象（递归所有字符串值），返回各类别命中计数。

    ``username`` 缺省时从运行环境推导（生产路径）；测试可显式注入合成用户名。
    ``exclude_ids`` 用于脱敏后的复查：排除已知的伪值 ID（见 :func:`scan_text`）。
    """
    stats = {cat: 0 for cat in STAT_CATEGORIES}
    if not isinstance(fixture, dict):
        return stats
    known_ids = _collect_known_ids(fixture)
    for s in _iter_logical_strings(fixture):
        _merge_stats(stats, scan_text(s, known_ids=known_ids, username=username, exclude_ids=exclude_ids))
    _count_host_messages(fixture, host_injected_pred, stats)
    return stats


def _replace_host_content(content: Any, kind: str, target_tokens: int | None = None) -> Any:
    """对宿主消息的 content 做等长占位替换；字符串与块列表（逐文本块）都支持。

    块列表的填充预算按整条消息的 token 量分摊到各文本块（块数通常为 1）。
    """
    if isinstance(content, str):
        return length_preserving_placeholder(content, kind, target_tokens=target_tokens)
    if isinstance(content, list):
        blocks = [
            b
            for b in content
            if isinstance(b, dict) and isinstance(b.get("text"), str) and b["text"]
        ]
        if not blocks:
            return content
        total_before = sum(estimate_tokens(b["text"]) for b in blocks)
        if target_tokens is None:
            target_tokens = total_before
        out_blocks: list[Any] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str) and block["text"]:
                share = estimate_tokens(block["text"])
                block_target = int(round(target_tokens * share / total_before)) if total_before else 0
                replaced = dict(block)
                replaced["text"] = length_preserving_placeholder(
                    block["text"], kind, target_tokens=block_target
                )
                out_blocks.append(replaced)
            else:
                out_blocks.append(block)
        return out_blocks
    return content


def _content_tokens(content: Any) -> int:
    """content（字符串或块列表）的 estimate_tokens 总量。"""
    if isinstance(content, str):
        return estimate_tokens(content)
    if isinstance(content, list):
        total = 0
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                total += estimate_tokens(block["text"])
        return total
    return 0


def deidentify_fixture(
    fixture: Any,
    *,
    host_injected_pred: Callable[[Any], bool] | None = None,
    username: str | None = None,
) -> tuple[Any, dict[str, int]]:
    """对夹具对象做整体脱敏（递归所有字符串值 + 宿主提示词等长占位），返回 (新对象, 计数)。"""
    stats: dict[str, Any] = {cat: 0 for cat in STAT_CATEGORIES}
    if not isinstance(fixture, dict):
        return fixture, stats
    known_ids = _collect_known_ids(fixture)

    def _transform(s: str) -> str:
        new, s_stats = deidentify_text(s, known_ids=known_ids, username=username)
        _merge_stats(stats, s_stats)
        return new

    # 先记录宿主消息「文本级脱敏前」的 token 量；填充目标统一抬到 +2% 容差上限：
    # 用户名 → dev 等文本替换（多发生在工具输出/参数里）本身会掉 token，宿主消息
    # 在 ±2% 容差内补回，尽量把夹具整体 token 保持在原值的 ±1% 内。
    orig_tokens: dict[int, int] = {}
    pad_targets: dict[int, int] = {}
    if isinstance(fixture.get("messages"), list):
        for idx, msg in enumerate(fixture["messages"]):
            if not isinstance(msg, dict):
                continue
            is_host_kind = msg.get("role") == "system" or (
                msg.get("role") == "user"
                and host_injected_pred is not None
                and host_injected_pred(msg)
            )
            if is_host_kind:
                base = _content_tokens(msg.get("content"))
                orig_tokens[idx] = base
                pad_targets[idx] = int(base * _LENGTH_PAD_FACTOR) if base else 0

    out = _iter_struct_texts(fixture, _transform)

    # 宿主系统提示词 / 宿主注入上下文提示词：等长占位（token 与文本脱敏前一致，
    # 保持夹具体积与压缩压力不变），并记录逐条差值的最大绝对百分比。
    token_diff_max = 0.0
    messages = out.get("messages")
    if isinstance(messages, list):
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            kind = None
            if msg.get("role") == "system":
                kind = "system"
            elif (
                msg.get("role") == "user"
                and host_injected_pred is not None
                and host_injected_pred(msg)
            ):
                kind = "host"
            if kind is None or idx not in orig_tokens:
                continue
            original = msg.get("content")
            if not isinstance(original, (str, list)) or not original:
                continue
            replaced = _replace_host_content(original, kind, target_tokens=pad_targets[idx])
            after_tokens = _content_tokens(replaced)
            before_tokens = orig_tokens[idx]
            if before_tokens > 0:
                diff_pct = abs(after_tokens - before_tokens) / before_tokens * 100.0
                if diff_pct > token_diff_max:
                    token_diff_max = diff_pct
            msg["content"] = replaced
            if kind == "system":
                stats["system_prompt_message"] += 1
            else:
                stats["host_context_message"] += 1
    stats["length_preserving"] = True
    stats["token_diff_max_abs_pct"] = round(token_diff_max, 4)
    return out, stats


def deidentify_messages(
    messages: Any,
    *,
    host_injected_pred: Callable[[Any], bool] | None = None,
    username: str | None = None,
) -> tuple[Any, dict[str, int]]:
    """对消息列表做整体脱敏（build_fixture 在凭证脱敏之后调用）。"""
    out, stats = deidentify_fixture(
        {"messages": messages}, host_injected_pred=host_injected_pred, username=username
    )
    return out.get("messages"), stats
