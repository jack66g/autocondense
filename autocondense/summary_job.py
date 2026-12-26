"""摘要任务模块：响应解析、算法验收与内置 HTTP 实现（docs/架构与逻辑.md §6 / §7 / §10）。

引擎（``engine.py``）把要压的段、提名条目、受保护条目打包成一条摘要任务，
宿主拿到任务去调模型；本模块负责宿主侧的两件事：

- ``parse_summary_response``：把模型返回的字符串（容忍代码围栏与前后废话）
  解析成一个 dict；
- ``validate_summary_result``：按 §7「算法验收」对解析后的结果做规范化与
  兜底——模型只压缩了一半也不能废，字段缺失给安全默认值，只有整体不是
  JSON 对象才在解析阶段失败；
- ``HTTPSummaryRunner``：可选的标准库 HTTP 实现（OpenAI 兼容 Chat
  Completions），带超时 / 5xx / 429 重试、错误分类与用量记账。
"""
from __future__ import annotations

import json
import re
import socket
import time
import urllib.error
import urllib.request

from .segmenter import segment_user_messages
from .summarize import SummaryRunnerError

__all__ = ["parse_summary_response", "validate_summary_result", "HTTPSummaryRunner"]

# ---- docs/架构与逻辑.md §5.1 / §6.3 的枚举值（与 blob.json 的条目 schema 一致） ----
ITEM_KINDS = ("done", "wip", "files", "errors", "decisions", "open")
ITEM_STATUSES = ("keep", "superseded", "dropped")
FACT_KINDS = ("fact", "constraint", "correction", "decision")

_DROPPED_DEFAULT_REASON = "（模型未给出丢弃理由）"

# 服务端响应体 error.code 的分类（docs/架构与逻辑.md §8；以智谱官方错误码表
# https://docs.bigmodel.cn/cn/api/api-code 为准，未识别的码一律按 http 处理——保守：
# 宁可让引擎走可恢复的失败路径，也不误标“模型不可用”把整个会话切到规则）
# 注意：HTTP 429 既可能是速率限制（1302）也可能是欠费（1113），必须按响应体
# error.code 区分，不能只看状态码。
_AUTH_ERROR_CODES = frozenset({1000, 1001, 1002, 1003, 1005})
# 欠费 / 用量上限 / 套餐类（重试无意义）：1113 账户已欠费、1308 达到用量上限、
# 1309 套餐到期、1310 达到每周/每月使用上限、1311 套餐未开放该模型、1313 公平使用
# 策略限频、1314 企业套餐失效、1315 API Key 仅限特定场景、1316–1321 5 小时 / 7 天
# 使用上限及各类组合——不重试，记 quota（宿主记“模型不可用”）
_QUOTA_ERROR_CODES = frozenset({1113, 1308, 1309, 1310, 1311, 1313, 1314, 1315, 1316, 1317, 1318, 1319, 1320, 1321})
# 速率限制类（瞬时限流，退避重试可恢复）：1302 账户达到速率限制、1305 模型访问量
# 过大——按瞬时错误退避重试，不记“模型不可用”（与 5xx 同口径）
_RATE_LIMIT_ERROR_CODES = frozenset({1302, 1305})

# 响应体读取上限（docs/架构与逻辑.md §10）：超过按 bad_response 处理，不把
# 异常巨大的响应体整个读进内存
_HTTP_BODY_MAX_BYTES = 16 * 1024 * 1024

_STATE_DELTA_TEXT_KEYS = ("goal", "next_step")
_STATE_DELTA_LIST_KEYS = ("task_progress", "value_changes", "open_questions", "entities")

# json.loads 对超过 C 解码器递归上限的深嵌套输入（约 1000 层以上）抛 RecursionError
# （RuntimeError 子类）——对模型给的文本或外部输入做解析时一律按解析失败处理，
# 不让裸异常逃出「失败也返回状态 / SummaryRunnerError」的接口约定
# （docs/架构与逻辑.md §8 / §10）
_JSON_DECODE_ERRORS = (ValueError, TypeError, RecursionError)


# ----------------------------------------------------------------------
# 响应解析
# ----------------------------------------------------------------------
# _json_object_spans 落单引号回退扫描的总字符预算下限（字符数）：旧实现的总
# 扫描量至多 n²，文本长度 ≤1000 时 n² ≤ 100 万——预算取 max(4n, 本下限) 使
# 短文本必然不被截断、与旧实现逐一相同；更长文本按 4n 封顶保持线性。
_SPAN_FRESH_SCAN_FLOOR = 1_000_000


def _json_object_spans(text: str):
    """依次产出文本里每个括号配平的 ``{...}`` 子串（跳过字符串里的花括号）。

    语义与旧实现（对每个候选 ``{`` 以「不在字符串里」的初始状态向后扫到配平，
    产出后从配平处继续、配不上从下一字符继续——未配平对象之后可能还跟着完整
    JSON，直接放弃会把本可救回的响应整次作废，docs/架构与逻辑.md §8）完全
    一致，耗时在线性量级，分两层：

    1. 全局单遍扫描：用栈记下「左括号位置 → 右括号位置」配对表 ``close_of``，
       同时记下每个位置在全局扫描下是否「在字符串外」（``outside[j]`` 是处理
       该字符前的状态）。候选 ``{`` 在字符串外时状态机无记忆——从它开始的
       新鲜扫描与全局扫描自该位置起的演化完全相同，配对表直接给出旧实现会
       得到的配平位置（O(1)；在字符串外却配不上对的候选，旧实现也只是空扫
       到末尾一无所获，同样跳过）。
    2. 落单引号回退：候选 ``{`` 落在全局扫描的字符串内部（它之前有奇数个
       ``"``）时配对表不可用——旧实现从该 ``{`` 以「不在字符串里」重新扫，
       能救回后面的完整 JSON。这里照旧做一次从候选开始的前向扫描；这类扫描
       的字符数从总预算 ``max(4 * n, _SPAN_FRESH_SCAN_FLOOR)`` 里扣，预算用尽
       后未知候选按配不上对处理（救不回就走失败路径）。下限 100 万字符保证
       **短文本必然与旧实现逐一相同**：旧实现的总扫描量至多 ``n²``，长度
       ≤1000 时 ``n² ≤ 下限``，预算必够；更长的文本按 ``4n`` 封顶——总字符
       工作量线性，``{`` 连篇或 ``'"{"'`` 连篇的坏输入不再平方级卡死同步调用
       （响应体上限 16 MB）。
    """
    n = len(text)
    close_of: dict[int, int] = {}
    outside = bytearray(n)
    stack: list[int] = []
    in_str = False
    esc = False
    for j in range(n):
        outside[j] = 0 if in_str else 1
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            stack.append(j)
        elif ch == "}" and stack:
            close_of[stack.pop()] = j
    # 落单引号回退扫描的总字符预算：max(4n, 下限)——短文本必然不截断（见函数
    # docstring 与 _SPAN_FRESH_SCAN_FLOOR 注释），长文本按 4n 封顶保持线性
    budget = max(4 * n, _SPAN_FRESH_SCAN_FLOOR)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        if outside[i]:
            end = close_of.get(i, -1)
        else:
            # 落单引号之后：从候选自己开始、以「不在字符串里」的初始状态前向
            # 扫描（与旧实现的内层循环相同），扫描字符数计入总预算
            end = -1
            depth = 0
            in_str2 = False
            esc2 = False
            j = i
            while j < n and budget > 0:
                budget -= 1
                ch = text[j]
                if in_str2:
                    if esc2:
                        esc2 = False
                    elif ch == "\\":
                        esc2 = True
                    elif ch == '"':
                        in_str2 = False
                    j += 1
                    continue
                if ch == '"':
                    in_str2 = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        end = j
                        break
                j += 1
        if end < 0:
            # 这个 { 配不上对（它后面没有足够的 }，或预算封顶后仍未知）：
            # 从下一个字符继续找
            i += 1
            continue
        yield text[i : end + 1]
        i = end + 1


def _one_line_snippet(text, limit: int = 200) -> str:
    """把一段文本压成单行并截到前 limit 个字符（解析失败的诊断线索用，
    docs/架构与逻辑.md §8：多行响应不能把异常文本冲乱）。"""
    return " ".join(str(text or "").split())[:max(1, int(limit))]


# 响应契约里出现的键名（docs/架构与逻辑.md §6.3）：值串融合拆分用——
# 「值 + 下一个键名」被模型融成一个字符串时（如 "status":"superseded_by":"i0012"，
# 应为 "status":"superseded","superseded_by":"i0012"），按已知键名从尾部拆开。
# 只信这套白名单键名，键名之外的重叠一律不拆（保守：修不了就让它继续失败）。
_RESPONSE_KNOWN_KEYS = frozenset(
    {
        "items",
        "facts",
        "state_delta",
        "coverage",
        "id",
        "kind",
        "text",
        "source_seg_ids",
        "seg_ids",
        "status",
        "superseded_by",
        "reason",
        "source_seg_id",
        "goal",
        "next_step",
        "task_progress",
        "value_changes",
        "open_questions",
        "entities",
    }
)


def _char_pos_from_loads_error(exc) -> int | None:
    """从 ``json.loads`` 报错文本里取 ``(char N)`` 的 0 基偏移；取不到返回 None。"""
    m = re.search(r"\(char (\d+)\)", str(exc))
    return int(m.group(1)) if m else None


def _parse_error_detail(raw, loads_error=None) -> str:
    """解析失败时 ``SummaryRunnerError.detail`` 的内容：原始长度、``json.loads``
    的报错信息与出错位置前后各 60 个字符（拿得到就带）、前 200 个字符。
    压成一行且有长度上限，便于诊断也不冲乱异常文本（docs/架构与逻辑.md §8）。"""
    if not isinstance(raw, str):
        return f"响应类型={type(raw).__name__}，原始长度=0"
    parts = [f"原始长度={len(raw)}"]
    if loads_error is not None:
        msg = _one_line_snippet(str(loads_error), 150)
        pos = _char_pos_from_loads_error(loads_error)
        if pos is not None:
            # 出错位置在文本内取前后各 60 字符；报错指到末尾（EOF，截断/缺括号类）
            # 时取末尾 60 字符——上下文总要在出错点附近才有诊断价值
            if 0 <= pos < len(raw):
                lo, hi = max(0, pos - 60), min(len(raw), pos + 60)
            else:
                lo, hi = max(0, len(raw) - 60), len(raw)
            parts.append(f"解析报错={msg}，出错位置前后 60 字符：{_one_line_snippet(raw[lo:hi], 130)}")
        else:
            parts.append(f"解析报错={msg}")
    parts.append(f"前 200 字符：{_one_line_snippet(raw)}")
    return "，".join(parts)


_JSON_WHITESPACE = " \t\r\n"
# 值域已知的键 -> 允许的枚举值（值串融合拆分时用：拆出的「值」必须在值域里，
# 候选不唯一的重叠一律不拆）
_KEY_VALUE_ENUMS = {
    "status": ITEM_STATUSES,
    "kind": ITEM_KINDS,
}


def _repair_json_text(text: str) -> str:
    """对解析失败的响应文本做**确定性机械修复**（不改变语义，docs/架构与逻辑.md §8）。

    只在直接解析失败后调用（合法响应不进这里，路径完全不变）。规则：

    - 字符串内部的裸控制字符（换行 / 制表符 / 回车等 <0x20，JSON 规范不允许）
      替换成空格；
    - 字符串外的尾逗号（``,`` 后跳过空白紧跟 ``]`` / ``}``）删掉；
    - 值 / 数组元素位置的裸标识符（``"superseded_by":n1``——既非字符串也非
      ``null``/``true``/``false``/数字）包成字符串；标识符必须是完整的 token
      （后面紧跟分隔符），``null``/``true``/``false`` 原样保留；
    - 「字符串值 + 下一个键名」被模型融合成一个字符串（``"status":"superseded_by":"..."``）
      时，仅当当前键的值域已知（status/kind）、融合串恰为某个已知键名、且拆出的
      值唯一落在值域里才拆开——多重解一律不拆（不猜测）。

    明确**不做**的猜测性修补：不自动补缺失的引号 / 括号 / 逗号，不猜任何拆分点
    ——修不了的让它继续走原有失败路径（detail 带报错与出错位置）。
    """
    out: list[str] = []
    in_str = False
    esc = False
    str_start = 0  # 当前字符串（含开引号）在输出流里的起始下标
    was_value_pos = False  # 进入字符串前是否处于值 / 元素位置
    cur_key = ""  # 当前对象里最近的一个键名（值串融合拆分用）
    stack: list[str] = []  # 括号栈，栈顶 [ 表示数组（数组内逗号后是元素位置）
    expect_value = False
    i = 0
    n = len(text)

    def _lookahead_non_ws(pos: int) -> str:
        while pos < n and text[pos] in _JSON_WHITESPACE:
            pos += 1
        return text[pos] if pos < n else ""

    while i < n:
        ch = text[i]
        if in_str:
            if esc:
                out.append(ch)
                esc = False
                i += 1
                continue
            if ch == "\\":
                out.append(ch)
                esc = True
                i += 1
                continue
            if ch == '"':
                out.append(ch)
                in_str = False
                content = "".join(out[str_start + 1 : -1])
                nxt = _lookahead_non_ws(i + 1)
                if was_value_pos and cur_key in _KEY_VALUE_ENUMS and nxt == ":":
                    # 值串闭合后紧跟冒号：键名融合形态（"status":"superseded_by":"..."）。
                    # 融合串 S = 值V 与下一个键名 K 共享重叠（V 是 K 的前缀，S == K），
                    # 拆回 `V,"K"`：仅当 S 恰为某个已知键名、且拆出的值唯一落在当前键
                    # 的值域里才拆，多重解一律不拆。
                    split_at = -1
                    if content in _RESPONSE_KNOWN_KEYS:
                        enum = _KEY_VALUE_ENUMS[cur_key]
                        candidates = [k for k in range(1, len(content)) if content[:k] in enum]
                        if len(candidates) == 1:
                            split_at = candidates[0]
                    if split_at > 0:
                        out[str_start:] = (
                            ['"'] + list(content[:split_at]) + ['"', ",", '"'] + list(content) + ['"']
                        )
                elif not was_value_pos and nxt == ":":
                    cur_key = content  # 键位置的字符串闭合且后面是冒号：记下键名
                i += 1
                continue
            if ord(ch) < 0x20:
                out.append(" ")  # 字符串内的裸控制字符：JSON 不允许，机械换成空格
                i += 1
                continue
            out.append(ch)
            i += 1
            continue
        # ---- 字符串外 ----
        if ch == '"':
            out.append(ch)
            in_str = True
            esc = False
            str_start = len(out) - 1
            was_value_pos = expect_value
            expect_value = False
            i += 1
            continue
        if ch in _JSON_WHITESPACE:
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            nxt = _lookahead_non_ws(i + 1)
            if nxt in ("]", "}"):
                i += 1  # 尾逗号：删掉
                expect_value = False
                continue
            out.append(ch)
            expect_value = bool(stack) and stack[-1] == "["
            cur_key = ""
            i += 1
            continue
        if ch == ":":
            out.append(ch)
            expect_value = True
            i += 1
            continue
        if ch == "[":
            out.append(ch)
            stack.append("[")
            expect_value = True
            i += 1
            continue
        if ch == "{":
            out.append(ch)
            stack.append("{")
            expect_value = False
            i += 1
            continue
        if ch in ("]", "}"):
            out.append(ch)
            if stack:
                stack.pop()
            expect_value = False
            cur_key = ""
            i += 1
            continue
        if (ch.isalpha() or ch == "_") and expect_value:
            # 值 / 元素位置的裸标识符：收集成完整 token，null/true/false 之外包成字符串
            j = i
            while j < n and (text[j].isalnum() or text[j] == "_"):
                j += 1
            word = text[i:j]
            nxt = text[j] if j < n else ""
            if nxt == "" or nxt in _JSON_WHITESPACE or nxt in (",", "]", "}"):
                if word not in ("null", "true", "false"):
                    out.append('"' + word + '"')
                else:
                    out.append(word)
                expect_value = False
                i = j
                continue
            out.append(ch)
            expect_value = False
            i += 1
            continue
        out.append(ch)
        expect_value = False
        i += 1
    return "".join(out)


def parse_summary_response(raw) -> dict:
    """把模型返回解析成一个 dict；解析失败抛 ``SummaryRunnerError(kind="parse")``。

    容忍三种形态：已经是 dict（宿主自己解析过，原样返回）、裸 JSON 字符串、
    带 ```json 围栏或前后废话的字符串（提取第一个能解析成 dict 的配平子串）。
    整体能解析但不是对象（数组、标量）也算 parse 失败。
    直接解析失败时先做一轮**确定性机械修复**（``_repair_json_text``：裸控制字符、
    尾逗号、裸标识符、键名融合拆分）再试；合法响应不进修复路径，行为不变。
    失败异常的 ``detail`` 带 ``json.loads`` 报错、出错位置前后 60 字符、原始响应
    前 200 个字符与原始长度，便于诊断（§8）。
    """
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise SummaryRunnerError("parse", f"响应类型无法解析：{type(raw).__name__}", detail=_parse_error_detail(raw))
    text = raw.strip()
    # 先试整体解析：能成功但不是 dict 的，直接按 parse 失败处理
    whole_err: Exception | None = None
    try:
        whole = json.loads(text)
    except _JSON_DECODE_ERRORS as exc:
        whole = None
        whole_err = exc
    if isinstance(whole, dict):
        return whole
    if whole is not None:
        raise SummaryRunnerError("parse", "响应整体不是 JSON 对象", detail=_parse_error_detail(raw))
    # 整体解析失败：先做确定性机械修复再试一次（只在失败路径上，合法响应不受影响）
    repaired = _repair_json_text(text)
    if repaired != text:
        try:
            obj = json.loads(repaired)
        except _JSON_DECODE_ERRORS:
            obj = None
        if isinstance(obj, dict):
            return obj
    for span in _json_object_spans(text):
        try:
            obj = json.loads(span)
        except _JSON_DECODE_ERRORS:
            obj = None
            # 子串原样解析失败：确定性机械修复后重试一次（合法子串不进这里）
            try:
                obj = json.loads(_repair_json_text(span))
            except _JSON_DECODE_ERRORS:
                obj = None
        if isinstance(obj, dict):
            return obj
    raise SummaryRunnerError("parse", "响应里没有可解析的 JSON 对象", detail=_parse_error_detail(raw, whole_err))


# ----------------------------------------------------------------------
# 算法验收（docs/架构与逻辑.md §7）
# ----------------------------------------------------------------------
def _as_str_list(value) -> list[str]:
    """容忍字符串 / 列表 / None 的字符串列表收敛（元素取 str，去掉空项）。"""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        if item is None:
            continue
        s = str(item)
        if s and s not in out:
            out.append(s)
    return out


def _job_current_items(job: dict) -> list[dict]:
    """从任务的 ``request.user`` 里取 ``current_items``（id/kind/text/来源段）。

    ``request.user`` 是序列化后的 JSON 字符串（docs/架构与逻辑.md §6.2）；容忍宿主直接传 dict。
    取不到就按空清单处理——此时模型返回的条目全部按新条目验收。
    """
    request = job.get("request") or {}
    user = request.get("user")
    payload = user
    if isinstance(user, str):
        try:
            payload = json.loads(user)
        except _JSON_DECODE_ERRORS:
            return []
    if not isinstance(payload, dict):
        return []
    items = payload.get("current_items")
    if not isinstance(items, list):
        return []
    out: list[dict] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        iid = str(raw.get("id") or "")
        if not iid:
            continue
        out.append(
            {
                "id": iid,
                "kind": str(raw.get("kind") or ""),
                "text": str(raw.get("text") or ""),
                "source_seg_ids": _as_str_list(raw.get("source_seg_ids")),
            }
        )
    return out


def validate_summary_result(
    job: dict,
    result,
    *,
    segments,
    blob_item_max_chars: int = 400,
) -> tuple[dict, list[str]]:
    """对模型返回做算法验收，返回（规范化后的结果 dict，问题清单）。

    - 只验证、兜底、记录问题，不抛异常；只有解析阶段（``parse_summary_response``）
      才会失败；
    - ``segments`` 是本批段的列表（``engine._build_summary_job`` 里同构的段：
      至少带 ``seg_id`` 与用户消息，兼容带 ``units``/``messages`` 的原始段），
      用于事实的逐字校验；
    - ``current_items`` 从 ``job["request"]["user"]`` 反序列化取得（只含被提名的条目，
      docs/架构与逻辑.md §6.2）；
    - 规范化结果沿用 docs/架构与逻辑.md §6.3 的四个顶层键，另带 ``covered_seg_ids`` /
      ``uncovered_seg_ids`` / ``complete``（以实际覆盖为准）与 ``ignored_rulings``
      （模型对非本批提名条目输出的、被忽略的裁定条数——宿主与评测据此判断模型
      是否还在回显）；提名条目的裁定保留在 ``items`` 里并从 current_items 继承
      kind/text/来源段（模型只写 id/status/superseded_by/reason 四个字段，
      docs/架构与逻辑.md §6.3），引擎合并时不必再查 blob。
    """
    issues: list[str] = []
    if not isinstance(job, dict):
        job = {}
    if not isinstance(result, dict):
        # 解析阶段保证是 dict；防御一层，按全缺失处理
        issues.append("结果不是 JSON 对象，已按空结果兜底")
        result = {}

    context = job.get("context") or {}
    if not isinstance(context, dict):
        context = {}
    seg_ids = _as_str_list(context.get("seg_ids"))
    if not seg_ids:  # 任务缺 context 时退回按传入段取清单
        seg_ids = [str(seg.get("seg_id")) for seg in (segments or []) if seg.get("seg_id")]
    seg_id_set = set(seg_ids)
    # 批内只有一段时来源段唯一可推断（docs/架构与逻辑.md §7 防编造的口径不变：逐字校验照做）。
    # 实测 glm-5.3-flash（reasoning_effort=low）常省略 id / source_seg_ids /
    # source_seg_id 字段——单段批补上来源段即可救回，多段批仍按原规则丢弃。
    single_seg = seg_ids[0] if len(seg_ids) == 1 else ""
    nominee_ids = _as_str_list(context.get("nominee_ids"))
    nominee_set = set(nominee_ids)
    # 受保护条目（context.protected_ids）由引擎保证不进提名清单（提名与受保护互斥，
    # docs/架构与逻辑.md §7），受保护靠「未提名条目的改写一律忽略」保证——这里
    # 不读 protected_ids，也不对裁定做受保护特判。
    current_items = _job_current_items(job)
    current_by_id = {item["id"]: item for item in current_items}
    current_ids = set(current_by_id)
    seg_users: dict[str, list[str]] = {}
    for seg in segments or []:
        sid = str(seg.get("seg_id") or "")
        if sid:
            seg_users[sid] = [m for m in segment_user_messages(seg) if m]

    max_chars = max(1, int(blob_item_max_chars))

    normalized: dict = {
        "items": [],
        "facts": [],
        "state_delta": {k: "" for k in _STATE_DELTA_TEXT_KEYS},
        "coverage": {},
        "covered_seg_ids": [],
        "uncovered_seg_ids": list(seg_ids),
        "complete": False,
    }
    for key in _STATE_DELTA_LIST_KEYS:
        normalized["state_delta"][key] = []

    # ---- items：新条目与提名裁定分开处理；superseded 指向的条目要等全部 id 收齐再验 ----
    raw_items = result.get("items")
    if raw_items is None:
        raw_items = []
    elif not isinstance(raw_items, list):
        issues.append("items 不是列表，已按空处理")
        raw_items = []

    rulings: dict[str, dict] = {}  # 提名裁定，id -> 规范化条目（保留首个）
    new_items: list[dict] = []
    new_ids: set[str] = set()
    ignored_rulings = 0  # 非本批提名条目的裁定被忽略的条数（docs/架构与逻辑.md §7）

    def _read_status(iid: str, raw: dict, label: str) -> str:
        """status 兜底：缺省按 keep；非法值改 keep 并记问题。"""
        raw_status = str(raw.get("status") or "").strip()
        if not raw_status:
            return "keep"
        if raw_status not in ITEM_STATUSES:
            issues.append(f"{label} {iid} status 非法（{raw_status}），已改回 keep")
            return "keep"
        return raw_status

    for pos, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            issues.append(f"items[{pos}] 不是对象，已跳过")
            continue
        iid = str(raw.get("id") or "").strip()
        if not iid:
            if single_seg:
                iid = f"auto-{pos + 1}"
                issues.append(f"items[{pos}] 缺少 id，已自动分配 {iid}")
            else:
                issues.append(f"items[{pos}] 缺少 id，已跳过")
                continue
        if iid in current_ids and iid not in nominee_set:
            # docs/架构与逻辑.md §7：没被提名的旧条目由引擎原样保留，模型改写一律忽略；
            # 逐条计数，宿主与评测据此判断模型是否还在回显旧条目
            issues.append(f"条目 {iid} 未被提名，模型的改写已忽略")
            ignored_rulings += 1
            continue

        if iid in nominee_set:
            if iid in rulings:
                issues.append(f"提名条目 {iid} 重复裁定，只取第一条")
                continue
            status = _read_status(iid, raw, "提名条目")
            reason = str(raw.get("reason") or "")
            if status == "dropped" and not reason.strip():
                issues.append(f"提名条目 {iid} 被丢弃但缺理由，已补默认理由")
                reason = _DROPPED_DEFAULT_REASON
            ruling = {
                "id": iid,
                "status": status,
                "superseded_by": str(raw.get("superseded_by")) if raw.get("superseded_by") else None,
                "reason": reason,
            }
            old = current_by_id.get(iid)  # 带上旧条目自身信息，方便引擎合并
            if old is not None:
                ruling["kind"] = old["kind"]
                ruling["text"] = old["text"]
                ruling["source_seg_ids"] = list(old["source_seg_ids"])
            rulings[iid] = ruling
            continue

        # 模型对“不在本批清单里的条目”输出的裁定（契约里 current_items 只含被提名条目，
        # 这种条目就是回显）：没有 text/kind/来源段，无法当新条目验收，忽略并计数
        text_raw = raw.get("text")
        if (
            iid not in current_ids
            and not (isinstance(text_raw, str) and text_raw.strip())
            and "kind" not in raw
            and "source_seg_ids" not in raw
            and ("status" in raw or "superseded_by" in raw or "reason" in raw)
        ):
            issues.append(f"条目 {iid} 不是本批被提名条目，裁定已忽略")
            ignored_rulings += 1
            continue

        # 新条目：text / kind / 来源段都要过验收
        if iid in new_ids:
            issues.append(f"新条目 {iid} 重复出现，只取第一条")
            continue
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            issues.append(f"新条目 {iid} 文本为空，整条丢弃")
            continue
        text = text.strip()
        if len(text) > max_chars:
            issues.append(f"新条目 {iid} 超长（{len(text)} > {max_chars}），已按前缀截断")
            text = text[:max_chars]
        kind = str(raw.get("kind") or "").strip()
        if kind not in ITEM_KINDS:
            issues.append(f"新条目 {iid} kind 非法（{kind or '缺省'}），已改 done")
            kind = "done"
        src_list = _as_str_list(raw.get("source_seg_ids"))
        if not src_list:
            # 兼容别名：部分模型把来源段号写在 seg_ids 键下（逐字校验与来源
            # 限制照做，不引入编造空间）
            src_list = _as_str_list(raw.get("seg_ids"))
        if not src_list and single_seg:
            src_list = [single_seg]
            issues.append(f"新条目 {iid} 缺少 source_seg_ids，已按单段批推断为 {single_seg}")
        unknown = [s for s in src_list if s not in seg_id_set]
        sources = [s for s in src_list if s in seg_id_set]
        if unknown:
            issues.append(f"新条目 {iid} 编造来源段 {'、'.join(unknown)}，已剔除")
        if not sources:
            issues.append(f"新条目 {iid} 没有合法来源段，整条丢弃")
            continue
        status = _read_status(iid, raw, "新条目")
        reason = str(raw.get("reason") or "")
        if status == "dropped" and not reason.strip():
            issues.append(f"新条目 {iid} 被丢弃但缺理由，已补默认理由")
            reason = _DROPPED_DEFAULT_REASON
        new_ids.add(iid)
        new_items.append(
            {
                "id": iid,
                "kind": kind,
                "text": text,
                "source_seg_ids": sources,
                "status": status,
                "superseded_by": str(raw.get("superseded_by")) if raw.get("superseded_by") else None,
                "reason": reason,
            }
        )

    # 被提名但响应里没给裁定的，按 keep 处理（docs/架构与逻辑.md §7），补成显式裁定方便引擎合并；
    # ``defaulted`` 标记「模型没给裁定、引擎补的 keep」——这类条目不算被模型重新看过，
    # 合并时不刷新 last_touched_turn（docs/架构与逻辑.md §7 提名口径）
    for iid in nominee_ids:
        if iid in rulings:
            continue
        ruling = {"id": iid, "status": "keep", "superseded_by": None, "reason": "", "defaulted": True}
        old = current_by_id.get(iid)
        if old is not None:
            ruling["kind"] = old["kind"]
            ruling["text"] = old["text"]
            ruling["source_seg_ids"] = list(old["source_seg_ids"])
        rulings[iid] = ruling

    # ---- superseded 指向校验：目标必须在 current_items 或本批新条目里 ----
    valid_targets = current_ids | new_ids

    def _check_superseded(entry: dict, label: str) -> None:
        target = entry.get("superseded_by")
        if entry["status"] == "superseded":
            if not target or target not in valid_targets or target == entry["id"]:
                issues.append(f"{label} {entry['id']} 的 superseded_by 指向不存在的条目，已改回 keep")
                entry["status"] = "keep"
                entry["superseded_by"] = None
        else:
            entry["superseded_by"] = None  # 非 superseded 不带指向

    for ruling in rulings.values():
        _check_superseded(ruling, "提名条目")
    for entry in new_items:
        _check_superseded(entry, "新条目")

    normalized["items"] = new_items + [rulings[iid] for iid in nominee_ids if iid in rulings]
    normalized["ignored_rulings"] = int(ignored_rulings)

    # ---- facts：逐字校验（沿用约束存储的口径），非法 kind 改 fact ----
    raw_facts = result.get("facts")
    if raw_facts is None:
        raw_facts = []
    elif not isinstance(raw_facts, list):
        issues.append("facts 不是列表，已按空处理")
        raw_facts = []
    seen_facts: set[tuple[str, str]] = set()
    for pos, raw in enumerate(raw_facts):
        if isinstance(raw, str):
            # 兼容：部分模型把事实输出成字符串数组——按 {"text": s} 验收
            # （逐字校验照做，不是用户原话子串的照样丢弃）
            raw = {"text": raw}
        if not isinstance(raw, dict):
            issues.append(f"facts[{pos}] 不是对象，已跳过")
            continue
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            issues.append(f"facts[{pos}] 文本为空，已丢弃")
            continue
        seg = str(raw.get("source_seg_id") or "").strip()
        if not seg and single_seg:
            seg = single_seg
            issues.append(f"facts[{pos}] 缺少 source_seg_id，已按单段批推断为 {single_seg}")
        if seg not in seg_id_set:
            issues.append(f"facts[{pos}] 来源段 {seg or '缺省'} 不在本批清单，已丢弃")
            continue
        msgs = seg_users.get(seg) or []
        if not any(text in m for m in msgs):
            issues.append(f"facts[{pos}] 不是段 {seg} 用户消息的逐字子串，已丢弃")
            continue
        kind = str(raw.get("kind") or "").strip()
        if kind not in FACT_KINDS:
            issues.append(f"facts[{pos}] kind 非法（{kind or '缺省'}），已改 fact")
            kind = "fact"
        key = (seg, text)
        if key in seen_facts:
            continue  # 重复事实只收一条，不记问题
        seen_facts.add(key)
        normalized["facts"].append({"text": text, "source_seg_id": seg, "kind": kind})

    # ---- state_delta：字段缺失给安全默认值 ----
    raw_sd = result.get("state_delta")
    if raw_sd is None:
        raw_sd = {}
    elif not isinstance(raw_sd, dict):
        issues.append("state_delta 不是对象，已按空处理")
        raw_sd = {}
    for key in _STATE_DELTA_TEXT_KEYS:
        value = raw_sd.get(key)
        normalized["state_delta"][key] = value if isinstance(value, str) else ""
    for key in _STATE_DELTA_LIST_KEYS:
        value = raw_sd.get(key)
        if value is None:
            normalized["state_delta"][key] = []
        elif isinstance(value, (list, tuple)):
            # 元素原样透传（dict / list / str 都不 str() 化），由引擎的
            # normalize_delta 规范化（docs/架构与逻辑.md §12.2：模型可能返回结构化的进度/取值条目）
            normalized["state_delta"][key] = list(value)
        elif isinstance(value, str):
            normalized["state_delta"][key] = [value]
        else:
            issues.append(f"state_delta.{key} 不是列表，已按空处理")
            normalized["state_delta"][key] = []

    # ---- 覆盖检查：以实际覆盖为准（docs/架构与逻辑.md §7），响应自带的 coverage 只对错记问题 ----
    covered: set[str] = set()
    for entry in new_items:
        covered.update(entry["source_seg_ids"])
    for fact in normalized["facts"]:
        covered.add(fact["source_seg_id"])
    normalized["covered_seg_ids"] = [s for s in seg_ids if s in covered]
    normalized["uncovered_seg_ids"] = [s for s in seg_ids if s not in covered]
    normalized["complete"] = not normalized["uncovered_seg_ids"]
    normalized["coverage"] = {"seg_ids": list(normalized["covered_seg_ids"]), "complete": normalized["complete"]}

    raw_cov = result.get("coverage")
    if raw_cov is not None:
        if not isinstance(raw_cov, dict):
            issues.append("coverage 不是对象，已按实际覆盖处理")
        else:
            claimed = _as_str_list(raw_cov.get("seg_ids"))
            if set(claimed) != covered or bool(raw_cov.get("complete")) != normalized["complete"]:
                issues.append("响应自带的 coverage 与实际覆盖不一致，已按实际覆盖为准")

    return normalized, issues


# ----------------------------------------------------------------------
# 内置 HTTP 实现（docs/架构与逻辑.md §10）
# ----------------------------------------------------------------------
def _read_error_body(exc: urllib.error.HTTPError) -> str:
    """读取服务端错误体（受响应体上限保护），供错误码分类与异常详情使用。

    错误码分类对**完整**响应体解析（错误体较长时 error.code 可能在末尾，
    docs/架构与逻辑.md §8）；展示与 detail 只用前 200 个字符（调用方截断）。
    """
    try:
        raw = exc.read(_HTTP_BODY_MAX_BYTES + 1)
    except Exception:  # noqa: BLE001 - 读不出错误体就不带详情
        return ""
    return raw.decode("utf-8", errors="replace").strip()


def _error_code_in_body(text: str) -> int | None:
    """从响应体 JSON 里取 ``error.code``（鉴权/额度分类用）；取不到返回 None。"""
    try:
        obj = json.loads(text)
    except _JSON_DECODE_ERRORS:
        return None
    if not isinstance(obj, dict):
        return None
    err = obj.get("error")
    if not isinstance(err, dict):
        return None
    try:
        return int(err.get("code"))
    except (TypeError, ValueError):
        return None


def _error_kind_for_code(code: int | None) -> str:
    """按服务端 error.code 分类（docs/架构与逻辑.md §8）；未识别的码与速率限制码
    （1302/1305，瞬时）一律按 http 处理——只有鉴权类记 auth、欠费 / 用量上限 /
    套餐类记 quota（不重试、记“模型不可用”），其余都可恢复。"""
    if code is None:
        return "http"
    if code in _AUTH_ERROR_CODES:
        return "auth"
    if code in _QUOTA_ERROR_CODES:
        return "quota"
    return "http"


class HTTPSummaryRunner:
    """OpenAI 兼容 Chat Completions 的内置 ``summary_runner``（标准库 urllib）。

    协议（docs/架构与逻辑.md §10）：``__call__(job)`` 入参任务 dict，返回解析后的 dict；
    失败抛 ``SummaryRunnerError``，``kind`` 说明错误类别：

    - ``timeout``：超时 / 连接失败（瞬时网络问题，按 ``retries`` 指数退避重试）；
    - ``http``：HTTP 5xx（重试）；429 按响应体 error.code 区分——限流码（1302 / 1305，
      瞬时限流）、未识别码与无码按瞬时错误重试（与 5xx 同退避），欠费 / 用量类码
      （1113 等）走 ``quota`` 不重试；其余 4xx 属客户端错误，不重试；
    - ``auth``：401 / 403，或响应体 error.code 属鉴权类（1000、1001、1002、1003、1005），
      不重试，宿主应改走规则路径；
    - ``quota``：欠费 / 用量上限 / 套餐类——HTTP 200/4xx 响应体 error.code 属额度类
      （1113 欠费、1308 / 1310 / 1316–1321 用量上限、1309 / 1311 / 1314 / 1315 套餐类、
      1313 公平使用限频），不重试，宿主应记为模型不可用、改走规则路径；
      HTTP 429 既可能是速率限制（1302）也可能是欠费（1113），必须按响应体
      error.code 区分，不能只看状态码；
    - ``truncated``：``finish_reason == "length"`` 或 content 为空；
    - ``parse``：响应体或 content 不是合法 JSON 对象；
    - ``bad_response``：响应体超过 ``_HTTP_BODY_MAX_BYTES``（16 MB）读取上限
      （detail 带实际长度），或引擎侧判整批未覆盖时使用。

    ``truncated`` 与 ``parse`` 异常的 ``detail`` 属性带原始响应前 200 个字符、
    原始长度与 ``finish_reason``（拿得到就带），``str(exc)`` 把它压成一行——
    只用于诊断，不影响重试与降级判断（docs/架构与逻辑.md §8）。

    请求体固定带 ``model`` / ``messages`` / ``max_tokens`` / ``stream``，
    ``extra_body`` 的键平铺进请求体（不出现嵌套 ``extra_body``），且永不发送
    ``thinking`` 字段（智谱强制思考、开关无效，发了也是白花钱）。``api_key``
    只进 ``Authorization`` 头，不进任何日志、异常文本或 ``repr``。
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60,
        max_tokens: int = 4096,
        extra_body: dict | None = None,
        retries: int = 2,
        backoff: float = 1.5,
        sleep=time.sleep,
    ) -> None:
        self.base_url = str(base_url).rstrip("/")
        self.api_key = str(api_key)
        self.model = str(model)
        self.timeout = float(timeout)
        self.max_tokens = max(1, int(max_tokens))
        self.extra_body = dict(extra_body or {})
        self.retries = max(0, int(retries))
        self.backoff = float(backoff)
        self._sleep = sleep
        # 用量逐次累加；retries_used 记每次调用里实际用掉的重试次数
        self.usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "calls": 0,
            "retries_used": 0,
        }
        self.last_finish_reason = ""
        self.last_http_status = 0

    def __repr__(self) -> str:  # 不带 api_key
        return (
            f"HTTPSummaryRunner(base_url={self.base_url!r}, model={self.model!r}, "
            f"timeout={self.timeout}, max_tokens={self.max_tokens}, retries={self.retries})"
        )

    def _build_payload(self, request: dict) -> dict:
        user = request.get("user")
        if not isinstance(user, str):
            # 契约上 user 已是序列化好的字符串；容忍宿主传 dict，当场序列化
            user = json.dumps(user, ensure_ascii=False, sort_keys=True, separators=(",", ":")) if isinstance(user, dict) else str(user or "")
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": str(request.get("system") or "")},
                {"role": "user", "content": user},  # 原样发送，不再包一层
            ],
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        extra = dict(self.extra_body or {})
        extra.pop("thinking", None)  # 该 runner 的硬约定：不发送 thinking
        payload.update(extra)  # 平铺进请求体
        return payload

    def _accumulate_usage(self, data: dict) -> None:
        usage = data.get("usage")
        if not isinstance(usage, dict):
            usage = {}
        details = usage.get("completion_tokens_details")
        if not isinstance(details, dict):
            details = {}
        self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        self.usage["reasoning_tokens"] += int(details.get("reasoning_tokens") or 0)
        self.usage["calls"] += 1

    def __call__(self, job: dict) -> dict:
        request = job.get("request") or {} if isinstance(job, dict) else {}
        if not isinstance(request, dict):
            request = {}
        payload = self._build_payload(request)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        attempts = 0
        while True:
            attempts += 1
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self.last_http_status = int(getattr(resp, "status", 0) or resp.getcode() or 0)
                    body = resp.read(_HTTP_BODY_MAX_BYTES + 1)
            except urllib.error.HTTPError as exc:
                # HTTPError 是 URLError 的子类，必须先接
                self.last_http_status = int(exc.code)
                err_body = _read_error_body(exc)
                detail = err_body[:200]
                if exc.code in (401, 403):
                    raise SummaryRunnerError("auth", f"鉴权失败（HTTP {exc.code}）{detail}") from exc
                # 4xx 响应体里带 error 对象时按错误码分类（docs/架构与逻辑.md §8：欠费/用量上限
                # 通常是 HTTP 4xx + body.error.code=1113/1310 等，记为 quota 不重试）——对完整
                # 响应体解析（截断只用于展示与 detail），错误体较长时错误码在末尾也能识别。
                # 429 按响应体 error.code 区分欠费与限流：限流码（1302/1305）、未识别码与无码
                # 的 kind 是 http，落到下方与 5xx 同口径的重试路径
                if 400 <= exc.code < 500:
                    kind = _error_kind_for_code(_error_code_in_body(err_body))
                    if kind != "http":
                        raise SummaryRunnerError(kind, f"服务端错误（HTTP {exc.code}，code 分类 {kind}）{detail}") from exc
                if (exc.code >= 500 or exc.code == 429) and attempts <= self.retries:
                    self.usage["retries_used"] += 1
                    self._sleep(self.backoff**attempts)  # 第 1 次重试等 backoff，之后指数翻倍
                    continue
                raise SummaryRunnerError("http", f"HTTP {exc.code}{detail}") from exc
            except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError) as exc:
                # 超时与连接失败同属瞬时网络问题（docs/架构与逻辑.md §8），归入 timeout 一类
                self.last_http_status = 0
                if attempts <= self.retries:
                    self.usage["retries_used"] += 1
                    self._sleep(self.backoff**attempts)
                    continue
                raise SummaryRunnerError("timeout", f"网络错误：{exc}") from exc
            if len(body) > _HTTP_BODY_MAX_BYTES:
                # 响应体超过读取上限：按 bad_response 处理，不把超大响应体读进内存
                raise SummaryRunnerError(
                    "bad_response",
                    f"响应体超过大小上限（{_HTTP_BODY_MAX_BYTES} 字节）",
                    detail=(
                        f"HTTP 状态={self.last_http_status}，响应体长度={len(body)}，"
                        f"上限={_HTTP_BODY_MAX_BYTES}"
                    ),
                )

            try:
                body_text = body.decode("utf-8", errors="replace")
                data_obj = json.loads(body_text)
            except _JSON_DECODE_ERRORS:
                raise SummaryRunnerError(
                    "parse",
                    "HTTP 响应体不是合法 JSON",
                    detail=(
                        f"HTTP 状态={self.last_http_status}，原始长度={len(body_text)}，"
                        f"前 200 字符：{_one_line_snippet(body_text)}"
                    ),
                ) from None
            if not isinstance(data_obj, dict):
                raise SummaryRunnerError(
                    "parse",
                    "HTTP 响应体不是 JSON 对象",
                    detail=(
                        f"HTTP 状态={self.last_http_status}，原始长度={len(body_text)}，"
                        f"前 200 字符：{_one_line_snippet(body_text)}"
                    ),
                )
            # HTTP 200 但响应体带 error 对象（docs/架构与逻辑.md §8）：按错误码分类；
            # 速率限制码（1302/1305，瞬时限流）与 429 同口径——退避重试，重试用尽抛
            # http；auth / quota 照旧直接抛出不重试。此分支发生在下方 usage 记账之前，
            # continue 不会留下半截账（成功响应统一先记账再验内容）
            err = data_obj.get("error")
            if isinstance(err, dict):
                try:
                    err_code = int(err.get("code"))
                except (TypeError, ValueError):
                    err_code = None
                kind = _error_kind_for_code(err_code)
                if err_code is not None and err_code in _RATE_LIMIT_ERROR_CODES and attempts <= self.retries:
                    self.usage["retries_used"] += 1
                    self._sleep(self.backoff**attempts)  # 与 429/5xx 同退避：第 1 次等 backoff，之后指数翻倍
                    continue
                raise SummaryRunnerError(
                    kind,
                    f"服务端返回错误（code={err.get('code')}）",
                )
            # token 已花掉，先记账再验内容
            self._accumulate_usage(data_obj)

            choices = data_obj.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise SummaryRunnerError("parse", "响应缺少 choices")
            choice = choices[0]
            finish = str(choice.get("finish_reason") or "")
            self.last_finish_reason = finish
            message = choice.get("message")
            if not isinstance(message, dict):
                message = {}
            content = message.get("content")
            if finish == "length" or not isinstance(content, str) or not content.strip():
                raise SummaryRunnerError(
                    "truncated",
                    f"输出被截断或为空（finish_reason={finish or 'none'}）",
                    detail=(
                        f"finish_reason={finish or 'none'}，"
                        f"原始长度={len(content) if isinstance(content, str) else 0}"
                    ),
                )
            try:
                return parse_summary_response(content)
            except SummaryRunnerError as exc:
                # 解析失败的诊断线索补上 finish_reason（拿得到就带，docs/架构与逻辑.md §8）
                if finish and "finish_reason" not in exc.detail:
                    exc.detail = f"{exc.detail}，finish_reason={finish}" if exc.detail else f"finish_reason={finish}"
                raise
