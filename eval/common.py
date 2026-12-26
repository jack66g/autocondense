"""回放评测架公共工具：token 估算、消息文本提取与确定性序列化。

只依赖标准库。token 估算规则对齐 ``autocondense.tokens``
（docs/架构与逻辑.md §16）：CJK 字符每个 1 token，其余字符每个 0.25 token，
向上取整。
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Iterable

# CJK 统一表意文字范围（含扩展 A、兼容表意文字），与 autocondense.tokens 一致。
_CJK_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
)


def display_path(path: Any, home: str | None = None) -> str:
    """本机绝对路径的显示脱敏：把用户目录前缀替换成 ``~``，其余路径原样返回。

    仓库公开，报告与 JSON 里不允许出现含本机用户名的绝对路径；Windows 反斜杠
    统一按正斜杠比较（大小写不敏感，兼容盘符大小写差异）。``home`` 仅供测试注入。
    """
    text = str(path or "")
    if not text:
        return ""
    home_text = str(home) if home is not None else os.path.expanduser("~")
    home_norm = home_text.replace("\\", "/").rstrip("/") if home_text else ""
    norm = text.replace("\\", "/")
    if not home_norm:
        return text
    if norm.lower() == home_norm.lower():
        return "~"
    prefix = home_norm.lower() + "/"
    if norm.lower().startswith(prefix):
        return "~" + norm[len(home_norm):]
    return text


def scrub_text(text: Any, home: str | None = None) -> str:
    """自由文本（错误消息 / 堆栈）脱敏：把其中所有「用户目录」前缀替换成 ``~``。

    与 :func:`display_path` 的分工：``display_path`` 处理**单个路径字段**（非前缀
    路径原样返回）；``scrub_text`` 处理**任意长度的自由文本**——堆栈与错误消息里
    可能内嵌多个本机绝对路径，统一把用户目录前缀（``C:\\Users\\<用户名>``，正斜杠 /
    反斜杠两种写法、盘符与用户名大小写不敏感）替换成 ``~``，其后紧跟的分隔符归一为
    ``/``，其余内容原样保留。替换幂等（``~`` 不会再被命中）。``home`` 仅供测试注入。
    """
    value = str(text or "")
    if not value:
        return ""
    home_text = str(home) if home is not None else os.path.expanduser("~")
    home_norm = home_text.replace("\\", "/").rstrip("/") if home_text else ""
    if not home_norm:
        return value
    # 主目录的每段之间允许 \ 或 /，整体大小写不敏感（堆栈里盘符/用户名大小写不定）；
    # 末尾负向断言保证「更长的同前缀名字」（如 home 是 …\demo 时出现 …\demo2）不被
    # 误当 home 前缀，与 display_path 的前缀边界口径一致；随后的分隔符并入匹配，
    # 归一成 ~/（不产生 ~\ 或 ~// 之类的重复分隔）。
    pattern = re.compile(
        r"[\\/]+".join(re.escape(part) for part in home_norm.split("/"))
        + r"(?![0-9A-Za-z_-])([\\/]+)?",
        re.IGNORECASE,
    )

    def _sub(match: "re.Match[str]") -> str:
        return "~/" if match.group(1) else "~"

    return pattern.sub(_sub, value)


def is_cjk(ch: str) -> bool:
    """判断单个字符是否属于 CJK 表意文字。"""
    code = ord(ch)
    for lo, hi in _CJK_RANGES:
        if lo <= code <= hi:
            return True
    return False


def estimate_tokens(text: Any) -> int:
    """估算一段文本的 token 数：CJK×1 + 其他×0.25，向上取整。"""
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    cjk = 0
    for ch in text:
        if is_cjk(ch):
            cjk += 1
    other = len(text) - cjk
    return int(-(-(cjk * 1.0 + other * 0.25) // 1))


def _json_or_str(value: Any) -> str:
    """把任意对象转成稳定的文本表示。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(value)


def _blocks_text(blocks: Any) -> list[str]:
    """提取消息 content 块列表中的全部可读文本（含推理与工具块）。"""
    parts: list[str] = []
    if blocks is None:
        return parts
    if isinstance(blocks, str):
        return [blocks]
    if isinstance(blocks, dict):
        blocks = [blocks]
    if not isinstance(blocks, list):
        return [str(blocks)]
    for block in blocks:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        btype = block.get("type")
        if btype in ("text", "input_text", "output_text"):
            text = block.get("text", block.get("content", ""))
            if text:
                parts.append(str(text))
        elif btype in ("reasoning", "thinking"):
            text = block.get("text", block.get("thinking", ""))
            if text:
                parts.append(str(text))
        elif btype in ("tool_call", "tool_use"):
            name = block.get("name", "")
            args = block.get("arguments", block.get("input", {}))
            parts.append(f"{name}({_json_or_str(args)})")
        elif btype in ("tool_result",):
            content = block.get("content", "")
            if isinstance(content, (dict, list)):
                parts.append(_content_to_text(content))
            elif content:
                parts.append(str(content))
        elif btype == "image":
            # 图像块不贡献可搜索文本。
            continue
        elif "raw" in block:
            parts.append(_json_or_str(block.get("raw")))
        elif "text" in block:
            parts.append(str(block.get("text") or ""))
        elif "content" in block:
            parts.append(_content_to_text(block.get("content")))
    return [p for p in parts if p]


def _content_to_text(content: Any) -> str:
    """把 content（字符串/块列表/对象）转成纯文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict):
                texts.extend(_blocks_text([part]))
            elif part is not None:
                texts.append(_json_or_str(part))
        return "".join(texts)
    if isinstance(content, dict):
        return _json_or_str(content)
    return str(content)


def message_text(message: Any) -> str:
    """返回一条消息的全部可读文本，供 token 估算与探针字面匹配。

    兼容三种形态：
    - OpenAI chat：role/content(str 或 list)/tool_calls/tool_call_id；
    - ZCode 原始模型 IO：assistant 带 content 块列表 + toolCalls；
    - 规范化消息：role/content(块列表)。
    """
    if not isinstance(message, dict):
        return str(message)
    parts: list[str] = []
    content = message.get("content")
    if isinstance(content, str):
        if content:
            parts.append(content)
    elif content is not None:
        parts.extend(_blocks_text(content))
    # OpenAI 风格 tool_calls
    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name") or tc.get("name") or ""
        args = fn.get("arguments")
        if args is None:
            args = tc.get("arguments")
        parts.append(f"{name}({_json_or_str(args)})")
    # ZCode 原始格式 toolCalls
    for tc in message.get("toolCalls") or []:
        if not isinstance(tc, dict):
            continue
        parts.append(f"{tc.get('name', '')}({_json_or_str(tc.get('input', {}))})")
    # 兼容显式 reasoning 字段
    reasoning = message.get("reasoning_content")
    if reasoning:
        parts.append(str(reasoning))
    # tool 消息的 name 不算内容，避免探针误命中工具名。
    return "\n".join(p for p in parts if p != "")


def messages_to_text(messages: Iterable[Any]) -> str:
    """把消息列表拼成用于 token 估算与探针匹配的文本。"""
    chunks = [message_text(m) for m in (messages or [])]
    return "\n".join(c for c in chunks if c != "")


def estimate_messages_tokens(messages: Iterable[Any]) -> int:
    """估算一组消息的 token 总数。"""
    return estimate_tokens(messages_to_text(messages))


def serialize_message(message: Any) -> str:
    """确定性序列化单条消息（键顺序固定、无多余空白）。"""
    return json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def serialize_messages(messages: Iterable[Any]) -> list[str]:
    """逐条确定性序列化消息列表（用于前缀稳定率比较）。"""
    return [serialize_message(m) for m in (messages or [])]


def is_prefix_messages(prev_messages: Iterable[Any], curr_messages: Iterable[Any]) -> bool:
    """判断前一序列化消息列表是否为后一列表的前缀。"""
    prev = serialize_messages(prev_messages)
    curr = serialize_messages(curr_messages)
    if len(prev) > len(curr):
        return False
    return curr[: len(prev)] == prev


def percentile(values: Iterable[float], q: float) -> float:
    """线性插值百分位数（q 取 0~1）；空列表返回 0.0。"""
    data = sorted(float(v) for v in values)
    if not data:
        return 0.0
    if len(data) == 1:
        return data[0]
    q = min(1.0, max(0.0, float(q)))
    pos = q * (len(data) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(data) - 1)
    frac = pos - lo
    return data[lo] * (1.0 - frac) + data[hi] * frac


def mean(values: Iterable[float]) -> float:
    """算术平均；空列表返回 0.0。"""
    data = [float(v) for v in values]
    return sum(data) / len(data) if data else 0.0
