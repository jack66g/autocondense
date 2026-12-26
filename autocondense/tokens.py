"""Token 估算工具。

估算规则（对应 docs/架构与逻辑.md §16）：
CJK 汉字每个算 1 token，其余字符每个算 0.25 token，向上取整。
只做估算与相对比较，不追求与具体分词器完全一致。
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable

# CJK 统一表意文字范围（含扩展 A、兼容表意文字）
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def estimate_tokens(
    text: Any,
    cjk: float | None = None,
    ascii: float | None = None,
) -> int:
    """估算一段文本的 token 数。

    默认 CJK 字符 × 1 + 其他字符 × 0.25（向后兼容）；可按模型配置传入
    ``cjk`` / ``ascii`` 系数（如 OpenAI 0.63/0.17、DeepSeek 0.6/0.3）。
    向上取整；空文本返回 0。
    """
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    cjk_count = count_cjk_chars(text)
    other = len(text) - cjk_count
    cjk_ratio = 1.0 if cjk is None else float(cjk)
    ascii_ratio = 0.25 if ascii is None else float(ascii)
    return int(math.ceil(cjk_count * cjk_ratio + other * ascii_ratio))


def count_cjk_chars(text: Any) -> int:
    """统计文本中的 CJK 字符数。

    估算口径是逐字符线性可加的（``estimate_tokens`` = ceil(ΣCJK×cjk系数 +
    Σ其他×ascii系数)），调用方可以先按行/条目统计字符数，再 O(1) 地组合出
    任意子集的精确估算，避免整篇文本反复重估。
    """
    if text is None:
        return 0
    if not isinstance(text, str):
        text = str(text)
    if not text:
        return 0
    return len(_CJK_RE.findall(text))


def estimate_message_tokens(
    message: dict,
    cjk: float | None = None,
    ascii: float | None = None,
) -> int:
    """估算单条规范化消息的 token 数（只统计文本内容）。"""
    from .formats import message_full_text

    return estimate_tokens(message_full_text(message), cjk=cjk, ascii=ascii)


def estimate_messages_tokens(
    messages: Iterable[dict],
    cjk: float | None = None,
    ascii: float | None = None,
) -> int:
    """估算一组规范化消息的总 token 数。"""
    total = 0
    for msg in messages:
        total += estimate_message_tokens(msg, cjk=cjk, ascii=ascii)
    return total
