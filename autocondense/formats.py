"""消息格式转换：OpenAI chat ↔ 内部规范化表示 ↔ Anthropic messages。

内部规范化表示是一个与厂商无关的消息列表，每条消息形如::

    {"role": "system" | "user" | "assistant" | "tool",
     "content": [block, ...]}

支持的规范化内容块：

- ``{"type": "text", "text": str}``
- ``{"type": "reasoning", "text": str, "signature": str(可选)}``
- ``{"type": "tool_call", "id": str, "name": str, "arguments": dict|list|str}``
- ``{"type": "tool_result", "tool_call_id": str, "name": str|None,
   "content": str, "is_error": bool}``
- ``{"type": "other", "fmt": str, "raw": Any}``（不认识的块原样保留，便于定位）

转换约束：
- 工具调用与工具结果保持配对；Anthropic 的 tool_result 位于 user 消息中，
  规范化时会拆成独立的 ``role="tool"`` 消息，导出 Anthropic 时再合并回
  user 消息的 content blocks（tool_use 后紧跟 tool_result）。
- Anthropic 顶层 system 不在 messages 里，因此导出 Anthropic 时丢弃
  ``role="system"`` 的规范化消息；OpenAI 则原样保留 system 消息。
"""
from __future__ import annotations

import copy
import json
from typing import Any, Iterable

FMT_OPENAI = "openai"
FMT_ANTHROPIC = "anthropic"
FMT_GEMINI = "gemini"
FMT_OPENAI_RESPONSES = "openai_responses"

_FMT_ALIASES = {
    "openai": FMT_OPENAI,
    "openai_chat": FMT_OPENAI,
    "openai-chat": FMT_OPENAI,
    "chat": FMT_OPENAI,
    "chat_completions": FMT_OPENAI,
    "anthropic": FMT_ANTHROPIC,
    "anthropic_messages": FMT_ANTHROPIC,
    "anthropic-messages": FMT_ANTHROPIC,
    "messages": FMT_ANTHROPIC,
    "gemini": FMT_GEMINI,
    "gemini_generate_content": FMT_GEMINI,
    "gemini-generate-content": FMT_GEMINI,
    "generate_content": FMT_GEMINI,
    "openai_responses": FMT_OPENAI_RESPONSES,
    "openai-responses": FMT_OPENAI_RESPONSES,
    "responses": FMT_OPENAI_RESPONSES,
}


def normalize_fmt(fmt: str | None) -> str:
    """规范化格式名（支持 4 种规范格式与常见别名），非法值抛 ValueError。"""
    if fmt is not None and not isinstance(fmt, str):
        raise ValueError(f"不支持的消息格式: {fmt!r}（支持 openai / anthropic / gemini / openai_responses 及别名）")
    raw = (fmt or FMT_OPENAI).strip().lower()
    if raw in _FMT_ALIASES:
        return _FMT_ALIASES[raw]
    raise ValueError(f"不支持的消息格式: {fmt!r}（支持 openai / anthropic / gemini / openai_responses 及别名）")


# ---------------------------------------------------------------------------
# 规范化消息构造与读取
# ---------------------------------------------------------------------------

def make_message(role: str, blocks: list[dict]) -> dict:
    """构造一条规范化消息。"""
    return {"role": role, "content": blocks}


def text_block(text: Any) -> dict:
    """构造文本块。"""
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    return {"type": "text", "text": text}


def make_user_message(text: str) -> dict:
    """构造一条只含文本的 user 消息。"""
    return make_message("user", [text_block(text)])


def make_system_message(text: str) -> dict:
    """构造一条只含文本的 system 消息。"""
    return make_message("system", [text_block(text)])


def make_assistant_message(text: str) -> dict:
    """构造一条只含文本的 assistant 消息。"""
    return make_message("assistant", [text_block(text)])


def content_text(blocks: Iterable[dict]) -> str:
    """拼接消息中所有 ``text`` 块的文本（不含工具/推理块）。"""
    parts: list[str] = []
    for block in blocks:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def message_text(message: dict) -> str:
    """返回一条规范化消息的“纯对话文本”（只含 text 块）。"""
    return content_text(message.get("content", []) or [])


def message_full_text(message: dict) -> str:
    """返回一条规范化消息的全部可读文本（供估算、摘要、回取使用）。"""
    parts: list[str] = []
    for block in message.get("content", []) or []:
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        btype = block.get("type")
        if btype == "text":
            parts.append(str(block.get("text", "")))
        elif btype == "reasoning":
            parts.append(str(block.get("text", "")))
        elif btype == "tool_call":
            parts.append(f"{block.get('name', '')}({_arguments_to_json(block.get('arguments'))})")
        elif btype == "tool_result":
            parts.append(str(block.get("content", "")))
        elif btype == "other":
            raw = block.get("raw")
            if isinstance(raw, str):
                parts.append(raw)
            else:
                try:
                    parts.append(json.dumps(raw, ensure_ascii=False, sort_keys=True))
                except (TypeError, ValueError):
                    parts.append(str(raw))
        else:
            parts.append(str(block.get("text", "")))
    return "\n".join(p for p in parts if p != "")


def _argument_obj(arguments: Any) -> Any:
    """把工具参数规范化为 Python 对象（能解析的 JSON 字符串解析成对象）。"""
    if arguments is None:
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (ValueError, TypeError):
            return arguments
        return parsed
    return arguments


def _arguments_to_json(arguments: Any) -> str:
    """把工具参数序列化为 JSON 字符串（用于 OpenAI tool_calls）。"""
    if isinstance(arguments, str):
        return arguments
    try:
        return json.dumps(arguments if arguments is not None else {}, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return json.dumps(str(arguments), ensure_ascii=False)


def _arguments_to_input(arguments: Any) -> dict:
    """把工具参数规范化为 Anthropic tool_use 的 input（必须是 dict）。"""
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
        return {"raw": arguments}
    if arguments is None:
        return {}
    if isinstance(arguments, list):
        return {"arguments": arguments}
    return {"value": arguments}


def _content_to_text(content: Any) -> str:
    """把工具结果的内容统一转成文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                texts.append(str(part.get("text", "")))
            elif part is not None:
                try:
                    texts.append(json.dumps(part, ensure_ascii=False, sort_keys=True))
                except (TypeError, ValueError):
                    texts.append(str(part))
        return "".join(texts)
    if isinstance(content, dict):
        try:
            return json.dumps(content, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(content)
    return str(content)


# ---------------------------------------------------------------------------
# OpenAI → 规范化
# ---------------------------------------------------------------------------

def _openai_blocks_from_content(content: Any, *, role: str) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [text_block(content)] if content != "" or role != "assistant" else []
    if isinstance(content, list):
        blocks: list[dict] = []
        for part in content:
            if isinstance(part, str):
                blocks.append(text_block(part))
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text"):
                    blocks.append(text_block(part.get("text", "")))
                elif ptype in ("reasoning", "thinking"):
                    blocks.append({"type": "reasoning", "text": str(part.get("text", part.get("thinking", "")))})
                else:
                    blocks.append({"type": "other", "fmt": FMT_OPENAI, "raw": copy.deepcopy(part)})
            else:
                blocks.append(text_block(str(part)))
        return blocks
    return [text_block(content)]


def openai_to_canonical(messages: Iterable[dict]) -> list[dict]:
    """OpenAI chat 消息列表 → 规范化消息列表。"""
    result: list[dict] = []
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "user").strip().lower()
        if role in ("system", "developer"):
            blocks = _openai_blocks_from_content(raw.get("content"), role="system")
            if not blocks:
                blocks = [text_block("")]
            result.append(make_message("system", blocks))
        elif role == "user":
            blocks = _openai_blocks_from_content(raw.get("content"), role="user")
            if not blocks:
                blocks = [text_block("")]
            result.append(make_message("user", blocks))
        elif role == "assistant":
            blocks: list[dict] = []
            reasoning = raw.get("reasoning_content")
            if reasoning is None:
                reasoning = raw.get("reasoning")
            if reasoning:
                blocks.append({"type": "reasoning", "text": str(reasoning)})
            content = raw.get("content")
            blocks.extend(_openai_blocks_from_content(content, role="assistant"))
            for tc in raw.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                call_id = str(tc.get("id") or "")
                name = str(fn.get("name") or tc.get("name") or "")
                arguments = fn.get("arguments")
                if arguments is None:
                    arguments = tc.get("arguments")
                blocks.append(
                    {
                        "type": "tool_call",
                        "id": call_id,
                        "name": name,
                        "arguments": _argument_obj(arguments),
                    }
                )
            if not blocks:
                blocks = [text_block("")]
            result.append(make_message("assistant", blocks))
        elif role in ("tool", "function"):
            if role == "function":
                call_id = str(raw.get("tool_call_id") or raw.get("id") or "")
                name = raw.get("name")
            else:
                call_id = str(raw.get("tool_call_id") or raw.get("id") or "")
                name = raw.get("name")
            block = {
                "type": "tool_result",
                "tool_call_id": call_id,
                "name": str(name) if name is not None else None,
                "content": _content_to_text(raw.get("content")),
                "is_error": bool(raw.get("is_error", False)),
            }
            result.append(make_message("tool", [block]))
        else:
            blocks = _openai_blocks_from_content(raw.get("content"), role="user")
            if not blocks:
                blocks = [text_block("")]
            result.append(make_message("other", blocks))
    return result


# ---------------------------------------------------------------------------
# Anthropic → 规范化
# ---------------------------------------------------------------------------

def _anthropic_block_to_canonical(block: Any) -> dict:
    if isinstance(block, str):
        return text_block(block)
    if not isinstance(block, dict):
        return text_block(str(block))
    btype = block.get("type")
    if btype == "text":
        return text_block(block.get("text", ""))
    if btype == "thinking":
        out = {"type": "reasoning", "text": str(block.get("thinking", block.get("text", "")))}
        if "signature" in block:
            out["signature"] = block.get("signature")
        return out
    if btype == "tool_use":
        return {
            "type": "tool_call",
            "id": str(block.get("id") or ""),
            "name": str(block.get("name") or ""),
            "arguments": _argument_obj(block.get("input")),
        }
    if btype == "tool_result":
        return {
            "type": "tool_result",
            "tool_call_id": str(block.get("tool_use_id") or block.get("tool_call_id") or ""),
            "name": block.get("name") if block.get("name") is None else str(block.get("name")),
            "content": _content_to_text(block.get("content")),
            "is_error": bool(block.get("is_error", False)),
        }
    return {"type": "other", "fmt": FMT_ANTHROPIC, "raw": copy.deepcopy(block)}


def anthropic_to_canonical(messages: Iterable[dict]) -> list[dict]:
    """Anthropic messages 消息列表 → 规范化消息列表。"""
    result: list[dict] = []
    call_names: dict[str, str] = {}
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "user").strip().lower()
        content = raw.get("content")
        if role == "system":
            blocks = _openai_blocks_from_content(content, role="system") if not isinstance(content, list) else [
                _anthropic_block_to_canonical(b) for b in content
            ]
            if not blocks:
                blocks = [text_block("")]
            result.append(make_message("system", blocks))
            continue
        if role == "assistant":
            if isinstance(content, str):
                blocks = [text_block(content)] if content != "" else [text_block("")]
            elif isinstance(content, list):
                blocks = [_anthropic_block_to_canonical(b) for b in content]
                if not blocks:
                    blocks = [text_block("")]
            else:
                blocks = [text_block("")]
            for block in blocks:
                if block.get("type") == "tool_call":
                    call_names[str(block.get("id") or "")] = str(block.get("name") or "")
            result.append(make_message("assistant", blocks))
            continue
        # user（含 tool_result 块）
        if isinstance(content, str):
            result.append(make_message("user", [text_block(content)]))
            continue
        if not isinstance(content, list):
            result.append(make_message("user", [text_block("")]))
            continue
        pending: list[dict] = []
        for raw_block in content:
            block = _anthropic_block_to_canonical(raw_block)
            if block.get("type") == "tool_result":
                if pending:
                    result.append(make_message("user", pending))
                    pending = []
                if block.get("name") is None:
                    block["name"] = call_names.get(str(block.get("tool_call_id") or ""))
                result.append(make_message("tool", [block]))
            else:
                pending.append(block)
        if pending:
            result.append(make_message("user", pending))
    return result


# ---------------------------------------------------------------------------
# 规范化 → OpenAI / Anthropic
# ---------------------------------------------------------------------------

def _canonical_other_to_openai_part(block: dict) -> Any:
    if block.get("fmt") == FMT_OPENAI:
        return copy.deepcopy(block.get("raw"))
    raw = block.get("raw")
    if isinstance(raw, dict) and raw.get("type") == "image":
        source = raw.get("source") or {}
        if source.get("type") == "base64":
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"},
            }
    return {"type": "text", "text": str(raw)}


def canonical_to_openai(messages: Iterable[dict]) -> list[dict]:
    """规范化消息列表 → OpenAI chat 消息列表。"""
    result: list[dict] = []
    for msg in messages or []:
        role = msg.get("role")
        blocks = msg.get("content", []) or []
        if role == "system":
            texts = content_text(blocks)
            if not any(b.get("type") == "text" for b in blocks):
                texts = ""
            result.append({"role": "system", "content": texts})
        elif role == "user":
            # 若 user 消息里混有 tool_result，先转成 tool 消息
            tool_blocks = [b for b in blocks if b.get("type") == "tool_result"]
            other_blocks = [b for b in blocks if b.get("type") != "tool_result"]
            for tb in tool_blocks:
                result.append(_tool_result_to_openai_message(tb))
            if tool_blocks and not other_blocks:
                continue
            content_parts: list[Any] = []
            has_non_text = False
            for b in other_blocks:
                btype = b.get("type")
                if btype == "text":
                    content_parts.append(text_block(b.get("text", "")))
                elif btype == "other":
                    part = _canonical_other_to_openai_part(b)
                    content_parts.append(part)
                    has_non_text = True
                elif btype == "reasoning":
                    content_parts.append(text_block(b.get("text", "")))
                else:
                    content_parts.append(text_block(str(b.get("text", ""))))
            if not has_non_text:
                text_blocks = [b for b in other_blocks if b.get("type") in ("text", "reasoning")]
                if len(text_blocks) <= 1:
                    text = "".join(str(b.get("text", "")) for b in text_blocks)
                    result.append({"role": "user", "content": text})
                else:
                    result.append(
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": str(b.get("text", ""))} for b in text_blocks],
                        }
                    )
            else:
                result.append({"role": "user", "content": content_parts})
        elif role == "assistant":
            reasoning_parts: list[str] = []
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            non_text_parts: list[Any] = []
            for b in blocks:
                btype = b.get("type")
                if btype == "reasoning":
                    reasoning_parts.append(str(b.get("text", "")))
                elif btype == "text":
                    text_parts.append(str(b.get("text", "")))
                elif btype == "tool_call":
                    tool_calls.append(
                        {
                            "id": str(b.get("id") or ""),
                            "type": "function",
                            "function": {
                                "name": str(b.get("name") or ""),
                                "arguments": _arguments_to_json(b.get("arguments")),
                            },
                        }
                    )
                elif btype == "other":
                    non_text_parts.append(_canonical_other_to_openai_part(b))
                else:
                    text_parts.append(str(b.get("text", "")))
            if non_text_parts:
                content: Any = [{"type": "text", "text": t} for t in text_parts] + non_text_parts
            elif len(text_parts) > 1:
                content = [{"type": "text", "text": t} for t in text_parts]
            else:
                text = "".join(text_parts)
                content = text if (text != "" or not tool_calls) else None
            out: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning_parts:
                out["reasoning_content"] = "".join(reasoning_parts)
            if tool_calls:
                out["tool_calls"] = tool_calls
            result.append(out)
        elif role == "tool":
            for b in blocks:
                if b.get("type") == "tool_result":
                    result.append(_tool_result_to_openai_message(b))
        else:
            text = content_text(blocks)
            result.append({"role": "user", "content": text})
    return result


def _tool_result_to_openai_message(block: dict) -> dict:
    out: dict[str, Any] = {
        "role": "tool",
        "tool_call_id": str(block.get("tool_call_id") or ""),
        "content": str(block.get("content", "")),
    }
    name = block.get("name")
    if name:
        out["name"] = str(name)
    if block.get("is_error"):
        out["is_error"] = True
    return out


def canonical_to_anthropic(messages: Iterable[dict]) -> list[dict]:
    """规范化消息列表 → Anthropic messages 消息列表。

    - 顶层 system 不在 messages 里，``role="system"`` 不输出。
    - 连续的 ``role="tool"`` 规范化消息合并进同一条 user 消息的 content blocks。
    - 文本块统一输出为 block list（Anthropic API 接受）。
    """
    result: list[dict] = []
    pending_tool_blocks: list[dict] = []

    def flush_tool_blocks() -> None:
        if pending_tool_blocks:
            result.append({"role": "user", "content": list(pending_tool_blocks)})
            pending_tool_blocks.clear()

    for msg in messages or []:
        role = msg.get("role")
        blocks = msg.get("content", []) or []
        if role == "system":
            # Anthropic 顶层 system 不进 messages
            continue
        if role == "tool":
            for b in blocks:
                if b.get("type") == "tool_result":
                    pending_tool_blocks.append(_tool_result_to_anthropic_block(b))
            continue
        if role == "user":
            flush_tool_blocks()
            out_blocks: list[dict] = []
            for b in blocks:
                btype = b.get("type")
                if btype == "text":
                    out_blocks.append({"type": "text", "text": str(b.get("text", ""))})
                elif btype == "tool_result":
                    out_blocks.append(_tool_result_to_anthropic_block(b))
                elif btype == "reasoning":
                    block = {"type": "thinking", "thinking": str(b.get("text", ""))}
                    if "signature" in b:
                        block["signature"] = b["signature"]
                    out_blocks.append(block)
                elif btype == "other":
                    out_blocks.append(_canonical_other_to_anthropic_block(b))
                else:
                    out_blocks.append({"type": "text", "text": str(b.get("text", ""))})
            if not out_blocks:
                out_blocks = [{"type": "text", "text": ""}]
            result.append({"role": "user", "content": out_blocks})
            continue
        if role == "assistant":
            flush_tool_blocks()
            out_blocks = []
            for b in blocks:
                btype = b.get("type")
                if btype == "text":
                    out_blocks.append({"type": "text", "text": str(b.get("text", ""))})
                elif btype == "reasoning":
                    block = {"type": "thinking", "thinking": str(b.get("text", ""))}
                    if "signature" in b:
                        block["signature"] = b["signature"]
                    out_blocks.append(block)
                elif btype == "tool_call":
                    out_blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(b.get("id") or ""),
                            "name": str(b.get("name") or ""),
                            "input": _arguments_to_input(b.get("arguments")),
                        }
                    )
                elif btype == "other":
                    out_blocks.append(_canonical_other_to_anthropic_block(b))
                else:
                    out_blocks.append({"type": "text", "text": str(b.get("text", ""))})
            if not out_blocks:
                out_blocks = [{"type": "text", "text": ""}]
            result.append({"role": "assistant", "content": out_blocks})
            continue
        # other 角色按 user 文本处理
        flush_tool_blocks()
        result.append({"role": "user", "content": [text_block(content_text(blocks))]})
    flush_tool_blocks()
    return result


def _tool_result_to_anthropic_block(block: dict) -> dict:
    out: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": str(block.get("tool_call_id") or ""),
        "content": str(block.get("content", "")),
    }
    if block.get("is_error"):
        out["is_error"] = True
    return out


def _canonical_other_to_anthropic_block(block: dict) -> dict:
    if block.get("fmt") == FMT_ANTHROPIC:
        raw = block.get("raw")
        if isinstance(raw, dict):
            return copy.deepcopy(raw)
    return {"type": "text", "text": str(block.get("raw"))}


# ---------------------------------------------------------------------------
# Gemini generateContent（contents / parts）
# ---------------------------------------------------------------------------

def _gemini_response_to_text(response: Any) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, (dict, list)):
        try:
            return json.dumps(response, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return str(response)
    return str(response)


def _gemini_part_to_canonical(part: Any) -> dict:
    if isinstance(part, str):
        return text_block(part)
    if not isinstance(part, dict):
        return text_block(str(part))
    known_keys = {
        "text", "thought", "thoughtSignature", "functionCall", "functionResponse",
        "inlineData", "fileData", "executableCode", "codeExecutionResult",
    }
    part_extra = {k: copy.deepcopy(v) for k, v in part.items() if k not in known_keys}
    if "functionCall" in part and isinstance(part.get("functionCall"), dict):
        fc = part["functionCall"]
        block: dict = {
            "type": "tool_call",
            "id": str(fc.get("id") or ""),
            "name": str(fc.get("name") or ""),
            "arguments": _argument_obj(fc.get("args") if "args" in fc else {}),
        }
        fc_extra = {k: copy.deepcopy(v) for k, v in fc.items() if k not in ("id", "name", "args")}
        if fc_extra:
            block["gemini_fc_extra"] = fc_extra
        if "thoughtSignature" in part:
            block["thought_signature"] = copy.deepcopy(part.get("thoughtSignature"))
        if part_extra:
            block["gemini_part_extra"] = part_extra
        return block
    if "functionResponse" in part and isinstance(part.get("functionResponse"), dict):
        fr = part["functionResponse"]
        resp = fr.get("response")
        block = {
            "type": "tool_result",
            "tool_call_id": str(fr.get("id") or fr.get("call_id") or ""),
            "name": (None if fr.get("name") is None else str(fr.get("name"))),
            "content": _gemini_response_to_text(resp),
            "is_error": bool(fr.get("is_error", False)),
            "gemini_response": copy.deepcopy(resp),
        }
        fr_extra = {k: copy.deepcopy(v) for k, v in fr.items() if k not in ("id", "name", "response", "is_error")}
        if fr_extra:
            block["gemini_fr_extra"] = fr_extra
        if "thoughtSignature" in part:
            block["thought_signature"] = copy.deepcopy(part.get("thoughtSignature"))
        if part_extra:
            block["gemini_part_extra"] = part_extra
        return block
    if part.get("thought") is True:
        block = {"type": "reasoning", "text": str(part.get("text", ""))}
        if "thoughtSignature" in part:
            block["thought_signature"] = copy.deepcopy(part.get("thoughtSignature"))
        if part_extra:
            block["gemini_part_extra"] = part_extra
        return block
    if "text" in part:
        block = {"type": "text", "text": str(part.get("text", ""))}
        if "thoughtSignature" in part:
            block["thought_signature"] = copy.deepcopy(part.get("thoughtSignature"))
        if part_extra:
            block["gemini_part_extra"] = part_extra
        return block
    return {"type": "other", "fmt": FMT_GEMINI, "raw": copy.deepcopy(part)}


def gemini_to_canonical(messages: Iterable[dict]) -> list[dict]:
    """Gemini contents 数组 → 规范化消息列表。"""
    result: list[dict] = []
    if isinstance(messages, dict):
        messages = messages.get("contents") or []  # type: ignore[assignment]
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "user").strip().lower()
        parts = raw.get("parts")
        if not isinstance(parts, list):
            parts = []
        blocks = [_gemini_part_to_canonical(p) for p in parts]
        if not blocks:
            blocks = [text_block("")]
        if role in ("model", "assistant"):
            result.append(make_message("assistant", blocks))
        elif role in ("system", "developer"):
            # Gemini contents 没有 system role：输入里的 system 转成 user 文本前缀
            result.append(make_message("user", blocks))
        else:
            pending: list[dict] = []
            for block in blocks:
                if block.get("type") == "tool_result":
                    if pending:
                        result.append(make_message("user", pending))
                        pending = []
                    result.append(make_message("tool", [block]))
                else:
                    pending.append(block)
            if pending:
                result.append(make_message("user", pending))
    return result


def _canonical_block_to_gemini_part(block: dict) -> dict:
    btype = block.get("type")
    if btype == "text":
        part: dict = {"text": str(block.get("text", ""))}
        if "thought_signature" in block:
            part["thoughtSignature"] = copy.deepcopy(block.get("thought_signature"))
        for k, v in (block.get("gemini_part_extra") or {}).items():
            part[k] = copy.deepcopy(v)
        return part
    if btype == "reasoning":
        part = {"thought": True, "text": str(block.get("text", ""))}
        if "thought_signature" in block:
            part["thoughtSignature"] = copy.deepcopy(block.get("thought_signature"))
        for k, v in (block.get("gemini_part_extra") or {}).items():
            part[k] = copy.deepcopy(v)
        return part
    if btype == "tool_call":
        fc: dict = {"name": str(block.get("name") or "")}
        if str(block.get("id") or ""):
            fc["id"] = str(block.get("id"))
        args = block.get("arguments")
        if not isinstance(args, (dict, list)):
            args = _argument_obj(args)
            if not isinstance(args, (dict, list)):
                args = {}
        fc["args"] = copy.deepcopy(args)
        for k, v in (block.get("gemini_fc_extra") or {}).items():
            fc[k] = copy.deepcopy(v)
        part = {"functionCall": fc}
        if "thought_signature" in block:
            part["thoughtSignature"] = copy.deepcopy(block.get("thought_signature"))
        for k, v in (block.get("gemini_part_extra") or {}).items():
            part[k] = copy.deepcopy(v)
        return part
    if btype == "tool_result":
        content = str(block.get("content", ""))
        if "gemini_response" in block and _gemini_response_to_text(block.get("gemini_response")) == content:
            response = copy.deepcopy(block.get("gemini_response"))
        else:
            response = {"content": content} if isinstance(block.get("gemini_response"), dict) else content
        fr: dict = {"response": response}
        if str(block.get("tool_call_id") or ""):
            fr["id"] = str(block.get("tool_call_id"))
        if block.get("name") is not None:
            fr["name"] = str(block.get("name"))
        if block.get("is_error"):
            fr["is_error"] = True
        for k, v in (block.get("gemini_fr_extra") or {}).items():
            fr[k] = copy.deepcopy(v)
        part = {"functionResponse": fr}
        if "thought_signature" in block:
            part["thoughtSignature"] = copy.deepcopy(block.get("thought_signature"))
        for k, v in (block.get("gemini_part_extra") or {}).items():
            part[k] = copy.deepcopy(v)
        return part
    if btype == "other":
        if block.get("fmt") == FMT_GEMINI and isinstance(block.get("raw"), dict):
            return copy.deepcopy(block.get("raw"))
        return {"text": str(block.get("raw"))}
    return {"text": str(block.get("text", ""))}


def canonical_to_gemini(messages: Iterable[dict]) -> list[dict]:
    """规范化消息列表 → Gemini contents 数组（role=user/model，parts）。"""
    result: list[dict] = []
    pending_tool_parts: list[dict] = []

    def flush_tool_parts() -> None:
        if pending_tool_parts:
            result.append({"role": "user", "parts": list(pending_tool_parts)})
            pending_tool_parts.clear()

    for msg in messages or []:
        role = msg.get("role")
        blocks = msg.get("content", []) or []
        if role == "system":
            flush_tool_parts()
            parts = [_canonical_block_to_gemini_part(b) for b in blocks]
            if not parts:
                parts = [{"text": ""}]
            result.append({"role": "user", "parts": parts})
        elif role == "tool":
            for b in blocks:
                if b.get("type") == "tool_result":
                    pending_tool_parts.append(_canonical_block_to_gemini_part(b))
            continue
        elif role == "user":
            flush_tool_parts()
            parts = [_canonical_block_to_gemini_part(b) for b in blocks]
            if not parts:
                parts = [{"text": ""}]
            result.append({"role": "user", "parts": parts})
        elif role == "assistant":
            flush_tool_parts()
            parts = [_canonical_block_to_gemini_part(b) for b in blocks]
            if not parts:
                parts = [{"text": ""}]
            result.append({"role": "model", "parts": parts})
        else:
            flush_tool_parts()
            parts = [_canonical_block_to_gemini_part(b) for b in blocks]
            if not parts:
                parts = [{"text": ""}]
            result.append({"role": "user", "parts": parts})
    flush_tool_parts()
    return result


# ---------------------------------------------------------------------------
# OpenAI Responses（item 数组）
# ---------------------------------------------------------------------------

def _responses_content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") in ("text", "input_text", "output_text") or "text" in part:
                    parts.append(str(part.get("text", "")))
                else:
                    try:
                        parts.append(json.dumps(part, ensure_ascii=False, sort_keys=True))
                    except (TypeError, ValueError):
                        parts.append(str(part))
        return "".join(parts)
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text", ""))
        try:
            return json.dumps(content, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(content)
    return str(content)


def _responses_content_blocks(content: Any) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [text_block(content)]
    if isinstance(content, list):
        blocks: list[dict] = []
        for part in content:
            if isinstance(part, str):
                blocks.append(text_block(part))
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("text", "input_text", "output_text"):
                    blocks.append(text_block(part.get("text", "")))
                elif "text" in part:
                    blocks.append(text_block(part.get("text", "")))
                else:
                    blocks.append({"type": "other", "fmt": FMT_OPENAI_RESPONSES, "raw": copy.deepcopy(part)})
            else:
                blocks.append(text_block(str(part)))
        return blocks
    if isinstance(content, dict):
        return [text_block(_responses_content_to_text(content))]
    return [text_block(str(content))]


def _responses_reasoning_text(item: dict) -> str:
    summary = item.get("summary")
    if isinstance(summary, str):
        return summary
    if isinstance(summary, list):
        parts: list[str] = []
        for part in summary:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and "text" in part:
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    content = item.get("content")
    if content is not None:
        return _responses_content_to_text(content)
    return ""


def openai_responses_to_canonical(messages: Iterable[dict]) -> list[dict]:
    """OpenAI Responses item 数组 → 规范化消息列表。

    连续的 assistant message / reasoning / function_call item 归并成一条带
    tool_call 块的 assistant 消息（保留 raw item 以便原样还原）；function_call_output
    转成 role=tool 消息。reasoning item 的 encrypted_content 等字段保留在 raw 中。
    """
    if isinstance(messages, dict):
        messages = messages.get("input") or []
    result: list[dict] = []
    pending_assistant: list[dict] = []

    def flush_assistant() -> None:
        if pending_assistant:
            result.append(make_message("assistant", list(pending_assistant)))
            pending_assistant.clear()

    items = list(messages or [])
    for raw in items:
        if not isinstance(raw, dict):
            continue
        itype = raw.get("type")
        role = raw.get("role")
        if itype == "reasoning":
            block: dict = {
                "type": "reasoning",
                "text": _responses_reasoning_text(raw),
                "responses_item": copy.deepcopy(raw),
            }
            if "encrypted_content" in raw:
                block["encrypted_content"] = copy.deepcopy(raw.get("encrypted_content"))
            pending_assistant.append(block)
            continue
        if itype == "function_call":
            call_id = str(raw.get("call_id") or raw.get("id") or "")
            block = {
                "type": "tool_call",
                "id": call_id,
                "name": str(raw.get("name") or ""),
                "arguments": _argument_obj(raw.get("arguments")),
                "responses_item": copy.deepcopy(raw),
            }
            if raw.get("id") is not None:
                block["item_id"] = str(raw.get("id"))
            pending_assistant.append(block)
            continue
        if itype == "function_call_output":
            flush_assistant()
            call_id = str(raw.get("call_id") or raw.get("id") or "")
            output = raw.get("output")
            block = {
                "type": "tool_result",
                "tool_call_id": call_id,
                "name": None,
                "content": output if isinstance(output, str) else _content_to_text(output),
                "is_error": bool(raw.get("is_error", False)),
                "responses_item": copy.deepcopy(raw),
            }
            result.append(make_message("tool", [block]))
            continue
        if role == "assistant":
            content = raw.get("content")
            if content is None and "text" in raw:
                content = raw.get("text")
            block = {"type": "text", "text": _responses_content_to_text(content), "responses_item": copy.deepcopy(raw)}
            pending_assistant.append(block)
            continue
        if role in ("user", "system", "developer"):
            flush_assistant()
            blocks = _responses_content_blocks(raw.get("content"))
            if not blocks:
                blocks = [text_block("")]
            if role in ("system", "developer"):
                msg = make_message("system", blocks)
                msg["raw_role"] = role
            else:
                msg = make_message("user", blocks)
            msg["responses_item"] = copy.deepcopy(raw)
            result.append(msg)
            continue
        # 未知 item：原样挂在 assistant 的 other 块上，回写时原样还原
        pending_assistant.append(
            {
                "type": "other",
                "fmt": FMT_OPENAI_RESPONSES,
                "raw": copy.deepcopy(raw),
                "responses_item": copy.deepcopy(raw),
            }
        )
    flush_assistant()
    # 补齐工具结果里的 tool name（能从前面的 function_call 找到时）
    call_names: dict[str, str] = {}
    for msg in result:
        for block in msg.get("content", []) or []:
            if block.get("type") == "tool_call":
                call_names[str(block.get("id") or "")] = str(block.get("name") or "")
            elif block.get("type") == "tool_result" and block.get("name") is None:
                tid = str(block.get("tool_call_id") or "")
                if tid in call_names:
                    block["name"] = call_names[tid]
    return result


def canonical_to_openai_responses(messages: Iterable[dict]) -> list[dict]:
    """规范化消息列表 → OpenAI Responses item 数组。"""
    out: list[dict] = []
    for msg in messages or []:
        role = msg.get("role")
        blocks = msg.get("content", []) or []
        if role == "system":
            raw = msg.get("responses_item")
            if isinstance(raw, dict):
                out.append(copy.deepcopy(raw))
            else:
                out.append({"role": msg.get("raw_role") or "system", "content": content_text(blocks)})
            continue
        if role == "user":
            raw = msg.get("responses_item")
            if isinstance(raw, dict):
                out.append(copy.deepcopy(raw))
            else:
                out.append({"role": "user", "content": content_text(blocks)})
            continue
        if role == "tool":
            for b in blocks:
                if b.get("type") != "tool_result":
                    continue
                raw = b.get("responses_item")
                content = str(b.get("content", ""))
                if isinstance(raw, dict):
                    item = copy.deepcopy(raw)
                    orig_output = raw.get("output")
                    orig_text = orig_output if isinstance(orig_output, str) else _content_to_text(orig_output)
                    if orig_text != content:
                        item["output"] = content
                    item["call_id"] = str(b.get("tool_call_id") or raw.get("call_id") or "")
                    out.append(item)
                else:
                    out.append(
                        {
                            "type": "function_call_output",
                            "call_id": str(b.get("tool_call_id") or ""),
                            "output": content,
                        }
                    )
            continue
        if role == "assistant":
            for b in blocks:
                raw = b.get("responses_item")
                if isinstance(raw, dict):
                    out.append(copy.deepcopy(raw))
                    continue
                btype = b.get("type")
                if btype == "reasoning":
                    out.append(
                        {
                            "type": "reasoning",
                            "summary": [{"type": "summary_text", "text": str(b.get("text", ""))}],
                        }
                    )
                elif btype == "tool_call":
                    out.append(
                        {
                            "type": "function_call",
                            "id": str(b.get("item_id") or b.get("id") or ""),
                            "call_id": str(b.get("id") or ""),
                            "name": str(b.get("name") or ""),
                            "arguments": _arguments_to_json(b.get("arguments")),
                        }
                    )
                elif btype == "text":
                    out.append({"role": "assistant", "content": str(b.get("text", ""))})
                elif btype == "other":
                    raw_other = b.get("raw")
                    if isinstance(raw_other, dict) and b.get("fmt") == FMT_OPENAI_RESPONSES:
                        out.append(copy.deepcopy(raw_other))
            continue
        out.append({"role": "user", "content": content_text(blocks)})
    return out


# ---------------------------------------------------------------------------
# 消息身份比较（事实层前缀比较统一入口）
# ---------------------------------------------------------------------------

# 纯透传键：只在校验/回写时使用的原始副本注解，不承载对话内容语义。
# 消息身份比较时忽略；``other`` 块里承载内容的 ``raw`` 不在忽略之列。
_PASS_THROUGH_KEYS = frozenset(
    {
        "responses_item",     # OpenAI Responses 原始 item 副本（回写时原样使用）
        "raw_role",           # Responses system/developer 原始角色
        "encrypted_content",  # Responses reasoning 加密内容副本
        "item_id",            # Responses function_call 的 item id 副本
        "thought_signature",  # Gemini thoughtSignature 副本
        "gemini_part_extra",  # Gemini part 未知键副本
        "gemini_fc_extra",    # Gemini functionCall 未知键副本
        "gemini_fr_extra",    # Gemini functionResponse 未知键副本
        "gemini_response",    # Gemini functionResponse.response 副本
    }
)


def _identity_value(obj: Any) -> Any:
    """递归生成用于身份比较的快照：剔除纯透传键，其余结构保持原样。"""
    if isinstance(obj, dict):
        return {k: _identity_value(v) for k, v in obj.items() if k not in _PASS_THROUGH_KEYS}
    if isinstance(obj, list):
        return [_identity_value(v) for v in obj]
    return obj


def messages_identical(a: dict, b: dict) -> bool:
    """两条规范化消息是否身份相同（忽略透传键）。"""
    return _identity_value(a) == _identity_value(b)


def canonical_prefix_length(a: list[dict], b: list[dict]) -> int:
    """两条规范化消息列表的最长公共前缀长度（按消息身份比较）。"""
    k = 0
    limit = min(len(a), len(b))
    while k < limit and messages_identical(a[k], b[k]):
        k += 1
    return k


def identity_head(msg: dict) -> Any:
    """消息身份里 content 之外的部分（角色 + 其余消息级身份键）。"""
    ident = _identity_value(msg)
    if not isinstance(ident, dict):
        return ident
    return {k: v for k, v in ident.items() if k != "content"}


def merge_compatible(a: dict, b: dict) -> bool:
    """两条消息是否可视为同一条宿主消息的先后版本（合并感知对齐用）。

    要求身份角色相同、content 之外的消息级身份键相同；content 块是否衔接
    由调用方逐块核对（见 ``identity_blocks``）。
    """
    ia = _identity_value(a)
    ib = _identity_value(b)
    if not isinstance(ia, dict) or not isinstance(ib, dict):
        return False
    if ia.get("role") != ib.get("role"):
        return False
    return identity_head(a) == identity_head(b)


def identity_blocks(msg: dict) -> list:
    """消息身份里的 content 块列表（非 list 视为空）。"""
    ident = _identity_value(msg)
    blocks = ident.get("content") if isinstance(ident, dict) else None
    return blocks if isinstance(blocks, list) else []


def fold_delta_message(current: dict, covered: int) -> dict:
    """构造折叠增补的差量消息。

    ``current`` 是宿主侧折叠后的完整消息，其 content 前 ``covered`` 个块已被
    事实层里的一条或多条同身份消息覆盖；差量消息只携带剩余的新块（保留块上的
    回写注解），角色与 ``current`` 相同，不带消息级透传键（避免回写时整条重复）。
    """
    blocks = current.get("content")
    blocks = list(blocks) if isinstance(blocks, list) else []
    return {
        "role": current.get("role"),
        "content": copy.deepcopy(blocks[covered:]),
    }


# ---------------------------------------------------------------------------
# 统一入口与校验
# ---------------------------------------------------------------------------

def to_canonical(messages: Iterable[dict], fmt: str = FMT_OPENAI) -> list[dict]:
    """按指定格式把消息列表转为规范化消息列表（支持 4 种格式及别名）。"""
    fmt = normalize_fmt(fmt)
    if fmt == FMT_OPENAI:
        return openai_to_canonical(messages)
    if fmt == FMT_ANTHROPIC:
        return anthropic_to_canonical(messages)
    if fmt == FMT_GEMINI:
        return gemini_to_canonical(messages)
    if fmt == FMT_OPENAI_RESPONSES:
        return openai_responses_to_canonical(messages)
    raise ValueError(f"不支持的消息格式: {fmt!r}")


def from_canonical(messages: Iterable[dict], fmt: str = FMT_OPENAI) -> list[dict]:
    """把规范化消息列表按指定格式导出（支持 4 种格式及别名）。"""
    fmt = normalize_fmt(fmt)
    if fmt == FMT_OPENAI:
        return canonical_to_openai(messages)
    if fmt == FMT_ANTHROPIC:
        return canonical_to_anthropic(messages)
    if fmt == FMT_GEMINI:
        return canonical_to_gemini(messages)
    if fmt == FMT_OPENAI_RESPONSES:
        return canonical_to_openai_responses(messages)
    raise ValueError(f"不支持的消息格式: {fmt!r}")


def convert_messages(messages: Iterable[dict], from_fmt: str, to_fmt: str) -> list[dict]:
    """在两种消息格式之间互转。"""
    return from_canonical(to_canonical(messages, from_fmt), to_fmt)


def detect_fmt(messages: Iterable[dict]) -> str:
    """根据消息结构推断格式（供 squeeze 等没有 fmt 参数的入口使用）。"""
    msg_list = list(messages or [])
    for msg in msg_list:
        if not isinstance(msg, dict):
            continue
        if isinstance(msg.get("parts"), list) or msg.get("role") == "model":
            return FMT_GEMINI
        if msg.get("type") in ("function_call", "function_call_output", "reasoning"):
            return FMT_OPENAI_RESPONSES
        if msg.get("role") == "tool":
            return FMT_OPENAI
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("tool_use", "tool_result", "thinking"):
                    return FMT_ANTHROPIC
        if msg.get("tool_calls"):
            return FMT_OPENAI
    # 没有明显标志时：用户/助手的 content 若为 list 视为 Anthropic blocks
    for msg in msg_list:
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
            return FMT_ANTHROPIC
    return FMT_OPENAI


def check_tool_pairing(messages: Iterable[dict], fmt: str = FMT_OPENAI) -> list[str]:
    """检查工具调用与结果是否配对，返回问题列表（空列表表示合法）。

    规范化视图中要求：
    - 每个 tool_result 的 id 都能在之前出现过的 tool_call 里找到；
    - 每个 tool_call 在后续消息里有对应的 tool_result。
    """
    issues: list[str] = []
    seen_calls: dict[str, int] = {}
    result_ids: set[str] = set()
    try:
        canon = to_canonical(messages, fmt)
    except ValueError:
        canon = list(messages)
    for idx, msg in enumerate(canon):
        for block in msg.get("content", []) or []:
            if block.get("type") == "tool_call":
                cid = str(block.get("id") or "")
                seen_calls[cid] = idx
            elif block.get("type") == "tool_result":
                tid = str(block.get("tool_call_id") or "")
                if tid not in seen_calls or seen_calls[tid] >= idx:
                    issues.append(f"孤立的工具结果: {tid} @消息{idx}")
                result_ids.add(tid)
    for cid, idx in seen_calls.items():
        if cid not in result_ids:
            issues.append(f"工具调用没有结果: {cid} @消息{idx}")
    return issues
