"""从真实会话模型 IO 记录抽取回放评测夹具。

用法::

    python -m eval.extract_fixtures            # 生成 eval/fixtures/*.json
    python -m eval.extract_fixtures --check    # 只校验已有夹具

数据来源与说明：
- 首选读取 ``~/.zcode/cli/rollout/model-io-sess_*.jsonl`` 里的 ``request.messages``
  （每行是一条模型 IO 记录；同一会话可能只有 tail/delta 切片，抽取时取最大的
  完整消息列表，缺失的主系统提示从 ``request.body.system`` 补齐）。
- 本机的 rollout 目录会随会话活跃状态轮转清理；若目标 rollout 文件不在，
  回退到 ZCode CLI 的 SQLite 库 ``~/.zcode/cli/db/db.sqlite``，按 message/part
  表把同一会话还原成 OpenAI chat 消息列表。两条路径最终都归一化为
  ``format = "openai"`` 的统一消息序列。
- ``fixture_specs`` 里的 ``source`` 指向本机 rollout / db（支持 ``~`` 前缀，
  读取时 expanduser），仅用于在本机重新抽取夹具，不随夹具内容公开。

本文件只写夹具，不改引擎包。所有内容使用中文注释。
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# 允许 ``python eval/extract_fixtures.py`` 与 ``python -m eval.extract_fixtures`` 两种方式运行。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from eval.common import (  # type: ignore
        estimate_messages_tokens,
        message_text,
        messages_to_text,
    )
    from eval.deidentify import (  # type: ignore
        DEIDENTIFIED_HOST_CONTENT_PREFIXES,
        GENERIC_USERNAME_NAMES,
        _ID_TOKEN_RE,
        deidentify_fixture,
        deidentify_messages,
        scan_fixture,
    )
    from eval.fixture_specs import FIXTURE_SPECS  # type: ignore
except ImportError:  # pragma: no cover - 兼容脚本直接运行
    from common import (  # type: ignore
        estimate_messages_tokens,
        message_text,
        messages_to_text,
    )
    from deidentify import (  # type: ignore
        DEIDENTIFIED_HOST_CONTENT_PREFIXES,
        GENERIC_USERNAME_NAMES,
        _ID_TOKEN_RE,
        deidentify_fixture,
        deidentify_messages,
        scan_fixture,
    )
    from fixture_specs import FIXTURE_SPECS  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURES_DIR = ROOT / "eval" / "fixtures"
DEFAULT_DB = Path.home() / ".zcode" / "cli" / "db" / "db.sqlite"
DEFAULT_ROLLOUT_DIR = Path.home() / ".zcode" / "cli" / "rollout"
VALID_FORMATS = ("openai", "anthropic")
VALID_PROBE_TYPES = ("enum", "value", "identifier", "constraint", "correction")
TOKEN_TARGET_MIN = 12_000
TOKEN_TARGET_MAX = 30_000

# 截断标记：保留前缀，并说明原始长度。
TRUNCATION_MARKER = "…[已截断：原 {original} 字符，保留前 {kept} 字符]"

# 凭证/密钥样式（只用于抽取时脱敏与最终校验，不会输出匹配到的内容）。
SECRET_PATTERNS = [
    # 前置负向断言，避免把 ``<task-notification>`` 里的 ``sk-notification`` 误判成密钥。
    ("sk_key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9_-]{12,}")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{12,}")),
    ("aws_ak", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_token", re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}")),
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("slack_token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}")),
    ("google_api_key", re.compile(r"AIza[0-9A-Za-z_-]{20,}")),
    ("private_key", re.compile(r"(?is)-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----")),
    (
        "named_secret",
        re.compile(r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*[\"']?[A-Za-z0-9._-]{12,}"),
    ),
]


# ---------------------------------------------------------------------------
# 脱敏
# ---------------------------------------------------------------------------

def redact_text(text: Any) -> tuple[str, int]:
    """把文本里的疑似凭证替换成占位符，返回 (新文本, 替换次数)。"""
    if not isinstance(text, str) or not text:
        return ("" if text is None else str(text)), 0
    total = 0
    out = text
    for _name, pattern in SECRET_PATTERNS:
        out, n = pattern.subn("[REDACTED_SECRET]", out)
        total += n
    return out, total


def find_secrets(text: Any) -> list[str]:
    """扫描文本中残留的凭证样式，返回命中的样式名列表（不返回原文）。"""
    if not isinstance(text, str) or not text:
        return []
    hits: list[str] = []
    for name, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return hits


def _redact_obj(value: Any) -> tuple[Any, int]:
    """递归脱敏 JSON 对象里的字符串。"""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        total = 0
        out_list = []
        for item in value:
            item2, n = _redact_obj(item)
            out_list.append(item2)
            total += n
        return out_list, total
    if isinstance(value, dict):
        total = 0
        out_dict = {}
        for key, item in value.items():
            item2, n = _redact_obj(item)
            out_dict[key] = item2
            total += n
        return out_dict, total
    return value, 0


def redact_messages(messages: list[dict]) -> tuple[list[dict], int]:
    """对消息列表做脱敏（保留消息结构），返回 (新列表, 总替换次数)。"""
    out: list[dict] = []
    total = 0
    for raw in messages:
        msg = copy.deepcopy(raw)
        # 只处理内容与工具参数，避免把 role/name 误改。
        if isinstance(msg.get("content"), str):
            msg["content"], n = redact_text(msg["content"])
            total += n
        elif isinstance(msg.get("content"), list):
            msg["content"], n = _redact_obj(msg["content"])
            total += n
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if not isinstance(fn, dict):
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                # arguments 是 JSON 文本时按 JSON 递归脱敏，保持合法 JSON。
                try:
                    parsed = json.loads(args)
                except (ValueError, TypeError):
                    fn["arguments"], n = redact_text(args)
                    total += n
                else:
                    parsed2, n = _redact_obj(parsed)
                    fn["arguments"] = json.dumps(parsed2, ensure_ascii=False, separators=(",", ":"))
                    total += n
        for tc in msg.get("toolCalls") or []:
            if isinstance(tc, dict):
                tc["input"], n = _redact_obj(tc.get("input"))
                total += n
        out.append(msg)
    return out, total


# ---------------------------------------------------------------------------
# rollout JSONL 抽取
# ---------------------------------------------------------------------------

def _blocks_to_text(content: Any, *, keep_reasoning: bool = False) -> str:
    """把 content（字符串或块列表）转成文本；默认丢掉 reasoning 块。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content)
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
            continue
        if not isinstance(block, dict):
            parts.append(str(block))
            continue
        btype = block.get("type")
        if btype in ("text", "input_text", "output_text"):
            text = block.get("text")
            if text:
                parts.append(str(text))
        elif btype in ("reasoning", "thinking"):
            if keep_reasoning:
                text = block.get("text", block.get("thinking"))
                if text:
                    parts.append(str(text))
        elif btype in ("tool_use", "tool_call"):
            name = block.get("name", "")
            args = block.get("input", block.get("arguments", {}))
            parts.append(f"{name}({json.dumps(args, ensure_ascii=False, separators=(',', ':'))})")
        elif btype == "tool_result":
            inner = block.get("content", "")
            parts.append(_blocks_to_text(inner))
        elif btype == "other":
            parts.append(str(block.get("raw", "")))
        else:
            text = block.get("text")
            if text:
                parts.append(str(text))
    return "".join(parts)


def _normalize_rollout_message(raw: dict) -> dict | None:
    """把 ZCode 模型 IO 的 request.messages 单条消息转成标准 OpenAI 消息。"""
    if not isinstance(raw, dict):
        return None
    role = str(raw.get("role") or "user").strip().lower()
    if role == "developer":
        role = "system"
    if role in ("system", "user"):
        text = _blocks_to_text(raw.get("content"), keep_reasoning=(role == "system"))
        return {"role": role, "content": text}
    if role == "assistant":
        text = _blocks_to_text(raw.get("content"), keep_reasoning=False)
        calls: list[dict] = []
        raw_calls = raw.get("toolCalls")
        if raw_calls is None:
            raw_calls = raw.get("tool_calls")
        for tc in raw_calls or []:
            if not isinstance(tc, dict):
                continue
            if isinstance(tc.get("function"), dict):
                fn = tc["function"]
                call_id = str(tc.get("id") or "")
                name = str(fn.get("name") or "")
                args = fn.get("arguments", {})
            else:
                call_id = str(tc.get("id") or "")
                name = str(tc.get("name") or "")
                args = tc.get("input", tc.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (ValueError, TypeError):
                    pass
            args_str = args if isinstance(args, str) else json.dumps(
                args if args is not None else {}, ensure_ascii=False, separators=(",", ":")
            )
            calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }
            )
        if not text and not calls:
            return None
        msg: dict[str, Any] = {"role": "assistant", "content": text if text else None}
        if calls:
            msg["tool_calls"] = calls
        return msg
    if role in ("tool", "function"):
        content = _blocks_to_text(raw.get("content"), keep_reasoning=False)
        call_id = str(raw.get("toolCallId") or raw.get("tool_call_id") or raw.get("id") or "")
        name = raw.get("toolName") or raw.get("name")
        msg = {"role": "tool", "tool_call_id": call_id, "content": content}
        if name:
            msg["name"] = str(name)
        if raw.get("isError") or raw.get("is_error"):
            msg["is_error"] = True
        return msg
    text = _blocks_to_text(raw.get("content"))
    return {"role": "user", "content": text}


def _system_messages_from_body(body: dict) -> list[dict]:
    """从 request.body.system 提取主系统提示消息。"""
    system = body.get("system") if isinstance(body, dict) else None
    out: list[dict] = []
    if isinstance(system, str):
        if system:
            out.append({"role": "system", "content": system})
        return out
    if isinstance(system, list):
        texts: list[str] = []
        for block in system:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if text is None:
                    text = block.get("content", "")
                if text:
                    texts.append(str(text))
        for text in texts:
            out.append({"role": "system", "content": text})
    return out


def extract_from_rollout(path: str | Path) -> tuple[list[dict], dict]:
    """从 rollout JSONL 抽取一份完整消息列表（标准 OpenAI 格式）。

    - 优先取最新一条 ``messagesKind == "full"`` 且消息最多的记录；
    - 若只有 ``delta``，按 offset 拼接；
    - 若只有 ``tail`` 切片，只能拿到尾部消息，会在 provenance 里注明缺少前缀。
    """
    path = Path(path)
    entries: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            req = obj.get("request") if isinstance(obj, dict) else None
            if not isinstance(req, dict):
                continue
            entries.append({"line_no": line_no, "obj": obj, "req": req})
    if not entries:
        raise ValueError(f"rollout 文件没有可用的 request 记录: {path}")

    full_candidates = [
        e for e in entries
        if e["req"].get("messagesKind") == "full" or int(e["req"].get("messageOffset") or 0) == 0
    ]
    chosen: dict | None = None
    if full_candidates:
        chosen = max(
            full_candidates,
            key=lambda e: (len(e["req"].get("messages") or []), int(e["req"].get("messageCount") or 0)),
        )
    else:
        # 只有 tail 时取 messageCount 最大的一条（至少拿到窗口内消息）。
        chosen = max(
            entries,
            key=lambda e: (int(e["req"].get("messageCount") or 0), len(e["req"].get("messages") or [])),
        )

    req = chosen["req"]
    raw_messages = req.get("messages") or []
    messages: list[dict] = []
    for raw in raw_messages:
        normalized = _normalize_rollout_message(raw)
        if normalized is not None:
            messages.append(normalized)

    # 若消息列表没有主系统提示，从 body.system 补齐到最前面。
    body = req.get("body") if isinstance(req.get("body"), dict) else {}
    has_main_system = False
    for msg in messages[:4]:
        if msg.get("role") == "system" and "You are ZCode" in str(msg.get("content", "")):
            has_main_system = True
            break
    system_msgs = _system_messages_from_body(body)
    if not has_main_system and system_msgs:
        messages = system_msgs + messages

    provenance = {
        "kind": "rollout",
        "path": str(path),
        "line_no": chosen["line_no"],
        "message_count": req.get("messageCount"),
        "messages_kind": req.get("messagesKind"),
        "message_offset": req.get("messageOffset"),
        "note": "取自 request.messages，未使用 response；已丢弃 reasoning 块并转成标准 OpenAI 消息。",
    }
    if req.get("messagesKind") == "tail" or int(req.get("messageOffset") or 0) != 0:
        provenance["tail_slice_only"] = True
        provenance["note"] += " 该记录只有尾部切片，前缀消息缺失。"
    return messages, provenance


# ---------------------------------------------------------------------------
# SQLite 回退抽取
# ---------------------------------------------------------------------------

def _json_load(value: Any, default: Any = None) -> Any:
    if value is None:
        return default
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return default


def _tool_state_output(state: dict) -> str:
    """从 ZCode part.state 提取工具结果文本。"""
    out = state.get("output")
    if out is None:
        out = state.get("error")
    if out is None:
        return ""
    if isinstance(out, str):
        return out
    try:
        return json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(out)


def extract_from_sqlite(
    db_path: str | Path,
    session_id: str,
    start_seq: int | None = None,
    end_seq: int | None = None,
) -> tuple[list[dict], dict]:
    """从 CLI 的 SQLite ``message`` / ``part`` 表还原会话消息（标准 OpenAI 格式）。

    还原规则对齐 ZCode 模型 IO：
    - ``role=user`` 的数据库消息保留为 ``role=user``（含 system_reminder / todo_reminder /
      background_notification 等宿主注入消息；它们在本机 DB 中本来就是 user 角色）；
    - ``role=assistant`` 的 text part 合并为 assistant.content，各 tool part 拆成
      一个 OpenAI ``tool_calls`` 项 + 紧随其后的 ``role=tool`` 消息；
    - 丢弃 reasoning / step-start / step-finish / timeline 等非对话块。
    """
    db_path = str(db_path)
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        sql = "select id, sequence, data from message where session_id=?"
        params: list[Any] = [session_id]
        if start_seq is not None:
            sql += " and sequence>=?"
            params.append(int(start_seq))
        if end_seq is not None:
            sql += " and sequence<=?"
            params.append(int(end_seq))
        sql += " order by sequence"
        cur.execute(sql, params)
        message_rows = cur.fetchall()

        part_sql = "select message_id, sequence, data from part where session_id=? order by sequence"
        cur.execute(part_sql, (session_id,))
        parts_by_msg: dict[str, list[dict]] = defaultdict(list)
        for message_id, _seq, raw in cur.fetchall():
            part = _json_load(raw, {})
            if isinstance(part, dict):
                parts_by_msg[message_id].append(part)
    finally:
        con.close()

    messages: list[dict] = []
    seqs: list[int] = []
    for message_id, seq, raw in message_rows:
        meta = _json_load(raw, {})
        if not isinstance(meta, dict):
            continue
        role = str(meta.get("role") or "user").strip().lower()
        sem = (meta.get("semantics") or {}).get("kind") if isinstance(meta.get("semantics"), dict) else None
        parts = parts_by_msg.get(message_id, [])
        if role == "user":
            texts = [
                str(part.get("text"))
                for part in parts
                if part.get("type") == "text" and part.get("text")
            ]
            if not texts:
                continue
            msg = {"role": "user", "content": "\n".join(texts)}
            msg["_seq"] = seq
            msg["_sem"] = sem
            messages.append(msg)
            seqs.append(seq)
        elif role == "system":
            texts = [
                str(part.get("text"))
                for part in parts
                if part.get("type") == "text" and part.get("text")
            ]
            if texts:
                msg = {"role": "system", "content": "\n".join(texts)}
                msg["_seq"] = seq
                msg["_sem"] = sem
                messages.append(msg)
                seqs.append(seq)
        elif role == "assistant":
            texts = [
                str(part.get("text"))
                for part in parts
                if part.get("type") == "text" and part.get("text")
            ]
            tool_parts = [part for part in parts if part.get("type") == "tool"]
            if not texts and not tool_parts:
                continue
            calls: list[dict] = []
            tool_entries: list[tuple[dict, dict]] = []
            for idx, part in enumerate(tool_parts):
                state = part.get("state") if isinstance(part.get("state"), dict) else {}
                call_id = str(part.get("callID") or f"call_{seq}_{idx}")
                name = str(part.get("tool") or "")
                input_obj = state.get("input")
                if input_obj is None:
                    input_obj = {}
                args_str = json.dumps(input_obj, ensure_ascii=False, separators=(",", ":"))
                call = {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": args_str},
                }
                calls.append(call)
                status = str(state.get("status") or "")
                is_error = bool(state.get("isError") or state.get("is_error") or status in ("error", "failed", "cancelled"))
                tool_entries.append((call, {"state": state, "is_error": is_error, "name": name}))
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(texts) if texts else None,
            }
            if calls:
                assistant_msg["tool_calls"] = calls
            assistant_msg["_seq"] = seq
            assistant_msg["_sem"] = sem
            messages.append(assistant_msg)
            seqs.append(seq)
            for call, info in tool_entries:
                tool_msg: dict[str, Any] = {
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": info["name"],
                    "content": _tool_state_output(info["state"]),
                }
                if info["is_error"]:
                    tool_msg["is_error"] = True
                tool_msg["_seq"] = seq
                tool_msg["_sem"] = "tool_result"
                messages.append(tool_msg)
                seqs.append(seq)
        # 其它角色（timeline 等）忽略

    provenance = {
        "kind": "sqlite-reconstruct",
        "path": db_path,
        "session_id": session_id,
        "start_seq": start_seq,
        "end_seq": end_seq,
        "message_rows": len(message_rows),
        "note": "rollout 文件不在时从 CLI DB 的 message/part 表按同一结构还原；未读取 response。",
    }
    return messages, provenance


def load_prompt_snapshot_system(db_path: str | Path, session_id: str) -> list[dict]:
    """读取 session_entry 的 runtime/prompt_snapshot 里的 system 消息。"""
    db_path = str(db_path)
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    try:
        cur = con.cursor()
        cur.execute(
            "select data from session_entry where session_id=? and type='runtime/prompt_snapshot' "
            "order by time_created desc limit 1",
            (session_id,),
        )
        row = cur.fetchone()
    except sqlite3.Error:
        return []
    finally:
        con.close()
    if not row:
        return []
    data = _json_load(row[0], {})
    system = data.get("system") if isinstance(data, dict) else None
    out: list[dict] = []
    if isinstance(system, list):
        for item in system:
            if isinstance(item, dict):
                content = item.get("content")
                if content is None:
                    content = item.get("text", "")
                if isinstance(content, list):
                    content = _blocks_to_text(content, keep_reasoning=True)
                if content:
                    out.append({"role": "system", "content": str(content)})
            elif isinstance(item, str) and item:
                out.append({"role": "system", "content": item})
    return out


def load_subagent_system_from_rollout(rollout_dir: str | Path | None = None) -> list[dict]:
    """从当前活跃的 subagent rollout 里取子智能体主系统提示（若存在）。"""
    rollout_dir = Path(rollout_dir) if rollout_dir else DEFAULT_ROLLOUT_DIR
    if not rollout_dir.exists():
        return []
    candidates = sorted(rollout_dir.glob("model-io-sess_subagent_agent_*.jsonl"))
    # 选第一条带 body.system 的记录；系统提示对同版本宿主应当一致。
    for path in candidates:
        try:
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    req = obj.get("request") if isinstance(obj, dict) else None
                    if not isinstance(req, dict):
                        continue
                    msgs = _system_messages_from_body(req.get("body") or {})
                    if msgs:
                        return msgs
        except (OSError, ValueError):
            continue
    return []


# ---------------------------------------------------------------------------
# 轮切分与截断
# ---------------------------------------------------------------------------

# ZCode 宿主注入的 role=user 上下文/提醒的稳定前缀（保守匹配，避免误伤人类消息）。
HOST_INJECTED_USER_PREFIXES = (
    "The user hasn't heard from you in a while",
    "The TodoWrite tool hasn't been used recently",
    "<task-notification>",
    "<subagent-message>",
    "SessionStart hook additional context:",
    "Stop hook additional context:",
    "UserPromptSubmit hook additional context:",
    "# Environment",
    "You are powered by the model named ",
    "Available agent types for the Agent tool:",
    "The following skills are available for use with the Skill tool:",
    "Codebase and user instructions are shown below",
    "As you answer the user's questions, you can use the following context:",
    "Today's date is ",
    "The date has changed.",
    "Called the Read tool with the following input:",
    "Result of calling the Read tool:",
    "[Request interrupted by user]",
    "This session is being continued from a previous conversation",
    "A plan file exists from plan mode at:",
    "A plan file exists",
    # 脱敏占位（eval.deidentify 的等长占位说明头）也要继续被识别为宿主注入，
    # 保证夹具脱敏后轮切分结果不变。
    *DEIDENTIFIED_HOST_CONTENT_PREFIXES,
)


def is_host_injected_user_message(msg: Any) -> bool:
    """判断一条 role=user 消息是否为宿主注入（而非真实人类提示词）。

    按稳定前缀/特征保守匹配：只有明确以这些提示词开头的消息才视为注入；
    真实人类消息即使正文里提到这些词，只要不是以其开头就不会误伤。
    """
    if not isinstance(msg, dict) or msg.get("role") != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, str):
        content = message_text(msg)
    text = (content or "").strip()
    if not text:
        return False
    # 兼容 <system-reminder> 包裹的宿主提醒：剥掉包裹后再看稳定前缀
    inner = text
    if inner.startswith("<system-reminder>"):
        inner = inner[len("<system-reminder>") :].lstrip()
        if inner.endswith("</system-reminder>"):
            inner = inner[: -len("</system-reminder>")].rstrip()
    for prefix in HOST_INJECTED_USER_PREFIXES:
        if text.startswith(prefix) or inner.startswith(prefix):
            return True
    # 任意 "<名称> hook additional context:" 形式
    if re.match(r"^[A-Za-z0-9_.-]+ hook additional context:", inner):
        return True
    return False


def build_turn_index(messages: list[dict]) -> list[dict]:
    """按“真实人类用户轮”切分消息，返回 0 基索引区间（1 基轮号）。

    规则（2026-12-24 修订）：
    - 只有**真实人类 user 消息**（``role=user`` 且非宿主注入）才开启新轮；
      同一轮内允许夹杂宿主注入 user 消息（提醒、环境、task-notification 等），
      它们保留在消息流里，不删除。
    - 每轮 ``prompt_index`` 指向该轮的真实人类 user 消息；``start`` 指向该轮起点：
      若紧邻该人类消息之前有连续宿主注入 user 消息，则包含它们（但不越过上一条
      非 user 消息/上一轮）；第 1 轮若前面存在只有宿主注入 user 消息/助手工具输出
      的领前段（切片从中途开始），``start`` 取首个非 system 用户消息位置以归入第 1 轮。
    - ``end`` 指向下一轮 ``start``（或消息列表末尾）；system 前导不属于任何轮。
    """
    human_indices = [
        idx
        for idx, msg in enumerate(messages)
        if msg.get("role") == "user" and not is_host_injected_user_message(msg)
    ]
    first_user_idx = next((idx for idx, msg in enumerate(messages) if msg.get("role") == "user"), None)
    turns: list[dict] = []
    for j, h in enumerate(human_indices, start=1):
        if j == 1 and first_user_idx is not None and first_user_idx < h:
            # 切片从宿主通知/工具输出中段开始：把领前对话归入第 1 轮起点
            start = first_user_idx
        else:
            start = h
            while (
                start > 0
                and messages[start - 1].get("role") == "user"
                and is_host_injected_user_message(messages[start - 1])
            ):
                start -= 1
        turns.append({"turn": j, "start": start, "prompt_index": h, "end": len(messages)})
    for idx, turn in enumerate(turns):
        turn["end"] = turns[idx + 1]["start"] if idx + 1 < len(turns) else len(messages)
    return turns


def find_empty_turns(messages: list[dict], turns: list[dict] | None = None) -> list[int]:
    """返回“只有 user 消息、没有 assistant 输出”的轮号列表（1 基）。

    合并连续 user 消息后，正常轮应当包含 assistant 输出（文本或工具调用）；
    没有任何 assistant 消息的轮会被引擎判为 open，属于夹具质量问题。
    """
    if turns is None:
        turns = build_turn_index(messages)
    empty: list[int] = []
    for t in turns:
        seg = messages[t["start"] : t["end"]]
        if not any(msg.get("role") == "assistant" for msg in seg):
            empty.append(int(t["turn"]))
    return empty


def exclude_empty_turns(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """尽量排除中间的空轮（只有 user 消息、无 assistant 输出）。

    - 尾轮为空可保留（评测时最后一轮只提问、不要求模型回答）；
    - 中间空轮直接移除（它们只有 user 消息，移除不会破坏 tool_calls 配对），
      并记录被移除轮次/消息数供 provenance 审计。
    返回 (新消息列表, 被移除轮记录)。
    """
    out = list(messages)
    removed: list[dict] = []
    while True:
        turns = build_turn_index(out)
        if not turns:
            break
        empty = find_empty_turns(out, turns)
        middle_empty = [n for n in empty if n != len(turns)]
        if not middle_empty:
            break
        # 一次移除所有中间空轮（从后往前删，避免索引漂移）
        target = [turns[n - 1] for n in middle_empty]
        for t in reversed(target):
            seg = out[t["start"] : t["end"]]
            removed.append(
                {
                    "turn": int(t["turn"]),
                    "removed_messages": len(seg),
                    "first_user_preview": (seg[0].get("content") or "")[:80] if seg else "",
                }
            )
            del out[t["start"] : t["end"]]
    return out, removed


def _turn_of_message(messages: list[dict]) -> list[int]:
    """给每条消息标注所属轮号（1 基；不属于任何轮的前导为 0）。"""
    turns = build_turn_index(messages)
    out = [0] * len(messages)
    for turn in turns:
        for idx in range(int(turn["start"]), int(turn["end"])):
            out[idx] = int(turn["turn"])
    return out


def _truncate_text(text: str, cap: int, kind: str, turn: int, role: str, name: str | None, log: list[dict]) -> str:
    """按字符上限截断文本并记录；cap<=0 表示不截断。"""
    if cap is None or cap <= 0 or len(text) <= cap:
        return text
    kept = text[:cap] + TRUNCATION_MARKER.format(original=len(text), kept=cap)
    entry: dict[str, Any] = {
        "turn": turn,
        "role": role,
        "kind": kind,
        "original_chars": len(text),
        "kept_chars": cap,
    }
    if name:
        entry["name"] = name
    log.append(entry)
    return kept


def _truncate_obj_strings(value: Any, cap: int, log: list[dict], *, turn: int, name: str, path: str = "") -> Any:
    """递归截断 JSON 参数里的超长字符串，保持 JSON 结构合法。"""
    if isinstance(value, str):
        if len(value) <= cap:
            return value
        log.append(
            {
                "turn": turn,
                "role": "assistant",
                "kind": "tool_arguments",
                "tool": name,
                "field": path or "$",
                "original_chars": len(value),
                "kept_chars": cap,
            }
        )
        return value[:cap] + TRUNCATION_MARKER.format(original=len(value), kept=cap)
    if isinstance(value, list):
        return [_truncate_obj_strings(v, cap, log, turn=turn, name=name, path=f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {
            k: _truncate_obj_strings(v, cap, log, turn=turn, name=name, path=f"{path}.{k}" if path else str(k))
            for k, v in value.items()
        }
    return value


def trim_messages(messages: list[dict], caps: dict[str, int]) -> tuple[list[dict], list[dict]]:
    """按配置的字符上限截断消息（只截断内容，不删除消息，工具配对保持合法）。"""
    turn_marks = _turn_of_message(messages)
    out: list[dict] = []
    log: list[dict] = []
    for idx, raw in enumerate(messages):
        msg = copy.deepcopy(raw)
        turn = turn_marks[idx]
        role = msg.get("role")
        sem = msg.get("_sem")
        content = msg.get("content")
        if role == "tool":
            if isinstance(content, str):
                msg["content"] = _truncate_text(
                    content,
                    int(caps.get("tool_output", 0)),
                    "tool_output",
                    turn,
                    role,
                    msg.get("name"),
                    log,
                )
        elif role == "assistant":
            if isinstance(content, str) and content:
                msg["content"] = _truncate_text(
                    content,
                    int(caps.get("assistant_text", 0)),
                    "assistant_text",
                    turn,
                    role,
                    None,
                    log,
                )
            arg_cap = int(caps.get("tool_arguments", 0))
            if arg_cap > 0:
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn, dict):
                        continue
                    args_str = fn.get("arguments")
                    if not isinstance(args_str, str):
                        continue
                    try:
                        parsed = json.loads(args_str)
                    except (ValueError, TypeError):
                        fn["arguments"] = _truncate_text(
                            args_str, arg_cap, "tool_arguments", turn, role, str(fn.get("name", "")), log
                        )
                        continue
                    parsed2 = _truncate_obj_strings(
                        parsed, arg_cap, log, turn=turn, name=str(fn.get("name", ""))
                    )
                    fn["arguments"] = json.dumps(parsed2, ensure_ascii=False, separators=(",", ":"))
        elif role == "user":
            if isinstance(content, str):
                is_human = not is_host_injected_user_message(msg) and (
                    sem == "user_prompt" or sem is None
                )
                if is_human:
                    cap = int(caps.get("user_prompt", 0))
                    kind = "user_prompt"
                else:
                    cap = int(caps.get("reminder_text", 0))
                    kind = "reminder_text"
                msg["content"] = _truncate_text(content, cap, kind, turn, role, None, log)
        elif role == "system":
            if isinstance(content, str):
                cap = int(caps.get("system_text", 0))
                msg["content"] = _truncate_text(content, cap, "system_text", turn, role, None, log)
        out.append(msg)
    return out, log


# ---------------------------------------------------------------------------
# 探针与夹具校验
# ---------------------------------------------------------------------------

def turn_texts(messages: list[dict]) -> dict[int, str]:
    """返回每轮（1 基）拼接后的文本，用于探针证据校验。"""
    turns = build_turn_index(messages)
    result: dict[int, str] = {}
    for t in turns:
        chunk = messages[t["start"] : t["end"]]
        result[t["turn"]] = messages_to_text(chunk)
    return result


def _system_text(messages: list[dict]) -> str:
    """返回首条用户消息之前（以及任何位置）system 消息的文本，用于泄漏检查。"""
    texts = [message_text(m) for m in messages if m.get("role") == "system"]
    return "\n".join(texts)


def check_tool_pairing(messages: list[dict]) -> list[str]:
    """检查工具调用与结果配对是否合法（OpenAI 消息形态）。"""
    issues: list[str] = []
    pending: dict[str, int] = {}
    seen_result: dict[str, int] = {}
    for idx, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                call_id = str(tc.get("id") or "")
                if not call_id:
                    issues.append(f"消息[{idx}] 的 tool_call 缺少 id")
                    continue
                if call_id in pending:
                    issues.append(f"消息[{idx}] 出现重复的 tool_call id: {call_id}")
                pending[call_id] = idx
        elif role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            if call_id not in pending:
                issues.append(f"消息[{idx}] 是孤立的工具结果: {call_id}")
            else:
                seen_result[call_id] = idx
                pending.pop(call_id, None)
    for call_id, idx in pending.items():
        issues.append(f"消息[{idx}] 的工具调用没有对应结果: {call_id}")
    return issues


# ---------------------------------------------------------------------------
# 与机器无关的隐私判据（--check 用）
# ---------------------------------------------------------------------------

# 夹具文本里允许出现的「用户目录槽位名字」（占位目录名与系统公共账户名，小写比较；
# dev 是本模块脱敏后的占位目录名，其余为 Windows 常见公共/系统账户）。
_ALLOWED_USER_DIR_NAMES = (
    {"dev", "user", "public", "default", "default user", "all users"}
    | {n.lower() for n in GENERIC_USERNAME_NAMES}
)

# 用户目录槽位的名字捕获：C:\Users\<名字> / C:/Users/<名字>（盘符与大小写、正反
# 斜杠变体都认）以及 MSYS 的 /c/Users/<名字>。名字不在白名单里即视为泄漏——
# deidentify 只替换本机运行时用户名，其他机器的用户名（复制的日志、协作文本）
# 靠这条与机器无关的判据兜底。捕获在 … [ ] 处截断：脱敏占位名后可能紧贴截断标记
# （dev…[已截断：…]），那是占位不是泄漏，不能把标记吞进名字里误报。
_USER_DIR_SLOT_RES = (
    re.compile(r"(?i)\b[a-zA-Z]:[\\/]+[uU][sS][eE][rR][sS][\\/]+([^\\/:*?\"<>|\s\[\]…]+)"),
    re.compile(r"(?i)[/\\][a-zA-Z][/\\][uU][sS][eE][rR][sS][\\/]+([^\\/:*?\"<>|\s\[\]…]+)"),
)


def _spec_real_session_ids() -> frozenset[str]:
    """规格表里有意保留的真实会话 ID（供本机重抽定位），公开夹具里不得出现。"""
    ids: set[str] = set()
    for spec in FIXTURE_SPECS:
        for key in ("session_id", "system_session_id"):
            val = spec.get(key)
            if isinstance(val, str) and val.strip():
                ids.add(val.strip())
        source = spec.get("source")
        if isinstance(source, str):
            ids.update(_ID_TOKEN_RE.findall(source))
    return frozenset(ids)


def validate_fixture(fixture: dict, *, require_token_target: bool = True) -> list[str]:
    """校验夹具结构与探针质量，返回问题列表（空列表表示通过）。"""
    issues: list[str] = []
    messages = fixture.get("messages")
    if not isinstance(messages, list) or not messages:
        return ["messages 缺失或为空"]
    if fixture.get("format") not in VALID_FORMATS:
        issues.append(f"format 非法: {fixture.get('format')!r}")
    if not fixture.get("name"):
        issues.append("缺少 name")

    # 消息合法性
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            issues.append(f"消息[{idx}] 不是对象")
            continue
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            issues.append(f"消息[{idx}] role 非法: {role!r}")
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict) or tc.get("type") != "function":
                    issues.append(f"消息[{idx}] tool_calls 结构不合法")
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict) or not fn.get("name"):
                    issues.append(f"消息[{idx}] tool_calls 缺少 function.name")
                    continue
                try:
                    json.loads(str(fn.get("arguments", "")))
                except (ValueError, TypeError):
                    issues.append(f"消息[{idx}] tool_calls arguments 不是合法 JSON")

    issues.extend(check_tool_pairing(messages))

    # token 体积
    tokens = estimate_messages_tokens(messages)
    if require_token_target and not (TOKEN_TARGET_MIN <= tokens <= TOKEN_TARGET_MAX):
        issues.append(f"token 估算 {tokens} 不在 {TOKEN_TARGET_MIN}-{TOKEN_TARGET_MAX} 范围内")

    # 轮数与探针
    turns = build_turn_index(messages)
    turn_count = len(turns)
    if turn_count < 2:
        issues.append(f"真实人类轮数 {turn_count} 少于 2")
    # 只有 user 消息、没有 assistant 输出的轮：中间轮必须重建；尾轮（只提问）可保留
    for empty_turn in find_empty_turns(messages, turns):
        if empty_turn != turn_count:
            issues.append(
                f"第 {empty_turn} 轮只有 user 消息、缺少 assistant 输出（中间空轮，请重建夹具）"
            )
    ttexts = turn_texts(messages)
    systext = _system_text(messages)

    raw_probes = fixture.get("probes")
    if not isinstance(raw_probes, list):
        issues.append("probes 缺失或不是列表")
        raw_probes = []
    if not (8 <= len(raw_probes) <= 12):
        issues.append(f"探针数量 {len(raw_probes)} 不在 8-12 范围内")
    seen_ids: set[str] = set()
    for i, probe in enumerate(raw_probes):
        if not isinstance(probe, dict):
            issues.append(f"探针[{i}] 不是对象")
            continue
        pid = probe.get("probe_id")
        if not pid:
            issues.append(f"探针[{i}] 缺少 probe_id")
        elif pid in seen_ids:
            issues.append(f"探针[{i}] probe_id 重复: {pid}")
        seen_ids.add(str(pid))
        ptype = probe.get("type")
        if ptype not in VALID_PROBE_TYPES:
            issues.append(f"探针[{pid or i}] type 非法: {ptype!r}")
        if not probe.get("question"):
            issues.append(f"探针[{pid or i}] 缺少 question")
        answer = probe.get("answer")
        if not isinstance(answer, str) or not answer:
            issues.append(f"探针[{pid or i}] 缺少 answer")
            continue
        ask_turn = probe.get("ask_turn")
        evidence_turn = probe.get("evidence_seg_turn")
        evidence_turn_alt = probe.get("evidence_turn")
        if evidence_turn_alt is not None and evidence_turn is not None and evidence_turn != evidence_turn_alt:
            issues.append(f"探针[{pid or i}] evidence_turn 与 evidence_seg_turn 不一致")
        if evidence_turn is None:
            evidence_turn = evidence_turn_alt
        if not isinstance(ask_turn, int) or not isinstance(evidence_turn, int):
            issues.append(f"探针[{pid or i}] ask_turn/evidence_seg_turn 必须是整数")
            continue
        if not (1 <= ask_turn <= turn_count):
            issues.append(f"探针[{pid or i}] ask_turn={ask_turn} 超出夹具轮数 {turn_count}")
        if not (1 <= evidence_turn <= turn_count):
            issues.append(f"探针[{pid or i}] evidence_seg_turn={evidence_turn} 超出夹具轮数 {turn_count}")
        if ask_turn <= evidence_turn:
            issues.append(f"探针[{pid or i}] ask_turn={ask_turn} 必须晚于 evidence_seg_turn={evidence_turn}")
        evidence_text = ttexts.get(evidence_turn, "")
        if answer not in evidence_text:
            issues.append(f"探针[{pid or i}] answer 未在 evidence_seg_turn={evidence_turn} 的原文中字面出现: {answer!r}")
        # 答案不得出现在证据轮之后（否则即使压缩旧段也能命中），也不得在系统提示或提问轮里泄漏。
        for t in range(evidence_turn + 1, turn_count + 1):
            if answer in ttexts.get(t, ""):
                issues.append(f"探针[{pid or i}] answer 泄漏到后续第 {t} 轮，不满足“只存在于会被压掉的旧段”")
        if answer in systext:
            issues.append(f"探针[{pid or i}] answer 出现在 system 消息中（不会被压缩）")
        if ask_turn <= turn_count and answer in str(probe.get("question", "")):
            issues.append(f"探针[{pid or i}] 问题文本包含 answer，存在自问自答泄漏")

    # 凭证扫描：整个夹具序列化后不应残留疑似凭证。
    blob = json.dumps(fixture, ensure_ascii=False)
    secret_hits = find_secrets(blob)
    if secret_hits:
        issues.append(f"夹具残留疑似凭证: {sorted(set(secret_hits))}")
    # 个人信息扫描：真实用户名/用户目录/用户专属目录等不应残留。
    # 说明：session_id/agent_id 两类不参与这里的类别判定——脱敏伪值与真实 ID 同前缀
    # 同格式，静态类别扫描无法区分；真值残留改由下面的两条与机器无关的判据兜底
    # （规格表真实 ID 黑名单 + 非占位用户目录路径）。system/宿主注入消息计数是结构
    # 计数、也不是残留。
    pii_stats = scan_fixture(fixture, host_injected_pred=is_host_injected_user_message)
    pii_left = {
        key: val
        for key, val in pii_stats.items()
        if val
        and key
        not in (
            "system_prompt_message",
            "host_context_message",
            "session_id",
            "agent_id",
        )
    }
    if pii_left:
        issues.append(f"夹具残留个人信息: {pii_left}")
    # 与机器无关的两条补充判据（session_id/agent_id 两类上面的类别扫描分不出
    # 伪值与真值，静态只能靠这两条兜底；命中任何一条都让 --check 失败）：
    # 1) 黑名单——规格表里有意保留的真实会话 ID（session_id / system_session_id
    #    / source 里的 sess_ 令牌）不得出现在夹具任何文本里（问题列表只报数量，
    #    不回显 ID 本身）。
    blob_text = json.dumps(fixture, ensure_ascii=False)
    real_id_hits = [rid for rid in sorted(_spec_real_session_ids()) if rid in blob_text]
    if real_id_hits:
        issues.append(
            f"夹具残留规格表真实会话 ID（黑名单命中 {len(real_id_hits)} 个，值不回显）"
        )
    # 2) 非占位的用户目录路径——C:\Users\<名字> / C:/Users/<名字>（含 MSYS 形式）
    #    的名字不在占位 / 系统白名单里即泄漏（可能是其他机器的真实用户名）。
    #    例外：脱敏占位名 dev 本身也可能被写盘截断切开（d / de / dev 紧跟截断标记），
    #    「白名单名的真前缀 + 紧跟截断标记」不算泄漏；真实用户名的前缀在脱敏阶段
    #    已被替换成 dev，落盘后同样只会留下 dev 的前缀。
    dir_leak_count = 0
    for slot_re in _USER_DIR_SLOT_RES:
        for m in slot_re.finditer(blob_text):
            slot_name = m.group(1)
            low = slot_name.lower()
            if low in _ALLOWED_USER_DIR_NAMES:
                continue
            next_ch = blob_text[m.end(): m.end() + 1]
            if next_ch == "…" and any(a.startswith(low) for a in _ALLOWED_USER_DIR_NAMES):
                continue
            dir_leak_count += 1
    if dir_leak_count:
        issues.append(
            f"夹具残留非占位用户目录路径（{dir_leak_count} 处，名字不在白名单，值不回显）"
        )
    # 内部字段不应泄漏到最终消息
    for idx, msg in enumerate(messages):
        leaked = [k for k in msg if str(k).startswith("_")]
        if leaked:
            issues.append(f"消息[{idx}] 残留内部字段: {leaked}")
            break
    return issues


# ---------------------------------------------------------------------------
# 组装夹具
# ---------------------------------------------------------------------------

def _strip_private(msg: dict) -> dict:
    return {k: v for k, v in msg.items() if not str(k).startswith("_")}


def _resolve_messages(spec: dict, *, db_path: Path, prefer_rollout: bool = False) -> tuple[list[dict], dict]:
    """按 spec 解析源消息：优先 rollout，缺失时回退 SQLite。

    ``spec["source"]`` 指向本机 rollout / db（支持 ``~`` 前缀，读取时 expanduser），
    仅用于在本机重新抽取夹具，不随夹具内容公开。
    """
    kind = spec.get("kind", "sqlite")
    rollout_path = Path(spec["source"]).expanduser() if spec.get("source") else None
    use_rollout = False
    if prefer_rollout and rollout_path and rollout_path.exists():
        use_rollout = True
    if kind == "rollout" and rollout_path and rollout_path.exists():
        use_rollout = True
    if use_rollout and rollout_path:
        messages, prov = extract_from_rollout(rollout_path)
        # 如果 spec 给了 seq_range，rollout 抽取的是完整消息，不做 seq 切片。
        return messages, prov
    if not spec.get("session_id"):
        raise ValueError(f"夹具 {spec.get('name')} 既没有可用 rollout 也没有 session_id")
    messages, prov = extract_from_sqlite(
        db_path,
        spec["session_id"],
        start_seq=spec.get("start_seq"),
        end_seq=spec.get("end_seq"),
    )
    if rollout_path:
        prov["rollout_path"] = str(rollout_path)
    return messages, prov


def _resolve_system(spec: dict, *, db_path: Path, rollout_dir: Path) -> tuple[list[dict], str]:
    """解析夹具的主系统提示（单独提供，避免混入 DB 的 user 角色消息）。"""
    mode = spec.get("system_mode", "none")
    if mode == "snapshot":
        sid = spec.get("system_session_id") or spec.get("session_id")
        msgs = load_prompt_snapshot_system(db_path, sid)
        if msgs:
            return msgs, f"sqlite prompt_snapshot:{sid}"
    if mode == "zcode_main":
        # 主会话同版本 ZCode 的系统提示：默认取规格表里 snapshot 模式那个主会话的快照
        # （snapshot 模式的夹具本身就是一台主会话，同版本宿主的系统提示一致）。
        sid = spec.get("system_session_id") or next(
            (
                s["session_id"]
                for s in FIXTURE_SPECS
                if s.get("system_mode") == "snapshot" and s.get("session_id")
            ),
            "",
        )
        msgs = load_prompt_snapshot_system(db_path, sid) if sid else []
        if msgs:
            return msgs, f"sqlite prompt_snapshot:{sid}（同版本 ZCode 主系统提示）"
    if mode == "subagent":
        msgs = load_subagent_system_from_rollout(rollout_dir)
        if msgs:
            return msgs, "rollout body.system（当前子智能体会话，同版本 ZCode 子智能体系统提示）"
    if mode == "minimal":
        return [{"role": "system", "content": "You are ZCode, an interactive agent"}], "minimal"
    return [], "none"


def build_fixture(spec: dict, *, db_path: Path, rollout_dir: Path, prefer_rollout: bool = False) -> tuple[dict, list[str]]:
    """根据一条 spec 生成夹具字典，并返回校验问题列表。"""
    messages_raw, prov = _resolve_messages(spec, db_path=db_path, prefer_rollout=prefer_rollout)
    system_msgs, system_source = _resolve_system(spec, db_path=db_path, rollout_dir=rollout_dir)

    if system_msgs:
        # 若抽取出的消息头部已有主系统提示，则避免重复。
        first_user = next((i for i, m in enumerate(messages_raw) if m.get("role") == "user"), len(messages_raw))
        head_system = [m for m in messages_raw[:first_user] if m.get("role") == "system"]
        if not head_system:
            messages_raw = system_msgs + messages_raw
        else:
            # 已有系统消息时不重复插入；记录原样。
            system_source += "（保留源消息内已有 system 消息）"
    prov["system_source"] = system_source

    # 连续 user 消息合并成轮后，若中间仍有“只有 user、没有 assistant 输出”的空轮，
    # 尽量剔除（尾轮可保留）；记录剔除结果供审计。
    messages_raw, excluded_empty_turns = exclude_empty_turns(messages_raw)
    if excluded_empty_turns:
        prov["excluded_empty_turns"] = excluded_empty_turns

    # 脱敏（在截断之前做，避免截断标记打断密钥匹配）。
    messages, redaction_count = redact_messages(messages_raw)
    # 个人信息脱敏（用户目录/用户名/会话与子智能体 ID/宿主提示词片段），
    # 同样必须在截断之前做，避免截断标记把 ID 或路径切断。
    messages, deid_stats = deidentify_messages(
        messages, host_injected_pred=is_host_injected_user_message
    )

    caps = spec.get("caps") or {}
    trimmed, truncations = trim_messages(messages, caps)

    # 把轮号附给截断记录：trim_messages 已经用轮号标注；统计时排除 system。
    turn_count = len(build_turn_index(trimmed))
    msg_tokens = estimate_messages_tokens(trimmed)

    # 计算每轮 token，便于核对体积分布。
    turns = build_turn_index(trimmed)
    turn_tokens = [
        estimate_messages_tokens(trimmed[t["start"] : t["end"]]) for t in turns
    ]

    probes_out: list[dict] = []
    for raw_probe in spec.get("probes") or []:
        probe = copy.deepcopy(raw_probe)
        evidence_turn = probe.get("evidence_seg_turn", probe.get("evidence_turn"))
        probe["evidence_seg_turn"] = evidence_turn
        probe["evidence_turn"] = evidence_turn
        # 统一字段顺序（也避免丢字段）
        probes_out.append(
            {
                "probe_id": probe.get("probe_id"),
                "ask_turn": probe.get("ask_turn"),
                "question": probe.get("question"),
                "answer": probe.get("answer"),
                "type": probe.get("type"),
                "evidence_seg_turn": evidence_turn,
                "evidence_turn": evidence_turn,
            }
        )
    # 探针字段与消息内容做一致的脱敏（伪值是同一确定性函数，字面校验不受影响）。
    probes_wrapped, probe_deid_stats = deidentify_fixture({"probes": probes_out})
    probes_out = probes_wrapped["probes"]
    for key, val in probe_deid_stats.items():
        if key in ("length_preserving", "token_diff_max_abs_pct"):
            # 等长占位的两个汇总键只属于消息侧（布尔标记不参与相加，否则 True+True=2）
            continue
        deid_stats[key] = deid_stats.get(key, 0) + val

    # 来源信息与消息走同一套文本脱敏（同一个确定性映射）：provenance 里有本机数据库
    # 绝对路径、rollout 路径、真实会话 ID（session_id / system_source）与空轮剔除
    # 记录里的原文预览；source 兜底值是本机路径或带真实会话 ID 的定位串——都不进
    # 公开夹具。source 的 ``~`` 前缀先展开成本机形式再脱敏，落盘形态与既有入库夹具
    # 一致（C:\Users\dev\... 占位 + 伪值 ID）。替换计数如实并入 deid_stats（口径与
    # 消息脱敏一致）；等长占位相关的两个汇总键只属于消息侧，不并入。
    source_value = str(Path(str(spec.get("source") or db_path)).expanduser())
    prov_wrapped, prov_deid_stats = deidentify_fixture(
        {"provenance": prov, "source": source_value}
    )
    prov = prov_wrapped["provenance"]
    source_value = prov_wrapped["source"]
    for key, val in prov_deid_stats.items():
        if key in ("length_preserving", "token_diff_max_abs_pct"):
            continue
        deid_stats[key] = deid_stats.get(key, 0) + val
    # meta 里单独落一份 excluded_empty_turns（与 prov 同源）：上面的脱敏产出的是新
    # 副本，meta 这份必须改用脱敏后的副本，否则空轮剔除记录里的原文预览会漏脱敏。
    excluded_empty_turns = prov.get("excluded_empty_turns", excluded_empty_turns)

    clean_messages = [_strip_private(m) for m in trimmed]
    fixture: dict[str, Any] = {
        "name": spec["name"],
        "source": source_value,
        "format": "openai",
        "messages": clean_messages,
        "probes": probes_out,
        "meta": {
            "description": spec.get("description", ""),
            "turns": turn_count,
            "message_count": len(clean_messages),
            "estimated_tokens": msg_tokens,
            "token_target": [TOKEN_TARGET_MIN, TOKEN_TARGET_MAX],
            "turn_tokens": turn_tokens,
            "provenance": prov,
            "excluded_empty_turns": excluded_empty_turns,
            "redaction_count": redaction_count,
            "deidentification": deid_stats,
            "truncation_count": len(truncations),
            "truncations": truncations,
        },
    }
    issues = validate_fixture(fixture)
    return fixture, issues


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def write_fixtures(
    *,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    db_path: Path = DEFAULT_DB,
    rollout_dir: Path = DEFAULT_ROLLOUT_DIR,
    only: list[str] | None = None,
    prefer_rollout: bool = False,
) -> dict[str, list[str]]:
    """生成并写出全部夹具，返回 {name: issues}。"""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    all_issues: dict[str, list[str]] = {}
    for spec in FIXTURE_SPECS:
        name = spec["name"]
        if only and name not in only:
            continue
        fixture, issues = build_fixture(
            spec, db_path=db_path, rollout_dir=rollout_dir, prefer_rollout=prefer_rollout
        )
        out_path = fixtures_dir / f"{name}.json"
        out_path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        all_issues[name] = issues
        meta = fixture["meta"]
        deid_total = sum(int(v) for v in (meta.get("deidentification") or {}).values())
        print(
            f"[extract] {name}: turns={meta['turns']} msgs={meta['message_count']} "
            f"tokens={meta['estimated_tokens']} probes={len(fixture['probes'])} "
            f"trunc={meta['truncation_count']} redact={meta['redaction_count']} "
            f"deid={deid_total} "
            f"src={meta['provenance'].get('kind')} -> {out_path}"
        )
        for issue in issues:
            print(f"  [issue] {issue}")
    return all_issues


def check_fixtures(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> dict[str, list[str]]:
    """只校验已有夹具文件。"""
    results: dict[str, list[str]] = {}
    for path in sorted(Path(fixtures_dir).glob("*.json")):
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            results[path.name] = [f"读取失败: {exc}"]
            continue
        if fixture.get("kind") == "autonomous":
            # 自主长跑夹具用自己的步骤/任务板/探针校验
            try:
                from eval.gen_autonomous_fixtures import validate_autonomous_fixture  # type: ignore
            except ImportError:  # pragma: no cover
                from gen_autonomous_fixtures import validate_autonomous_fixture  # type: ignore
            issues = validate_autonomous_fixture(fixture)
        else:
            issues = validate_fixture(fixture)
        results[fixture.get("name", path.stem)] = issues
        meta = fixture.get("meta") or {}
        print(
            f"[check] {fixture.get('name', path.stem)}: kind={fixture.get('kind', 'regular')} "
            f"turns={len(build_turn_index(fixture.get('messages', [])))} "
            f"steps={len(fixture.get('steps', [])) if fixture.get('steps') else '-'} "
            f"tokens={estimate_messages_tokens(fixture.get('messages', []))} probes={len(fixture.get('probes', []))} "
            f"issues={len(issues)}"
        )
        for issue in issues:
            print(f"  [issue] {issue}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从真实会话记录抽取回放评测夹具")
    parser.add_argument("--check", action="store_true", help="只校验 eval/fixtures 下已有夹具")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR, help="夹具输出/校验目录")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="ZCode CLI SQLite 库路径（rollout 缺失时回退）")
    parser.add_argument("--rollout-dir", type=Path, default=DEFAULT_ROLLOUT_DIR, help="rollout 目录（用于读取子智能体系统提示）")
    parser.add_argument("--only", action="append", default=None, help="只处理指定夹具名（可重复）")
    parser.add_argument("--prefer-rollout", action="store_true", help="rollout 文件存在时优先用 rollout 抽取")
    args = parser.parse_args(argv)

    if args.check:
        results = check_fixtures(args.fixtures_dir)
        return 1 if any(results.values()) else 0

    results = write_fixtures(
        fixtures_dir=args.fixtures_dir,
        db_path=args.db,
        rollout_dir=args.rollout_dir,
        only=args.only,
        prefer_rollout=args.prefer_rollout,
    )
    return 1 if any(results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
