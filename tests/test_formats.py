"""消息格式转换测试：OpenAI ↔ 规范化 ↔ Anthropic。"""
from __future__ import annotations

from autocondense.formats import (
    check_tool_pairing,
    convert_messages,
    detect_fmt,
    from_canonical,
    normalize_fmt,
    to_canonical,
)


OPENAI_SAMPLE = [
    {"role": "system", "content": "你是编程助手。"},
    {"role": "user", "content": "看看 src/app.py"},
    {
        "role": "assistant",
        "content": None,
        "reasoning_content": "先读文件",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "port = 8080\n"},
    {"role": "assistant", "content": "端口是 8080。"},
]


def test_openai_roundtrip_canonical_equal():
    canon = to_canonical(OPENAI_SAMPLE, "openai")
    back = from_canonical(canon, "openai")
    assert to_canonical(back, "openai") == canon
    # 工具调用参数被解析成对象，导出时序列化回 JSON 字符串
    assistant = [m for m in back if m["role"] == "assistant"][0]
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["name"] == "read_file"
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"path":"src/app.py"}'
    assert assistant["reasoning_content"] == "先读文件"
    # system 原文保留
    assert back[0] == {"role": "system", "content": "你是编程助手。"}
    # 工具消息保留信封与配对 id
    tool_msg = [m for m in back if m["role"] == "tool"][0]
    assert tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["name"] == "read_file"
    assert tool_msg["content"] == "port = 8080\n"
    assert check_tool_pairing(back, "openai") == []


def test_anthropic_roundtrip_and_shape():
    anthropic_msgs = [
        {"role": "user", "content": "看看 src/app.py"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "先读文件"},
                {"type": "text", "text": "我来读一下。"},
                {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "src/app.py"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "port = 8080"}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "端口是 8080。"}]},
    ]
    canon = to_canonical(anthropic_msgs, "anthropic")
    # tool_result 被规范化为独立的 tool 消息
    assert [m["role"] for m in canon] == ["user", "assistant", "tool", "assistant"]
    assert canon[2]["content"][0]["tool_call_id"] == "tu_1"
    assert canon[2]["content"][0]["content"] == "port = 8080"
    back = from_canonical(canon, "anthropic")
    # Anthropic messages 只允许 user/assistant
    assert all(m["role"] in ("user", "assistant") for m in back)
    # tool_use 后紧跟带 tool_result 的 user 消息
    assert back[1]["content"][2]["type"] == "tool_use"
    assert back[2]["role"] == "user"
    assert back[2]["content"][0]["type"] == "tool_result"
    assert back[2]["content"][0]["tool_use_id"] == "tu_1"
    assert to_canonical(back, "anthropic") == canon
    assert check_tool_pairing(back, "anthropic") == []


def test_cross_format_roundtrip_tool_pairing():
    # OpenAI → Anthropic → 规范化（system 不进 Anthropic messages，比较时去掉）
    canon = to_canonical(OPENAI_SAMPLE, "openai")
    non_system = [m for m in canon if m["role"] != "system"]
    anthropic_msgs = from_canonical(canon, "anthropic")
    assert all(m["role"] in ("user", "assistant") for m in anthropic_msgs)
    assert to_canonical(anthropic_msgs, "anthropic") == non_system
    assert check_tool_pairing(anthropic_msgs, "anthropic") == []
    # Anthropic → OpenAI → 规范化
    anthropic_msgs2 = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "grep", "input": {"q": "x"}},
                {"type": "tool_use", "id": "b", "name": "read", "input": {"p": "y"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "A"},
                {"type": "tool_result", "tool_use_id": "b", "content": "B", "is_error": True},
            ],
        },
    ]
    canon2 = to_canonical(anthropic_msgs2, "anthropic")
    openai_msgs = from_canonical(canon2, "openai")
    assert to_canonical(openai_msgs, "openai") == canon2
    assert [m["role"] for m in openai_msgs].count("tool") == 2
    assert check_tool_pairing(openai_msgs, "openai") == []
    # 再转回 Anthropic 时两个 tool_result 合并进同一条 user 消息
    anthropic_again = from_canonical(to_canonical(openai_msgs, "openai"), "anthropic")
    tool_results_msg = [m for m in anthropic_again if m["role"] == "user"][1]
    assert len(tool_results_msg["content"]) == 2
    assert tool_results_msg["content"][1]["is_error"] is True


def test_convert_messages_and_system_handling():
    out = convert_messages(OPENAI_SAMPLE, "openai", "anthropic")
    # 顶层 system 不在 Anthropic messages 里
    assert all(m["role"] != "system" for m in out)
    back = convert_messages(out, "anthropic", "openai")
    # 文本与工具往返后仍一致（顶层 system 已按 Anthropic 约定不进入 messages）
    expected_without_system = [m for m in to_canonical(OPENAI_SAMPLE, "openai") if m["role"] != "system"]
    assert to_canonical(back, "openai") == expected_without_system


def test_detect_fmt_and_pairing_check_orphan():
    assert detect_fmt(OPENAI_SAMPLE) == "openai"
    an = from_canonical(to_canonical(OPENAI_SAMPLE, "openai"), "anthropic")
    assert detect_fmt(an) == "anthropic"
    orphan = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "missing", "content": "x"},
    ]
    issues = check_tool_pairing(orphan, "openai")
    assert any("孤立" in i for i in issues)
    dangling = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
    ]
    issues2 = check_tool_pairing(dangling, "openai")
    assert any("没有结果" in i for i in issues2)


def test_format_aliases():
    assert normalize_fmt("openai") == "openai"
    assert normalize_fmt("openai_chat") == "openai"
    assert normalize_fmt("OPENAI-CHAT") == "openai"
    assert normalize_fmt("anthropic_messages") == "anthropic"
    assert normalize_fmt("gemini_generate_content") == "gemini"
    assert normalize_fmt("openai_responses") == "openai_responses"
    assert normalize_fmt("responses") == "openai_responses"
    # 别名参与转换
    assert convert_messages(OPENAI_SAMPLE, "openai_chat", "openai_chat")[0] == OPENAI_SAMPLE[0]


def test_gemini_roundtrip_preserves_signatures_and_tools():
    gemini_msgs = [
        {"role": "user", "parts": [{"text": "看 src/a.py"}]},
        {
            "role": "model",
            "parts": [
                {"text": "先想想", "thought": True, "thoughtSignature": "sig-think-1"},
                {"text": "我来读", "thoughtSignature": "sig-text-2"},
                {
                    "functionCall": {"id": "fc1", "name": "read_file", "args": {"path": "src/a.py"}},
                    "thoughtSignature": "sig-call-3",
                },
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "fc1",
                        "name": "read_file",
                        "response": {"content": "port = 8080"},
                    }
                }
            ],
        },
        {"role": "model", "parts": [{"text": "端口是 8080"}]},
    ]
    canon = to_canonical(gemini_msgs, "gemini")
    assert [m["role"] for m in canon] == ["user", "assistant", "tool", "assistant"]
    assistant_blocks = canon[1]["content"]
    assert assistant_blocks[0]["type"] == "reasoning"
    assert assistant_blocks[0]["thought_signature"] == "sig-think-1"
    assert assistant_blocks[1]["thought_signature"] == "sig-text-2"
    assert assistant_blocks[2]["type"] == "tool_call"
    assert assistant_blocks[2]["id"] == "fc1"
    assert assistant_blocks[2]["thought_signature"] == "sig-call-3"
    assert canon[2]["content"][0]["tool_call_id"] == "fc1"
    back = from_canonical(canon, "gemini")
    assert back == gemini_msgs  # 含 thoughtSignature，原样保留
    assert to_canonical(back, "gemini") == canon
    assert check_tool_pairing(back, "gemini") == []
    assert detect_fmt(back) == "gemini"
    # 输入里的 system 角色转成 user 文本前缀；canonical system 导出为 user
    sys_msgs = [{"role": "system", "parts": [{"text": "系统提示"}]}, {"role": "user", "parts": [{"text": "hi"}]}]
    sys_canon = to_canonical(sys_msgs, "gemini")
    assert all(m["role"] == "user" for m in sys_canon)
    assert "系统提示" in str(sys_canon)
    from_system = from_canonical([{"role": "system", "content": [{"type": "text", "text": "sys"}]}], "gemini")
    assert from_system[0]["role"] == "user"
    assert from_system[0]["parts"][0]["text"] == "sys"


def test_openai_responses_roundtrip_preserves_reasoning_and_tool_items():
    items = [
        {"role": "user", "content": "看 src/a.py"},
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "先想一下"}],
            "encrypted_content": "ENC_OPAQUE_123",
        },
        {"role": "assistant", "content": "我来读文件"},
        {
            "type": "function_call",
            "id": "fc_item_1",
            "call_id": "call_1",
            "name": "read_file",
            "arguments": '{"path":"src/a.py"}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": "port = 8080"},
        {"role": "assistant", "content": "端口是 8080"},
    ]
    canon = to_canonical(items, "openai_responses")
    # 连续 assistant / reasoning / function_call 归并成一条带 tool_call 的 assistant 消息
    assert [m["role"] for m in canon] == ["user", "assistant", "tool", "assistant"]
    ab = canon[1]["content"]
    assert [b["type"] for b in ab] == ["reasoning", "text", "tool_call"]
    assert ab[0]["encrypted_content"] == "ENC_OPAQUE_123"
    assert ab[0]["responses_item"]["encrypted_content"] == "ENC_OPAQUE_123"
    assert ab[2]["id"] == "call_1" and ab[2]["name"] == "read_file"
    assert canon[2]["content"][0]["tool_call_id"] == "call_1"
    back = from_canonical(canon, "openai_responses")
    assert back == items  # 含 encrypted_content / id / call_id 原样还原
    assert to_canonical(back, "openai_responses") == canon
    assert check_tool_pairing(back, "openai_responses") == []
    assert detect_fmt(back) == "openai_responses"
    # developer 角色原样保留
    dev_items = [{"role": "developer", "content": "规则"}, {"role": "user", "content": "hi"}]
    dev_canon = to_canonical(dev_items, "openai_responses")
    assert dev_canon[0]["role"] == "system" and dev_canon[0]["raw_role"] == "developer"
    assert from_canonical(dev_canon, "openai_responses") == dev_items
