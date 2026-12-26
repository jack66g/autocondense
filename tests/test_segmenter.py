"""切段与消息单元测试。"""
from __future__ import annotations

from autocondense.formats import make_assistant_message, make_message, make_system_message, make_user_message, text_block
from autocondense.segmenter import (
    get_prompt_message,
    segment_messages,
    segment_raw_text,
    segment_user_messages,
    split_preamble,
)


def _tool_call_block(cid, name, args):
    return {"type": "tool_call", "id": cid, "name": name, "arguments": args}


def _tool_result_block(cid, name, content):
    return {"type": "tool_result", "tool_call_id": cid, "name": name, "content": content, "is_error": False}


def _sample_messages():
    return [
        make_system_message("sys"),
        make_user_message("第一轮请求"),
        make_message(
            "assistant",
            [
                {"type": "reasoning", "text": "想一想"},
                text_block("调用工具"),
                _tool_call_block("c1", "read_file", {"path": "a.py"}),
            ],
        ),
        make_message("tool", [_tool_result_block("c1", "read_file", "content a")]),
        make_assistant_message("第一轮完成"),
        make_user_message("第二轮请求"),
        make_assistant_message("第二轮完成"),
    ]


def test_split_preamble_and_segments():
    msgs = _sample_messages()
    preamble, segs = split_preamble(msgs)
    assert len(preamble) == 1
    assert preamble[0]["role"] == "system"
    assert [s["seg_id"] for s in segs] == ["s001", "s002"]
    assert [s["turn"] for s in segs] == [1, 2]
    assert segs[0]["start_seq"] == 1
    assert segs[0]["end_seq"] == 5
    assert segs[1]["start_seq"] == 5
    assert segs[1]["end_seq"] == 7
    assert segs[0]["user_prompt"] == "第一轮请求"
    assert segs[1]["user_prompt"] == "第二轮请求"
    assert segment_messages(msgs) == segs


def test_units_kinds_and_text():
    seg = segment_messages(_sample_messages())[0]
    kinds = [u["type"] for u in seg["units"]]
    assert kinds == [
        "user",
        "reasoning",
        "assistant_text",
        "tool_call",
        "tool_result",
        "assistant_text",
    ]
    call = [u for u in seg["units"] if u["type"] == "tool_call"][0]
    assert call["id"] == "c1"
    assert call["name"] == "read_file"
    assert call["arguments"] == {"path": "a.py"}
    result = [u for u in seg["units"] if u["type"] == "tool_result"][0]
    assert result["tool_call_id"] == "c1"
    assert result["content"] == "content a"
    raw = segment_raw_text(seg)
    assert "第一轮请求" in raw
    assert "read_file" in raw
    assert "content a" in raw
    assert segment_user_messages(seg) == ["第一轮请求"]


def test_get_prompt_message_and_empty():
    msgs = _sample_messages()
    last = get_prompt_message(msgs)
    assert last is not None
    assert last["role"] == "user"
    assert segment_messages([]) == []
    # 没有 user 消息时全部进入前导，不产生段
    only_sys = [make_system_message("sys"), make_assistant_message("hi")]
    preamble, segs = split_preamble(only_sys)
    assert segs == []
    assert len(preamble) == 2


def test_seg_id_zero_padding():
    msgs = []
    for i in range(1, 12):
        msgs.append(make_user_message(f"q{i}"))
        msgs.append(make_assistant_message(f"a{i}"))
    segs = segment_messages(msgs)
    assert segs[0]["seg_id"] == "s001"
    assert segs[9]["seg_id"] == "s010"
    assert segs[10]["seg_id"] == "s011"


def test_split_preamble_with_boundaries_creates_subsegments():
    msgs = [
        make_user_message("问题"),
        make_assistant_message("步骤1"),
        make_assistant_message("步骤2"),
        make_assistant_message("步骤3"),
    ]
    # 边界在事实层 seq=2 与 seq=3：切出 s001 / s001.2 / s001.3
    segs = segment_messages(msgs, boundaries=[2, 3])
    assert [s["seg_id"] for s in segs] == ["s001", "s001.2", "s001.3"]
    assert all(s["turn"] == 1 for s in segs)
    assert segs[0]["messages"][0] == msgs[0]
    assert segs[0]["user_messages"] == ["问题"]
    assert segs[1]["user_messages"] == []
    assert segs[2]["user_messages"] == []
    assert segs[0]["ends_at_boundary"] is True
    assert segs[1]["ends_at_boundary"] is True
    assert segs[2]["ends_at_boundary"] is False
    assert [s["start_seq"] for s in segs] == [0, 2, 3]
    assert [s["end_seq"] for s in segs] == [2, 3, 4]


def test_consecutive_user_messages_merge_into_same_segment():
    msgs = [
        make_system_message("sys"),
        make_user_message("# Environment\n宿主注入的上下文"),
        make_user_message("You are powered by ..."),
        make_user_message("真正的问题一"),
        make_assistant_message("回答一"),
        make_user_message("Available agent types ..."),
        make_user_message("真正的问题二"),
        make_assistant_message("回答二"),
    ]
    preamble, segs = split_preamble(msgs)
    assert len(preamble) == 1
    assert [s["seg_id"] for s in segs] == ["s001", "s002"]
    assert [s["turn"] for s in segs] == [1, 2]
    assert segs[0]["user_messages"] == ["# Environment\n宿主注入的上下文", "You are powered by ...", "真正的问题一"]
    assert segs[1]["user_messages"] == ["Available agent types ...", "真正的问题二"]
    assert [u["type"] for u in segs[0]["units"]].count("user") == 3
    # 当前提示词取最后一条 user 消息
    assert get_prompt_message(msgs)["content"][0]["text"] == "真正的问题二"
    assert "真正的问题一" in segment_raw_text(segs[0])
    assert "宿主注入的上下文" in segment_raw_text(segs[0])
