"""回放评测架的离线单测：抽取、校验、指标、渲染与假引擎回放。

测试完全离线、快速；不依赖真实 autocondense 引擎，也不重放 12k+ token 大夹具。
"""
from __future__ import annotations

import copy
import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.common import (  # noqa: E402
    display_path,
    estimate_messages_tokens,
    estimate_tokens,
    is_prefix_messages,
    messages_to_text,
    percentile,
)
from eval.extract_fixtures import (  # noqa: E402
    DEFAULT_FIXTURES_DIR,
    build_turn_index,
    check_tool_pairing,
    exclude_empty_turns,
    extract_from_rollout,
    extract_from_sqlite,
    find_empty_turns,
    find_secrets,
    is_host_injected_user_message,
    redact_messages,
    trim_messages,
    turn_texts,
    validate_fixture,
)
from eval.fixture_specs import FIXTURE_SPECS  # noqa: E402
from eval.gen_autonomous_fixtures import (  # noqa: E402
    LONG_TOKEN_RANGE,
    SHORT_TOKEN_RANGE,
    generate_autonomous_fixture,
    validate_autonomous_fixture,
)
from eval import replay  # noqa: E402
from autocondense.summarize import SummaryRunnerError  # noqa: E402
from eval.strategies_blob import run_blob_baseline  # noqa: E402


# ---------------------------------------------------------------------------
# 公共小工具
# ---------------------------------------------------------------------------

def make_tiny_fixture(turns: int = 10) -> dict:
    """构造一个 10 轮小夹具（消息结构合法、探针答案只在第 1 轮）。"""
    messages = [{"role": "system", "content": "系统提示"}]
    for t in range(1, turns + 1):
        # 第 1 轮塞入两条只应存在于早期轮次的事实（任务细节 + 口令）
        extra = "；口令 alpha-one" if t == 1 else ""
        messages.append({"role": "user", "content": f"第{t}轮：请处理任务 {t} 的细节{extra}"})
        messages.append({"role": "assistant", "content": f"完成第{t}轮"})
    probes = [
        {
            "probe_id": "p1",
            "ask_turn": turns,
            "question": "最早要处理的任务细节是什么？",
            "answer": "请处理任务 1 的细节",
            "type": "value",
            "evidence_seg_turn": 1,
            "evidence_turn": 1,
        },
        {
            "probe_id": "p2",
            "ask_turn": turns,
            "question": "最早一轮的任务口令是什么？",
            "answer": "alpha-one",
            "type": "constraint",
            "evidence_seg_turn": 1,
            "evidence_turn": 1,
        },
    ]
    return {"name": "tiny", "source": "synthetic", "format": "openai", "messages": messages, "probes": probes}


# ---------------------------------------------------------------------------
# token 估算与文本提取
# ---------------------------------------------------------------------------

def test_token_estimation_rules():
    # CJK 每个 1 token，其他字符每个 0.25 token，向上取整
    assert estimate_tokens("中文abc") == 3  # 2 + 0.75 -> ceil 3
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0
    assert estimate_tokens("中") == 1
    # 消息文本提取包含 content、tool_calls 参数与 tool 结果
    msgs = [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": '{"path":"a.py"}'}}
        ]},
        {"role": "tool", "tool_call_id": "c1", "name": "Read", "content": "文件内容"},
    ]
    text = messages_to_text(msgs)
    assert "Read" in text and "a.py" in text and "文件内容" in text
    assert estimate_messages_tokens(msgs) > 0


# ---------------------------------------------------------------------------
# 夹具抽取：rollout / sqlite / 脱敏 / 截断
# ---------------------------------------------------------------------------

def test_extract_from_rollout_picks_latest_full_and_normalizes(tmp_path):
    rollout = tmp_path / "model-io-demo.jsonl"
    line1 = {
        "request": {
            "messagesKind": "full",
            "messageOffset": 0,
            "messageCount": 1,
            "body": {"system": [{"type": "text", "text": "You are ZCode, an interactive agent"}]},
            "messages": [{"role": "user", "content": "旧消息"}],
        }
    }
    line2 = {
        "request": {
            "messagesKind": "full",
            "messageOffset": 0,
            "messageCount": 4,
            "body": {"system": [{"type": "text", "text": "You are ZCode, an interactive agent"}]},
            "messages": [
                {"role": "user", "content": "请修一下，顺便测试密钥 sk-test1234567890abcdef 是否泄漏"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "reasoning", "text": "内部思考不要进夹具"},
                        {"type": "text", "text": "我先读取 config.py"},
                    ],
                    "toolCalls": [{"id": "call_1", "name": "Read", "input": {"file_path": "config.py"}}],
                },
                {"role": "tool", "toolCallId": "call_1", "toolName": "Read", "content": "port = 8000"},
            ],
        }
    }
    rollout.write_text(
        json.dumps(line1, ensure_ascii=False) + "\n" + json.dumps(line2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    messages, prov = extract_from_rollout(rollout)
    assert prov["kind"] == "rollout"
    assert prov["line_no"] == 1
    assert "tail_slice_only" not in prov
    # 主系统提示从 body.system 补到最前
    assert messages[0]["role"] == "system"
    assert "You are ZCode" in messages[0]["content"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assistant = messages[2]
    assert assistant["content"] == "我先读取 config.py"
    assert "内部思考" not in json.dumps(messages, ensure_ascii=False)
    assert assistant["tool_calls"][0]["id"] == "call_1"
    assert assistant["tool_calls"][0]["function"]["name"] == "Read"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"file_path": "config.py"}
    tool = messages[3]
    assert tool["role"] == "tool" and tool["tool_call_id"] == "call_1" and tool["content"] == "port = 8000"

    # 脱敏：密钥被替换，且不残留凭证样式
    redacted, count = redact_messages(messages)
    assert count >= 1
    assert "sk-test1234567890abcdef" not in json.dumps(redacted, ensure_ascii=False)
    assert "[REDACTED_SECRET]" in json.dumps(redacted, ensure_ascii=False)
    assert find_secrets(json.dumps(redacted, ensure_ascii=False)) == []
    # 不能把 <task-notification> 误判成密钥
    assert find_secrets("<task-notification>hello</task-notification>") == []


def test_extract_from_rollout_tail_slice_is_marked(tmp_path):
    rollout = tmp_path / "tail.jsonl"
    obj = {
        "request": {
            "messagesKind": "tail",
            "messageOffset": 10,
            "messageCount": 12,
            "body": {},
            "messages": [{"role": "user", "content": "尾部切片"}],
        }
    }
    rollout.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    messages, prov = extract_from_rollout(rollout)
    assert prov.get("tail_slice_only") is True
    assert len(messages) == 1 and messages[0]["role"] == "user"


def _make_sqlite_db(tmp_path: Path) -> Path:
    db = tmp_path / "db.sqlite"
    con = sqlite3.connect(db)
    cur = con.cursor()
    cur.execute("create table message (id text, session_id text, sequence integer, data text)")
    cur.execute("create table part (id text, message_id text, session_id text, sequence integer, data text)")
    rows = [
        ("m1", "s1", 1, {"role": "user", "semantics": {"kind": "user_prompt"}}),
        ("m2", "s1", 2, {"role": "assistant", "semantics": {"kind": "assistant_response"}}),
        ("m3", "s1", 3, {"role": "user", "semantics": {"kind": "todo_reminder"}}),
        ("m4", "s1", 4, {"role": "user", "semantics": {"kind": "user_prompt"}}),
        ("m5", "s1", 5, {"role": "assistant", "semantics": {"kind": "assistant_response"}}),
    ]
    for mid, sid, seq, data in rows:
        cur.execute("insert into message values (?,?,?,?)", (mid, sid, seq, json.dumps(data, ensure_ascii=False)))
    parts = [
        ("p1", "m1", "s1", 1, {"type": "text", "text": "第一轮用户消息"}),
        ("p2", "m2", "s1", 2, {"type": "reasoning", "text": "思考不应出现"}),
        ("p3", "m2", "s1", 3, {"type": "text", "text": "好的，我来读文件"}),
        ("p4", "m2", "s1", 4, {
            "type": "tool",
            "callID": "call_x",
            "tool": "Read",
            "state": {"status": "completed", "input": {"file_path": "a.py"}, "output": "line1\nline2"},
        }),
        ("p5", "m3", "s1", 5, {"type": "text", "text": "The TodoWrite tool hasn't been used recently. 提醒"}),
        ("p6", "m4", "s1", 6, {"type": "text", "text": "第二轮用户消息"}),
        ("p7", "m5", "s1", 7, {"type": "text", "text": "第二轮回答"}),
    ]
    for pid, mid, sid, seq, data in parts:
        cur.execute("insert into part values (?,?,?,?,?)", (pid, mid, sid, seq, json.dumps(data, ensure_ascii=False)))
    con.commit()
    con.close()
    return db


def test_extract_from_sqlite_reconstructs_openai_messages(tmp_path):
    db = _make_sqlite_db(tmp_path)
    messages, prov = extract_from_sqlite(db, "s1")
    assert prov["kind"] == "sqlite-reconstruct"
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "user", "user", "assistant"]
    assert messages[0]["content"] == "第一轮用户消息"
    assistant = messages[1]
    assert assistant["content"] == "好的，我来读文件"
    assert "思考不应出现" not in json.dumps(messages, ensure_ascii=False)
    call = assistant["tool_calls"][0]
    assert call["id"] == "call_x"
    assert call["function"]["name"] == "Read"
    assert json.loads(call["function"]["arguments"]) == {"file_path": "a.py"}
    assert messages[2]["tool_call_id"] == "call_x"
    assert messages[2]["content"] == "line1\nline2"
    # 工具调用与结果成对；m3 是宿主注入的 TodoWrite 提醒，不开启新轮，
    # 它留在消息流里并作为第 2 轮 start 前的连续注入；m4 才是第 2 轮真实 prompt。
    assert check_tool_pairing(messages) == []
    assert is_host_injected_user_message(messages[3]) is True
    assert is_host_injected_user_message(messages[4]) is False
    turns = build_turn_index(messages)
    assert len(turns) == 2
    assert turns[0] == {"turn": 1, "start": 0, "prompt_index": 0, "end": 3}
    assert turns[1] == {"turn": 2, "start": 3, "prompt_index": 4, "end": 6}
    assert find_empty_turns(messages, turns) == []
    assert messages[0]["_sem"] == "user_prompt"
    assert messages[3]["_sem"] == "todo_reminder"
    assert messages[4]["_sem"] == "user_prompt"
    assert replay.prompt_text_at(messages, 2) == "第二轮用户消息"

    # seq 切片：[1,2] 只拿第一轮及其工具调用结果
    sliced, _ = extract_from_sqlite(db, "s1", start_seq=1, end_seq=2)
    assert [m["role"] for m in sliced] == ["user", "assistant", "tool"]
    assert check_tool_pairing(sliced) == []


def test_trim_messages_truncates_and_keeps_json_and_pairs():
    messages = [
        {"role": "user", "content": "提醒" * 20, "_sem": "todo_reminder"},
        {
            "role": "assistant",
            "content": "助" * 50,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "arguments": json.dumps({"file_path": "a.py", "content": "x" * 200}, ensure_ascii=False),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "Write", "content": "y" * 200},
    ]
    caps = {
        "tool_output": 20,
        "tool_arguments": 10,
        "assistant_text": 10,
        "reminder_text": 5,
        "user_prompt": 100,
    }
    trimmed, log = trim_messages(messages, caps)
    assert len(trimmed) == len(messages)  # 只截断，不删除
    assert trimmed[0]["content"].startswith("提醒提醒提")
    assert "已截断" in trimmed[0]["content"]
    assert "已截断" in trimmed[1]["content"]
    # tool_calls 参数仍是合法 JSON，超长字符串被截断
    args = json.loads(trimmed[1]["tool_calls"][0]["function"]["arguments"])
    assert args["file_path"] == "a.py"
    assert "已截断" in args["content"] and len(args["content"]) < 200
    assert "已截断" in trimmed[2]["content"]
    kinds = {item["kind"] for item in log}
    assert {"reminder_text", "assistant_text", "tool_arguments", "tool_output"} <= kinds
    assert check_tool_pairing(trimmed) == []


def test_build_turn_index_ignores_host_injected_user_messages():
    msgs = [
        {"role": "system", "content": "系统前导"},
        {"role": "user", "content": "真实提示词"},
        {"role": "user", "content": "# Environment 宿主注入"},
        {"role": "user", "content": "Today's date is 2026-12-24."},
        {"role": "assistant", "content": "回答一"},
        {"role": "tool", "tool_call_id": "c1", "content": "工具结果"},
        {"role": "user", "content": "<task-notification>子任务完成</task-notification>"},
        {"role": "user", "content": "第二轮提示词"},
        {"role": "assistant", "content": "回答二"},
    ]
    turns = build_turn_index(msgs)
    # 第 1 轮：真实提示词 1 + 紧随其后的宿主注入，end 到下一轮 start；
    # 第 2 轮：紧邻真实提示词 7 前的注入 6 归入本轮 start，prompt_index 指向 7。
    assert turns == [
        {"turn": 1, "start": 1, "prompt_index": 1, "end": 6},
        {"turn": 2, "start": 6, "prompt_index": 7, "end": 9},
    ]
    assert replay.prompt_text_at(msgs, 1) == "真实提示词"
    assert replay.prompt_text_at(msgs, 2) == "第二轮提示词"
    assert find_empty_turns(msgs, turns) == []
    # 宿主注入识别：精确/包裹/泛化 hook 前缀；正文中间出现不算
    assert is_host_injected_user_message(msgs[2]) is True
    assert is_host_injected_user_message(msgs[3]) is True
    assert is_host_injected_user_message(msgs[6]) is True
    assert is_host_injected_user_message({"role": "user", "content": "<system-reminder>\nStop hook additional context: 压缩\n</system-reminder>"}) is True
    assert is_host_injected_user_message({"role": "user", "content": "SessionStart hook additional context: 初始化"}) is True
    assert is_host_injected_user_message({"role": "user", "content": "PostToolUse hook additional context: 注入"}) is True
    assert is_host_injected_user_message({"role": "user", "content": "请记住 Today's date is 很重要"}) is False
    assert is_host_injected_user_message({"role": "assistant", "content": "# Environment"}) is False
    assert is_host_injected_user_message({"role": "user", "content": "普通人类消息"}) is False
    # 截断日志的轮号：人类 prompt 与其后的宿主提醒同属第 1 轮，提醒按 reminder 上限截断
    trimmed, log = trim_messages(
        [
            {"role": "user", "content": "甲" * 20},
            {"role": "user", "content": "Today's date is " + "乙" * 20},
            {"role": "assistant", "content": "丙" * 20},
        ],
        {"reminder_text": 5, "assistant_text": 5},
    )
    assert len(trimmed) == 3
    assert {item["turn"] for item in log} == {1}
    assert trimmed[0]["content"] == "甲" * 20  # 人类 prompt 不受 reminder_text 上限影响
    assert trimmed[1]["content"].startswith("Today")
    # 即使源数据误标 _sem=user_prompt，宿主注入仍按 reminder_text 截断
    injected, injected_log = trim_messages(
        [{"role": "user", "content": "The TodoWrite tool hasn't been used recently " + "长" * 40, "_sem": "user_prompt"}],
        {"user_prompt": 100, "reminder_text": 10},
    )
    assert injected_log and injected_log[0]["kind"] == "reminder_text"
    assert injected_log[0]["kept_chars"] == 10
    assert "已截断" in injected[0]["content"]


def test_empty_turn_detection_and_exclusion():
    # 中间空轮：user 后面跟了 system 间隔，再出现下一条 user，导致中间轮只有 user 无 assistant
    msgs = [
        {"role": "system", "content": "前导"},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "孤立的 user 轮"},
        {"role": "system", "content": "间隔"},
        {"role": "user", "content": "u3"},
            {"role": "user", "content": "Today's date is 2026-12-24."},
        {"role": "assistant", "content": "a3"},
    ]
    turns = build_turn_index(msgs)
    assert len(turns) == 3
    assert find_empty_turns(msgs, turns) == [2]
    cleaned, removed = exclude_empty_turns(msgs)
    assert len(removed) == 1 and removed[0]["turn"] == 2
    assert find_empty_turns(cleaned) == []
    assert [m["content"] for m in cleaned if m["role"] == "assistant"] == ["a1", "a3"]
    # 只有 user 的尾轮允许保留
    tail = [
        {"role": "user", "content": "p1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "最后只提问"},
    ]
    assert find_empty_turns(tail) == [2]
    kept, removed_tail = exclude_empty_turns(tail)
    assert removed_tail == []
    assert kept == tail


# ---------------------------------------------------------------------------
# 夹具校验：已入库夹具必须全部合法
# ---------------------------------------------------------------------------

def test_checked_in_fixtures_are_valid_and_probes_are_literal():
    paths = sorted(Path(DEFAULT_FIXTURES_DIR).glob("*.json"))
    regular_paths = []
    autonomous_paths = []
    for path in paths:
        fixture = json.loads(path.read_text(encoding="utf-8"))
        if fixture.get("kind") == "autonomous":
            autonomous_paths.append((path, fixture))
        else:
            regular_paths.append((path, fixture))
    assert len(regular_paths) == 5, f"应有 5 个普通夹具，实际 {[p.name for p, _ in regular_paths]}"
    assert len(autonomous_paths) == 2, f"应有 2 个 autonomous 夹具，实际 {[p.name for p, _ in autonomous_paths]}"

    expected_turns = {
        "dev_autocondense": 4,
        "kernel_long_session": 8,
        "regular_session_3": 6,
        "multi_turn_ablation": 15,
        "chat_support": 60,
    }
    assert {fixture["name"] for _, fixture in regular_paths} == set(expected_turns)
    for spec in FIXTURE_SPECS:
        assert int(spec["caps"]["user_prompt"]) >= 2000
    for path, fixture in regular_paths:
        issues = validate_fixture(fixture)
        assert issues == [], f"{path.name} 校验失败: {issues}"
        msgs = fixture["messages"]
        turns = build_turn_index(msgs)
        assert len(turns) == expected_turns[fixture["name"]]
        assert len(turns) >= 2
        assert 8 <= len(fixture["probes"]) <= 12
        assert 12_000 <= estimate_messages_tokens(msgs) <= 30_000
        assert fixture["format"] == "openai"
        assert check_tool_pairing(msgs) == []
        assert find_empty_turns(msgs, turns) == []
        # 真实抽取夹具里存在宿主注入 user 消息（保留在流中但不开启新轮）；
        # 合成夹具（消融 + 纯文字客服）全部是真实人类轮。
        if fixture["name"] in ("multi_turn_ablation", "chat_support"):
            assert all(
                m.get("role") != "user" or not is_host_injected_user_message(m) for m in msgs
            )
        else:
            assert any(
                m.get("role") == "user" and is_host_injected_user_message(m) for m in msgs
            )
        for turn in turns:
            human = msgs[turn["prompt_index"]]
            assert human["role"] == "user"
            assert is_host_injected_user_message(human) is False
            assert turn["start"] <= turn["prompt_index"] < turn["end"]
        assert fixture["meta"]["turns"] == len(turns)
        assert len(fixture["meta"]["turn_tokens"]) == len(turns)
        # 真实人类 prompt 的截断上限 >= 2000（当前规格 4000），不会截到 200 字
        for item in fixture["meta"].get("truncations", []):
            if item.get("kind") == "user_prompt":
                assert item["kept_chars"] >= 2000
        assert find_secrets(json.dumps(fixture, ensure_ascii=False)) == []
        texts = turn_texts(msgs)
        for probe in fixture["probes"]:
            assert probe["answer"] in texts[probe["evidence_seg_turn"]], probe["probe_id"]
            assert probe["ask_turn"] > probe["evidence_seg_turn"], probe["probe_id"]
            for later in range(probe["evidence_seg_turn"] + 1, len(texts) + 1):
                assert probe["answer"] not in texts[later], f"{probe['probe_id']} 泄漏到第 {later} 轮"

    # autonomous 夹具：单提示词 + 25–40+ 工具步 + 任务板时间线 + 12 条探针
    expected_steps = {"autonomous_fullstack": 32, "autonomous_long_fullstack": 42}
    for path, fixture in autonomous_paths:
        issues = validate_autonomous_fixture(fixture)
        assert issues == [], f"{path.name} 校验失败: {issues}"
        assert fixture["name"] in expected_steps
        assert len(fixture["steps"]) == expected_steps[fixture["name"]]
        assert len(fixture["probes"]) == 12
        meta = fixture["meta"]
        assert meta["long"] is ("long" in fixture["name"])
        lo, hi = LONG_TOKEN_RANGE if meta["long"] else SHORT_TOKEN_RANGE
        tokens = estimate_messages_tokens(fixture["messages"])
        assert lo <= tokens <= hi
        assert len({p["type"] for p in fixture["probes"]}) >= 4
        # 所有步骤的 task_board 均为 5 个 todo，最终全部 done
        assert all(len(s["task_board"]) == 5 for s in fixture["steps"])
        assert all(item["status"] == "done" for item in fixture["steps"][-1]["task_board"])


def test_autonomous_generators_are_deterministic_and_tuned():
    short1 = generate_autonomous_fixture(long=False)
    short2 = generate_autonomous_fixture(long=False)
    long1 = generate_autonomous_fixture(long=True)
    long2 = generate_autonomous_fixture(long=True)
    assert short1 == short2
    assert long1 == long2
    assert validate_autonomous_fixture(short1) == []
    assert validate_autonomous_fixture(long1) == []
    assert SHORT_TOKEN_RANGE[0] <= short1["meta"]["estimated_tokens"] <= SHORT_TOKEN_RANGE[1]
    assert LONG_TOKEN_RANGE[0] <= long1["meta"]["estimated_tokens"] <= LONG_TOKEN_RANGE[1]
    # 长夹具 160k/20k 真实预算下应在 ~112k 触发，且最早触发步早于所有 ask_step
    usable, reserve = 160_000, 20_000
    first = None
    for step in long1["steps"]:
        hist = estimate_messages_tokens(long1["messages"][: step["message_start"]])
        ratio = hist / usable
        if ratio >= 0.7 or (usable - hist) < reserve or ratio >= 0.9:
            first = step["step"]
            break
    assert first is not None
    assert first <= 40
    assert min(int(p["ask_step"]) for p in long1["probes"]) > first


def test_validate_fixture_reports_bad_structures():
    bad = {
        "name": "bad",
        "format": "openai",
        "messages": [
            {"role": "system", "content": "系统里有答案词"},
            {"role": "user", "content": "第一轮内容"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}
                ],
            },
            {"role": "user", "content": "第二轮内容"},
        ],
        "probes": [
            {
                "probe_id": "p1",
                "ask_turn": 2,
                "question": "问一个不存在的事实",
                "answer": "第一轮内容",
                "type": "value",
                "evidence_seg_turn": 2,
            }
        ],
    }
    issues = validate_fixture(bad)
    joined = "\n".join(issues)
    assert "工具调用没有对应结果" in joined
    assert "必须晚于" in joined
    assert "answer 未在 evidence_seg_turn=2" in joined
    # 2 轮满足最低轮数；轮数不足的夹具另行校验
    one_turn = {
        "name": "one_turn",
        "format": "openai",
        "messages": [
            {"role": "user", "content": "唯一一轮"},
            {"role": "assistant", "content": "回答"},
        ],
        "probes": [],
    }
    assert any("真实人类轮数 1 少于 2" in x for x in validate_fixture(one_turn))
    assert "探针数量 1 不在 8-12 范围内" in joined
    assert "token 估算" in joined
    # 系统消息泄漏答案也要报错（答案在 evidence 轮不存在，但额外检查系统泄漏）
    leak = {
        "name": "leak",
        "format": "openai",
        "messages": [{"role": "system", "content": "关键字X"}, {"role": "user", "content": "轮一关键字X"}],
        "probes": [
            {
                "probe_id": "p1",
                "ask_turn": 2,
                "question": "问",
                "answer": "关键字X",
                "type": "value",
                "evidence_seg_turn": 1,
            }
        ],
    }
    assert any("system 消息中" in x for x in validate_fixture(leak))
    # 尾轮只有 user 消息允许保留；中间轮只有 user 消息（无 assistant 输出）必须报错
    assert not any("缺少 assistant 输出" in x for x in validate_fixture(bad))
    bare_mid = {
        "name": "bare_mid",
        "format": "openai",
        "messages": [
            {"role": "system", "content": "前导"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "中间空轮"},
            {"role": "system", "content": "间隔"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
        ],
        "probes": [],
    }
    issues = validate_fixture(bare_mid)
    assert any("第 2 轮只有 user 消息、缺少 assistant 输出" in x for x in issues)
    assert any("中间空轮，请重建夹具" in x for x in issues)


# ---------------------------------------------------------------------------
# 指标纯函数
# ---------------------------------------------------------------------------

def test_view_token_ratio_stats():
    stats = replay.compute_view_token_ratio([10, 20, 30], [100, 100, 100])
    assert stats["mean"] == pytest.approx(0.2)
    assert stats["final"] == pytest.approx(0.3)
    assert stats["min"] == pytest.approx(0.1)
    assert stats["max"] == pytest.approx(0.3)
    # 分母为 0 时按 1.0 保护
    assert replay.compute_view_token_ratio([10], [0])["ratios"] == [1.0]
    assert replay.compute_view_token_ratio([], [])["mean"] == 0.0


def test_prefix_stability_stats():
    a = {"role": "user", "content": "a"}
    b = {"role": "assistant", "content": "b"}
    views = [[a], [a, b], [b]]
    stats = replay.compute_prefix_stability(views)
    assert stats == {"pairs": 2, "stable": 1, "rate": 0.5}
    assert is_prefix_messages([a], [a, b]) is True
    assert is_prefix_messages([a, b], [a]) is False
    assert replay.compute_prefix_stability([views[0]]) == {"pairs": 0, "stable": 0, "rate": 1.0}


def test_latency_stats_and_percentile():
    assert percentile([], 0.95) == 0.0
    assert percentile([5.0], 0.95) == 5.0
    # sorted [20,40,60,80,100]；pos = 0.95 * 4 = 3.8 -> 80 + 0.8*(100-80) = 96
    assert percentile([100, 20, 40, 60, 80], 0.95) == pytest.approx(96.0)
    stats = replay.compute_latency_stats([100, 20, 40, 60, 80])
    assert stats["count"] == 5
    assert stats["first_ms"] == 100.0
    assert stats["mean_ms"] == pytest.approx(60.0)
    assert stats["p95_ms"] == pytest.approx(96.0)
    # warm 剔除首轮：sorted [20,40,60,80]；pos = 0.95 * 3 = 2.85 -> 60+0.85*20=77
    assert stats["warm_count"] == 4
    assert stats["warm_mean_ms"] == pytest.approx(50.0)
    assert stats["warm_p95_ms"] == pytest.approx(77.0)
    assert replay.compute_latency_stats([])["count"] == 0
    # 跨夹具 warm 可显式传入池化后的值
    custom = replay.compute_latency_stats([10, 20, 100, 40], warm_latency_ms=[20, 40])
    assert custom["warm_mean_ms"] == pytest.approx(30.0)
    assert custom["warm_p95_ms"] == pytest.approx(39.0)


def test_probe_recall_and_constraint_retention_stats():
    results = [
        {"probe_id": "p1", "type": "value", "in_view": True, "with_tool": True},
        {"probe_id": "p2", "type": "value", "in_view": False, "recall_hit": True, "with_tool": True},
        {"probe_id": "p3", "type": "constraint", "in_view": False, "with_tool": False},
        {"probe_id": "p4", "type": "correction", "in_view": True, "with_tool": True},
    ]
    inview = replay.summarize_probe_results(results, "in_view")
    assert inview["hits"] == 2 and inview["total"] == 4
    assert inview["rate"] == pytest.approx(0.5)
    assert inview["by_type"]["value"] == {"hits": 1, "total": 2, "rate": 0.5}
    assert inview["by_type"]["constraint"]["rate"] == 0.0
    assert inview["by_type"]["correction"]["rate"] == 1.0

    with_tool = replay.summarize_probe_results(results, "with_tool")
    assert with_tool["hits"] == 3 and with_tool["total"] == 4
    assert with_tool["rate"] == pytest.approx(0.75)

    # field 为 None 的结果不计入总数
    partial = [{"type": "value", "in_view": True, "with_tool": None}]
    assert replay.summarize_probe_results(partial, "with_tool") == {"hits": 0, "total": 0, "rate": None, "by_type": {}}

    retention = replay.summarize_constraint_retention(results, "in_view")
    assert retention == {"hits": 1, "total": 2, "rate": 0.5}
    assert replay.summarize_constraint_retention([{"type": "value", "in_view": True}]) is None


def test_aggregate_strategy_weighted_average():
    per_fixture = {
        "f1": {
            "turns": 2,
            "view_token_ratio": {"mean": 0.5, "final": 0.4},
            "probe_recall_inview": {
                "hits": 1,
                "total": 2,
                "by_type": {"value": {"hits": 1, "total": 1}, "constraint": {"hits": 0, "total": 1}},
            },
            "probe_recall_with_tool": {"hits": 2, "total": 2},
            "constraint_retention": {"hits": 0, "total": 1},
            "prefix_stability": {"pairs": 1, "stable": 1},
            "compression_events": 3,
            "before_turn_latency_ms": {"values_ms": [10, 20]},
            "elapsed_s": 1.0,
        },
        "f2": {
            "turns": 2,
            "view_token_ratio": {"mean": 0.25, "final": 0.2},
            "probe_recall_inview": {
                "hits": 2,
                "total": 2,
                "by_type": {"value": {"hits": 2, "total": 2}},
            },
            "probe_recall_with_tool": {"hits": 2, "total": 2},
            "constraint_retention": {"hits": 1, "total": 1},
            "prefix_stability": {"pairs": 1, "stable": 0},
            "compression_events": 2,
            "before_turn_latency_ms": {"values_ms": [100, 40]},
            "elapsed_s": 2.0,
        },
        "broken": {"error": "boom", "turns": 99},
    }
    summary = replay.aggregate_strategy(per_fixture)
    assert summary["fixture_count"] == 2
    assert summary["turns"] == 4
    assert summary["view_token_ratio"] == pytest.approx((0.5 * 2 + 0.25 * 2) / 4)
    assert summary["view_token_ratio_final"] == pytest.approx((0.4 * 2 + 0.2 * 2) / 4)
    assert summary["probe_recall_inview"]["hits"] == 3
    assert summary["probe_recall_inview"]["total"] == 4
    assert summary["probe_recall_inview"]["rate"] == pytest.approx(0.75)
    assert summary["probe_recall_inview"]["by_type"]["value"] == {"hits": 3, "total": 3, "rate": 1.0}
    assert summary["probe_recall_inview"]["by_type"]["constraint"] == {"hits": 0, "total": 1, "rate": 0.0}
    assert summary["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
    assert summary["constraint_retention"] == {"hits": 1, "total": 2, "rate": 0.5}
    assert summary["prefix_stability"] == {"pairs": 2, "stable": 1, "rate": 0.5}
    assert summary["compression_events"] == 5
    assert summary["elapsed_s"] == pytest.approx(3.0)
    lat = summary["before_turn_latency_ms"]
    assert lat["count"] == 4
    assert lat["mean_ms"] == pytest.approx(42.5)
    assert lat["p95_ms"] == pytest.approx(91.0)
    # warm 剔除每个夹具首轮：[20, 40]
    assert lat["warm_count"] == 2
    assert lat["warm_mean_ms"] == pytest.approx(30.0)
    assert lat["warm_p95_ms"] == pytest.approx(39.0)
    # 全失败夹具时返回空汇总
    empty = replay.aggregate_strategy({"broken": {"error": "boom", "turns": 99}})
    assert empty["fixture_count"] == 0 and empty["probe_recall_inview"] is None


# ---------------------------------------------------------------------------
# 基线回放、假引擎回放、报告渲染与 CLI
# ---------------------------------------------------------------------------

def test_replay_baselines_on_tiny_fixture():
    fixture = make_tiny_fixture()
    report = replay.run_replay(
        [fixture],
        strategies=[("full", None), ("tail_2", 2)],
        generated_at="2026-01-01T00:00:00+0000",
    )
    assert report["errors"] == []
    full = report["results"]["full"]["tiny"]
    tail = report["results"]["tail_2"]["tiny"]
    # full 视图等于全量历史：占比 1，探针全命中
    assert full["view_token_ratio"]["mean"] == pytest.approx(1.0)
    assert full["probe_recall_inview"]["rate"] == pytest.approx(1.0)
    assert full["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
    # tail_2 丢掉第 1 轮事实：探针应全部落空，且最终视图明显变小
    assert tail["probe_recall_inview"]["rate"] == pytest.approx(0.0)
    assert tail["probe_recall_with_tool"] is None
    assert tail["constraint_retention"]["rate"] == pytest.approx(0.0)
    assert tail["view_token_ratio"]["final"] < 0.6
    assert tail["turns"] == 10
    # 汇总加权：概率按探针加权
    assert report["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)
    assert report["summary"]["tail_2"]["probe_recall_inview"]["rate"] == pytest.approx(0.0)
    # 报告可 JSON 序列化且带 markdown
    blob = json.dumps(report, ensure_ascii=False)
    assert "markdown_table" in report and "策略" in report["markdown_table"]
    assert "tail_2" in blob and "tiny" in report["markdown_details"]


def test_run_replay_with_fake_engine_contract():
    fixture = make_tiny_fixture()

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.has_recall_tool = kwargs.get("has_recall_tool", True)

    class FakeView:
        def __init__(self, messages, meta):
            self.messages = messages
            self.meta = meta

    class FakeEngine:
        instances = []

        def __init__(self, store_dir, config=None, summary_runner=None):
            self.store_dir = store_dir
            self.config = config
            self.summary_runner = summary_runner
            self.before_calls = []
            self.after_calls = []
            self.take_job_calls = 0
            FakeEngine.instances.append(self)

        def before_turn(self, session_id, prompt, messages, task_board=None, usage=None, fmt="openai", summary_runner=None):
            self.before_calls.append((session_id, len(messages), fmt))
            # 模拟压缩：只保留系统消息 + 最后两条
            head = [m for m in messages[:1] if m.get("role") == "system"]
            view_msgs = head + messages[-2:] if len(messages) > 2 else list(messages)
            meta = {"compression_event": len(messages) % 3 == 0}
            return FakeView(view_msgs, meta)

        def after_turn(self, session_id, messages, task_board=None, fmt="openai"):
            self.after_calls.append((session_id, len(messages), fmt))
            return {}

        def take_summary_job(self, session_id):
            self.take_job_calls += 1
            return None

        def submit_summary_result(self, session_id, job_id, result=None, error=None):
            raise AssertionError("离线回放不应产生摘要任务")

        def context_recall(self, session_id, query, top_k=5):
            return [{"seg_id": "s1", "turn": 1, "text": "请处理任务 1 的细节；口令 alpha-one", "score": 1.0}]

    report = replay.run_replay(
        [fixture],
        strategies=[("autocondense", None)],
        engine_cls=FakeEngine,
        config_cls=FakeConfig,
        top_k=3,
        usable_tokens=4000,
        reserve_tokens=500,
        tail_turns=5,
    )
    assert report["errors"] == []
    assert report["config"]["engine_available"] is True
    result = report["results"]["autocondense"]["tiny"]
    # 两个 pass（无工具/有工具），每轮都调 before_turn 与 after_turn
    assert len(FakeEngine.instances) == 2
    configs = {inst.config.has_recall_tool for inst in FakeEngine.instances}
    assert configs == {False, True}
    for inst in FakeEngine.instances:
        assert len(inst.before_calls) == 10
        assert len(inst.after_calls) == 10
        assert all(call[2] == "openai" for call in inst.before_calls)
        assert inst.config.kwargs["usable_tokens"] == 4000
        assert inst.config.kwargs["reserve_tokens"] == 500
        assert inst.config.kwargs["tail_turns"] == 5
        # 离线回放（无 summary_runner）：引擎构造收 None、不进摘要任务循环
        assert inst.summary_runner is None
        assert inst.take_job_calls == 0
    # len(messages) 每轮为 2t，t=3,6,9 时被 3 整除 -> 每 pass 3 次压缩事件
    assert result["compression_events"] == 3
    assert result["passes"]["has_recall_tool_false"]["compression_events"] == 3
    assert result["passes"]["has_recall_tool_true"]["compression_events"] == 3
    # 无工具严格口径：旧事实不在 view；带工具：靠 context_recall 命中
    assert result["probe_recall_inview"]["rate"] == pytest.approx(0.0)
    assert result["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
    assert result["constraint_retention"]["rate"] == pytest.approx(0.0)
    with_tool_probes = result["probe_results_with_recall_tool"]
    assert all(p["recall_hit"] is True for p in with_tool_probes)
    lat = result["before_turn_latency_ms"]
    assert lat["count"] == 10 and lat["mean_ms"] >= 0.0
    assert report["summary"]["autocondense"]["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
    # 引擎不可用（导入失败）时应记录错误但基线仍运行
    report2 = replay.run_replay(
        [fixture],
        strategies=[("full", None)],
        engine_cls=None,
        config_cls=None,
    )
    assert report2["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)


def test_report_markdown_rendering():
    report = replay.run_replay([make_tiny_fixture()], strategies=[("full", None), ("tail_5", 5)])
    table = replay.render_summary_table(report)
    lines = table.splitlines()
    header = lines[0]
    for col in [
        "策略",
        "夹具数",
        "视图占比",
        "探针召回(in-view)",
        "探针召回(+回取工具)",
        "约束保留率",
        "前缀稳定率",
        "压缩事件数",
        "before_turn 延迟 P95(ms)",
    ]:
        assert col in header
    assert any(line.startswith("| full | 1 |") and "100.0% (2/2)" in line for line in lines)
    assert any(line.startswith("| tail_5 | 1 |") and "0.0% (0/2)" in line and "| — |" in line for line in lines)
    details = replay.render_detail_table(report)
    assert "tail_5" in details and "tiny" in details
    markdown = replay.render_markdown(report)
    assert "汇总" in markdown and "按夹具明细" in markdown


def test_usable_tokens_parsing_and_reserve_rule():
    assert replay.parse_usable_tokens(8000) == [8000]
    assert replay.parse_usable_tokens("8000,16000") == [8000, 16000]
    assert replay.parse_usable_tokens(" 8000, 8000 ,16000 ") == [8000, 16000]
    assert replay.parse_usable_tokens([16000, 8000]) == [16000, 8000]
    with pytest.raises(ValueError):
        replay.parse_usable_tokens("8000,abc")
    with pytest.raises(ValueError):
        replay.parse_usable_tokens("8000,0")
    with pytest.raises(ValueError):
        replay.parse_usable_tokens("")
    # reserve = min(reserve_arg, usable // 5)
    assert replay.reserve_for_usable(8000, 1500) == 1500
    assert replay.reserve_for_usable(16000, 1500) == 1500
    assert replay.reserve_for_usable(4000, 1500) == 800
    assert replay.reserve_for_usable(4000, 500) == 500
    assert replay.reserve_for_usable(8000, 0) == 0
    assert replay.profile_label(8000) == "压力档 8k"
    assert replay.profile_label(16000) == "常规档 16k"
    assert replay.profile_label(12000) == "中间档 12k"


def test_single_profile_backward_compat():
    report = replay.run_replay(
        [make_tiny_fixture()],
        strategies=[("full", None), ("tail_2", 2)],
        usable_tokens=8000,
        generated_at="2026-01-01T00:00:00+0000",
    )
    assert report["profile_order"] == ["8000"]
    assert set(report["profiles"].keys()) == {"8000"}
    prof = report["profiles"]["8000"]
    assert prof["label"] == "压力档 8k"
    assert prof["usable_tokens"] == 8000
    assert prof["reserve_tokens"] == 1500
    # 单档顶层保留旧结构，行为向后兼容
    assert report["results"] == prof["results"]
    assert report["summary"] == prof["summary"]
    assert report["config"]["usable_tokens"] == 8000
    assert report["config"]["reserve_tokens"] == 1500
    assert report["config"]["profiles"] == ["8000"]
    assert report["markdown_table"].startswith("| 策略 |")
    assert "压力档 8k" in prof["markdown_table"]
    assert "usable_tokens=8000" in prof["markdown_table"]


def test_multi_budget_profiles_and_report_md():
    report = replay.run_replay(
        [make_tiny_fixture()],
        strategies=[("full", None), ("tail_2", 2)],
        usable_tokens="8000,16000",
        generated_at="2026-01-02T00:00:00+0000",
    )
    assert report["profile_order"] == ["8000", "16000"]
    assert set(report["profiles"].keys()) == {"8000", "16000"}
    assert report["config"]["usable_tokens"] == [8000, 16000]
    assert report["config"]["reserve_tokens"] == [1500, 1500]
    # 多档按 profiles 分组，不在顶层混放单档结构
    assert "results" not in report and "summary" not in report
    for key, label in [("8000", "压力档 8k"), ("16000", "常规档 16k")]:
        prof = report["profiles"][key]
        assert prof["label"] == label
        assert prof["usable_tokens"] == int(key)
        assert prof["reserve_tokens"] == 1500
        assert set(prof["results"].keys()) == {"full", "tail_2"}
        assert prof["results"]["full"]["tiny"]["view_token_ratio"]["mean"] == pytest.approx(1.0)
        assert prof["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)
        assert label in prof["markdown_table"]
        assert f"usable_tokens={key}" in prof["markdown_table"]
        assert "| 策略 |" in prof["markdown_table"]
        assert label in prof["markdown_details"]
    # 顶层 markdown_table 汇总所有档位，每档各一张表
    assert "压力档 8k" in report["markdown_table"]
    assert "常规档 16k" in report["markdown_table"]
    rendered = replay.render_markdown(report)
    assert rendered.count("### 汇总（跨夹具加权平均）") == 2
    assert rendered.count("### 按夹具明细") == 2

    md = replay.render_report_md(report)
    for needle in [
        "# autocondense 回放评测报告",
        "生成时间",
        "2026-01-02",
        "## 1. 夹具清单",
        "| 夹具 |",
        "## 2. 每档汇总表",
        "压力档 8k",
        "常规档 16k",
        "## 3. 按夹具明细",
        "## 4. 配置与局限说明",
        "usable_tokens=8000",
        "usable_tokens=16000",
    ]:
        assert needle in md, needle


def test_multi_budget_fake_engine_profiles():
    fixture = make_tiny_fixture()

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.has_recall_tool = kwargs.get("has_recall_tool", True)

    class FakeView:
        def __init__(self, messages, meta):
            self.messages = messages
            self.meta = meta

    class FakeEngine:
        instances = []

        def __init__(self, store_dir, config=None, summary_runner=None):
            self.config = config
            self.before_calls = []
            self.after_calls = []
            FakeEngine.instances.append(self)

        def before_turn(self, session_id, prompt, messages, task_board=None, usage=None, fmt="openai", summary_runner=None):
            self.before_calls.append((session_id, len(messages), fmt))
            head = [m for m in messages[:1] if m.get("role") == "system"]
            view_msgs = head + messages[-2:] if len(messages) > 2 else list(messages)
            return FakeView(view_msgs, {"compression_event": len(messages) % 3 == 0})

        def after_turn(self, session_id, messages, task_board=None, fmt="openai"):
            self.after_calls.append((session_id, len(messages), fmt))
            return {}

        def context_recall(self, session_id, query, top_k=5):
            return [{"seg_id": "s1", "turn": 1, "text": "请处理任务 1 的细节；口令 alpha-one", "score": 1.0}]

    report = replay.run_replay(
        [fixture],
        strategies=[("autocondense", None)],
        engine_cls=FakeEngine,
        config_cls=FakeConfig,
        top_k=2,
        usable_tokens="8000,16000",
        reserve_tokens=1500,
    )
    assert report["profile_order"] == ["8000", "16000"]
    assert len(FakeEngine.instances) == 4  # 2 预算档 × 2 个 has_recall_tool pass
    combos = sorted(
        (
            inst.config.kwargs["usable_tokens"],
            inst.config.kwargs["reserve_tokens"],
            inst.config.kwargs["has_recall_tool"],
        )
        for inst in FakeEngine.instances
    )
    assert combos == [
        (8000, 1500, False),
        (8000, 1500, True),
        (16000, 1500, False),
        (16000, 1500, True),
    ]
    for key in ["8000", "16000"]:
        prof = report["profiles"][key]
        res = prof["results"]["autocondense"]["tiny"]
        assert res["compression_events"] == 3
        assert res["probe_recall_inview"]["rate"] == pytest.approx(0.0)
        assert res["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
        assert prof["summary"]["autocondense"]["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
        assert prof["errors"] == []


def test_replay_cli_writes_report(tmp_path):
    fixture = make_tiny_fixture()
    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir()
    (fixtures_dir / "tiny.json").write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "results" / "report.json"
    rc = replay.main(
        [
            "--fixtures",
            str(fixtures_dir),
            "--out",
            str(out),
            "--strategies",
            "full,tail_2",
        ]
    )
    assert rc == 0
    assert out.exists()
    report = json.loads(out.read_text(encoding="utf-8"))
    assert set(report["results"].keys()) == {"full", "tail_2"}
    assert report["fixtures"]["tiny"]["turns"] == 10
    assert report["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)
    # 默认随 --out 同目录写出 report.md
    md_path = out.parent / "report.md"
    assert md_path.exists()
    # report.json 里 report_md 只写显示值（用户目录前缀替换成 ~），不落本机绝对路径
    assert report["report_md"] == display_path(str(md_path))
    assert str(tmp_path) not in report["report_md"]
    assert report["report_md"].startswith("~")
    assert "配置与局限说明" in md_path.read_text(encoding="utf-8")


def test_replay_cli_multi_budget_report_md_options(tmp_path):
    fixture = make_tiny_fixture()
    fixtures_dir = tmp_path / "fixtures"
    fixtures_dir.mkdir()
    (fixtures_dir / "tiny.json").write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "results" / "report.json"
    rc = replay.main(
        [
            "--fixtures",
            str(fixtures_dir),
            "--out",
            str(out),
            "--strategies",
            "full,tail_2",
            "--usable-tokens",
            "8000,16000",
        ]
    )
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["profile_order"] == ["8000", "16000"]
    assert report["config"]["usable_tokens"] == [8000, 16000]
    md_path = out.parent / "report.md"
    assert md_path.exists()
    md = md_path.read_text(encoding="utf-8")
    assert "压力档 8k" in md and "常规档 16k" in md
    assert "配置与局限说明" in md
    # --report-md 指定路径时写到指定位置
    out2 = tmp_path / "other" / "r.json"
    md2 = tmp_path / "docs" / "r.md"
    rc2 = replay.main(
        [
            "--fixtures",
            str(fixtures_dir),
            "--out",
            str(out2),
            "--report-md",
            str(md2),
            "--strategies",
            "full",
            "--usable-tokens",
            "8000",
        ]
    )
    assert rc2 == 0
    assert md2.exists()
    assert not (out2.parent / "report.md").exists()
    assert "压力档 8k" in md2.read_text(encoding="utf-8")
    # 非法 --usable-tokens 返回非零
    rc3 = replay.main(["--fixtures", str(fixtures_dir), "--out", str(out2), "--usable-tokens", "8000,abc"])
    assert rc3 == 2



# ---------------------------------------------------------------------------
# 新策略 / autonomous / 真实预算 / LLM 跳过路径
# ---------------------------------------------------------------------------

def make_tiny_autonomous_fixture(steps: int = 8, *, long: bool = False) -> dict:
    """构造一个小型 autonomous 夹具（单提示词 + steps 个工具步 + 任务板）。"""
    prompt = "完成小项目：所有读写必须记录日志。"
    messages: list[dict] = [{"role": "user", "content": prompt}]
    step_items: list[dict] = []
    for k in range(1, steps + 1):
        start = len(messages)
        cid = f"call_s{k:02d}"
        if k == 1:
            assistant = "读取规格文件。"
            call = {"id": cid, "type": "function", "function": {"name": "Read", "arguments": json.dumps({"file_path": "s.md"})}}
            tool_out = "约束：必须只读；alpha-token-42"
        elif k == 2:
            assistant = "写实现并记录结果。"
            call = {"id": cid, "type": "function", "function": {"name": "Write", "arguments": json.dumps({"file_path": "a.py"})}}
            tool_out = "created beta-value=77"
        else:
            assistant = f"继续步骤 {k}。"
            call = {"id": cid, "type": "function", "function": {"name": "Bash", "arguments": json.dumps({"command": f"step {k}"})}}
            tool_out = f"step {k} done"
        messages.append({"role": "assistant", "content": assistant, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": cid, "name": call["function"]["name"], "content": tool_out})
        board = []
        for tid in ("T1", "T2", "T3"):
            if k >= steps and tid == "T3":
                st = "done"
            elif k >= 3 and tid == "T2":
                st = "done"
            elif k >= 2 and tid == "T1":
                st = "done"
            elif tid == "T1":
                st = "doing"
            else:
                st = "todo"
            board.append({"id": tid, "title": f"任务 {tid}", "status": st})
        step_items.append(
            {
                "step": k,
                "description": f"步骤 {k}",
                "task_board": board,
                "message_start": start,
                "message_end": len(messages),
            }
        )
    probes = [
        {"probe_id": "tp_v1", "type": "value", "evidence_step": 1, "ask_step": steps,
         "question": "第一步给出的令牌是什么？", "answer": "alpha-token-42"},
        {"probe_id": "tp_c1", "type": "constraint", "evidence_step": 1, "ask_step": steps,
         "question": "第一步约束原文是什么？", "answer": "必须只读"},
        {"probe_id": "tp_v2", "type": "value", "evidence_step": 2, "ask_step": steps,
         "question": "第二步写出的值是什么？", "answer": "beta-value=77"},
    ]
    return {
        "name": "tiny_autonomous_long" if long else "tiny_autonomous",
        "kind": "autonomous",
        "source": "synthetic",
        "format": "openai",
        "messages": messages,
        "steps": step_items,
        "probes": probes,
        "meta": {"long": long, "steps": steps, "turns": 1, "description": "tiny autonomous fixture"},
    }


class _FakeLLMConfig:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.has_recall_tool = kwargs.get("has_recall_tool", True)


class _FakeLLMView:
    def __init__(self, messages, meta):
        self.messages = messages
        self.meta = meta


class _FakeEngineBase:
    instances: list = []

    def __init__(self, store_dir, config=None, summary_runner=None):
        self.store_dir = store_dir
        self.config = config
        self.summary_runner = summary_runner
        self.before_calls = []
        self.after_calls = []
        self.take_job_calls = 0
        type(self).instances.append(self)

    def before_turn(self, session_id, prompt, messages, task_board=None, usage=None, fmt="openai", summary_runner=None):
        self.before_calls.append(
            {"session_id": session_id, "prompt": prompt, "n_messages": len(messages),
             "task_board": copy.deepcopy(task_board), "fmt": fmt, "summary_runner": summary_runner}
        )
        head = [m for m in messages[:1] if m.get("role") in ("system", "user")]
        if task_board is not None:
            view_msgs = head + messages[-1:] if len(messages) > 1 else list(messages)
        else:
            view_msgs = head + messages[-2:] if len(messages) > 2 else list(messages)
        meta = {"compression_event": len(messages) % 3 == 0}
        return _FakeLLMView(view_msgs, meta)

    def after_turn(self, session_id, messages, task_board=None, fmt="openai"):
        self.after_calls.append(
            {"session_id": session_id, "n_messages": len(messages),
             "task_board": copy.deepcopy(task_board), "fmt": fmt}
        )
        return {}

    def take_summary_job(self, session_id):
        self.take_job_calls += 1
        return None

    def submit_summary_result(self, session_id, job_id, result=None, error=None):
        raise AssertionError("离线回放不应产生摘要任务")

    def context_recall(self, session_id, query, top_k=5):
        return [{"seg_id": "s1", "turn": 1, "text": "alpha-token-42 beta-value=77 必须只读", "score": 1.0}]


def test_whole_summary_baseline_and_rendering():
    fixture = make_tiny_fixture()
    result = replay.run_whole_summary_strategy(fixture, usable=80, reserve=20)
    assert result["turns"] == 10
    assert result["compression_events"] >= 1
    assert result["first_compression_step"] is not None
    assert result["view_token_ratio"]["mean"] > 0.0
    assert result["probe_recall_inview"]["total"] == 2
    assert result["probe_recall_with_tool"] is None
    assert result["constraint_retention"] is not None
    assert result["before_turn_latency_ms"]["count"] == 10
    # 离线（LLM 未启用）：语义统计块带 unjudged/complete，但无未判分探针
    assert result["probe_semantic_recall"] == {"in_view": None, "with_tool": None, "unjudged": 0, "complete": True}
    from eval.strategies_extra import render_whole_summary, build_pseudo_segment

    seg = build_pseudo_segment(fixture["messages"][:3])
    summary = {
        "conclusion": ["结论A"],
        "reusable_details": ["细节X"],
        "decisions": ["决策D"],
        "pitfalls": ["坑P"],
        "user_messages": ["用户原话U"],
        "remaining_work": ["剩余R"],
    }
    text = render_whole_summary(summary)
    for needle in ["【整篇摘要】", "结论A", "细节X", "决策D", "坑P", "用户原话U", "剩余R"]:
        assert needle in text
    assert seg["user_messages"]
    assert result["elapsed_s"] >= 0.0


def test_token_totals_recorded_and_aggregated():
    """token 记账字段：任务记录带 view_tokens_total / full_tokens_total，并进入档位汇总。"""
    fixture = make_tiny_fixture(turns=10)
    msgs = fixture["messages"]
    turns = build_turn_index(msgs)
    expected_full = sum(
        estimate_messages_tokens(msgs[: int(t.get("prompt_index", t["start"])) + 1]) for t in turns
    )
    # full 基线：视图=全量，两本总账相等
    base = replay.run_baseline_strategy(fixture, "full")
    assert base["full_tokens_total"] == expected_full
    assert base["view_tokens_total"] == expected_full

    # whole_summary：压缩后每轮视图 ≤ 全量，总账成立。
    # 注入新契约的假 summary_runner（docs/架构与逻辑.md §6 伪任务 → blob 形状响应），
    # 避免依赖 autocondense 包。
    class _FakeSummaryRunner:
        def __call__(self, task):
            payload = json.loads(task["request"]["user"])
            segs = payload.get("segments") or []
            seg_ids = [s["seg_id"] for s in segs]
            return {
                "items": [
                    {"id": f"n{i}", "kind": "done", "text": f"假摘要 {sid}", "source_seg_ids": [sid]}
                    for i, sid in enumerate(seg_ids, start=1)
                ],
                "facts": [],
                "state_delta": {"goal": "", "next_step": ""},
                "coverage": {"seg_ids": seg_ids, "complete": True},
            }

    ws = replay.run_whole_summary_strategy(
        fixture, usable=80, reserve=20, summary_runner=_FakeSummaryRunner()
    )
    assert ws["full_tokens_total"] == expected_full
    assert 0 < ws["view_tokens_total"] <= ws["full_tokens_total"]
    # 回放聚合：任务记录与 summary 都带这两本总账
    _FakeEngineBase.instances = []
    report = replay.run_replay(
        [fixture],
        strategies=[("full", None), ("tail_5", 5), ("whole_summary", None), ("autocondense", None)],
        engine_cls=_FakeEngineBase,
        config_cls=_FakeLLMConfig,
        generated_at="2026-01-12T00:00:00+0000",
    )
    for strat in ("full", "tail_5", "whole_summary", "autocondense"):
        task = report["results"][strat]["tiny"]
        assert 0 < task["view_tokens_total"] <= task["full_tokens_total"] == expected_full
        s = report["summary"][strat]
        assert s["view_tokens_total"] == pytest.approx(task["view_tokens_total"])
        assert s["full_tokens_total"] == expected_full


def test_blob_baseline_task_shape_and_metrics():
    """整块摘要基线：任务描述符合 docs/架构与逻辑.md §6.2 请求契约，产出同口径指标与 token 总账。"""
    fixture = make_tiny_fixture(turns=10)
    calls: list[dict] = []

    def runner(task: dict):
        calls.append(task)
        payload = json.loads(task["request"]["user"])
        segs = payload["segments"]
        items = [
            {
                "id": f"n{i}",
                "kind": "done",
                "text": f"第{s['turn']}轮已沟通并登记。",
                "source_seg_ids": [s["seg_id"]],
                "status": "keep",
                "superseded_by": None,
                "reason": "",
            }
            for i, s in enumerate(segs, start=1)
        ]
        facts = [
            {"text": s["user_messages"][0], "source_seg_id": s["seg_id"], "kind": "fact"}
            for s in segs
            if s["user_messages"]
        ]
        return {
            "items": items,
            "facts": facts,
            "state_delta": {"goal": "处理任务", "next_step": ""},
            "coverage": {"seg_ids": [s["seg_id"] for s in segs], "complete": True},
            "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
        }

    result = run_blob_baseline(
        fixture, runner=runner, usable_tokens=100, reserve_tokens=20, keep_turns=2
    )
    assert calls
    task = calls[0]
    assert task["request"]["system"] and task["job_id"]
    payload = json.loads(task["request"]["user"])
    assert {"plan", "current_items", "segments"} <= set(payload.keys())
    assert payload["plan"]["reason"] == "soft_watermark"
    assert payload["plan"]["segments_to_fold"] == [s["seg_id"] for s in payload["segments"]]
    seg0 = payload["segments"][0]
    assert {"seg_id", "turn", "user_messages", "text"} <= set(seg0.keys())
    assert "请处理任务" in seg0["user_messages"][0]  # 用户原话逐字进入请求
    assert result["compression_events"] >= 1
    assert result["first_compression_step"] is not None
    assert result["fold_calls"] == len(calls)
    assert result["fold_failures"] == 0
    assert result["llm_usage"]["summary_calls"] == len(calls)
    assert result["llm_usage"]["summary_failures"] == 0
    assert result["llm_usage"]["usage"]["total_tokens"] == 40 * len(calls)
    assert result["view_tokens_total"] > 0 and result["full_tokens_total"] > 0
    assert result["probe_recall_inview"]["total"] == 2
    assert result["probe_recall_inview"]["rate"] == pytest.approx(1.0)  # 逐字事实进块后可召回
    assert result["probe_recall_with_tool"] is None
    assert result["max_view_over_budget"] > 0.0


def test_blob_baseline_failure_keeps_previous_blob_and_records():
    """调用失败：保留上一版摘要块并记录失败，不产生压缩事件。"""
    fixture = make_tiny_fixture(turns=10)
    calls: list[dict] = []

    def failing_runner(task: dict):
        calls.append(task)
        return None

    result = run_blob_baseline(
        fixture, runner=failing_runner, usable_tokens=100, reserve_tokens=20
    )
    assert result["fold_calls"] == len(calls) > 0
    assert result["fold_failures"] == result["fold_calls"]
    assert result["llm_usage"]["summary_failures"] == result["fold_calls"]
    assert result["llm_usage"]["summary_failures_by_kind"].get("bad_response") == result["fold_calls"]
    assert result["last_error"]
    assert result["compression_events"] == 0
    assert result["first_compression_step"] is None


def test_blob_baseline_runner_exception_and_coverage_failure():
    """runner 抛异常与覆盖率检查不通过都按失败路径处理（异常用引擎的 SummaryRunnerError）。"""
    fixture = make_tiny_fixture(turns=8)

    def raising_runner(task: dict):
        raise SummaryRunnerError("http", "HTTP 429: rate limited")

    result = run_blob_baseline(fixture, runner=raising_runner, usable_tokens=100, reserve_tokens=20)
    assert result["fold_failures"] >= 1
    assert "429" in result["last_error"]
    assert result["llm_usage"]["summary_failures_by_kind"].get("http") >= 1
    assert result["compression_events"] == 0

    def no_coverage_runner(task: dict):
        payload = json.loads(task["request"]["user"])
        segs = payload["segments"]
        return {
            "items": [{"id": "n1", "text": "摘要", "source_seg_ids": [segs[0]["seg_id"]]}],
            "coverage": {"seg_ids": [segs[0]["seg_id"]], "complete": False},
        }

    result2 = run_blob_baseline(fixture, runner=no_coverage_runner, usable_tokens=100, reserve_tokens=20)
    assert result2["fold_failures"] >= 1
    assert "覆盖率" in result2["last_error"]
    assert result2["compression_events"] == 0


def test_blob_baseline_wired_into_replay_and_rendered():
    """blob_baseline 接入回放：可选策略（不在默认列表）、结果与汇总可渲染。"""
    parsed = replay.parse_strategies("full,blob_baseline", 5)
    assert ("blob_baseline", None) in parsed
    assert "blob_baseline" not in [n for n, _ in replay._default_strategies()]
    fixture = make_tiny_fixture(turns=10)
    _FakeEngineBase.instances = []
    report = replay.run_replay(
        [fixture],
        strategies=[("full", None), ("blob_baseline", None)],
        engine_cls=_FakeEngineBase,
        config_cls=_FakeLLMConfig,
        usable_tokens=100,
        reserve_tokens=20,
        generated_at="2026-01-13T00:00:00+0000",
    )
    assert report["errors"] == []
    res = report["results"]["blob_baseline"]["tiny"]
    assert "error" not in res
    assert res["compression_events"] >= 1
    assert res["view_tokens_total"] > 0 and res["full_tokens_total"] > 0
    assert report["summary"]["blob_baseline"]["fixture_count"] == 1
    assert report["summary"]["blob_baseline"]["view_tokens_total"] == pytest.approx(res["view_tokens_total"])
    md = replay.render_report_md(report)
    assert "blob_baseline" in md


def test_blob_baseline_rejected_for_autonomous_fixtures():
    """blob_baseline 仅支持普通多轮夹具；autonomous 夹具记录错误并跳过。"""
    fixture = make_tiny_autonomous_fixture(steps=4)
    _FakeEngineBase.instances = []
    report = replay.run_replay(
        [fixture],
        strategies=[("blob_baseline", None)],
        engine_cls=_FakeEngineBase,
        config_cls=_FakeLLMConfig,
        generated_at="2026-01-14T00:00:00+0000",
    )
    sec = report["autonomous"]["8000"]
    res = sec["results"]["blob_baseline"]["tiny_autonomous"]
    assert "error" in res and "仅支持普通多轮夹具" in res["error"]
    assert sec["summary"]["blob_baseline"]["fixture_count"] == 0


def test_default_strategies_parse_and_run_with_fake_engine():
    parsed = replay.parse_strategies(replay.DEFAULT_STRATEGIES, 5)
    assert [name for name, _ in parsed] == [
        "full", "tail_5", "whole_summary", "autocondense_noprompt", "autocondense"
    ]
    fixture = make_tiny_fixture()
    _FakeEngineBase.instances = []
    report = replay.run_replay(
        [fixture],
        strategies=parsed,
        engine_cls=_FakeEngineBase,
        config_cls=_FakeLLMConfig,
        generated_at="2026-01-03T00:00:00+0000",
    )
    assert report["errors"] == []
    assert set(report["results"].keys()) == {
        "full", "tail_5", "whole_summary", "autocondense_noprompt", "autocondense"
    }
    assert report["summary"]["whole_summary"]["fixture_count"] == 1
    assert report["summary"]["autocondense"]["probe_recall_inview"]["total"] == 2
    assert report["summary"]["tail_5"]["probe_recall_inview"]["rate"] == pytest.approx(0.0)
    assert len(_FakeEngineBase.instances) == 4
    prompt_aware_vals = sorted(inst.config.kwargs.get("prompt_aware") for inst in _FakeEngineBase.instances)
    assert prompt_aware_vals == [False, False, True, True]
    assert report["config"]["prompt_aware_supported"] is True
    assert report["llm_status"].startswith("skipped:")


def test_noprompt_skipped_when_config_lacks_prompt_aware():
    fixture = make_tiny_fixture()

    class StrictConfig:
        def __init__(self, usable_tokens, reserve_tokens, tail_turns, has_recall_tool):
            self.usable_tokens = usable_tokens
            self.reserve_tokens = reserve_tokens
            self.tail_turns = tail_turns
            self.has_recall_tool = has_recall_tool

    _FakeEngineBase.instances = []
    report = replay.run_replay(
        [fixture],
        strategies=[("autocondense_noprompt", None), ("autocondense", None)],
        engine_cls=_FakeEngineBase,
        config_cls=StrictConfig,
        generated_at="2026-01-04T00:00:00+0000",
    )
    assert report["config"]["prompt_aware_supported"] is False
    nop = report["results"]["autocondense_noprompt"]["tiny"]
    assert "error" in nop and "prompt_aware" in nop["error"]
    normal = report["results"]["autocondense"]["tiny"]
    assert "error" not in normal
    assert report["summary"]["autocondense"]["fixture_count"] == 1
    assert report["summary"]["autocondense_noprompt"]["fixture_count"] == 0
    assert any(e.get("strategy") == "autocondense_noprompt" for e in report["errors"])
    md = replay.render_report_md(report)
    assert "不支持 prompt_aware" in md


def test_autonomous_harness_with_fake_engine_and_task_board():
    fixture = make_tiny_autonomous_fixture(steps=8)
    _FakeEngineBase.instances = []
    report = replay.run_replay(
        [fixture],
        strategies=[
            ("full", None),
            ("tail_5", 5),
            ("whole_summary", None),
            ("autocondense_noprompt", None),
            ("autocondense", None),
        ],
        engine_cls=_FakeEngineBase,
        config_cls=_FakeLLMConfig,
        usable_tokens=8000,
        reserve_tokens=1500,
        generated_at="2026-01-05T00:00:00+0000",
    )
    assert report["errors"] == []
    assert set(report["autonomous"].keys()) == {"8000"}
    sec = report["autonomous"]["8000"]
    assert sec["summary"]["full"]["steps"] == 8
    assert sec["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)
    assert sec["summary"]["tail_5"]["probe_recall_inview"]["rate"] == pytest.approx(0.0)
    auto = sec["results"]["autocondense"]["tiny_autonomous"]
    assert auto["steps"] == 8
    assert auto["compression_events"] == 3
    assert auto["first_compression_step"] == 2
    assert auto["probe_recall_inview"]["rate"] == pytest.approx(0.0)
    assert auto["probe_recall_with_tool"]["rate"] == pytest.approx(1.0)
    assert sec["summary"]["autocondense"]["first_compression_step"] == 2
    assert len(_FakeEngineBase.instances) == 4
    for inst in _FakeEngineBase.instances:
        assert len(inst.before_calls) == 8
        assert len(inst.after_calls) == 8
        assert inst.before_calls[0]["n_messages"] == 1
        assert inst.before_calls[0]["prompt"] == fixture["messages"][0]["content"]
        assert inst.before_calls[2]["task_board"] == fixture["steps"][2]["task_board"]
        assert inst.after_calls[0]["n_messages"] == fixture["steps"][0]["message_end"]
        assert inst.after_calls[0]["task_board"] == fixture["steps"][0]["task_board"]
    names = [n for n, _ in replay.parse_strategies(replay.DEFAULT_STRATEGIES, 5)]
    table = replay.render_autonomous_summary_table(sec["summary"], names)
    assert "首次压缩步" in table and "视图占比(mean/终/max)" in table
    assert "autocondense" in table
    details = replay.render_autonomous_detail_table(sec["results"], report["fixtures"], names)
    assert "tiny_autonomous" in details
    md = replay.render_report_md(report)
    assert "## 5. 自主长跑" in md and "## 6. 真实预算（160k）长会话" in md


def test_real_budget_long_section():
    fixture = make_tiny_autonomous_fixture(steps=4, long=True)
    report = replay.run_replay(
        [fixture],
        strategies=[("full", None)],
        engine_cls=_FakeEngineBase,
        config_cls=_FakeLLMConfig,
        usable_tokens=8000,
        long_usable_tokens=160000,
        long_reserve_tokens=20000,
        generated_at="2026-01-06T00:00:00+0000",
    )
    rb = report["real_budget"]
    assert isinstance(rb, dict)
    assert rb["usable_tokens"] == 160000
    assert rb["reserve_tokens"] == 20000
    assert rb["results"]["full"]["tiny_autonomous_long"]["steps"] == 4
    assert rb["summary"]["full"]["steps"] == 4
    assert report["config"]["long_usable_tokens"] == 160000
    assert report["config"]["long_reserve_tokens"] == 20000
    md = replay.render_report_md(report)
    assert "## 6. 真实预算（160k）长会话" in md
    assert "真实预算（160k，reserve=20000）" in md
    rendered = replay.render_markdown(report)
    assert "真实预算" in rendered


def test_report_md_llm_skipped_status_and_fixture_table():
    report = replay.run_replay(
        [make_tiny_fixture()],
        strategies=[("full", None)],
        generated_at="2026-01-07T00:00:00+0000",
    )
    assert report["llm_status"].startswith("skipped:")
    assert report["llm"]["status"] == report["llm_status"]
    md = replay.render_report_md(report)
    assert "LLM 模式：`skipped:" in md
    assert "## 7. LLM / 语义判分" in md
    assert "LLM 不可用/未配置" in md
    # 离线无摘要调用：摘要侧总账半句与记账警示块都不出现，渲染保持原样
    assert "真实摘要占比" not in md
    assert "LLM 记账警示" not in md
    report2 = replay.run_replay(
        [make_tiny_fixture()],
        strategies=[("full", None)],
        llm_base_url="http://127.0.0.1:1",
        llm_api_key_env="AUTOCONDENSE_TEST_MISSING_KEY_ENV",
    )
    assert report2["llm_status"].startswith("skipped:")
    assert "AUTOCONDENSE_TEST_MISSING_KEY_ENV" in report2["llm_status"]
    assert report2["summary"]["full"]["probe_recall_inview"]["rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 路径显示脱敏 / 摘要调用诊断渲染 / ignored_rulings 记账
# ---------------------------------------------------------------------------

def test_display_path_replaces_home_prefix_with_tilde():
    from eval.common import display_path

    # Windows 反斜杠与正斜杠都能识别；盘符大小写不敏感
    assert display_path(r"C:\Users\demo\cache", home=r"C:\Users\demo") == "~/cache"
    assert display_path("C:/Users/demo/cache", home=r"C:\Users\demo") == "~/cache"
    assert display_path(r"c:\USERS\demo\x\y", home=r"C:\Users\demo") == "~/x/y"
    # 恰好是用户目录本身
    assert display_path(r"C:\Users\demo", home=r"C:\Users\demo") == "~"
    # 非 home 前缀的路径原样返回
    assert display_path(r"D:\work\cache", home=r"C:\Users\demo") == r"D:\work\cache"
    assert display_path(r"C:\Users\demo2\cache", home=r"C:\Users\demo") == r"C:\Users\demo2\cache"
    assert display_path("relative/path", home=r"C:\Users\demo") == "relative/path"
    # 空值与无 home 兜底
    assert display_path("", home=r"C:\Users\demo") == ""
    assert display_path(None, home=r"C:\Users\demo") == ""
    # 不注入 home 时用真实用户目录：非匹配路径不受影响
    assert display_path("/opt/data/cache") == "/opt/data/cache"


def _diag_report() -> dict:
    """构造一份带摘要调用诊断与缓存统计的最小 report（渲染测试用）。"""
    from eval.llm import SummaryCallDiagnostics

    diag = SummaryCallDiagnostics()
    diag.record({"result": "ok", "sync": False, "task": "", "elapsed_s": 1.5, "request_tokens": 1800,
                 "segments_to_fold": 3, "nominees": 2, "existing_items": 1})
    diag.record({"result": "ok", "sync": True, "task": "8k/full/tiny", "elapsed_s": 3.0, "request_tokens": 9000,
                 "segments_to_fold": 5, "nominees": 0, "existing_items": 2})
    diag.record({"result": "timeout", "sync": True, "task": "8k/full/tiny", "elapsed_s": 45.2, "request_tokens": 15000,
                 "segments_to_fold": 8, "nominees": 1, "existing_items": 0,
                 "detail": "网络错误：超时" * 40, "finish_reason": ""})
    diag.record({"result": "parse", "sync": False, "task": "8k/autocondense/tiny2", "elapsed_s": 2.0,
                 "request_tokens": 3000, "segments_to_fold": 2, "nominees": 0, "existing_items": 4,
                 "detail": "HTTP 响应体不是合法 JSON：" + "|" * 200, "finish_reason": "length"})
    return {
        "llm_status": "ran",
        "llm": {
            "status": "ran",
            "requested": True,
            "model": "mock-model",
            "sync_timeout_s": 45.0,
            "sync_retries": 0,
            "summary_call_diagnostics": diag.to_dict(),
            "cache": {"enabled": True, "root": r"C:\Users\demo\AppData\cache", "hits": 3, "misses": 4, "entries": 2},
            "summary_failures_by_kind": {},
        },
        "config": {"strategies": ["full"]},
    }


def test_render_llm_section_includes_summary_call_diagnostics():
    report = _diag_report()
    md = replay.render_llm_section_markdown(report)
    assert "#### 摘要调用诊断" in md
    assert "| 请求大小 |" in md
    # 表格行：四个分桶各一行，成功率与耗时列如实（3000→2k–6k 失败、15000→>12k 失败）
    assert "| ≤2k | 1 | 1 | 0 | 100.0% |" in md
    assert "| 2k–6k | 1 | 0 | 1 | 0.0% |" in md
    assert "| 6k–12k | 1 | 1 | 0 | 100.0% |" in md
    assert "| >12k | 1 | 0 | 1 | 0.0% |" in md
    assert "同步等待：" in md
    assert "硬水位同步回调 2 次（失败 1）" in md
    assert "后台任务 2 次（失败 1）" in md
    # 按任务的同步等待（用户等了多久，按会话看）
    assert "按任务的同步等待" in md
    assert "- 8k/full/tiny：同步 2 次（失败 1），最大 45.20s" in md
    # 失败样本（detail 截断显示）带任务标签
    assert "失败样本（前 2 条" in md
    assert '"task": "8k/autocondense/tiny2"' in json.dumps(
        (report["llm"]["summary_call_diagnostics"]["failure_samples"]), ensure_ascii=False
    )
    assert "[timeout]" in md and "[parse]" in md
    assert "finish_reason=length" in md
    # 完整 report.md 渲染同样包含该小节
    full_md = replay.render_report_md(report)
    assert "#### 摘要调用诊断" in full_md


def test_render_llm_section_hides_cache_absolute_path():
    report = _diag_report()
    md = replay.render_llm_section_markdown(report)
    assert "响应缓存：启用；命中 3 / 未命中 4 / 条目 2" in md
    # 本机绝对路径（含用户目录）不出现在报告里
    assert "C:\\Users\\demo" not in md
    assert "C:/Users/demo" not in md
    # 诊断为空 / LLM 未请求时不渲染该小节
    empty = {"llm_status": "ran", "llm": {"status": "ran", "requested": True, "summary_call_diagnostics": {"total": 0}}}
    assert "摘要调用诊断" not in replay.render_llm_section_markdown(empty)
    offline = {"llm_status": "skipped: 未运行", "llm": {"status": "skipped: 未运行", "requested": False}}
    assert "响应缓存" not in replay.render_llm_section_markdown(offline)


def test_ignored_rulings_bookkeeping_from_submit():
    """submit 返回值的 ignored_rulings 记进 engine_meta 与 llm_usage 合并；字段缺失不崩。"""
    from eval.strategies_extra import (
        merge_engine_meta,
        merge_llm_usage,
        new_engine_meta,
        note_summary_job_result,
        submit_ignored_rulings,
    )

    # 旧版引擎返回 dict 没有 ignored_rulings：按 0 兜底
    assert submit_ignored_rulings({"state": "done"}) == 0
    assert submit_ignored_rulings(None) == 0
    assert submit_ignored_rulings({"ignored_rulings": "bad"}) == 0

    meta = new_engine_meta()
    note_summary_job_result(meta, {"state": "done", "ignored_rulings": 2})
    note_summary_job_result(meta, {"state": "done", "ignored_rulings": "3"})
    note_summary_job_result(meta, {"state": "done"})  # 无该字段的旧引擎返回
    assert meta["ignored_rulings"] == 5
    merged = merge_engine_meta(meta, new_engine_meta())
    assert merged["ignored_rulings"] == 5

    usage = merge_llm_usage(
        {"summary_calls": 1, "ignored_rulings": 2},
        {"summary_calls": 1, "ignored_rulings": 3},
        {"summary_calls": 1},  # 无该字段的旧任务
    )
    assert usage["ignored_rulings"] == 5
    assert usage["summary_calls"] == 3



def test_blob_baseline_failure_kinds_not_double_counted():
    """runner 抛 timeout 异常 5 次：summary_failures == 5 且 by_kind 总和 == 5（修复前会多记 bad_response）。

    前 5 次调用抛超时异常、之后返回合法响应：异常路径只记异常 kind，bad_response 只留给
    「runner 正常返回了非 dict」。
    """
    fixture = make_tiny_fixture(turns=30)
    state = {"calls": 0}

    def flaky_runner(task: dict):
        state["calls"] += 1
        if state["calls"] <= 5:
            raise SummaryRunnerError("timeout", "网络错误：超时")
        payload = json.loads(task["request"]["user"])
        segs = payload["segments"]
        return {
            "items": [
                {"id": f"n{i}", "kind": "done", "text": f"第{s['turn']}轮已沟通。",
                 "source_seg_ids": [s["seg_id"]], "status": "keep", "superseded_by": None, "reason": ""}
                for i, s in enumerate(segs, start=1)
            ],
            "facts": [],
            "state_delta": {"goal": "", "next_step": ""},
            "coverage": {"seg_ids": [s["seg_id"] for s in segs], "complete": True},
        }

    result = run_blob_baseline(fixture, runner=flaky_runner, usable_tokens=100, reserve_tokens=20)
    usage = result["llm_usage"]
    assert usage["summary_failures"] == 5
    assert usage["summary_failures_by_kind"] == {"timeout": 5}
    assert sum(usage["summary_failures_by_kind"].values()) == usage["summary_failures"] == 5
    assert "bad_response" not in usage["summary_failures_by_kind"]
    assert result["fold_failures"] == 5
    assert state["calls"] == result["fold_calls"] >= 5
    assert result["compression_events"] >= 1  # 后续恢复成功
