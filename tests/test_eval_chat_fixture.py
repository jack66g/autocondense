"""纯文字客服夹具 chat_support 的离线单测：生成确定性、校验、纯文字与探针设计约束。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.common import estimate_messages_tokens  # noqa: E402
from eval.extract_fixtures import (  # noqa: E402
    DEFAULT_FIXTURES_DIR,
    build_turn_index,
    find_empty_turns,
    find_secrets,
    validate_fixture,
)
from eval.gen_chat_fixture import (  # noqa: E402
    DEFAULT_NAME,
    EXPECTED_TURNS,
    MIN_EVIDENCE_ASK_GAP,
    TOKEN_TARGET_RANGE,
    check_chat_fixture,
    generate_chat_fixture,
    write_chat_fixture,
)


def test_chat_generator_is_deterministic_and_idempotent(tmp_path):
    first = generate_chat_fixture()
    second = generate_chat_fixture()
    assert first == second
    assert first["name"] == DEFAULT_NAME
    assert first["kind"] == "regular"
    assert first["format"] == "openai"
    # 两次生成的序列化结果逐字节一致
    assert json.dumps(first, ensure_ascii=False, indent=2) == json.dumps(
        second, ensure_ascii=False, indent=2
    )

    path = write_chat_fixture(tmp_path)
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == first
    # 再次写盘内容不变（幂等），--check 也不报问题
    write_chat_fixture(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == first
    assert check_chat_fixture(tmp_path) == []


def test_chat_fixture_passes_validation_and_targets():
    fixture = generate_chat_fixture()
    assert validate_fixture(fixture) == []
    msgs = fixture["messages"]
    turns = build_turn_index(msgs)
    assert len(turns) == EXPECTED_TURNS
    assert find_empty_turns(msgs, turns) == []
    assert TOKEN_TARGET_RANGE[0] <= estimate_messages_tokens(msgs) <= TOKEN_TARGET_RANGE[1]
    assert fixture["meta"]["turns"] == len(turns)
    assert len(fixture["meta"]["turn_tokens"]) == len(turns)
    assert find_secrets(json.dumps(fixture, ensure_ascii=False)) == []

    # 纯文字：只有 system/user/assistant 三种角色，无 tool_calls、无 tool 结果
    assert {m.get("role") for m in msgs} == {"system", "user", "assistant"}
    assert msgs[0]["role"] == "system"
    for turn in turns:
        seg = msgs[turn["start"] : turn["end"]]
        roles = [m.get("role") for m in seg]
        assert "user" in roles and "assistant" in roles
        assert "tool" not in roles
        assert not any(m.get("tool_calls") for m in seg)

    probes = fixture["probes"]
    assert len(probes) == 12
    types = [p["type"] for p in probes]
    assert set(types) == {"value", "identifier", "constraint", "correction"}
    assert types.count("identifier") + types.count("value") >= 3  # 用户说过的事实
    assert types.count("correction") >= 1
    assert types.count("constraint") >= 1
    # 证据轮全部在 30 轮之前、提问轮在 55-60，间隔满足最低要求
    for probe in probes:
        assert probe["evidence_seg_turn"] <= 30
        assert probe["ask_turn"] >= 55
        assert probe["ask_turn"] - probe["evidence_seg_turn"] >= MIN_EVIDENCE_ASK_GAP


def test_chat_fixture_answers_appear_once_and_anaphora_exists():
    """答案逐字只出现在证据轮；后续轮次存在对早期实体的简短回指。"""
    fixture = generate_chat_fixture()
    msgs = fixture["messages"]
    turns = build_turn_index(msgs)

    def turn_text(no: int) -> str:
        t = turns[no - 1]
        return "\n".join(str(m.get("content") or "") for m in msgs[t["start"] : t["end"]])

    for probe in fixture["probes"]:
        occurrences = [no for no in range(1, len(turns) + 1) if probe["answer"] in turn_text(no)]
        assert occurrences == [probe["evidence_seg_turn"]], probe["probe_id"]

    # 后续轮次使用回指（不含具体值的指代词），验证至少一处
    anaphora_markers = ("那张券", "礼物单", "这两副鞋垫", "备注的时段", "改口", "按登记")
    later = "\n".join(turn_text(no) for no in range(31, 55))
    assert any(marker in later for marker in anaphora_markers)


def test_chat_checked_in_fixture_matches_generator():
    path = DEFAULT_FIXTURES_DIR / f"{DEFAULT_NAME}.json"
    assert path.exists()
    fixture = json.loads(path.read_text(encoding="utf-8"))
    assert fixture == generate_chat_fixture()
    assert validate_fixture(fixture) == []
    assert check_chat_fixture(DEFAULT_FIXTURES_DIR) == []
