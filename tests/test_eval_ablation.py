"""多轮消融夹具的离线单测：生成确定性、夹具校验与探针设计约束。"""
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
from eval.gen_ablation_fixture import (  # noqa: E402
    DEFAULT_NAME,
    EXPECTED_TURNS,
    TOKEN_TARGET_RANGE,
    check_ablation_fixture,
    generate_ablation_fixture,
    write_ablation_fixture,
)


def test_ablation_generator_is_deterministic_and_idempotent(tmp_path):
    first = generate_ablation_fixture()
    second = generate_ablation_fixture()
    assert first == second
    assert first["name"] == DEFAULT_NAME
    assert first["format"] == "openai"

    path = write_ablation_fixture(tmp_path)
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk == first
    # 再次写盘内容不变（幂等），--check 也不报问题
    write_ablation_fixture(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == first
    assert check_ablation_fixture(tmp_path) == []


def test_ablation_fixture_passes_validation_and_targets():
    fixture = generate_ablation_fixture()
    assert validate_fixture(fixture) == []
    msgs = fixture["messages"]
    turns = build_turn_index(msgs)
    assert len(turns) == EXPECTED_TURNS
    assert find_empty_turns(msgs, turns) == []
    assert TOKEN_TARGET_RANGE[0] <= estimate_messages_tokens(msgs) <= TOKEN_TARGET_RANGE[1]
    assert fixture["meta"]["turns"] == len(turns)
    assert len(fixture["meta"]["turn_tokens"]) == len(turns)
    assert find_secrets(json.dumps(fixture, ensure_ascii=False)) == []

    # 每轮有 user prompt + assistant 工具调用 + tool result，工具配对合法
    for turn in turns:
        seg = msgs[turn["start"] : turn["end"]]
        roles = [m.get("role") for m in seg]
        assert "user" in roles and "assistant" in roles and "tool" in roles
        assistant = next(m for m in seg if m.get("role") == "assistant")
        assert assistant.get("tool_calls")
        assert any(m.get("role") == "tool" for m in seg)

    probes = fixture["probes"]
    assert len(probes) == 12
    assert {p["type"] for p in probes} == {"enum", "value", "identifier", "constraint", "correction"}
    early = [p for p in probes if p["evidence_seg_turn"] <= 3]
    assert len(early) >= 4
    for probe in early:
        assert 11 <= probe["ask_turn"] <= 15
        assert probe["ask_turn"] > probe["evidence_seg_turn"]
    # 至少 4 条早期探针的答案只落在早期轮（不进入后续约束/通用词块）
    early_answers = [p["answer"] for p in early]
    assert len(set(early_answers)) == len(early_answers)


def test_ablation_checked_in_fixture_matches_generator():
    path = DEFAULT_FIXTURES_DIR / f"{DEFAULT_NAME}.json"
    assert path.exists()
    fixture = json.loads(path.read_text(encoding="utf-8"))
    assert fixture == generate_ablation_fixture()
    assert validate_fixture(fixture) == []
    assert check_ablation_fixture(DEFAULT_FIXTURES_DIR) == []
