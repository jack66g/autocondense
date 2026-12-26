"""修复回归测试（审查缺陷 1–7）。

覆盖：
1. store.py 半截 JSON 容错（read_facts / ingest_facts / _read_json / _write_json 原子写）；
2. squeeze.py Gemini dict 型 functionResponse 掩蔽幂等；
3. squeeze.py 无 id 工具调用/结果的指针指对段与轮保护；
4. state.py 列表硬上限与 O(n) 裁剪渲染；
5. formats.normalize_fmt 非字符串抛 ValueError；
6. config 构造期数值校验；
7. classify._strong_values 死分支删除后行为不变。

全部离线、确定性。
"""
from __future__ import annotations

import json
import os
import time

import pytest

from autocondense import CondenseEngine
from autocondense.classify import _strong_values
from autocondense.config import Config
from autocondense.formats import (
    FMT_GEMINI,
    make_assistant_message,
    make_message,
    make_user_message,
    normalize_fmt,
    to_canonical,
)
from autocondense.squeeze import POINTER_PREFIX, squeeze_view
from autocondense.state import (
    merge_delta,
    normalize_state,
    render_state_block,
    render_state_block_keep_recent,
)
from autocondense.store import SessionStore
from autocondense.tokens import estimate_tokens
from autocondense.view import View


# ---------------------------------------------------------------------------
# 工具构造
# ---------------------------------------------------------------------------
def _tool_call(cid, name, args=None):
    return {"type": "tool_call", "id": cid, "name": name, "arguments": args or {}}


def _tool_result(cid, name, content):
    return {"type": "tool_result", "tool_call_id": cid, "name": name, "content": content, "is_error": False}


LONG1 = "登录超时堆栈 " + "x" * 1200 + " E_AUTH_401 timeout_ms=30000"
LONG2 = "支付回调日志 " + "y" * 1200 + " E_PAY_502 signature_mismatch"
LONG3 = "部署探针输出 " + "z" * 1200 + " E_DEPLOY_9 exit_code=3"


def _gemini_contents(with_ids: bool) -> list[dict]:
    """三段各一个工具调用/结果的 Gemini contents（with_ids=False 时全部无 id）。"""

    def fc(i: int) -> dict:
        call = {"name": "run_probe", "args": {"path": f"src/m{i}.py"}}
        if with_ids:
            call["id"] = f"c{i}"
        return call

    def fr(i: int, text: str) -> dict:
        resp = {"name": "run_probe", "response": {"content": text, "status": "ok"}}
        if with_ids:
            resp["id"] = f"c{i}"
        return resp

    return [
        {"role": "user", "parts": [{"text": "第一轮：探测 src/m1.py 的登录超时"}]},
        {"role": "model", "parts": [{"functionCall": fc(1)}]},
        {"role": "user", "parts": [{"functionResponse": fr(1, LONG1)}]},
        {"role": "model", "parts": [{"text": "第一轮完成。"}]},
        {"role": "user", "parts": [{"text": "第二轮：探测 src/m2.py 的支付回调"}]},
        {"role": "model", "parts": [{"functionCall": fc(2)}]},
        {"role": "user", "parts": [{"functionResponse": fr(2, LONG2)}]},
        {"role": "model", "parts": [{"text": "第二轮完成。"}]},
        {"role": "user", "parts": [{"text": "第三轮：探测 src/m3.py 的部署探针"}]},
        {"role": "model", "parts": [{"functionCall": fc(3)}]},
        {"role": "user", "parts": [{"functionResponse": fr(3, LONG3)}]},
        {"role": "model", "parts": [{"text": "第三轮完成。"}]},
    ]


def _squeeze_config(**overrides) -> Config:
    base = {
        "squeeze_keep_tool_turns": 1,
        "squeeze_read_exempt_bytes": 0,
        "squeeze_min_savings_ratio": 0.0,
    }
    base.update(overrides)
    return Config(**base)


# ---------------------------------------------------------------------------
# 缺陷 1：store 半截 JSON 容错
# ---------------------------------------------------------------------------
def test_read_facts_skips_bad_lines_and_records_diagnostic(tmp_path):
    store = SessionStore(tmp_path, "s1")
    good = [
        make_user_message("第一轮：修复登录超时"),
        make_assistant_message("已定位原因"),
        make_user_message("第二轮：继续"),
    ]
    store.append_facts(good)
    p = store.path("facts.jsonl")
    # 构造：中间一行坏行 + 末尾半截行（进程写到一半被杀）
    raw = p.read_text(encoding="utf-8").splitlines()
    raw.insert(1, '{"role": "user", "content": [THIS IS NOT JSON')
    raw.append('{"role": "tool", "content": [{"type":"tool_result","too')
    p.write_text("\n".join(raw) + "\n", encoding="utf-8")

    facts = store.read_facts()
    assert facts == good  # 坏行跳过、好行不丢
    err = store.last_read_error
    assert err, "坏行必须留下诊断信息"
    assert "facts.jsonl" in err
    assert "第2行" in err

    # 干净的会话读取后诊断应为空
    store2 = SessionStore(tmp_path, "s2")
    store2.append_facts(good)
    assert store2.read_facts() == good
    assert store2.last_read_error == ""


def test_ingest_facts_survives_corrupt_tail_line(tmp_path):
    store = SessionStore(tmp_path, "s3")
    good = [
        make_user_message("第一轮：修复登录超时"),
        make_assistant_message("已修复"),
    ]
    store.append_facts(good)
    with store.path("facts.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"role": "assistant", "cont')  # 半截行（无换行符）

    new = [make_user_message("第二轮：处理支付回调")]
    facts, appended = store.ingest_facts(good + new)
    assert appended == 1
    assert facts == good + new
    assert store.last_read_error, "半截行必须留下诊断信息"

    # 事实永不缩短：文件里原有内容原样保留，只追加了新行
    with store.path("facts.jsonl").open("r", encoding="utf-8") as fh:
        content = fh.read()
    first_line = json.dumps(good[0], ensure_ascii=False, separators=(",", ":"))
    assert content.startswith(first_line)
    assert content.count("\n") >= 2  # 追加确实发生了


def test_read_json_corrupt_returns_default_with_diagnostic(tmp_path):
    store = SessionStore(tmp_path, "s4")
    store.path("blob.json").write_text('{"version": 1, "items": [{"i', encoding="utf-8")
    blob = store.load_blob()  # 不抛异常
    assert isinstance(blob, dict)
    assert blob["items"] == [] and blob["covered_seg_ids"] == []
    assert store.last_read_error and "blob.json" in store.last_read_error

    # 正常文件读取后诊断清空
    store.save_blob({"version": 2, "items": [{"id": "b1"}], "covered_seg_ids": ["s001"]})
    assert store.load_blob()["version"] == 2
    assert store.last_read_error == ""


def test_write_json_fsyncs_and_leaves_no_tmp(tmp_path, monkeypatch):
    orig_fsync = os.fsync
    seen: list[int] = []
    monkeypatch.setattr(os, "fsync", lambda fd: seen.append(fd) or orig_fsync(fd))
    store = SessionStore(tmp_path, "s5")
    store.save_blob({"version": 1, "items": [{"id": "b1"}]})
    assert seen, "_write_json 必须 flush + fsync 后再 replace"
    assert store.load_blob()["items"][0]["id"] == "b1"
    assert not list(store.root.glob("*.tmp"))


def test_engine_before_turn_survives_corrupt_blob(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "blob-fault"
    prompt1 = "第一轮：修复登录超时，端口 8080。"
    msgs = [{"role": "user", "content": prompt1}]
    engine.before_turn(sid, prompt1, msgs)
    msgs.append({"role": "assistant", "content": "已定位超时原因。"})
    engine.after_turn(sid, msgs)

    store = SessionStore(tmp_path, sid)
    # 已并入的段没有任何条目可渲染（blob 只有覆盖标记）
    blob = store.load_blob()
    blob["covered_seg_ids"] = ["s001"]
    blob["written_seg_ids"] = ["s001"]
    store.save_blob(blob)
    msgs2 = msgs + [{"role": "user", "content": "第二轮：继续。"}]
    view2 = engine.before_turn(sid, "第二轮：继续。", msgs2)
    assert isinstance(view2, View)
    assert view2.messages
    assert isinstance(view2.meta.get("levels"), dict)

    # blob.json 半截（进程中断）：下一次 before_turn 仍能返回合法视图
    with store.path("blob.json").open("a", encoding="utf-8") as fh:
        fh.write('{"version": 9, "items": [{"id": "b"')
    view3 = engine.before_turn(
        sid,
        "第三轮：收尾。",
        msgs2 + [{"role": "user", "content": "第三轮：收尾。"}],
    )
    assert isinstance(view3, View)
    assert view3.messages
    assert isinstance(view3.meta.get("levels"), dict)


# ---------------------------------------------------------------------------
# 缺陷 2：Gemini dict 型 functionResponse 掩蔽幂等
# ---------------------------------------------------------------------------
def test_squeeze_gemini_dict_response_idempotent():
    contents = _gemini_contents(with_ids=True)
    facts = to_canonical(contents, FMT_GEMINI)
    cfg = _squeeze_config()
    view = View(messages=contents, meta={"fmt": FMT_GEMINI})

    v1 = squeeze_view("sid", view, 10000, 100, facts=facts, config=cfg)
    meta1 = v1.meta["squeeze"]
    assert meta1["applied"] is True
    assert meta1["saved_tokens"] > 0
    resp1 = v1.messages[2]["parts"][0]["functionResponse"]["response"]
    assert isinstance(resp1, dict)
    assert resp1["content"].startswith(POINTER_PREFIX)
    assert "seg=s001" in resp1["content"]

    # 第二次：全部已是掩蔽指针 → applied=False、saved_tokens=0、消息逐字不变
    v2 = squeeze_view("sid", v1, 10000, 100, facts=facts, config=cfg)
    assert v2.meta["squeeze"]["applied"] is False
    assert v2.meta["squeeze"]["saved_tokens"] == 0
    assert json.dumps(v2.messages, ensure_ascii=False) == json.dumps(v1.messages, ensure_ascii=False)

    # 第三次：同样不重复掩蔽
    v3 = squeeze_view("sid", v2, 10000, 100, facts=facts, config=cfg)
    assert v3.meta["squeeze"]["applied"] is False
    assert v3.meta["squeeze"]["saved_tokens"] == 0
    assert json.dumps(v3.messages, ensure_ascii=False) == json.dumps(v2.messages, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 缺陷 3：无 id 工具调用/结果的指针指对段、轮保护生效
# ---------------------------------------------------------------------------
def test_squeeze_idless_pointers_point_to_own_segment():
    contents = _gemini_contents(with_ids=False)
    facts = to_canonical(contents, FMT_GEMINI)
    cfg = _squeeze_config()
    view = View(messages=contents, meta={"fmt": FMT_GEMINI})

    v1 = squeeze_view("sid", view, 10000, 100, facts=facts, config=cfg)
    meta = v1.meta["squeeze"]
    assert meta["applied"] is True
    resp1 = v1.messages[2]["parts"][0]["functionResponse"]["response"]
    resp2 = v1.messages[6]["parts"][0]["functionResponse"]["response"]
    resp3 = v1.messages[10]["parts"][0]["functionResponse"]["response"]
    # 两个被掩蔽的结果分别指向自己的段
    assert isinstance(resp1, dict) and "seg=s001" in resp1["content"]
    assert isinstance(resp2, dict) and "seg=s002" in resp2["content"]
    assert resp1["content"].startswith(POINTER_PREFIX)
    assert resp2["content"].startswith(POINTER_PREFIX)
    # 轮保护：最新的第 3 个工具轮不掩蔽
    assert resp3["content"] == LONG3
    assert meta["masked_seg_ids"] == ["s001", "s002"]


def test_squeeze_idless_round_guard_protects_recent_turns():
    contents = _gemini_contents(with_ids=False)
    facts = to_canonical(contents, FMT_GEMINI)
    cfg = _squeeze_config(squeeze_keep_tool_turns=3)
    view = View(messages=contents, meta={"fmt": FMT_GEMINI})

    v1 = squeeze_view("sid", view, 10000, 100, facts=facts, config=cfg)
    # 三个无 id 结果分属 3 个工具轮，全部落在保护窗口内 → 什么都不掩蔽
    assert v1.meta.get("squeeze") is None
    assert v1.messages[2]["parts"][0]["functionResponse"]["response"]["content"] == LONG1
    assert v1.messages[6]["parts"][0]["functionResponse"]["response"]["content"] == LONG2


def test_squeeze_with_ids_behavior_unchanged():
    contents = _gemini_contents(with_ids=True)
    facts = to_canonical(contents, FMT_GEMINI)
    cfg = _squeeze_config()
    view = View(messages=contents, meta={"fmt": FMT_GEMINI})

    v1 = squeeze_view("sid", view, 10000, 100, facts=facts, config=cfg)
    meta = v1.meta["squeeze"]
    assert meta["applied"] is True
    resp1 = v1.messages[2]["parts"][0]["functionResponse"]["response"]
    resp2 = v1.messages[6]["parts"][0]["functionResponse"]["response"]
    resp3 = v1.messages[10]["parts"][0]["functionResponse"]["response"]
    assert "seg=s001" in resp1["content"]
    assert "seg=s002" in resp2["content"]
    assert resp3["content"] == LONG3
    assert meta["masked_tool_call_ids"] == ["c1", "c2"]


# ---------------------------------------------------------------------------
# 缺陷 4：state 列表硬上限 + O(n) 裁剪
# ---------------------------------------------------------------------------
def test_merge_delta_caps_lists_and_evicts_oldest():
    state: dict = {}
    for i in range(250):
        state = merge_delta(state, {"open_questions": [f"问题{i}"]})
    assert len(state["open_questions"]) == 200
    assert state["open_questions"][0] == "问题50"  # 超限淘汰最旧
    assert state["open_questions"][-1] == "问题249"
    state = merge_delta(state, {"open_questions": ["问题249"]})  # 重复不再入列
    assert len(state["open_questions"]) == 200

    st2: dict = {}
    for i in range(330):
        st2 = merge_delta(st2, {"value_changes": [{"key": f"k{i}", "value": str(i)}]})
    assert len(st2["value_changes"]) == 300
    assert st2["value_changes"][0]["key"] == "k30"
    assert st2["value_changes"][-1]["key"] == "k329"

    st3: dict = {}
    for i in range(310):
        st3 = merge_delta(st3, {"task_progress": [{"task": f"任务{i}", "status": "doing"}]})
    assert len(st3["task_progress"]) == 300
    assert st3["task_progress"][0]["task"] == "任务10"

    # entities 原有 200 上限保持不变
    st4: dict = {}
    for i in range(230):
        st4 = merge_delta(st4, {"entities": [f"src/file{i}.py"]})
    assert len(st4["entities"]) == 200
    assert st4["entities"][0] == "src/file30.py"
    # 更新已有 key 不新增条目
    st5 = merge_delta(st2, {"value_changes": [{"key": "k329", "value": "新值"}]})
    assert len(st5["value_changes"]) == 300
    assert st5["value_changes"][-1] == {"key": "k329", "value": "新值"}


def test_render_state_block_4000_questions_fast():
    state = normalize_state(
        {
            "goal": "修复登录超时",
            "next_step": "运行回归测试",
            "open_questions": [f"问题{i:04d}" for i in range(4000)],
        }
    )
    t0 = time.perf_counter()
    text = render_state_block(state, 1500)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"渲染 4000 条未决问题耗时 {elapsed:.2f}s"
    assert text.startswith("【工作状态】")
    assert estimate_tokens(text) <= 1500
    # 修前口径：丢最新、保留最旧前缀
    assert "问题0000" in text
    assert "问题3999" not in text


def test_render_state_block_keep_recent_keeps_newest():
    state = normalize_state({"open_questions": [f"q{i:03d}" for i in range(400)]})
    text = render_state_block_keep_recent(state, 120)
    assert text.startswith("【工作状态】")
    assert estimate_tokens(text) <= 120
    assert "q399" in text  # 保留最新
    assert "q000" not in text  # 丢弃最旧


def test_render_state_block_extreme_small_limit():
    state = normalize_state({"goal": "修复登录超时问题", "open_questions": ["问题一", "问题二"]})
    text = render_state_block(state, 1)
    assert len(text) > 0
    assert estimate_tokens(text) <= 1
    text2 = render_state_block_keep_recent(state, 1)
    assert len(text2) > 0
    assert estimate_tokens(text2) <= 1


def test_merge_delta_800_rounds_fast_and_bounded():
    state: dict = {}
    t0 = time.perf_counter()
    for i in range(800):
        state = merge_delta(
            state,
            {
                "open_questions": [f"问题{i}"],
                "value_changes": [{"key": f"k{i}", "value": "v"}],
                "task_progress": [{"task": f"任务{i}", "status": "doing"}],
                "entities": [f"src/f{i}.py"],
            },
        )
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"800 轮 merge 耗时 {elapsed:.2f}s"
    assert len(state["open_questions"]) == 200
    assert len(state["value_changes"]) == 300
    assert len(state["task_progress"]) == 300
    assert len(state["entities"]) == 200


# ---------------------------------------------------------------------------
# 缺陷 5：normalize_fmt 非字符串抛 ValueError
# ---------------------------------------------------------------------------
def test_normalize_fmt_rejects_non_string_with_value_error():
    with pytest.raises(ValueError):
        normalize_fmt(123)
    with pytest.raises(ValueError):
        normalize_fmt(["openai"])
    assert normalize_fmt(None) == "openai"
    assert normalize_fmt("") == "openai"
    assert normalize_fmt("chat") == "openai"
    assert normalize_fmt("gemini") == "gemini"
    with pytest.raises(ValueError):
        normalize_fmt("bogus")


# ---------------------------------------------------------------------------
# 缺陷 6：config 构造期数值校验
# ---------------------------------------------------------------------------
def test_config_validates_numeric_fields_at_construction():
    with pytest.raises(ValueError) as ei:
        Config.from_dict({"usable_tokens": "not-a-number"})
    assert "usable_tokens" in str(ei.value)
    with pytest.raises(ValueError) as ei2:
        Config.from_dict({"soft_threshold": True})
    assert "soft_threshold" in str(ei2.value)
    with pytest.raises(ValueError):
        Config(usable_tokens=object())
    with pytest.raises(ValueError):
        Config.from_dict({"context_window": "abc"})

    # 合法数值照常通过；可转数值的字符串被转换
    cfg = Config.from_dict({"usable_tokens": "160000", "state_max_tokens": 800})
    assert cfg.usable_tokens == 160000
    assert cfg.state_max_tokens == 800
    # None 表示未设置（usable_budget 按窗口推导），不应被拒
    assert Config.from_dict({"usable_tokens": None}).usable_budget() > 0
    # float 标注字段照常收小数
    assert Config.from_dict({"squeeze_min_savings_ratio": 0.33}).squeeze_min_savings_ratio == 0.33
    # int 标注字段拒绝非整数浮点（下游会静默截断，2026-12-26 起的口径，
    # docs/改动记录.md 第 58 条；整数浮点 2.0 仍按 2 收下）
    with pytest.raises(ValueError):
        Config.from_dict({"reserve_tokens": 1.5})
    assert Config.from_dict({"reserve_tokens": 2.0}).reserve_tokens == 2


# ---------------------------------------------------------------------------
# 缺陷 7：_strong_values 死分支删除后行为不变
# ---------------------------------------------------------------------------
def test_strong_values_behavior_unchanged_after_dead_branch_removal():
    out = _strong_values(["src/app.py", "E_CONN_42", "8080", "继续聊聊", "", None])
    assert "src/app.py" in out
    assert "E_CONN_42" in out
    assert "8080" in out
    assert all(item for item in out)
    assert _strong_values(["继续", "好的", "天气不错"]) == []  # 泛词不算强实体
    # 保序去重
    out2 = _strong_values(["src/a.py", "src/a.py", "8080"])
    assert out2 == ["src/a.py", "8080"]
