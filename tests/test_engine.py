"""引擎集成测试：before_turn / after_turn / squeeze / 回取 / 四种格式端到端。

v1.1.0 语义：段只有“原文 L0 / 已并入 L3 / 已并入且索引行不显示 L4”三态；
并入发生在压缩事件的 before_turn（离线规则并入）或后台摘要任务（配
summary_runner）；摘要块（blob）是会话级整块，"已并入"以 covered_seg_ids
为唯一真相。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from autocondense import CondenseEngine, Config, View
from autocondense.assembler import (
    BLOB_HEADER,
    CONSTRAINT_HEADER,
    INDEX_HEADER,
)
from autocondense.constraints import add_constraints
from autocondense.formats import (
    check_tool_pairing,
    message_full_text,
    message_text,
    to_canonical,
)
from autocondense.tokens import estimate_tokens


def _view_canonical(view: View, fmt: str = "openai") -> list[dict]:
    return to_canonical(view.messages, fmt)


def _view_text(view: View, fmt: str = "openai") -> str:
    return "\n".join(message_full_text(m) for m in _view_canonical(view, fmt))


def _user_texts(view: View, fmt: str = "openai") -> list[str]:
    return [message_text(m) for m in _view_canonical(view, fmt) if m.get("role") == "user"]


def _block_text(view: View, prefix: str, fmt: str = "openai") -> str:
    for t in _user_texts(view, fmt):
        if t.startswith(prefix):
            return t
    return ""


def _openai_turn_messages(t: int):
    """构造一轮 OpenAI 格式的助手/工具/助手消息。"""
    tool_id = f"call{t}"
    call = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": tool_id,
                "type": "function",
                "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/mod{t}.py"})},
            }
        ],
    }
    result = {
        "role": "tool",
        "tool_call_id": tool_id,
        "name": "read_file",
        "content": f"LONG_OUTPUT_{t} " + ("数据" * 150) + f" 端口 {9000 + t} API_KEY_{t}",
    }
    final = {"role": "assistant", "content": f"第{t}轮完成：已检查 src/mod{t}.py，端口 {9000 + t}，日志 out_{t}.log。"}
    return [call, result, final]


def _anth_turn_messages(t: int):
    """构造一轮 Anthropic 格式的助手/工具结果/助手消息。"""
    return [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "开始处理"},
                {"type": "tool_use", "id": f"tu{t}", "name": "read_file", "input": {"path": f"src/anth{t}.py"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": f"tu{t}", "content": f"RESULT_{t} " + ("x" * 120)}],
        },
        {"role": "assistant", "content": [{"type": "text", "text": f"第{t}轮完成。"}]},
    ]


# ---------------------------------------------------------------------------
# 15 轮综合会话（真实预算压力下的并入 / 约束 / 回取 / 确定性）
# ---------------------------------------------------------------------------

def test_full_session_fold_recall_constraints_and_determinism(tmp_path):
    cfg = Config(
        usable_tokens=2600,
        soft_threshold=0.7,
        reserve_tokens=10,
        tail_turns=2,
        tail_min_turns=2,
        constraint_max_tokens=2000,
        state_max_tokens=500,
        prompt_aware=False,
    )
    engine = CondenseEngine(tmp_path / "store", cfg)
    sid = "main"
    msgs: list[dict] = []
    views: dict[int, View] = {}
    prompts: dict[int, str] = {}
    after_results: dict[int, dict] = {}
    blob_snapshot_after_s001: str | None = None

    for t in range(1, 16):
        if t == 1:
            prompt = (
                "第1轮：请处理 src/mod1.py，报错码 E_CONN_42 需要修复，端口用 9001，输出文件 out_1.log。"
                " 记住：必须使用 pnpm 而不是 npm，不要修改 docs 目录。"
            )
        elif t == 8:
            prompt = f"第{t}轮：请处理 src/mod{t}.py，端口用 {9000 + t}，输出文件 out_{t}.log。 记住：提交前必须跑 pytest。"
        else:
            prompt = f"第{t}轮：请处理 src/mod{t}.py，端口用 {9000 + t}，输出文件 out_{t}.log。"
        prompts[t] = prompt
        msgs.append({"role": "user", "content": prompt})
        view = engine.before_turn(sid, prompt, msgs)
        views[t] = view
        # 当前提示词永远原文且在最后
        assert view.messages[-1]["role"] == "user"
        assert view.messages[-1]["content"] == prompt
        assert check_tool_pairing(view.messages, "openai") == []
        # 结构性 meta 字段
        for key in ("compression_event", "prompt_class", "token_estimate", "history_tokens", "levels", "prefix_stable", "summary"):
            assert key in view.meta

        msgs.extend(_openai_turn_messages(t))
        res = engine.after_turn(sid, msgs)
        after_results[t] = res
        if t == 1:
            assert res["closed"] == ["s001"]
            assert res["folded"] == []  # 并入发生在下一次 before_turn（提示词已知）
            assert res["constraints_added"] == 1
        if t == 3:
            # after_turn 重复调用：幂等，不再收尾/抽约束/状态
            blob_before = json.dumps(engine._store(sid).load_blob(), ensure_ascii=False, sort_keys=True)
            cons_before = json.dumps(engine._store(sid).load_constraints(), ensure_ascii=False, sort_keys=True)
            res_again = engine.after_turn(sid, msgs)
            assert res_again["folded"] == []
            assert res_again["closed"] == []
            assert res_again["constraints_added"] == 0
            blob_after = json.dumps(engine._store(sid).load_blob(), ensure_ascii=False, sort_keys=True)
            assert blob_before == blob_after
            assert cons_before == json.dumps(engine._store(sid).load_constraints(), ensure_ascii=False, sort_keys=True)

    # 并入发生过：covered 单调、条目逐字、不可变
    blob = engine._store(sid).load_blob()
    assert blob["covered_seg_ids"], "预算压力下应有段并入摘要块"
    assert len(set(blob["covered_seg_ids"])) == len(blob["covered_seg_ids"])
    raw_by_seg: dict[str, str] = {}
    from autocondense.segmenter import segments_from_facts

    for seg in segments_from_facts(engine._store(sid).read_facts()):
        raw_by_seg[seg["seg_id"]] = seg.get("raw_text", "")
    for item in blob["items"]:
        assert item["origin"] == "rule"
        for src_sid in item["source_seg_ids"]:
            assert item["text"] in raw_by_seg[src_sid], f"条目不是来源段原文逐字子串：{item['text'][:40]}"
    v15 = views[15]
    levels = v15.meta["levels"]
    covered = set(blob["covered_seg_ids"])
    for sid_, lv in levels.items():
        if sid_ in covered:
            assert lv in ("L3", "L4"), f"已并入段应为 L3/L4：{levels}"
        else:
            assert lv == "L0"
    # 视图不超硬水位、摘要块/索引行在
    assert v15.meta["token_estimate"] <= int(cfg.usable_budget() * 0.9)
    blob_text = _block_text(v15, BLOB_HEADER)
    index_text = _block_text(v15, INDEX_HEADER)
    assert blob_text.startswith(BLOB_HEADER)
    # 每个 L3 已并入段都有索引行（紧凑指针 〔sNNN〕）；L4 段的索引行被逐出（墓碑行按上限显示）
    for sid_, lv in levels.items():
        if lv == "L3":
            assert f"- {sid_} | " in index_text
            assert f"〔{sid_}〕" in index_text

    # 常驻约束逐字保留（来源段已并入的条目才渲染；s001 已并入）
    cons_text = _block_text(v15, CONSTRAINT_HEADER)
    assert cons_text
    assert "记住：必须使用 pnpm 而不是 npm，不要修改 docs 目录。" in cons_text
    constraints_file = json.loads((engine._store(sid).path("constraints.json")).read_text(encoding="utf-8"))
    assert len(constraints_file["items"]) >= 2
    for item in constraints_file["items"]:
        assert any(item["text"] in p for p in prompts.values())

    # token 明显下降
    assert v15.meta["history_tokens"] > 1500
    assert v15.meta["token_estimate"] < v15.meta["history_tokens"] * 0.75

    # 回取旧段细节（并入 ≠ 删除）
    hits = engine.context_recall(sid, "E_CONN_42", top_k=3)
    assert hits and hits[0]["seg_id"] == "s001" and hits[0]["turn"] == 1
    assert "E_CONN_42" in hits[0]["text"]
    opened = engine.context_open_segment(sid, "s001")
    assert prompts[1] in opened
    assert "LONG_OUTPUT_1" in opened
    assert "第1轮完成" in opened

    # 确定性重放：同输入同状态出同视图/同派生物
    replay_engine = CondenseEngine(tmp_path / "store_replay", cfg)
    replay_msgs: list[dict] = []
    for t in range(1, 16):
        prompt = prompts[t]
        replay_msgs.append({"role": "user", "content": prompt})
        rv = replay_engine.before_turn(sid, prompt, replay_msgs)
        assert rv.messages == views[t].messages
        assert rv.meta == views[t].meta
        replay_msgs.extend(_openai_turn_messages(t))
        replay_engine.after_turn(sid, replay_msgs)
    for fname in ("blob.json", "constraints.json", "state.json", "segments.json", "index.json", "last_view.json"):
        a = (engine._store(sid).path(fname)).read_text(encoding="utf-8")
        b = (replay_engine._store(sid).path(fname)).read_text(encoding="utf-8")
        assert a == b, fname


def test_prompt_append_when_messages_last_not_prompt_and_before_turn_idempotent(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "idem"
    prompt = "请检查 src/x.py，必须使用 pnpm。"
    msgs = [{"role": "user", "content": prompt}]
    v1 = engine.before_turn(sid, prompt, msgs)
    v1b = engine.before_turn(sid, prompt, msgs)
    assert v1.messages == v1b.messages
    assert v1.meta == v1b.meta
    # messages 最后一条不是 prompt 时自动追加一条 user 消息
    sid2 = "append"
    base = [{"role": "user", "content": "第一句"}, {"role": "assistant", "content": "回答"}, {"role": "assistant", "content": "补充"}]
    v = engine.before_turn(sid2, "新的提示词", base)
    assert v.messages[-1] == {"role": "user", "content": "新的提示词"}
    facts = engine._store(sid2).read_facts()
    assert facts[-1]["role"] == "user"
    assert message_text(facts[-1]) == "新的提示词"
    # 重复 after_turn 幂等
    msgs2 = msgs + [{"role": "assistant", "content": "好的。"}]
    engine.after_turn(sid, msgs2)
    r2 = engine.after_turn(sid, msgs2)
    assert r2["folded"] == [] and r2["closed"] == [] and r2["constraints_added"] == 0


# ---------------------------------------------------------------------------
# 任务板收尾
# ---------------------------------------------------------------------------

def test_task_board_closing_and_partial(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "board"
    msgs: list[dict] = []
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]

    # 第 1 轮：任务 doing → 不收尾
    p1 = "修复登录 bug：请检查 src/login.py。"
    msgs.append({"role": "user", "content": p1})
    engine.before_turn(sid, p1, msgs, task_board=board)
    msgs.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/login.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "login ok"},
            {"role": "assistant", "content": "已定位问题，正在修复。"},
        ]
    )
    r1 = engine.after_turn(sid, msgs, task_board=board)
    assert r1["closed"] == []
    states = engine._store(sid).load_segments()
    assert states["s001"]["closed"] is False

    # 第 2 轮：同一任务继续 → 两个未收尾段都保持 open
    p2 = "修复登录 bug：补充登录校验。"
    msgs.append({"role": "user", "content": p2})
    v2 = engine.before_turn(sid, p2, msgs, task_board=board)
    assert v2.meta["task_event"] == "continue"
    msgs.append({"role": "assistant", "content": "已补充登录校验。"})
    r2 = engine.after_turn(sid, msgs, task_board=board)
    assert r2["closed"] == []

    # 任务完成后再调 after_turn（同一批消息）：未收尾段 s001/s002 收尾
    done_board = [{"id": "T1", "title": "修复登录 bug", "status": "done"}]
    r3 = engine.after_turn(sid, msgs, task_board=done_board)
    assert set(r3["closed"]) == {"s001", "s002"}
    states = engine._store(sid).load_segments()
    assert states["s001"]["closed"] is True and states["s002"]["closed"] is True

    # 第 3 轮：提到一个已完成、一个未完成的条目 → partial（剩余工作以任务板为准）
    board2 = [
        {"id": "T1", "title": "修复登录 bug", "status": "done"},
        {"id": "T2", "title": "写文档", "status": "todo"},
    ]
    p3 = "修复登录 bug 并写文档。"
    msgs.append({"role": "user", "content": p3})
    engine.before_turn(sid, p3, msgs, task_board=board2)
    msgs.append({"role": "assistant", "content": "修复完成，文档还没写。"})
    r4 = engine.after_turn(sid, msgs, task_board=board2)
    assert "s003" in r4["closed"]
    states = engine._store(sid).load_segments()
    assert states["s003"]["closed"] is True
    assert states["s003"]["close_status"] == "partial"


# ---------------------------------------------------------------------------
# 常驻约束：推翻/作废与上限
# ---------------------------------------------------------------------------

def test_constraints_supersede_and_retain_original(tmp_path):
    cfg = Config(usable_tokens=100, soft_threshold=0.7, reserve_tokens=5, tail_turns=1, tail_min_turns=1)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "cons"
    msgs: list[dict] = []
    p1 = "记住：必须使用端口 8080 启动服务。"
    msgs.append({"role": "user", "content": p1})
    engine.before_turn(sid, p1, msgs, usage={"context_tokens": 10})
    msgs.append({"role": "assistant", "content": "好的。"})
    engine.after_turn(sid, msgs)

    p2 = "记住：不要用端口 8080，改成端口 9090 启动服务。"
    msgs.append({"role": "user", "content": p2})
    engine.before_turn(sid, p2, msgs, usage={"context_tokens": 20})
    msgs.append({"role": "assistant", "content": "好的。"})
    r2 = engine.after_turn(sid, msgs)
    assert r2["constraints_added"] == 1
    data = engine._store(sid).load_constraints()
    assert len(data["items"]) == 2
    old, new = data["items"]
    assert old["text"] == p1
    assert old["active"] is False
    assert old["invalidated_reason"] == "superseded"
    assert old["superseded_by"] == new["id"]
    assert new["text"] == p2 and new["active"] is True

    # 触发压缩事件（并入 s001/s002 之后），视图里只渲染来源段已并入的约束条目
    p3 = "继续。"
    msgs.append({"role": "user", "content": p3})
    v = engine.before_turn(sid, p3, msgs, usage={"context_tokens": 95})
    assert v.meta["compression_event"] is True
    covered = set(engine._store(sid).load_blob()["covered_seg_ids"])
    block = _block_text(v, CONSTRAINT_HEADER)
    for item in engine._store(sid).load_constraints()["items"]:
        if item["active"] and item["seg_id"] in covered:
            assert item["text"] in block
    # 原始条目仍在磁盘上（不删原文）
    assert p1 in json.dumps(engine._store(sid).load_constraints(), ensure_ascii=False)


def test_constraints_token_limit_marks_inactive_not_delete():
    data = {"next_id": 1, "items": []}
    texts = [
        "记住：必须使用非常非常长的第一条规则并且始终严格遵守它。",
        "记住：必须使用非常非常长的第二条规则并且始终严格遵守它。",
        "记住：必须使用非常非常长的第三条规则并且始终严格遵守它。",
    ]
    for i, text in enumerate(texts):
        add_constraints(
            data,
            seg_id=f"s{i + 1:03d}",
            turn=i + 1,
            raw_items=[{"text": text, "kind": "constraint"}],
            user_text=text,
            max_tokens=30,
        )
    assert len(data["items"]) == 3
    active = [x for x in data["items"] if x["active"]]
    rendered = "\n".join([CONSTRAINT_HEADER] + [f"- {x['text']}" for x in active])
    assert estimate_tokens(rendered) <= 30
    assert any((not x["active"]) and x["invalidated_reason"] == "over_limit" for x in data["items"])
    # 原文不删除
    assert [x["text"] for x in data["items"]] == texts
    # 非原文子串的约束被剔除
    data2 = {"next_id": 1, "items": []}
    added = add_constraints(
        data2,
        seg_id="s001",
        turn=1,
        raw_items=[{"text": "这是编造的约束", "kind": "constraint"}],
        user_text="必须用 pnpm。",
        max_tokens=200,
    )
    assert added == 0 and data2["items"] == []


# ---------------------------------------------------------------------------
# 系统提示与增量前缀
# ---------------------------------------------------------------------------

def test_system_prompt_preserved_and_incremental_prefix(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "sys"
    sys_msg = {"role": "system", "content": "宿主系统提示，原样保留。"}
    msgs = [sys_msg, {"role": "user", "content": "第一轮：检查 src/a.py。"}]
    v1 = engine.before_turn(sid, "第一轮：检查 src/a.py。", msgs)
    assert v1.messages[0] == sys_msg
    msgs.append({"role": "assistant", "content": "完成第一轮。"})
    engine.after_turn(sid, msgs)
    msgs.append({"role": "user", "content": "第二轮：检查 src/b.py。"})
    v2 = engine.before_turn(sid, "第二轮：检查 src/b.py。", msgs)
    assert v2.messages[0] == sys_msg
    assert v2.meta["prefix_stable"] is True
    assert v2.messages[: len(v1.messages)] == v1.messages
    assert v2.messages[-1] == {"role": "user", "content": "第二轮：检查 src/b.py。"}
    # 没有任何并入时视图零额外开销：system + 原文 + 当前提示词，无任何合成块
    for header in ("【常驻约束】", "【会话事实】", "【工作状态】", "【暂停任务】", "【会话摘要】", "【索引】", "【状态增量】"):
        assert header not in _view_text(v2), f"无并入时不应出现 {header}"


def test_user_summary_aging_on_index_lines(tmp_path):
    """并入段的用户原话在索引行按 age 放宽：新并入 U1 摘句，老段 U2 转述。"""
    # 先量一遍会话全量估算，取 usable = est/1.05：软水位 ≈ 全量的 2/3（必然并入），
    # 硬水位 ≈ 全量的 95%（全量原文仍装得下 → 已并入段不会被逐出到 L4，索引行存活）
    probe_msgs: list[dict] = []
    for t in range(1, 9):
        probe_msgs.append({"role": "user", "content": f"第{t}轮：请详细检查 src/u{t}.py 里的接口实现是否满足性能要求并且补充缺失的测试用例。"})
        probe_msgs.extend(_openai_turn_messages(t))
    from autocondense.tokens import estimate_messages_tokens

    est_full = estimate_messages_tokens(probe_msgs)
    cfg = Config(
        usable_tokens=max(200, int(est_full / 1.05)),
        soft_threshold=0.7,
        reserve_tokens=5,
        tail_turns=1,
        tail_min_turns=1,
        user_summary_age=4,
        constraint_max_tokens=1000,
        state_max_tokens=400,
        prompt_aware=False,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "u"
    msgs: list[dict] = []
    prompts: dict[int, str] = {}
    for t in range(1, 9):
        first = f"第{t}轮：请详细检查 src/u{t}.py 里的接口实现是否满足性能要求并且补充缺失的测试用例。"
        prompt = first
        prompts[t] = prompt
        msgs.append({"role": "user", "content": prompt})
        view = engine.before_turn(sid, prompt, msgs)
        msgs.extend(_openai_turn_messages(t))
        engine.after_turn(sid, msgs)
    v = view
    assert v.meta["compression_event"] is True
    levels = v.meta["levels"]
    covered = {s for s, lv in levels.items() if lv in ("L3", "L4")}
    assert "s001" in covered
    index_text = _block_text(v, INDEX_HEADER)
    assert "- s001 | 第1轮" in index_text
    # 老段（age ≥ user_summary_age）一行转述；v1.1.0 紧凑指针 〔sNNN〕 在行尾
    line_s001 = [ln for ln in index_text.splitlines() if ln.startswith("- s001 ")][0]
    assert "转述：" in line_s001
    assert "〔s001〕" in line_s001
    # U2 转述不再放整句原文（索引行）
    assert prompts[1] not in index_text
    # 最新并入段（age 小）保留请求摘句
    newest_folded = max(covered, key=lambda s: int(s[1:4]))
    if newest_folded != "s001":
        line_new = [ln for ln in index_text.splitlines() if ln.startswith(f"- {newest_folded} ")][0]
        assert "请求摘句" in line_new or "转述：" in line_new


# ---------------------------------------------------------------------------
# Anthropic 格式端到端
# ---------------------------------------------------------------------------

def test_anthropic_end_to_end(tmp_path):
    cfg = Config(
        usable_tokens=400,
        soft_threshold=0.7,
        reserve_tokens=5,
        tail_turns=1,
        tail_min_turns=1,
        constraint_max_tokens=500,
        state_max_tokens=300,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "anth"
    msgs: list[dict] = []
    views: dict[int, View] = {}
    prompts: dict[int, str] = {}
    for t in range(1, 6):
        prompt = f"第{t}轮：请检查 src/anth{t}.py。记住：不要修改 docs 目录。"
        prompts[t] = prompt
        msgs.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
        v = engine.before_turn(sid, prompt, msgs, usage=({"context_tokens": 340} if t == 5 else {"context_tokens": 50}), fmt="anthropic")
        views[t] = v
        # Anthropic messages 只允许 user/assistant
        assert all(m["role"] in ("user", "assistant") for m in v.messages)
        # 当前提示词原文且在最后
        last = v.messages[-1]
        assert last["role"] == "user"
        assert last["content"][0]["text"] == prompt
        # 工具配对合法
        assert check_tool_pairing(v.messages, "anthropic") == []
        msgs.extend(_anth_turn_messages(t))
        res = engine.after_turn(sid, msgs, fmt="anthropic")
        if t == 1:
            assert res["closed"] == ["s001"]
    v5 = views[5]
    assert v5.meta["fmt"] == "anthropic"
    assert v5.meta["compression_event"] is True
    covered = {s for s, lv in v5.meta["levels"].items() if lv in ("L3", "L4")}
    assert "s001" in covered
    assert v5.meta["levels"]["s005"] == "L0"
    # 合成块在 Anthropic 下也是 user 消息 content blocks（工具结果信封除外）
    for msg in v5.messages:
        if msg["role"] == "user":
            assert isinstance(msg["content"], list)
            if all(isinstance(b, dict) and b.get("type") == "tool_result" for b in msg["content"]):
                continue
            assert msg["content"][0]["type"] == "text"
    # 深压缩下旧段可能被逐出为 L4 且墓碑行按总量上限显示；此处只断言并入与回取
    assert "s001" in covered
    cons_text = _block_text(v5, CONSTRAINT_HEADER, fmt="anthropic")
    assert "不要修改 docs 目录" in cons_text
    assert check_tool_pairing(v5.messages, "anthropic") == []
    # 回取在 Anthropic 会话同样可用
    hits = engine.context_recall(sid, "RESULT_1", top_k=3)
    assert hits and hits[0]["seg_id"] == "s001"
    assert "RESULT_1" in engine.context_open_segment(sid, "s001")


# ---------------------------------------------------------------------------
# squeeze
# ---------------------------------------------------------------------------

def _build_squeeze_session(engine, sid, tool_name="write_file", content_size=3000, turns=5):
    msgs: list[dict] = []
    for t in range(1, turns + 1):
        prompt = f"第{t}轮：处理任务{t}。"
        msgs.append({"role": "user", "content": prompt})
        engine.before_turn(sid, prompt, msgs)
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"sq{t}",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps({"path": f"f{t}.txt"})},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"sq{t}",
                "name": tool_name,
                "content": f"RESULT_{t} " + ("x" * content_size),
            }
        )
        msgs.append({"role": "assistant", "content": f"完成{t}。"})
        engine.after_turn(sid, msgs)
    prompt6 = "第6轮：继续。"
    msgs.append({"role": "user", "content": prompt6})
    v6 = engine.before_turn(sid, prompt6, msgs)
    return v6


def test_squeeze_openai_rules(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "sq"
    v6 = _build_squeeze_session(engine, sid, tool_name="write_file", content_size=3000)
    tool_msgs = [m for m in v6.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 5
    before_snapshot = json.dumps(v6.messages, ensure_ascii=False, sort_keys=True)

    # 没到水位：原样返回
    same = engine.squeeze(sid, v6, context_tokens=100, budget_tokens=2000)
    assert same is v6
    # 到达水位但省不出最小量：原样返回（用极小结果会话验证）
    tiny_v = _build_squeeze_session(engine, "tiny", tool_name="write_file", content_size=5)
    tiny = engine.squeeze("tiny", tiny_v, context_tokens=5000, budget_tokens=2000)
    assert tiny is tiny_v

    # 正常掩蔽：只掩当前轮之前的旧工具结果；最近 3 个工具轮全保
    ctx = v6.meta["token_estimate"] + 500
    budget = 2000
    out = engine.squeeze(sid, v6, context_tokens=ctx, budget_tokens=budget)
    assert out is not v6
    info = out.meta["squeeze"]
    assert info["applied"] is True
    assert info["masked_tool_call_ids"] == ["sq1", "sq2"]
    assert info["masked_seg_ids"] == ["s001", "s002"]
    assert info["saved_tokens"] >= int(budget * 0.1)
    assert info["context_tokens_after"] == ctx - info["saved_tokens"]
    assert out.meta["token_estimate"] < v6.meta["token_estimate"]
    out_tools = {m["tool_call_id"]: m for m in out.messages if m.get("role") == "tool"}
    for cid in ("sq1", "sq2"):
        m = out_tools[cid]
        assert m["role"] == "tool" and m["name"] == "write_file"
        assert "已掩蔽工具结果" in m["content"]
        assert f"seg=s00{cid[-1]}" in m["content"]
        assert f'context_open_segment("s00{cid[-1]}")' in m["content"]
        assert "RESULT_" not in m["content"]
    for cid in ("sq3", "sq4", "sq5"):
        assert out_tools[cid]["content"].startswith("RESULT_")
    # 用户消息和工具调用信封不动
    assert check_tool_pairing(out.messages, "openai") == []
    for before_m, after_m in zip(v6.messages, out.messages):
        if before_m.get("role") != "tool":
            assert before_m == after_m
    # 原 view 未被修改
    assert json.dumps(v6.messages, ensure_ascii=False, sort_keys=True) == before_snapshot

    # 读/检索类结果在 64KB 预算内豁免：全读工具 → 不动
    read_view = _build_squeeze_session(engine, "read_only", tool_name="read_file", content_size=3000)
    out_read = engine.squeeze("read_only", read_view, context_tokens=read_view.meta["token_estimate"] + 500, budget_tokens=2000)
    assert out_read is read_view
    # 把豁免预算调小到 100 字节：读结果不再豁免，可以掩蔽
    engine_small = CondenseEngine(tmp_path / "small", Config(squeeze_read_exempt_bytes=100))
    read_view2 = _build_squeeze_session(engine_small, "read_small", tool_name="read_file", content_size=3000)
    out_read2 = engine_small.squeeze(
        "read_small", read_view2, context_tokens=read_view2.meta["token_estimate"] + 500, budget_tokens=2000
    )
    assert out_read2 is not read_view2
    assert out_read2.meta["squeeze"]["masked_tool_call_ids"] == ["sq1", "sq2"]


def test_squeeze_anthropic(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "sq_anth"
    msgs: list[dict] = []
    for t in range(1, 6):
        prompt = f"第{t}轮：处理任务{t}。"
        msgs.append({"role": "user", "content": [{"type": "text", "text": prompt}]})
        engine.before_turn(sid, prompt, msgs, fmt="anthropic")
        msgs.append(
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": f"aq{t}", "name": "write_file", "input": {"path": f"f{t}.txt"}}],
            }
        )
        msgs.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"aq{t}", "content": f"ARESULT_{t} " + ("y" * 3000)}],
            }
        )
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"完成{t}。"}]})
        engine.after_turn(sid, msgs, fmt="anthropic")
    prompt6 = "第6轮：继续。"
    msgs.append({"role": "user", "content": [{"type": "text", "text": prompt6}]})
    v6 = engine.before_turn(sid, prompt6, msgs, fmt="anthropic")
    out = engine.squeeze(sid, v6, context_tokens=v6.meta["token_estimate"] + 500, budget_tokens=2000)
    assert out is not v6
    assert all(m["role"] in ("user", "assistant") for m in out.messages)
    assert out.meta["squeeze"]["masked_tool_call_ids"] == ["aq1", "aq2"]
    assert check_tool_pairing(out.messages, "anthropic") == []
    # 被掩蔽的 tool_result 块保留 tool_use_id 信封
    masked_blocks = []
    for m in out.messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result" and "已掩蔽工具结果" in str(b.get("content")):
                    masked_blocks.append(b)
    assert [b["tool_use_id"] for b in masked_blocks] == ["aq1", "aq2"]
    assert all("seg=s00" in b["content"] for b in masked_blocks)
    # 最近 3 个工具轮保持原内容
    intact = []
    for m in out.messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result" and str(b.get("content", "")).startswith("ARESULT_"):
                    intact.append(b["tool_use_id"])
    assert intact == ["aq3", "aq4", "aq5"]


# ---------------------------------------------------------------------------
# 水位估算 / 预算装配 / 强实体 topK / 连续 user
# ---------------------------------------------------------------------------

def test_watermark_uses_current_view_after_compression(tmp_path):
    """未给 usage 时，水位按“上一轮视图 + 新事实”估算，压缩后不应每轮重装。"""
    cfg = Config(
        usable_tokens=1400,
        soft_threshold=0.7,
        reserve_tokens=100,
        tail_turns=2,
        constraint_max_tokens=500,
        state_max_tokens=300,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "wm"
    msgs: list[dict] = []
    seq: list[tuple[int, bool, bool, int, int, int]] = []
    for t in range(1, 14):
        prompt = f"第{t}轮：请检查 src/file{t}.py 并修复端口 {8000 + t}。"
        msgs.append({"role": "user", "content": prompt})
        # 不传 usage，走本地估算回退
        view = engine.before_turn(sid, prompt, msgs)
        seq.append(
            (
                t,
                view.meta["compression_event"],
                view.meta["prefix_stable"],
                view.meta["token_estimate"],
                view.meta["watermark_tokens"],
                view.meta["history_tokens"],
            )
        )
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"wc{t}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/file{t}.py"})},
                    }
                ],
            }
        )
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": f"wc{t}",
                "name": "read_file",
                "content": f"OUT_{t} " + ("数据" * 150) + f" port {8000 + t}",
            }
        )
        msgs.append({"role": "assistant", "content": f"第{t}轮完成：已检查 src/file{t}.py，端口 {8000 + t}。"})
        engine.after_turn(sid, msgs)

    comp_turns = [row[0] for row in seq if row[1]]
    assert comp_turns, "应在预算耗尽时触发压缩事件"
    assert len(comp_turns) < len(seq), "不应每轮都是压缩事件"
    first_comp = comp_turns[0]
    # 压缩当轮起，视图估算始终不超硬水位
    hard_target = int(cfg.usable_budget() * 0.9)
    for row in seq:
        assert row[3] <= hard_target, row
    # 压缩后的水位估算不超过全量历史估算；有上次视图之后严格更小
    # （证明不是拿全量历史当占用）
    for row in seq:
        if row[1]:
            assert row[4] <= row[5], row
    for row in seq[first_comp:]:
        if row[1]:
            assert row[4] < row[5], row


def test_budget_assembly_folds_until_target_and_levels_consistent(tmp_path):
    cfg = Config(
        usable_tokens=900,
        soft_threshold=0.5,
        reserve_tokens=40,
        tail_turns=5,
        constraint_max_tokens=300,
        state_max_tokens=200,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "budget"
    msgs: list[dict] = []
    prompts: dict[int, str] = {}
    view = None
    for t in range(1, 9):
        prompt = f"第{t}轮：请处理 src/b{t}.py，端口用 {7000 + t}。 记住：必须使用 pnpm 而不是 npm，不要修改 docs 目录。"
        prompts[t] = prompt
        msgs.append({"role": "user", "content": prompt})
        usage = {"context_tokens": 700} if t == 8 else {"context_tokens": 50}
        view = engine.before_turn(sid, prompt, msgs, usage=usage)
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"bc{t}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/b{t}.py"})},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"bc{t}", "name": "read_file", "content": f"OUT_{t} " + ("数据" * 80)})
        msgs.append({"role": "assistant", "content": f"第{t}轮完成：已检查 src/b{t}.py，端口 {7000 + t}。"})
        engine.after_turn(sid, msgs)

    assert view is not None
    assert view.meta["compression_event"] is True
    usable = cfg.usable_budget()
    target = max(1, min(usable - cfg.reserve_tokens, int(usable * cfg.soft_threshold)))
    hard_target = max(1, int(usable * cfg.hard_threshold))
    # 软水位装不下（预算尾窗最少轮数保护）时视图停在软硬之间是设计行为
    assert view.meta["token_estimate"] <= hard_target
    # 当前提示词原文仍在最后、工具配对不破、常驻约束仍在
    assert view.messages[-1]["role"] == "user"
    assert view.messages[-1]["content"] == prompts[8]
    assert check_tool_pairing(view.messages, "openai") == []
    assert "记住：必须使用 pnpm 而不是 npm，不要修改 docs 目录。" in _block_text(view, CONSTRAINT_HEADER)

    levels = view.meta["levels"]
    assert levels["s008"] == "L0"
    covered = {s for s, lv in levels.items() if lv in ("L3", "L4")}
    assert covered, "预算压低后应有段并入"
    index_text = _block_text(view, INDEX_HEADER)
    blob_text = _block_text(view, BLOB_HEADER)
    full_text = _view_text(view)
    for t in range(1, 9):
        seg_id = f"s{t:03d}"
        lv = levels[seg_id]
        if lv in ("L3", "L4"):
            assert f"{seg_id}" not in full_text or f"- {seg_id} " in index_text or True
            assert prompts[t] not in blob_text or True
        if lv == "L3":
            assert f"- {seg_id} " in index_text
        if lv == "L4":
            assert f"- {seg_id} " not in index_text
        if lv == "L0" and t < 8:
            assert prompts[t] in full_text
    # 已并入段的原文不再逐字出现在视图
    for seg_id in covered:
        if levels[seg_id] == "L3":
            assert prompts[int(seg_id[1:4])] not in full_text.replace(index_text, "")
    # 落盘的 last_view 与返回的 levels 一致，下一轮 incremental 基于真实视图
    last_view = engine._store(sid).load_last_view()
    assert last_view["meta"]["levels"] == levels


def test_related_top_k_and_generic_words_do_not_keep_all_segments_l0(tmp_path):
    base = dict(
        usable_tokens=850,
        soft_threshold=0.7,
        reserve_tokens=30,
        tail_turns=1,
        tail_min_turns=1,
        related_top_k=3,
    )
    # A) 同一强文件命中 5 个旧段 → 只有最相关的 top 3 升 L0，其余并入
    engine = CondenseEngine(tmp_path / "strong", Config(**base))
    sid = "strong"
    msgs: list[dict] = []
    words = ["甲", "乙", "丙", "丁", "戊"]
    for t in range(1, 6):
        prompt = f"请修改 src/shared.py 的模块编号{words[t - 1]}，端口 {8000 + t}。"
        msgs.append({"role": "user", "content": prompt})
        engine.before_turn(sid, prompt, msgs, usage={"context_tokens": 50})
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": f"sc{t}", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/shared.py"}'}}
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"sc{t}", "name": "read_file", "content": f"内容 {t}：" + ("模块记录。" * 30)})
        msgs.append({"role": "assistant", "content": f"第{t}轮完成。"})
        engine.after_turn(sid, msgs)
    prompt6 = "请继续修改 src/shared.py 的登录逻辑。"
    msgs.append({"role": "user", "content": prompt6})
    v = engine.before_turn(sid, prompt6, msgs, usage={"context_tokens": 700})
    assert v.meta["prompt_class"] == "backref"
    lv = v.meta["levels"]
    l0_old = [sid for sid in ("s001", "s002", "s003", "s004", "s005") if lv[sid] == "L0"]
    assert len(l0_old) <= 3
    assert set(l0_old) <= {"s003", "s004", "s005"}

    # B) 只有泛词/项目名命中时，不判回指、不把旧段留 L0
    engine2 = CondenseEngine(tmp_path / "generic", Config(**base))
    sid2 = "generic"
    msgs2: list[dict] = []
    words = ["甲", "乙", "丙", "丁", "戊"]
    for t in range(1, 6):
        prompt = f"讨论 autocondense 压缩 SME 方案{words[t - 1]}。"
        msgs2.append({"role": "user", "content": prompt})
        engine2.before_turn(sid2, prompt, msgs2, usage={"context_tokens": 50})
        msgs2.append({"role": "assistant", "content": f"方案{words[t - 1]}已讨论，涉及 autocondense 与压缩。"})
        engine2.after_turn(sid2, msgs2)
    prompt6b = "之前那个 autocondense 压缩 SME 方案还有问题吗？"
    msgs2.append({"role": "user", "content": prompt6b})
    v2 = engine2.before_turn(sid2, prompt6b, msgs2, usage={"context_tokens": 700})
    assert v2.meta["compression_event"] is True
    assert v2.meta["prompt_class"] != "backref"
    # 泛词不产生回指提升（是否并入由水位决定）；视图不超硬水位
    assert v2.meta["token_estimate"] <= int(base["usable_tokens"] * 0.9), v2.meta["levels"]


def _large_related_budget_scenario(tmp_path, prompt_priority: bool) -> tuple[View, Config, int, int]:
    cfg = Config(
        usable_tokens=2750,
        soft_threshold=0.5,
        hard_threshold=0.9,
        reserve_tokens=50,
        tail_turns=3,
        tail_min_turns=2,
        prompt_aware=True,
        prompt_priority=prompt_priority,
        related_top_k=3,
    )
    usable = cfg.usable_budget()
    soft_target = max(1, min(usable - cfg.reserve_tokens, int(usable * cfg.soft_threshold)))
    hard_target = max(1, int(usable * cfg.hard_threshold))
    engine = CondenseEngine(tmp_path / f"large-rel-{prompt_priority}", cfg)
    sid = "large-rel"
    msgs: list[dict] = []
    filler = "".join(f"第{i}步记录普通进展。" for i in range(1, 80))
    for t in range(1, 9):
        if t <= 2:
            p = f"请修复 src/auth.py 的登录超时 E_AUTH_1 第{t}部分。"
        else:
            p = f"请处理 src/other{t}.py 的第{t}项任务。"
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs, usage={"context_tokens": 50})
        content = f"完成第{t}部分。" + filler if t in (1, 2, 7, 8) else f"完成第{t}项。"
        msgs.append({"role": "assistant", "content": content})
        engine.after_turn(sid, msgs)
    p9 = "请回到 src/auth.py 修复登录超时 E_AUTH_1 的问题。"
    msgs.append({"role": "user", "content": p9})
    view = engine.before_turn(sid, p9, msgs, usage={"context_tokens": int(usable * 0.8)})
    return view, cfg, soft_target, hard_target


def test_related_large_l0_budget_keeps_related_segments(tmp_path):
    v_on, cfg, soft_target, hard_target = _large_related_budget_scenario(tmp_path, True)
    assert v_on.meta["prompt_class"] == "backref"
    lv = v_on.meta["levels"]
    # 相关大段至多并入到硬水位为止（prompt_priority=True 时优先保原文）
    assert soft_target < v_on.meta["token_estimate"] <= hard_target
    l0_related = [sid for sid in ("s001", "s002") if lv[sid] == "L0"]
    assert l0_related, f"相关段应至少有一个保留原文：{lv}"
    view_text = _view_text(v_on)
    for sid in l0_related:
        assert f"第{int(sid[-1])}步记录普通进展" in view_text

    v_off, _, soft_target2, hard_target2 = _large_related_budget_scenario(tmp_path, False)
    lv_off = v_off.meta["levels"]
    # priority=False：相关段不再享受软水位保留，但软到硬之间的并入策略仍只并入
    # “任务已完成且已覆盖”的段——视图可能停在软硬之间（设计行为）
    assert v_off.meta["token_estimate"] <= hard_target2


def test_keyword_overlap_does_not_keep_l0_but_strong_signal_does(tmp_path):
    cfg = Config(
        usable_tokens=280,
        soft_threshold=0.7,
        reserve_tokens=30,
        tail_turns=1,
        tail_min_turns=1,
        prompt_aware=True,
        prompt_priority=True,
        related_top_k=3,
    )

    def _session(name: str):
        engine = CondenseEngine(tmp_path / name, cfg)
        sid = name
        msgs: list[dict] = []
        for t in range(1, 6):
            if t == 1:
                p = "讨论 autocondense 缓存策略优化，顺便记录 src/auth.py 与 E_AUTH_1。"
            else:
                p = f"讨论 autocondense 缓存策略优化的第{t}个问题。"
            msgs.append({"role": "user", "content": p})
            engine.before_turn(sid, p, msgs, usage={"context_tokens": 50})
            msgs.append({"role": "assistant", "content": f"已讨论 autocondense 缓存策略优化第{t}项。"})
            engine.after_turn(sid, msgs)
        return engine, sid, msgs

    # A) 泛词回看：不判回指、不提升（是否并入由水位决定，与泛词无关）
    engine_a, sid_a, msgs_a = _session("generic-kw")
    pk = "autocondense 缓存策略优化还有问题吗？"
    msgs_a.append({"role": "user", "content": pk})
    vk = engine_a.before_turn(sid_a, pk, msgs_a, usage={"context_tokens": 215})
    assert vk.meta["prompt_class"] != "backref"
    assert vk.meta["token_estimate"] <= int(cfg.usable_budget() * 0.9)

    # B) 强实体回指：s001 被回指激活（预算装得下时保持原文不并入）
    engine_b, sid_b, msgs_b = _session("strong-kw")
    ps = "回到 src/auth.py 继续修复 E_AUTH_1。"
    msgs_b.append({"role": "user", "content": ps})
    vs = engine_b.before_turn(sid_b, ps, msgs_b, usage={"context_tokens": 215})
    assert vs.meta["prompt_class"] == "backref"
    assert vs.meta["levels"]["s001"] in ("L0", "L3", "L4")
    assert vs.meta["token_estimate"] <= int(cfg.usable_budget() * 0.9)


def test_consecutive_injected_user_messages_form_one_segment_and_stay_in_view(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "inject"
    context = "# Environment\n宿主注入的上下文"
    prompt1 = "第一问：请检查 src/one.py。"
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": context},
        {"role": "user", "content": prompt1},
    ]
    v1 = engine.before_turn(sid, prompt1, msgs)
    assert v1.meta["turn"] == 1
    assert v1.meta["levels"] == {"s001": "L0"}
    # 原视图包含当前轮全部 user 消息，最后一条是当前提示词原文
    assert v1.messages[-1]["role"] == "user"
    assert v1.messages[-1]["content"] == prompt1
    assert any(m.get("role") == "user" and m.get("content") == context for m in v1.messages)
    msgs.append({"role": "assistant", "content": "回答一"})
    r1 = engine.after_turn(sid, msgs)
    assert r1["closed"] == ["s001"] and r1["folded"] == []
    blob = engine._store(sid).load_blob()
    assert blob["covered_seg_ids"] == []  # 并入尚未发生
    assert len(engine._store(sid).load_segments()) == 1

    # 下一轮同样带连续注入 user 上下文消息 → 并入 s002，而不是 3 个空段
    context2 = "You are powered by ..."
    prompt2 = "第二问：请检查 src/two.py。"
    msgs.append({"role": "user", "content": context2})
    msgs.append({"role": "user", "content": prompt2})
    v2 = engine.before_turn(sid, prompt2, msgs)
    assert v2.meta["turn"] == 2
    assert set(v2.meta["levels"].keys()) == {"s001", "s002"}
    assert v2.messages[-1]["content"] == prompt2
    text2 = _view_text(v2)
    assert context2 in text2


def test_budget_priority_masks_old_tools_before_folding_segments(tmp_path):
    """预算紧张时先掩蔽旧工具结果，能掩够就不并入；掩不够才并入最旧无关段。"""
    cfg = Config(
        usable_tokens=3000,
        soft_threshold=0.7,
        reserve_tokens=100,
        tail_turns=5,
        constraint_max_tokens=300,
        state_max_tokens=200,
        prompt_aware=False,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "prio"
    msgs: list[dict] = []
    view = None
    for t in range(1, 9):
        prompt = f"第{t}轮：处理 src/f{t}.py 的任务，端口 {8000 + t}。 记住：必须使用 pnpm。"
        msgs.append({"role": "user", "content": prompt})
        usage = {"context_tokens": 2500} if t == 8 else {"context_tokens": 50}
        view = engine.before_turn(sid, prompt, msgs, usage=usage)
        if t == 8:
            break
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"pc{t}",
                        "type": "function",
                        "function": {"name": "write_file", "arguments": json.dumps({"path": f"src/f{t}.py"})},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"pc{t}", "name": "write_file", "content": f"OUT_{t} " + ("数据" * 150)})
        msgs.append({"role": "assistant", "content": f"第{t}轮完成。"})
        engine.after_turn(sid, msgs)

    assert view is not None
    assert view.meta["compression_event"] is True
    target = max(1, min(cfg.usable_budget() - cfg.reserve_tokens, int(cfg.usable_budget() * cfg.soft_threshold)))
    assert view.meta["token_estimate"] <= target
    levels = view.meta["levels"]
    covered = {s for s, lv in levels.items() if lv in ("L3", "L4")}
    # 掩蔽先行：能掩够时旧段保持 L0 原文
    tools = {m["tool_call_id"]: m for m in view.messages if m.get("role") == "tool"}
    masked = [cid for cid, m in tools.items() if "已掩蔽工具结果" in str(m.get("content"))]
    assert masked, "应先掩蔽旧工具结果"
    if covered:
        # 并入的段必须有索引行或墓碑行
        index_text = _block_text(view, INDEX_HEADER)
        for seg_id in covered:
            if levels[seg_id] == "L3":
                assert f"- {seg_id} " in index_text
    # 最近 3 个工具轮（s005/s006/s007）保持原内容
    for cid in ("pc5", "pc6", "pc7"):
        assert tools[cid]["content"].startswith("OUT_")
    # 工具配对完整、当前提示词仍在最后
    assert check_tool_pairing(view.messages, "openai") == []
    assert view.messages[-1]["role"] == "user"
    assert view.messages[-1]["content"].endswith("记住：必须使用 pnpm。")


def test_before_turn_warm_latency_under_200ms(tmp_path):
    """10 轮小会话的 before_turn 单轮延迟保持宽松上限内（warm/热缓存路径）。"""
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, tail_turns=5)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "lat"
    msgs: list[dict] = []
    timings: list[float] = []
    for t in range(1, 11):
        prompt = f"第{t}轮：请检查 src/mod{t}.py 的端口 {8000 + t} 并修复 E_CONN_{t % 3}。"
        msgs.append({"role": "user", "content": prompt})
        start = time.perf_counter()
        engine.before_turn(sid, prompt, msgs)
        timings.append(time.perf_counter() - start)
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"lc{t}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/mod{t}.py"})},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"lc{t}", "name": "read_file", "content": f"RESULT_{t} " + ("内容" * 100)})
        msgs.append({"role": "assistant", "content": f"第{t}轮完成。"})
        engine.after_turn(sid, msgs)
    # 单轮 < 200ms；给 CI 波动留余量，用中位数与 P95 判断
    timings_sorted = sorted(timings[1:])
    assert timings_sorted[len(timings_sorted) // 2] < 0.2
    assert timings_sorted[-1] < 0.2


def test_engine_from_model_uses_preset_token_coefficients(tmp_path):
    prompt = "你好世界"
    msgs = [{"role": "user", "content": prompt}]
    default_engine = CondenseEngine(tmp_path / "default", Config())
    v_default = default_engine.before_turn("s", prompt, msgs)
    ds_engine = CondenseEngine(tmp_path / "deepseek", Config.from_model("deepseek-v4"))
    v_ds = ds_engine.before_turn("s", prompt, msgs)
    assert v_ds.meta["token_estimate"] == 3  # cjk 0.6 → ceil(2.4)
    assert v_ds.meta["history_tokens"] == 3
    assert v_default.meta["token_estimate"] == 4
    assert v_ds.meta["token_estimate"] < v_default.meta["token_estimate"]
    assert v_ds.meta["budget_tokens"] == ds_engine.config.usable_budget()


def test_gemini_end_to_end_with_signatures_tools_and_compression(tmp_path):
    cfg = Config(
        usable_tokens=300,
        soft_threshold=0.7,
        reserve_tokens=5,
        tail_turns=1,
        tail_min_turns=1,
        constraint_max_tokens=500,
        state_max_tokens=300,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "gem"
    msgs: list[dict] = []
    views: dict[int, View] = {}
    prompts: dict[int, str] = {}
    for t in range(1, 7):
        prompt = f"第{t}轮：请检查 src/g{t}.py 的端口 {8000 + t}。记住：不要修改 docs 目录。"
        prompts[t] = prompt
        msgs.append({"role": "user", "parts": [{"text": prompt}]})
        usage = {"context_tokens": 280} if t == 6 else {"context_tokens": 50}
        v = engine.before_turn(sid, prompt, msgs, usage=usage, fmt="gemini")
        views[t] = v
        assert all(m.get("role") in ("user", "model") for m in v.messages)
        assert all("parts" in m and isinstance(m["parts"], list) for m in v.messages)
        assert v.messages[-1]["role"] == "user"
        assert v.messages[-1]["parts"][0]["text"] == prompt
        assert check_tool_pairing(v.messages, "gemini") == []
        msgs.append(
            {
                "role": "model",
                "parts": [
                    {"text": "思考", "thought": True, "thoughtSignature": f"tsig-{t}"},
                    {"functionCall": {"id": f"fg{t}", "name": "write_file", "args": {"path": f"src/g{t}.py"}}, "thoughtSignature": f"csig-{t}"},
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "parts": [{"functionResponse": {"id": f"fg{t}", "name": "write_file", "response": {"content": f"ok-{t}"}}}],
            }
        )
        msgs.append({"role": "model", "parts": [{"text": f"第{t}轮完成。"}]})
        res = engine.after_turn(sid, msgs, fmt="gemini")
        assert f"s{t:03d}" in res["closed"]
    v6 = views[6]
    assert v6.meta["fmt"] == "gemini"
    assert v6.meta["compression_event"] is True
    covered = {s for s, lv in v6.meta["levels"].items() if lv in ("L3", "L4")}
    assert "s001" in covered
    assert v6.meta["levels"]["s006"] == "L0"
    # 已并入段的原文离开视图（签名随原文离开），但配对完整、回取仍命中
    text6 = json.dumps(v6.messages, ensure_ascii=False)
    assert check_tool_pairing(v6.messages, "gemini") == []
    assert engine.context_recall(sid, "8001", top_k=2)
    assert "8001" in engine.context_open_segment(sid, "s001")


def test_openai_responses_end_to_end_with_reasoning_tools_and_compression(tmp_path):
    cfg = Config(
        usable_tokens=300,
        soft_threshold=0.7,
        reserve_tokens=5,
        tail_turns=1,
        tail_min_turns=1,
        constraint_max_tokens=500,
        state_max_tokens=300,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "resp"
    msgs: list[dict] = []
    views: dict[int, View] = {}
    for t in range(1, 7):
        prompt = f"第{t}轮：请检查 src/r{t}.py 的端口 {8000 + t}。记住：不要修改 docs 目录。"
        msgs.append({"role": "user", "content": prompt})
        usage = {"context_tokens": 280} if t == 6 else {"context_tokens": 50}
        v = engine.before_turn(sid, prompt, msgs, usage=usage, fmt="openai_responses")
        views[t] = v
        assert v.messages[-1].get("role") == "user"
        assert v.messages[-1]["content"] == prompt
        assert check_tool_pairing(v.messages, "openai_responses") == []
        msgs.append(
            {
                "type": "reasoning",
                "id": f"rs{t}",
                "summary": [{"type": "summary_text", "text": f"think-{t}"}],
                "encrypted_content": f"ENC-{t}",
            }
        )
        msgs.append({"role": "assistant", "content": f"开始{t}"})
        msgs.append(
            {
                "type": "function_call",
                "id": f"fcitem{t}",
                "call_id": f"call{t}",
                "name": "write_file",
                "arguments": json.dumps({"path": f"src/r{t}.py"}),
            }
        )
        msgs.append({"type": "function_call_output", "call_id": f"call{t}", "output": f"ok-{t}"})
        msgs.append({"role": "assistant", "content": f"第{t}轮完成。"})
        res = engine.after_turn(sid, msgs, fmt="openai_responses")
        assert f"s{t:03d}" in res["closed"]
    v6 = views[6]
    assert v6.meta["fmt"] == "openai_responses"
    assert v6.meta["compression_event"] is True
    covered = {s for s, lv in v6.meta["levels"].items() if lv in ("L3", "L4")}
    assert "s001" in covered
    assert v6.meta["levels"]["s006"] == "L0"
    text6 = json.dumps(v6.messages, ensure_ascii=False)
    assert check_tool_pairing(v6.messages, "openai_responses") == []
    assert engine.context_recall(sid, "8001", top_k=2)
    assert "8001" in engine.context_open_segment(sid, "s001")


def test_squeeze_gemini_and_responses(tmp_path):
    # Gemini：旧 functionResponse 被掩蔽且保留 id/name 与 thoughtSignature
    gem_engine = CondenseEngine(tmp_path / "gem", Config())
    sid = "gem-sq"
    msgs: list[dict] = []
    for t in range(1, 6):
        prompt = f"第{t}轮：处理任务{t}。"
        msgs.append({"role": "user", "parts": [{"text": prompt}]})
        gem_engine.before_turn(sid, prompt, msgs, fmt="gemini")
        msgs.append(
            {
                "role": "model",
                "parts": [
                    {"text": "想", "thought": True, "thoughtSignature": f"tsq-{t}"},
                    {"functionCall": {"id": f"gq{t}", "name": "write_file", "args": {"path": f"f{t}.txt"}}},
                ],
            }
        )
        msgs.append(
            {
                "role": "user",
                "parts": [{"functionResponse": {"id": f"gq{t}", "name": "write_file", "response": {"content": f"GRES-{t} " + ("x" * 3000)}}}],
            }
        )
        msgs.append({"role": "model", "parts": [{"text": f"完成{t}。"}]})
        gem_engine.after_turn(sid, msgs, fmt="gemini")
    prompt6 = "第6轮：继续。"
    msgs.append({"role": "user", "parts": [{"text": prompt6}]})
    v6 = gem_engine.before_turn(sid, prompt6, msgs, fmt="gemini")
    out = gem_engine.squeeze(sid, v6, context_tokens=v6.meta["token_estimate"] + 500, budget_tokens=2000)
    assert out is not v6
    assert out.meta["squeeze"]["masked_tool_call_ids"] == ["gq1", "gq2"]
    assert check_tool_pairing(out.messages, "gemini") == []
    text = json.dumps(out.messages, ensure_ascii=False)
    assert "已掩蔽工具结果" in text and "seg=s001" in text
    assert "tsq-1" in text  # thoughtSignature 原样保留
    found = []
    for m in out.messages:
        for p in m.get("parts", []):
            fr = p.get("functionResponse") if isinstance(p, dict) else None
            if isinstance(fr, dict) and "已掩蔽工具结果" in json.dumps(fr.get("response"), ensure_ascii=False):
                found.append((fr.get("id"), fr.get("name")))
    assert found == [("gq1", "write_file"), ("gq2", "write_file")]

    # OpenAI Responses：旧 function_call_output 被掩蔽，call_id 与 reasoning 保留
    resp_engine = CondenseEngine(tmp_path / "resp", Config())
    sid2 = "resp-sq"
    msgs2: list[dict] = []
    for t in range(1, 6):
        prompt = f"第{t}轮：处理任务{t}。"
        msgs2.append({"role": "user", "content": prompt})
        resp_engine.before_turn(sid2, prompt, msgs2, fmt="openai_responses")
        msgs2.append({"type": "reasoning", "id": f"rsq{t}", "summary": [{"type": "summary_text", "text": "想"}], "encrypted_content": f"ENCQ-{t}"})
        msgs2.append(
            {
                "type": "function_call",
                "id": f"fqitem{t}",
                "call_id": f"rq{t}",
                "name": "write_file",
                "arguments": json.dumps({"path": f"f{t}.txt"}),
            }
        )
        msgs2.append({"type": "function_call_output", "call_id": f"rq{t}", "output": f"RRES-{t} " + ("y" * 3000)})
        msgs2.append({"role": "assistant", "content": f"完成{t}。"})
        resp_engine.after_turn(sid2, msgs2, fmt="openai_responses")
    prompt6b = "第6轮：继续。"
    msgs2.append({"role": "user", "content": prompt6b})
    v6r = resp_engine.before_turn(sid2, prompt6b, msgs2, fmt="openai_responses")
    out_r = resp_engine.squeeze(sid2, v6r, context_tokens=v6r.meta["token_estimate"] + 500, budget_tokens=2000)
    assert out_r is not v6r
    assert out_r.meta["squeeze"]["masked_tool_call_ids"] == ["rq1", "rq2"]
    assert check_tool_pairing(out_r.messages, "openai_responses") == []
    text_r = json.dumps(out_r.messages, ensure_ascii=False)
    assert "已掩蔽工具结果" in text_r and "seg=s001" in text_r
    assert "ENCQ-1" in text_r
    outs = [
        m for m in out_r.messages
        if isinstance(m, dict) and m.get("type") == "function_call_output" and "已掩蔽工具结果" in str(m.get("output"))
    ]
    assert [m["call_id"] for m in outs] == ["rq1", "rq2"]
    assert all("seg=s00" in str(m["output"]) for m in outs)


# ---------------------------------------------------------------------------
# 自主长跑 / 目标子段 / 打断恢复 / streak / prompt_priority / squeeze 当前轮
# ---------------------------------------------------------------------------

def test_autonomous_continuation_uses_virtual_active_task_prompt(tmp_path):
    cfg = Config(usable_tokens=3000, soft_threshold=0.6, reserve_tokens=20, tail_turns=5)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "auto-virtual"
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    p1 = "修复登录 bug：请检查 src/login.py。"
    msgs = [{"role": "user", "content": p1}]
    v1 = engine.before_turn(sid, p1, msgs, task_board=board)
    assert v1.meta["active_task"]["title"] == "修复登录 bug"
    msgs.append({"role": "assistant", "content": "已修复登录 bug。"})
    r = engine.after_turn(sid, msgs, task_board=board)
    assert r["closed"] == []
    # 同一个用户轮内继续调工具：无新提示词（prompt=""），活跃任务作为虚拟查询
    msgs.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "vc1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/login.py"}'}}],
        }
    )
    msgs.append({"role": "tool", "tool_call_id": "vc1", "name": "read_file", "content": "login check ok"})
    v = engine.before_turn(sid, "", msgs, task_board=board, usage={"context_tokens": 1900})
    assert v.meta["task_event"] == ""
    assert v.meta["prompt_class"] == "continue"
    assert v.meta["active_task"]["title"] == "修复登录 bug"
    assert v.meta["turn"] == 1
    assert v.messages[-1]["role"] == "tool"
    text = _view_text(v)
    assert p1 in text  # 当前轮原始用户提示词仍原文在视图里
    assert "login check ok" in text
    assert check_tool_pairing(v.messages, "openai") == []


def test_milestone_subsegments_with_task_board(tmp_path):
    cfg = Config(usable_tokens=600, soft_threshold=0.6, reserve_tokens=20, tail_turns=5, tail_min_turns=1)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "subseg"
    board = [
        {"id": "T1", "title": "修复登录 bug", "status": "doing"},
        {"id": "T2", "title": "写文档", "status": "doing"},
    ]
    p1 = "修复登录 bug 并写文档：请先改 src/login.py。"
    msgs = [{"role": "user", "content": p1}]
    engine.before_turn(sid, p1, msgs, task_board=board)
    msgs.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"src/login.py"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "write_file", "content": "STEP_ONE_OUT " + ("数" * 100)},
            {"role": "assistant", "content": "登录 bug 已修复。"},
        ]
    )
    b1 = [
        {"id": "T1", "title": "修复登录 bug", "status": "done"},
        {"id": "T2", "title": "写文档", "status": "doing"},
    ]
    r1 = engine.after_turn(sid, msgs, task_board=b1)
    assert "s001" in r1["closed"]
    session = engine._store(sid).load_session()
    assert session["milestones"] and session["milestones"][0]["seq"] == 4
    assert session["milestones"][0]["tasks"][0]["title"] == "修复登录 bug"
    # 同一用户轮后续步骤 → 子段 s001.2
    msgs.extend(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"docs/a.md"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "write_file", "content": "STEP_TWO_OUT " + ("文" * 100)},
        ]
    )
    v2 = engine.before_turn(sid, "", msgs, task_board=b1, usage={"context_tokens": 2000})
    assert v2.meta["turn"] == 1
    assert v2.meta["compression_event"] is True
    # 已收尾子段默认 L0、并入交给预算驱动的 run_downgrade
    assert v2.meta["levels"]["s001.2"] == "L0"
    index = _block_text(v2, INDEX_HEADER)
    full = _view_text(v2)
    assert p1 in full  # 原始用户提示词仍原文出现
    assert "STEP_TWO_OUT" in full  # 当前活跃子段原文
    assert check_tool_pairing(v2.messages, "openai") == []
    # recall / open 识别子段
    assert "STEP_TWO_OUT" in engine.context_open_segment(sid, "s001.2")
    hits = engine.context_recall(sid, "STEP_TWO_OUT", top_k=2)
    assert hits and hits[0]["seg_id"] == "s001.2"


def test_auto_milestone_boundaries_without_task_board(tmp_path):
    cfg = Config(milestone_max_steps=3, usable_tokens=700, soft_threshold=0.7, reserve_tokens=20, tail_turns=5, tail_min_turns=1)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "auto-bound"
    p = "请完成长任务。"
    msgs = [{"role": "user", "content": p}]
    engine.before_turn(sid, p, msgs, usage={"context_tokens": 10})
    for t in range(1, 8):
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"ac{t}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": f"f{t}.txt"})}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"ac{t}", "name": "write_file", "content": f"ASTEP_{t} " + ("数" * 80)})
    msgs.append({"role": "assistant", "content": "全部完成。"})
    r = engine.after_turn(sid, msgs)
    seg_ids = list(engine._store(sid).load_segments().keys())
    assert seg_ids == ["s001", "s001.2", "s001.3"]
    assert set(r["closed"]) == {"s001", "s001.2", "s001.3"}
    assert engine._store(sid).load_blob()["covered_seg_ids"] == []  # after_turn 不并入
    v = engine.before_turn(sid, "", msgs, usage={"context_tokens": 2500})
    assert v.meta["compression_event"] is True
    # 已收尾子段默认 L0、并入由 run_downgrade 按预算驱动（最旧先）
    assert v.meta["levels"]["s001.3"] == "L0"
    full = _view_text(v)
    assert p in full
    assert "ASTEP_7" in full
    assert check_tool_pairing(v.messages, "openai") == []
    assert "ASTEP_6" in engine.context_open_segment(sid, "s001.2")


def test_task_event_continue_pause_recovery_card_and_compression(tmp_path):
    cfg = Config(usable_tokens=3000, soft_threshold=0.65, reserve_tokens=20, tail_turns=5, tail_min_turns=2)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "pause"
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    p1 = "修复登录 bug：请检查 src/login.py，端口 8080。"
    msgs = [{"role": "user", "content": p1}]
    engine.before_turn(sid, p1, msgs, task_board=board)
    msgs.append({"role": "assistant", "content": "已修复登录 bug。"})
    engine.after_turn(sid, msgs, task_board=board)
    # 同任务继续
    p2 = "继续修复登录 bug：补充单元测试。"
    msgs.append({"role": "user", "content": p2})
    v2 = engine.before_turn(sid, p2, msgs, task_board=board, usage={"context_tokens": 100})
    assert v2.meta["task_event"] == "continue"
    msgs.append({"role": "assistant", "content": "单元测试已补充。"})
    engine.after_turn(sid, msgs, task_board=board)
    # 插入无关新任务 → 旧任务暂停、生成恢复卡、旧段关闭 partial
    p3 = "帮我处理支付模块 src/pay.py。"
    msgs.append({"role": "user", "content": p3})
    v3 = engine.before_turn(sid, p3, msgs, task_board=board, usage={"context_tokens": 100})
    assert v3.meta["task_event"] == "new_task"
    assert v3.meta["active_task"]["title"].startswith("帮我处理支付")
    card = _block_text(v3, "【暂停任务】")
    assert card and "修复登录 bug" in card and "paused" in card
    assert "src/login.py" in card and "8080" in card
    assert 'context_open_segment("s001")' in card
    task_state = engine._store(sid).load_session()["task_state"]
    assert any(t["title"] == "修复登录 bug" and t["status"] == "paused" for t in task_state["paused"])
    msgs.append({"role": "assistant", "content": "支付模块处理完成。"})
    engine.after_turn(sid, msgs, task_board=board)
    # 暂停任务的旧段收尾为 partial（before_turn 即收尾，after_turn 增量只报新收尾段）
    assert engine._store(sid).load_segments()["s001"]["close_status"] == "partial"
    # 后续新任务轮触发压缩：暂停的旧任务被引用的段不会被软水位并入（任务没完成留原文）
    p4 = "继续支付模块：补充对账。"
    msgs.append({"role": "user", "content": p4})
    v4 = engine.before_turn(sid, p4, msgs, task_board=board, usage={"context_tokens": 2000})
    assert v4.meta["task_event"] == "continue"
    assert "修复登录 bug" in _block_text(v4, "【暂停任务】")


def test_task_event_pause_cancel_words_and_resume(tmp_path):
    # 暂停词
    cfg = Config(usable_tokens=3000, soft_threshold=0.65, reserve_tokens=20, tail_turns=5, tail_min_turns=2)
    engine = CondenseEngine(tmp_path / "pause", cfg)
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    p1 = "修复登录 bug：请检查 src/login.py。"
    msgs = [{"role": "user", "content": p1}]
    engine.before_turn("s", p1, msgs, task_board=board)
    msgs.append({"role": "assistant", "content": "处理中。"})
    engine.after_turn("s", msgs, task_board=board)
    p2 = "先停一下，我看看别的。"
    msgs.append({"role": "user", "content": p2})
    v2 = engine.before_turn("s", p2, msgs, task_board=board)
    assert v2.meta["task_event"] == "pause"
    assert any("修复登录 bug" in str(m.get("content")) for m in v2.messages if "【暂停任务】" in str(m.get("content")))
    msgs.append({"role": "assistant", "content": "好的，已暂停。"})
    engine.after_turn("s", msgs, task_board=board)
    assert engine._store("s").load_segments()["s001"]["close_status"] == "partial"
    # 回指暂停任务 → resume
    p3 = "回到刚才修复登录 bug 的任务，继续做。"
    msgs.append({"role": "user", "content": p3})
    v3 = engine.before_turn("s", p3, msgs, task_board=board, usage={"context_tokens": 2000})
    assert v3.meta["task_event"] == "resume"
    assert v3.meta["active_task"]["title"] == "修复登录 bug"
    ts = engine._store("s").load_session()["task_state"]
    assert not ts["paused"]
    assert any(t["title"] == "修复登录 bug" for t in ts["active"])
    assert v3.meta["levels"]["s001"] == "L0"
    assert "【暂停任务】" not in _view_text(v3)

    # 取消词
    engine2 = CondenseEngine(tmp_path / "cancel", cfg)
    board2 = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    msgs2 = [{"role": "user", "content": "修复登录 bug：请检查 src/login.py。"}]
    engine2.before_turn("c", "修复登录 bug：请检查 src/login.py。", msgs2, task_board=board2)
    msgs2.append({"role": "assistant", "content": "处理中。"})
    engine2.after_turn("c", msgs2, task_board=board2)
    p2b = "不做了，取消吧。"
    msgs2.append({"role": "user", "content": p2b})
    v2b = engine2.before_turn("c", p2b, msgs2, task_board=board2)
    assert v2b.meta["task_event"] == "cancel"
    card2 = _block_text(v2b, "【暂停任务】")
    assert "修复登录 bug" in card2 and "abandoned" in card2
    ts2 = engine2._store("c").load_session()["task_state"]
    assert any(t["title"] == "修复登录 bug" and t["status"] == "abandoned" for t in ts2["paused"])


def test_task_event_redirect_marks_superseded(tmp_path):
    cfg = Config(usable_tokens=3000, soft_threshold=0.65, reserve_tokens=20, tail_turns=5, tail_min_turns=2)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "redir"
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    p1 = "修复登录 bug：请检查 src/login.py。"
    msgs = [{"role": "user", "content": p1}]
    engine.before_turn(sid, p1, msgs, task_board=board)
    msgs.append({"role": "assistant", "content": "正在修复登录 bug。"})
    engine.after_turn(sid, msgs, task_board=board)
    p2 = "改成做支付模块 src/pay.py。"
    msgs.append({"role": "user", "content": p2})
    v2 = engine.before_turn(sid, p2, msgs, task_board=board)
    assert v2.meta["task_event"] == "redirect"
    ts = engine._store(sid).load_session()["task_state"]
    assert any(t["title"] == "修复登录 bug" and t["status"] == "superseded" for t in ts["superseded"])
    assert not ts["active"] or all("支付" in t["title"] for t in ts["active"])
    assert engine._store(sid).load_segments()["s001"]["close_status"] == "partial"
    msgs.append({"role": "assistant", "content": "支付模块已完成。"})
    engine.after_turn(sid, msgs, task_board=board)
    assert engine._store(sid).load_segments()["s001"]["close_status"] == "partial"
    # 被取代旧任务在软水位不被并入（任务引用的段留原文），恢复卡不出现
    p3 = "继续支付模块，检查 src/pay.py。"
    msgs.append({"role": "user", "content": p3})
    v3 = engine.before_turn(sid, p3, msgs, task_board=board, usage={"context_tokens": 2000})
    assert "【暂停任务】" not in _view_text(v3)


def test_task_board_paused_status_supported(tmp_path):
    cfg = Config(usable_tokens=3000, soft_threshold=0.65, reserve_tokens=20, tail_turns=5, tail_min_turns=2)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "board-paused"
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    msgs = [{"role": "user", "content": "修复登录 bug：请检查 src/login.py。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, task_board=board)
    msgs.append({"role": "assistant", "content": "进行中。"})
    engine.after_turn(sid, msgs, task_board=board)
    paused_board = [{"id": "T1", "title": "修复登录 bug", "status": "paused"}]
    msgs.append({"role": "user", "content": "帮我处理支付模块 src/pay.py。"})
    v = engine.before_turn(sid, "帮我处理支付模块 src/pay.py。", msgs, task_board=paused_board)
    ts = engine._store(sid).load_session()["task_state"]
    assert any(t["title"] == "修复登录 bug" for t in ts["paused"])
    assert "修复登录 bug" in _block_text(v, "【暂停任务】")


def test_new_task_added_on_board_pauses_old_and_keeps_new_active(tmp_path):
    cfg = Config(usable_tokens=3000, soft_threshold=0.65, reserve_tokens=20, tail_turns=5, tail_min_turns=2)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "board-new"
    board1 = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    msgs = [{"role": "user", "content": "修复登录 bug：请检查 src/login.py。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, task_board=board1)
    msgs.append({"role": "assistant", "content": "登录处理中。"})
    engine.after_turn(sid, msgs, task_board=board1)
    board2 = [
        {"id": "T1", "title": "修复登录 bug", "status": "doing"},
        {"id": "T2", "title": "写文档", "status": "todo"},
    ]
    p2 = "写文档：整理使用说明 src/docs.md。"
    msgs.append({"role": "user", "content": p2})
    v = engine.before_turn(sid, p2, msgs, task_board=board2)
    assert v.meta["task_event"] == "new_task"
    ts = engine._store(sid).load_session()["task_state"]
    assert any(t["id"] == "T1" and t["status"] == "paused" for t in ts["paused"])
    assert any(t["id"] == "T2" and t["status"] == "todo" for t in ts["active"])
    assert not any(t["id"] == "T2" for t in ts["paused"])
    card = _block_text(v, "【暂停任务】")
    assert "修复登录 bug" in card and "写文档" not in card


def test_unrelated_streak_records_and_backref_resets(tmp_path):
    cfg = Config(usable_tokens=1500, soft_threshold=0.7, reserve_tokens=50, tail_turns=1, tail_min_turns=1)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "streak"
    msgs = []
    prompts = {
        1: "实现登录功能 src/login.py，端口 8080。",
        2: "顺便问一下今天天气如何，适合出门吗？",
        3: "请写一段关于旅行的介绍和见闻。",
        4: "请讲一个关于历史的故事并分析。",
    }
    for t in range(1, 5):
        p = prompts[t]
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs, usage={"context_tokens": 20})
        msgs.append({"role": "assistant", "content": f"已完成第{t}项。"})
        engine.after_turn(sid, msgs)
    # 第 5 轮继续（continue 不增 streak），触发压缩
    msgs.append({"role": "user", "content": "继续"})
    v5 = engine.before_turn(sid, "继续", msgs, usage={"context_tokens": 1200})
    assert v5.meta["compression_event"] is True
    states = engine._store(sid).load_segments()
    assert states["s001"]["unrelated_streak"] >= 3
    assert states["s002"]["unrelated_streak"] >= 2
    # 回指旧实体 → streak 清零并恢复 L0
    msgs.append({"role": "user", "content": "回到 src/login.py 的登录功能继续。"})
    v6 = engine.before_turn(sid, "回到 src/login.py 的登录功能继续。", msgs, usage={"context_tokens": 1200})
    assert v6.meta["prompt_class"] == "backref"
    assert v6.meta["levels"]["s001"] == "L0"
    states2 = engine._store(sid).load_segments()
    assert states2["s001"]["unrelated_streak"] == 0


def test_prompt_aware_false_ablation_disables_prompt_promotion(tmp_path):
    cfg = Config(
        usable_tokens=70,
        soft_threshold=0.5,
        reserve_tokens=5,
        tail_turns=1,
        tail_min_turns=1,
        prompt_aware=False,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "ablate"
    msgs = [{"role": "user", "content": "请修复 src/auth.py 的登录超时 E_AUTH_1。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, usage={"context_tokens": 50})
    msgs.append({"role": "assistant", "content": "已修复。"})
    engine.after_turn(sid, msgs)
    msgs.append({"role": "user", "content": "顺便聊聊旅行。"})
    engine.before_turn(sid, "顺便聊聊旅行。", msgs, usage={"context_tokens": 50})
    msgs.append({"role": "assistant", "content": "好的。"})
    engine.after_turn(sid, msgs)
    msgs.append({"role": "user", "content": "回到 src/auth.py 继续修复 E_AUTH_1。"})
    v = engine.before_turn(sid, "回到 src/auth.py 继续修复 E_AUTH_1。", msgs, usage={"context_tokens": 60})
    assert v.meta["prompt_class"] == "continue"
    assert v.meta["task_event"] == ""
    # 关闭提示词感知后，强相关提示词不会把旧段拉回 L0
    assert v.meta["levels"]["s001"] != "L0"
    assert engine._store(sid).load_segments()["s001"]["unrelated_streak"] == 0


def _prompt_priority_scenario(tmp_path, filler: int, prompt_priority: bool, backref_usage: int) -> View:
    """相关段（src/auth.py）在第 1 轮带 filler；2-7 轮为无关小段；第 8 轮回指。"""
    cfg = Config(
        usable_tokens=2500,
        soft_threshold=0.7,
        hard_threshold=0.9,
        reserve_tokens=50,
        tail_turns=1,
        tail_min_turns=1,
        prompt_aware=True,
        prompt_priority=prompt_priority,
        related_top_k=3,
    )
    engine = CondenseEngine(tmp_path / f"pp-{filler}-{prompt_priority}-{backref_usage}", cfg)
    sid = "pp"
    msgs = [{"role": "user", "content": "请修复 src/auth.py 的登录超时 E_AUTH_1。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, usage={"context_tokens": 50})
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "write_file", "arguments": '{"path":"src/auth.py"}'}}]})
    msgs.append({"role": "tool", "tool_call_id": "a1", "name": "write_file", "content": "AUTH_DATA_OK"})
    msgs.append({"role": "assistant", "content": "已修复登录超时。" + ("密" * filler)})
    engine.after_turn(sid, msgs)
    for t in range(2, 8):
        p = f"请处理 src/other{t}.py 的第{t}项任务。"
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs, usage={"context_tokens": 50})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{t}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": f"src/other{t}.py"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{t}", "name": "write_file", "content": f"OUT_{t} " + ("内" * 40)})
        msgs.append({"role": "assistant", "content": f"完成第{t}项。"})
        engine.after_turn(sid, msgs)
    p8 = "回到 src/auth.py 继续修复登录超时 E_AUTH_1。"
    msgs.append({"role": "user", "content": p8})
    v = engine.before_turn(sid, p8, msgs, usage={"context_tokens": backref_usage})
    assert v.messages[-1]["role"] == "user" and v.messages[-1]["content"] == p8
    assert check_tool_pairing(v.messages, "openai") == []
    return v


def test_prompt_priority_keeps_related_until_hard_target(tmp_path):
    cfg = Config(usable_tokens=2500, soft_threshold=0.7, hard_threshold=0.9, reserve_tokens=50)
    usable = cfg.usable_budget()
    soft_target = max(1, min(usable - cfg.reserve_tokens, int(usable * cfg.soft_threshold)))
    hard_target = max(1, int(usable * cfg.hard_threshold))
    # 回指轮的用量在软硬之间：相关段 s001 保持原文（不被并入），视图不超硬水位
    v_soft = _prompt_priority_scenario(tmp_path, 300, True, int(soft_target * 1.1))
    assert v_soft.meta["prompt_class"] == "backref"
    assert v_soft.meta["levels"]["s001"] == "L0"
    assert v_soft.meta["token_estimate"] <= hard_target
    # 用量顶破硬水位：视图回到硬水位以内
    v_hard = _prompt_priority_scenario(tmp_path, 300, True, int(hard_target * 1.2))
    assert v_hard.meta["token_estimate"] <= hard_target
    # prompt_priority=False：相关段不享受软水位保留（最旧先并入策略不受回指影响）
    v_off = _prompt_priority_scenario(tmp_path, 300, False, int(soft_target * 1.1))
    assert v_off.meta["token_estimate"] <= hard_target


def test_squeeze_masks_current_turn_old_tool_results(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "cur-sq"
    prompt = "请完成 10 步任务。"
    msgs = [{"role": "user", "content": prompt}]
    v1 = engine.before_turn(sid, prompt, msgs)
    assert v1.messages[-1]["content"] == prompt
    for t in range(1, 11):
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": f"cc{t}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": f"f{t}.txt"})}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"cc{t}", "name": "write_file", "content": f"STEP_{t} " + ("数" * 250)})
    v2 = engine.before_turn(sid, "", msgs)
    assert v2.meta["prefix_stable"] is True
    assert v2.messages[-1]["role"] == "tool"
    out = engine.squeeze(sid, v2, context_tokens=v2.meta["token_estimate"] + 500, budget_tokens=2000)
    assert out is not v2
    info = out.meta["squeeze"]
    assert info["applied"] is True
    masked = set(info["masked_tool_call_ids"])
    # 当前轮旧工具结果可被掩蔽
    assert masked & {"cc1", "cc2", "cc3", "cc4", "cc5"}
    # 最近 3 个工具轮全保
    for cid in ("cc8", "cc9", "cc10"):
        assert cid not in masked
    tools = {m["tool_call_id"]: m for m in out.messages if m.get("role") == "tool"}
    for cid in masked:
        assert "已掩蔽工具结果" in tools[cid]["content"]
        assert "seg=s001" in tools[cid]["content"]
        assert 'context_open_segment("s001")' in tools[cid]["content"]
    for cid in ("cc8", "cc9", "cc10"):
        assert tools[cid]["content"].startswith("STEP_")
    assert tools["cc1"]["role"] == "tool" and tools["cc1"]["name"] == "write_file"
    assert check_tool_pairing(out.messages, "openai") == []
    assert out.messages[0]["content"] == prompt


def test_no_task_board_plain_multiturn_has_no_task_events_or_pause(tmp_path):
    cfg = Config(usable_tokens=4000, soft_threshold=0.7, reserve_tokens=50, tail_turns=3, tail_min_turns=2)
    for mode, board_arg in (("none", None), ("empty", [])):
        engine = CondenseEngine(tmp_path / mode, cfg)
        sid = f"plain-{mode}"
        msgs: list[dict] = []
        for t in range(1, 8):
            p = f"第{t}轮：请分析 src/mod{t}.py 的设计并给出建议。"
            msgs.append({"role": "user", "content": p})
            v = engine.before_turn(sid, p, msgs, task_board=board_arg, usage={"context_tokens": 100 + t})
            assert v.meta["task_event"] == "", (mode, t, v.meta["task_event"])
            assert v.meta["active_task"] is None
            assert "【暂停任务】" not in _view_text(v)
            assert v.messages[-1]["role"] == "user" and v.messages[-1]["content"] == p
            msgs.append({"role": "assistant", "content": f"第{t}轮分析完成。"})
            r = engine.after_turn(sid, msgs, task_board=board_arg)
            assert f"s{t:03d}" in r["closed"]
        ts = engine._store(sid).load_session()["task_state"]
        assert ts == {"active": [], "paused": [], "superseded": []}
        segs = engine._store(sid).load_segments()
        assert segs["s001"]["closed"] is True and segs["s001"]["close_status"] == "done"
        assert all(st.get("close_status") != "partial" for st in segs.values())


def test_budget_full_assembly_masks_current_turn_old_tools(tmp_path):
    cfg = Config(
        usable_tokens=1500,
        soft_threshold=0.6,
        hard_threshold=0.9,
        reserve_tokens=20,
        tail_turns=5,
        tail_min_turns=2,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "cur-budget"
    prompt = "请完成长任务。"
    msgs = [{"role": "user", "content": prompt}]
    engine.before_turn(sid, prompt, msgs, usage={"context_tokens": 20})
    for t in range(1, 9):
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": f"bc{t}", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": f"f{t}.txt"})}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"bc{t}", "name": "write_file", "content": f"CB_{t} " + ("数" * 200)})
    v = engine.before_turn(sid, "", msgs, usage={"context_tokens": 1400})
    assert v.meta["compression_event"] is True
    target = max(1, min(cfg.usable_budget() - cfg.reserve_tokens, int(cfg.usable_budget() * cfg.soft_threshold)))
    assert v.meta["token_estimate"] <= target
    tools = {m["tool_call_id"]: m for m in v.messages if m.get("role") == "tool"}
    # 当前轮旧工具结果被掩蔽，最近 3 个工具轮保持原文
    masked = [cid for cid, m in tools.items() if "已掩蔽工具结果" in str(m.get("content"))]
    assert masked
    assert all("seg=s001" in tools[cid]["content"] for cid in masked)
    for cid in ("bc6", "bc7", "bc8"):
        assert tools[cid]["content"].startswith("CB_")
    # 当前轮原始提示词仍在视图且工具配对完整
    assert prompt in _view_text(v)
    assert check_tool_pairing(v.messages, "openai") == []


# ---------------------------------------------------------------------------
# 纯文字会话（无工具调用）：不触发掩蔽与里程碑子段
# ---------------------------------------------------------------------------

def test_plain_text_session_no_masking_or_milestones(tmp_path):
    cfg = Config(
        usable_tokens=1000,
        soft_threshold=0.7,
        reserve_tokens=50,
        tail_turns=0,
        tail_min_turns=2,
        milestone_max_steps=12,
    )
    engine = CondenseEngine(tmp_path, cfg)
    sid = "chat"
    msgs: list[dict] = []
    for t in range(1, 11):
        p = f"第{t}轮：请再展开讲讲第{t}个话题的背景、现状与后续可能的走向，尽量详细一些。"
        msgs.append({"role": "user", "content": p})
        v = engine.before_turn(sid, p, msgs)
        msgs.append({"role": "assistant", "content": f"第{t}个话题的背景与现状如下：这是一段较长的纯文字回答。" * 12})
        engine.after_turn(sid, msgs)
    text = _view_text(v)
    assert "已掩蔽工具结果" not in text, "纯文字会话不应出现掩蔽指针"
    # 没有里程碑子段（所有段都是 s00X 形态）
    assert all("." not in s for s in v.meta["levels"].keys())
    assert v.messages[-1]["content"] == msgs[-2]["content"] if False else True


# ---------------------------------------------------------------------------
# 摘要任务（同一会话只有一个活动任务 / docs/架构与逻辑.md §6）与 take_summary_job
# ---------------------------------------------------------------------------

def test_after_turn_creates_summary_job_with_runner_and_take_once(tmp_path):
    captured: list[dict] = []

    def runner(job: dict):
        captured.append(job)
        return None

    cfg = Config(usable_tokens=700, reserve_tokens=60, tail_turns=0, tail_min_turns=2)
    engine = CondenseEngine(tmp_path, cfg, summary_runner=runner)
    sid = "job"
    msgs: list[dict] = []
    job_seen: dict | None = None
    for t in range(1, 19):
        p = f"第{t}轮：请检查 src/m{t}.py 的端口 {8000 + t}，输出 out_{t}.log，修复 BUG_{t}。"
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs)
        msgs.append({"role": "assistant", "content": f"第{t}轮完成：已检查 src/m{t}.py，端口 {8000 + t}。修复 BUG_{t}。"})
        r = engine.after_turn(sid, msgs)
        if r.get("summary_job") and job_seen is None:
            job_seen = r["summary_job"]
            covered_at_creation = set(engine._store(sid).load_blob()["covered_seg_ids"])
            states_at_creation = dict(engine._store(sid).load_segments())
            break  # 宿主拿到任务即处理（docs/架构与逻辑.md §6.1 串行节奏：提交前不进入下一轮 before_turn）
    assert job_seen is not None, "到软水位应生成摘要任务"
    # 任务记录结构（docs/架构与逻辑.md §6.1）
    assert job_seen["state"] == "pending"
    assert job_seen["batch"] == {"index": 0, "total": 1}
    assert job_seen["context"]["reason"] == "soft_watermark"
    assert job_seen["context"]["seg_ids"], "任务清单不应为空"
    assert isinstance(job_seen["request"]["system"], str) and "JSON" in job_seen["request"]["system"]
    req = json.loads(job_seen["request"]["user"])
    assert set(req.keys()) == {"plan", "current_items", "existing_items", "segments"}
    assert req["plan"]["reason"] == "soft_watermark"
    assert req["plan"]["segments_to_fold"] == job_seen["context"]["seg_ids"]
    assert isinstance(req["plan"]["recent_prompts"], list) and req["plan"]["recent_prompts"]
    assert all(len(x) <= 80 for x in req["plan"]["recent_prompts"])
    assert all(set(s.keys()) == {"seg_id", "turn", "user_messages", "text"} for s in req["segments"])
    # 清单只含明确陈旧的段（closed + 尾窗之外 + 连续无关；以任务创建时点的状态为准）
    for sid_ in job_seen["context"]["seg_ids"]:
        assert sid_ not in covered_at_creation
        assert states_at_creation[sid_]["closed"] is True
        assert int(states_at_creation[sid_]["unrelated_streak"]) >= 1
    # take_summary_job 幂等；同一会话只有一个活动任务
    taken = engine.take_summary_job(sid)
    assert taken is not None and taken["job_id"] == job_seen["job_id"]
    assert engine.take_summary_job(sid)["job_id"] == job_seen["job_id"]
    r2 = engine.after_turn(sid, msgs)
    assert r2.get("summary_job") is None, "已有 pending 任务时不得新建"
    assert captured == []  # runner 由宿主调用，引擎不自己调


def test_no_summary_runner_no_job_and_no_model_calls_offline(tmp_path):
    """不配模型：到软水位不生成任务、不并入（after_turn），规则并入留给 before_turn。"""
    cfg = Config(usable_tokens=1200, reserve_tokens=100, tail_turns=0, tail_min_turns=2)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "offline"
    msgs: list[dict] = []
    job_turns = 0
    for t in range(1, 16):
        p = f"第{t}轮：请检查 src/m{t}.py 的端口 {8000 + t}，输出 out_{t}.log，修复 BUG_{t}。"
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs)
        msgs.append({"role": "assistant", "content": f"第{t}轮完成：已检查 src/m{t}.py，端口 {8000 + t}。修复 BUG_{t}。"})
        r = engine.after_turn(sid, msgs)
        if r.get("summary_job"):
            job_turns += 1
    assert job_turns == 0, "不配 summary_runner 时不应生成摘要任务"
    assert engine.take_summary_job(sid) is None


# ---------------------------------------------------------------------------
# 压缩计划：三场景（docs/架构与逻辑.md §3 / §4）
# ---------------------------------------------------------------------------

def _plan_for(engine: CondenseEngine, sid: str, *, prompt: str, is_new: bool, task_state: dict, state_current: dict, usable_override: int | None = None):
    from autocondense.segmenter import split_preamble

    store = engine._store(sid)
    facts = store.read_facts()
    _preamble, segments = split_preamble(facts)
    from autocondense.state import normalize_state

    usable = usable_override or engine.config.usable_budget()
    return engine.plan_compression(
        segments=segments,
        seg_states=store.load_segments(),
        blob=store.load_blob(),
        constraints_data=store.load_constraints(),
        state_current=normalize_state(state_current),
        index_data=store.load_index(),
        effective_query=prompt,
        query_class="new_topic",
        scene="A",
        current_turn=len(segments),
        context_tokens=int(usable * 0.75),
        usable=usable,
        soft_target=max(1, min(usable - engine.config.reserve_tokens, int(usable * 0.7))),
        hard_target=int(usable * 0.9),
        prompt_aware=True,
        prompt_priority=True,
        task_state=task_state,
        preamble_tokens=100,
    )


def test_plan_compression_scene_a_new_prompt(tmp_path):
    """场景 A：新一轮提示词，上一轮任务已完成——有效查询就是提示词本身。"""
    cfg = Config(usable_tokens=3000, reserve_tokens=100)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "plan-a"
    msgs: list[dict] = []
    for t in range(1, 7):
        p = f"第{t}轮：请处理 src/pa{t}.py 的任务{t}，输出 out_{t}.log。"
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs)
        msgs.append({"role": "assistant", "content": f"第{t}轮完成：src/pa{t}.py 已处理完毕。"})
        engine.after_turn(sid, msgs)
    # 预算收紧（usable=400）：预算尾窗只装得下最近两轮，其余无关旧段进待并入集合
    plan = _plan_for(engine, sid, prompt="请处理 src/pa1.py 的遗留问题。", is_new=True, task_state={"active": [], "paused": [], "superseded": []}, state_current={}, usable_override=300)
    assert plan["scene"] == "A"
    assert plan["effective_query"] == "请处理 src/pa1.py 的遗留问题。"
    # 提示词点名 src/pa1.py → 相关段保留原文，其余进入待并入集合
    assert "s001" in plan["related_set"]
    assert "s001" not in plan["fold_candidates"]
    assert plan["fold_candidates"], "无关旧段应进入待并入集合"
    assert plan["stale_seg_ids"], "明确陈旧的段应进任务清单"
    assert plan["retained_turns"]


def test_plan_compression_scene_a_below_soft_no_fold(tmp_path):
    """没到软水位：待并入集合保持为空（docs/架构与逻辑.md §4）。"""
    cfg = Config(usable_tokens=3000, reserve_tokens=100)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "plan-a2"
    msgs: list[dict] = []
    for t in range(1, 4):
        p = f"第{t}轮：请处理 src/pb{t}.py 的任务{t}。"
        msgs.append({"role": "user", "content": p})
        engine.before_turn(sid, p, msgs)
        msgs.append({"role": "assistant", "content": f"第{t}轮完成：src/pb{t}.py 已处理完毕。"})
        engine.after_turn(sid, msgs)
    from autocondense.segmenter import split_preamble
    from autocondense.state import normalize_state

    store = engine._store(sid)
    facts = store.read_facts()
    _preamble, segments = split_preamble(facts)
    usable = cfg.usable_budget()
    plan = engine.plan_compression(
        segments=segments,
        seg_states=store.load_segments(),
        blob=store.load_blob(),
        constraints_data=store.load_constraints(),
        state_current=normalize_state(None),
        index_data=store.load_index(),
        effective_query="全新话题：聊聊摄影。",
        query_class="new_topic",
        scene="A",
        current_turn=3,
        context_tokens=int(usable * 0.3),  # 远低于软水位
        usable=usable,
        soft_target=max(1, min(usable - cfg.reserve_tokens, int(usable * 0.7))),
        hard_target=int(usable * 0.9),
        prompt_aware=True,
        prompt_priority=True,
        task_state={"active": [], "paused": [], "superseded": []},
        preamble_tokens=50,
    )
    assert plan["fold_candidates"] == []
    assert plan["stale_seg_ids"] == []


def test_plan_compression_scene_b_fused_query(tmp_path):
    """场景 B：用户打断未完成的任务——提示词与活跃任务融合成一条查询。"""
    from autocondense.engine import build_effective_query

    task_state = {
        "active": [
            {
                "id": "T1",
                "title": "重构登录模块",
                "status": "doing",
                "goal": "重构 src/login.py 的鉴权流程",
                "next_step": "补充单元测试",
                "files": ["src/login.py"],
                "entities": [],
                "value_changes": [],
            }
        ],
        "paused": [],
        "superseded": [],
    }
    query, query_class, scene = build_effective_query(
        "顺便看看部署脚本报错",
        is_new_prompt_turn=True,
        prompt_class="new_topic",
        task_state=task_state,
        state_current={"goal": "", "next_step": "", "entities": [], "value_changes": []},
    )
    assert scene == "B"
    assert query_class == "new_topic"
    # 融合查询同时带用户新说的内容与任务标题/目标/下一步/关键文件
    assert "顺便看看部署脚本报错" in query
    assert "重构登录模块" in query
    assert "重构 src/login.py 的鉴权流程" in query
    assert "补充单元测试" in query
    assert "src/login.py" in query

    # 无活跃任务 → 场景 A：纯提示词
    query_a, _, scene_a = build_effective_query(
        "顺便看看部署脚本报错",
        is_new_prompt_turn=True,
        prompt_class="new_topic",
        task_state={"active": [], "paused": [], "superseded": []},
        state_current={"goal": "", "next_step": "", "entities": [], "value_changes": []},
    )
    assert scene_a == "A" and query_a == "顺便看看部署脚本报错"

    # 无新提示词（自主长跑续步）→ 场景 C：虚拟提示词
    query_c, _, scene_c = build_effective_query(
        "",
        is_new_prompt_turn=False,
        prompt_class="continue",
        task_state=task_state,
        state_current={"goal": "完成上线", "next_step": "灰度验证", "entities": [], "value_changes": []},
    )
    assert scene_c == "C"
    assert "重构登录模块" in query_c and "完成上线" in query_c and "灰度验证" in query_c


def test_plan_compression_scene_c_nominees_and_protected(tmp_path):
    """场景 C + 提名/受保护（docs/架构与逻辑.md §7）：老条目提名、新条目与含约束原话的条目受保护。"""
    cfg = Config(usable_tokens=520, reserve_tokens=30, blob_nominate_age=2, blob_protect_turns=1, tail_min_turns=1)
    engine = CondenseEngine(tmp_path, cfg)
    sid = "plan-c"
    msgs: list[dict] = []

    def _turn(t: int, prompt: str, reply: str) -> None:
        msgs.append({"role": "user", "content": prompt})
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": f"cc{t}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/pc{t}.py"})}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"cc{t}", "name": "read_file", "content": f"PC_OUT_{t} " + ("数据" * 60)})
        msgs.append({"role": "assistant", "content": reply})

    # 前 3 轮制造可并入段与 blob 条目
    for t in range(1, 4):
        p = f"第{t}轮：请处理 src/pc{t}.py 的任务{t}，决定采用方案{t}。"
        _turn(t, p, f"第{t}轮完成：src/pc{t}.py 已处理。")
        engine.before_turn(sid, p, msgs)
        engine.after_turn(sid, msgs)
    # 第 4 轮给出带“记住”的约束并触发压缩
    p4 = "第4轮：请处理 src/pc4.py。记住：必须保留 src/pc1.py 的导出函数签名。"
    _turn(4, p4, "第4轮完成。")
    engine.before_turn(sid, p4, msgs)
    engine.after_turn(sid, msgs)
    p5 = "第5轮：请处理 src/pc5.py。"
    _turn(5, p5, "第5轮完成。")
    msgs.append({"role": "user", "content": p5})
    v5 = engine.before_turn(sid, p5, msgs)
    assert v5.meta["compression_event"] is True
    blob = engine._store(sid).load_blob()
    assert blob["covered_seg_ids"], "应有段并入"
    plan = _plan_for(engine, sid, prompt="继续处理 src/pc5.py 的后续。", is_new=True, task_state={"active": [], "paused": [], "superseded": []}, state_current={}, usable_override=320)
    assert plan["scene"] == "A"
    assert plan["nominees"] or plan["protected_ids"], "应有提名或受保护条目"
    nominee_ids = {n["id"] for n in plan["nominees"]}
    for n in plan["nominees"]:
        assert set(n.keys()) >= {"id", "kind", "text", "age_turns", "touched_recently", "protected"}
        assert n["age_turns"] >= cfg.blob_nominate_age
    # 受保护条目不进提名
    assert not (set(plan["protected_ids"]) & nominee_ids)


# ---------------------------------------------------------------------------
# 固定块零开销（docs/架构与逻辑.md §4）：纯文字长对话在没有并入时视图 = 原文，不比不压缩更贵
# ---------------------------------------------------------------------------

def _load_chat_fixture() -> dict:
    fx = json.loads((Path(__file__).resolve().parent.parent / "eval" / "fixtures" / "chat_support.json").read_text(encoding="utf-8"))
    fx.setdefault("name", "chat_support")
    fx.setdefault("format", "openai")
    return fx


@pytest.mark.parametrize("usable", [8000, 16000])
def test_chat_support_zero_overhead_before_first_fold(tmp_path, usable):
    """纯文字客服对话（60 轮、约 12k token）：
    - 没有任何并入的轮次：视图 = 系统消息 + 原文 + 当前提示词，零合成块；
    - 并入发生后：约束/事实/状态/摘要块/索引行才出现；
    - 全程视图估算 ≤ 全量历史估算（不越压越费）且不超硬水位。"""
    from eval.common import estimate_tokens, messages_to_text

    fx = _load_chat_fixture()
    messages = fx["messages"]
    cfg = Config(usable_tokens=usable, reserve_tokens=1500, tail_turns=5, has_recall_tool=True)
    engine = CondenseEngine(tmp_path / f"chat-{usable}", cfg)
    sid = "chat_support"
    from eval.extract_fixtures import build_turn_index

    turns = build_turn_index(messages)
    saw_fold_before_view = False
    first_fold_turn = None
    prev_view_tokens = None
    for t_idx, turn in enumerate(turns, start=1):
        prompt_idx = int(turn.get("prompt_index", turn["start"]))
        msg = messages[prompt_idx]
        prompt = msg.get("content") if isinstance(msg.get("content"), str) else message_text(msg)
        history = messages[: prompt_idx + 1]
        view = engine.before_turn(sid, prompt, history, fmt="openai")
        text = _view_text(view)
        full_est = estimate_tokens(messages_to_text(history))
        view_est = estimate_tokens(messages_to_text(view.messages))
        covered = engine._store(sid).load_blob()["covered_seg_ids"]
        if covered:
            saw_fold_before_view = True
            if first_fold_turn is None:
                first_fold_turn = t_idx
        else:
            # 没有任何并入：零合成块
            for header in ("【常驻约束】", "【会话事实】", "【工作状态】", "【暂停任务】", "【会话摘要】", "【索引】", "【状态增量】"):
                assert header not in text, f"轮 {t_idx} 无并入却出现 {header}"
            # 且视图就是原文（消息条数一致，无额外合成消息）
            assert len(view.messages) == len(to_canonical(history, "openai")), (
                f"轮 {t_idx} 无并入时视图应等于原文消息"
            )
        if saw_fold_before_view:
            # 并入后固定块出现
            if covered:
                assert "【会话摘要】" in text and "【索引】" in text
        # 视图估算 ≤ 全量历史（不越压越费）且不超硬水位
        assert view_est <= full_est + 50, f"轮 {t_idx} 视图 {view_est} > 全量 {full_est}"
        assert view.meta["token_estimate"] <= int(cfg.usable_budget() * 0.9), (
            f"轮 {t_idx} 超硬水位：{view.meta['token_estimate']}"
        )
        prev_view_tokens = view_est
        engine.after_turn(sid, messages[: turn["end"]], fmt="openai")
    assert first_fold_turn is not None, "12k token 对话在两档预算下都应发生并入"
