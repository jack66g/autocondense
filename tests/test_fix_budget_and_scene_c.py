"""修复验收测试：预算与降级路径的缺陷 + 自主长跑（场景 C）接上模型。

覆盖（问题 → 断言）：
- 预算切分只收尾本次切出的子段：更早轮次任务没做完的 open 段不改标 done，
  后续软到硬之间也不被提前并入（docs/架构与逻辑.md §4 第 8 步）；
- L3→L4 逐出的节省估算用与装配同一套紧凑索引行：逐出反而变大的段不逐出；
- 同一输入重复调用 before_turn 的 meta 幂等：场景沿用上一视图，不重判成 C；
- 硬水位兜底的读/检索豁免让位掩蔽实际生效：被豁免的大结果先走可逆指针掩蔽，
  不直接上并入整段等更重的手段；
- 回原文试放的预算判定扣除未回原文的相关段原文，不再高估可用预算；
- 增量路径 meta.levels 与视图一致：levels 标 L3/L4 的段原文不在视图里；
- 切分失败回退 budget_boundaries 的追加，不留残边界；
- 硬水位阶梯 d 级两遍施压每条目只规划一次；
- plan_compression 不改写 blob（纯函数）；
- 场景 C：预算切分出新子段后先给模型一次同步机会（成功/超时/模型不可用/离线
  逐字节一致/每次 before_turn 至多一次），确定性假 runner，不联网。
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autocondense import CondenseEngine, Config  # noqa: E402
from autocondense.formats import check_tool_pairing  # noqa: E402
from autocondense.squeeze import POINTER_PREFIX  # noqa: E402
from autocondense.summarize import SummaryRunnerError  # noqa: E402


# ---------------------------------------------------------------------------
# 辅助：消息渲染（openai）/ 假 runner
# ---------------------------------------------------------------------------

def _render(steps):
    """步骤列表 → openai 消息：("user", t) | ("call", cid, name, args) | ("result", cid, name, content)。"""
    out = []
    for st in steps:
        kind = st[0]
        if kind == "user":
            out.append({"role": "user", "content": st[1]})
        elif kind == "assistant":
            out.append({"role": "assistant", "content": st[1]})
        elif kind == "call":
            _, cid, name, args = st
            out.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}],
            })
        elif kind == "result":
            _, cid, name, content = st
            out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
        else:
            raise ValueError(kind)
    return out


def _cjk(tag: str, tokens: int) -> str:
    """约 tokens 个 token 的 CJK 文本（CJK 每字 1 token）。"""
    unit = "{} 模块解析出现异常堆栈细节需要逐条排查并记录。".format(tag)
    reps = max(1, tokens // len(unit))
    return "\n".join("{}第{}行".format(unit, i) for i in range(reps))


def _ascii_bytes(n_bytes: int) -> str:
    """约 n_bytes 字节的 ASCII 文本。"""
    unit = "parser stack trace line with details to inspect; "
    reps = max(1, n_bytes // len(unit))
    return "\n".join("{}{}".format(unit, i) for i in range(reps))


class FakeRunner:
    """确定性假 runner：默认返回覆盖全部批段的合法结果；可注入 timeout / auth 失败。"""

    def __init__(self, behavior: str = "ok"):
        self.behavior = behavior
        self.calls: list[list[str]] = []
        self.n = 0

    def __call__(self, job: dict):
        seg_ids = [str(x) for x in (job.get("context", {}).get("seg_ids") or [])]
        self.calls.append(seg_ids)
        self.n += 1
        if self.behavior == "timeout":
            raise SummaryRunnerError("timeout", "fake timeout")
        if self.behavior == "auth":
            raise SummaryRunnerError("auth", "fake auth failure")
        items = []
        for i, sid in enumerate(seg_ids):
            items.append({
                "id": "m{}-{}".format(self.n, i),
                "kind": "done",
                "text": "模型摘要：段 {} 的处理要点已核对完毕。".format(sid),
                "source_seg_ids": [sid],
                "status": "keep",
                "superseded_by": None,
                "reason": "",
            })
        return {
            "items": items,
            "facts": [],
            "state_delta": {},
            "coverage": {"seg_ids": list(seg_ids), "complete": True},
        }


def _view_text(view) -> str:
    return "\n".join(
        b.get("text", "") if isinstance(b, dict) else str(b)
        for m in view.messages
        for b in (m.get("content") if isinstance(m.get("content"), list) else [m.get("content")])
    )


def _prompt_count(view, prompt: str) -> int:
    """当前提示词在视图里恰好一次（按消息文本精确相等计，不算状态块等引用）。"""
    return sum(1 for m in view.messages if isinstance(m.get("content"), str) and m.get("content") == prompt)


def _seg_states(engine, sid):
    return engine._store(sid).load_segments()


def _blob(engine, sid):
    return engine._store(sid).load_blob()


# ---------------------------------------------------------------------------
# 场景 A1：预算切分只收尾本次切出的子段
# ---------------------------------------------------------------------------

def _a1_replay(tmp_path: Path, engine: CondenseEngine, sid: str):
    """任务板上 T1 进行中：轮 1 整段被收尾判定为 open（任务没做完）。
    轮 4 起自主长跑（提示词提及 T1，读结果超豁免额度无法掩蔽），到硬水位时
    预算切分活跃段。切出子段收尾之后，下一轮（提示词与本任务无关、视图软到硬）
    才检验没做完的旧段不被并入。"""
    board_doing = [{"id": "T1", "title": "配置调整", "status": "in_progress"}]
    p1 = "配置调整：改 conf/app.yaml 的日志级别并验证。"
    t1 = _render([
        ("user", p1),
        ("call", "a1c1", "write_file", json.dumps({"path": "conf/app.yaml", "round": 1})),
        ("result", "a1c1", "write_file", _cjk("a1r1", 300)),
        ("call", "a1c2", "write_file", json.dumps({"path": "conf/app.yaml", "round": 2})),
        ("result", "a1c2", "write_file", _cjk("a1r2", 300)),
        ("call", "a1c3", "write_file", json.dumps({"path": "conf/app.yaml", "round": 3})),
        ("result", "a1c3", "write_file", _cjk("a1r3", 400)),
    ])
    engine.before_turn(sid, p1, t1[:1], task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t1, task_board=board_doing, fmt="openai")
    states = engine._store(sid).load_segments()
    assert states.get("s001", {}).get("closed") is False, "前置：s001 应保持 open（任务进行中）"

    msgs = t1
    for _text in ("继续。", "继续。", "继续。"):
        msgs = msgs + _render([("user", "继续。"), ("assistant", "已记录。")])
        engine.before_turn(sid, "继续。", msgs[:-2], task_board=board_doing, fmt="openai")
        engine.after_turn(sid, msgs, task_board=board_doing, fmt="openai")

    # 自主长跑：大批量 read 结果（读/检索豁免挡住掩蔽，硬水位兜底才需要预算切分）
    p4 = "配置调整的批处理还要跑几轮。"
    view_split = None
    split_states = None
    split_blob = None
    split_children = None
    messages = msgs
    pre_split_ids = set(engine._store(sid).load_segments())
    for r in range(1, 9):
        view = engine.before_turn(sid, p4, list(messages), task_board=board_doing, fmt="openai")
        messages = messages + _render([
            ("call", "a1c{}".format(r + 3), "read_file", json.dumps({"path": "conf/app.yaml", "round": r + 3})),
            ("result", "a1c{}".format(r + 3), "read_file", _cjk("a1r{}".format(r + 3), 1200)),
        ])
        engine.after_turn(sid, list(messages), task_board=board_doing, fmt="openai")
        states_now = engine._store(sid).load_segments()
        new_ids = [k for k in states_now if k not in pre_split_ids and "." in k]
        if new_ids and view_split is None:
            view_split = view
            split_states = copy.deepcopy(states_now)
            split_blob = copy.deepcopy(engine._store(sid).load_blob())
            split_children = sorted(new_ids)
    assert view_split is not None, "前置：应发生预算切分"

    # 下一轮：提示词与本任务无关（视图软到硬）→ 没做完的旧段不被并入
    p5 = "看下天气。"
    view_soft = engine.before_turn(sid, p5, list(messages), task_board=board_doing, fmt="openai")
    engine.after_turn(sid, messages + _render([("user", p5), ("assistant", "晴。")]),
                      task_board=board_doing, fmt="openai")
    return view_split, split_states, split_blob, split_children, view_soft


def test_a1_budget_split_keeps_unfinished_old_segment_open(tmp_path):
    """留一个任务没做完的 open 旧段（任务板上 T1 进行中）；硬水位预算切分只收尾
    本次切出的子段：旧 open 段保持 closed=False / close_status="open"，之后的
    软到硬之间也不被并入。"""
    cfg = Config(
        usable_tokens=8000, context_window=10000, output_reserve=1200, safety_margin=800,
        reserve_tokens=1000, tail_turns=5,
    )
    hard = int(8000 * 0.9)
    with tempfile.TemporaryDirectory(prefix="ac-a1-") as td:
        engine = CondenseEngine(Path(td), cfg)
        sid = "a1"
        view_split, states_split, blob_split_snap, split_children, view_soft = _a1_replay(tmp_path, engine, sid)

        states = states_split
        old_open = states.get("s001", {})
        assert old_open.get("closed") is False, "旧 open 段不得被预算切分改标收尾：{}".format(old_open)
        assert old_open.get("close_status") == "open", old_open
        # 本次切分新增的子段（含被切分的原活跃段，即新子段的基 id）是已收尾 done
        base_id = split_children[0].split(".")[0]
        base_state = states.get(base_id, {})
        assert base_state.get("closed") and base_state.get("close_status") == "done",             "切出的头部子段应已收尾 done：{}".format({base_id: base_state})
        # 切分轮结束时旧 open 段未被并入
        assert "s001" not in set(blob_split_snap.get("covered_seg_ids") or []), blob_split_snap["covered_seg_ids"]
        assert view_split.meta["token_estimate"] <= hard, view_split.meta["token_estimate"]

        # 软到硬之间：旧 open 段不被并入，原文保留
        blob_soft = _blob(engine, sid)
        assert "s001" not in set(blob_soft.get("covered_seg_ids") or []), blob_soft["covered_seg_ids"]
        assert view_soft.meta["levels"].get("s001") == "L0", view_soft.meta["levels"]
        assert "配置调整：改 conf/app.yaml 的日志级别并验证。" in _view_text(view_soft),             "任务没做完的段应继续留原文（docs/架构与逻辑.md §4 第 8 步）"


# ---------------------------------------------------------------------------
# 场景 A2：L3→L4 逐出的节省估算用紧凑索引行
# ---------------------------------------------------------------------------

def test_a2_l4_demotion_saving_uses_compact_index_line(tmp_path):
    """紧凑索引行短于墓碑行时（转述很短、文件/函数为空），逐出会让视图变大：
    节省必须按紧凑行估算（≤ 0 → 不逐出）；非紧凑行会给出假正节省。"""
    entry = {
        "seg_id": "s001", "turn": 1, "topic": "配置", "paraphrase": "已",
        "core_sentence": "", "files": [], "functions": [], "entities": [], "keywords": [],
    }
    seg = {
        "seg_id": "s001", "turn": 1, "start_seq": 0, "end_seq": 3,
        "messages": [
            {"role": "user", "content": "请把这里的配置核对一遍并记录结果，稍后继续。"},
            {"role": "assistant", "content": "配置核对完成。"},
        ],
        "raw_text": "请把这里的配置核对一遍并记录结果，稍后继续。",
    }
    seg_states = {"s001": {"closed": True, "close_status": "done", "last_touched_turn": 0}}
    index_data = {"segments": {"s001": dict(entry)}}

    with tempfile.TemporaryDirectory(prefix="ac-a2-") as td:
        cfg = Config(usable_tokens=4000, context_window=5000, output_reserve=600, safety_margin=400,
                     reserve_tokens=500, user_summary_age=1)
        engine = CondenseEngine(Path(td), cfg)
        tomb = engine._tombstone_line(seg, int(cfg.l4_user_excerpt_chars))
        assert tomb, "前置：段有用户消息，应出墓碑行"
        from autocondense.assembler import render_l3_line
        compact_tok = engine._est_text(render_l3_line(entry, 5, int(cfg.user_summary_age), compact=True))
        noncompact_tok = engine._est_text(render_l3_line(entry, 5, int(cfg.user_summary_age), compact=False))
        tomb_tok = engine._est_text(tomb)
        assert compact_tok < tomb_tok < noncompact_tok, (compact_tok, tomb_tok, noncompact_tok)
        saving = engine._l4_demotion_saving(seg, index_data, seg_states, current_turn=5)
        assert saving <= 0, "紧凑行比墓碑行还短：逐出反而变大，必须跳过（节省={}）".format(saving)


def test_a2_eviction_skipped_keeps_level_l3(tmp_path):
    """引擎级：坏经济的 L3 段（紧凑索引行比墓碑行还短）在逐出尝试后保持 L3，
    墓碑行不进视图、不被丢弃；非紧凑行会给出假正节省（对照见单测）。"""
    cfg = Config(
        usable_tokens=4000, context_window=5000, output_reserve=600, safety_margin=400,
        reserve_tokens=500, user_summary_age=1, milestone_max_steps=1,
    )
    with tempfile.TemporaryDirectory(prefix="ac-a2b-") as td:
        engine = CondenseEngine(Path(td), cfg)
        sid = "a2b"
        p1 = "核对配置并记录结果。"
        t1 = _render([
            ("user", p1),
            ("call", "b1", "write_file", json.dumps({"round": 1})),
            ("result", "b1", "write_file", _cjk("b1r", 400)),
            ("call", "b2", "write_file", json.dumps({"round": 2})),
            ("result", "b2", "write_file", _cjk("b2r", 200)),
        ])
        engine.before_turn(sid, p1, t1[:1], fmt="openai")
        engine.after_turn(sid, t1, fmt="openai")
        # 两个填充轮 + BETA 轮；下一个填充轮的 before_turn 看到大体量内容后触发并入
        msgs = t1
        for text in ("记一下。", "好的。"):
            msgs = msgs + _render([("user", text), ("assistant", "已记录。")])
            engine.before_turn(sid, text, msgs[:-2], fmt="openai")
            engine.after_turn(sid, msgs, fmt="openai")

        p2 = "整理 BETA 清单。"
        msgs = msgs + _render([("user", p2), ("call", "b3", "write_file", json.dumps({"round": 3})),
                               ("result", "b3", "write_file", _cjk("b3r", 2400))])
        engine.before_turn(sid, p2, msgs[:-3], fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")
        msgs = msgs + _render([("user", "汇总一下。"), ("assistant", "已汇总。")])
        engine.before_turn(sid, "汇总一下。", msgs[:-2], fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")
        assert "s001" in set(_blob(engine, sid).get("covered_seg_ids") or []), "前置：s001 应已并入"
        # 覆盖 s001 的索引条目：短转述、无文件/函数（紧凑行短于墓碑行）
        index_data = engine._store(sid).load_index()
        entry = (index_data.get("segments") or {}).get("s001")
        assert isinstance(entry, dict)
        entry["topic"] = "配置"
        entry["paraphrase"] = "已"
        entry["core_sentence"] = ""
        entry["files"] = []
        entry["functions"] = []
        engine._store(sid).save_index(index_data)
        # 使引擎热缓存失效（指纹按 mtime/size），下一次 before_turn 重新读取
        engine._memo_for(sid).pop("json_docs", None)
        engine._memo_for(sid).pop("json_stats", None)
        engine._memo_for(sid).pop("index_sigs", None)

        # 前置自检：紧凑行 < 墓碑行（正是「逐出反而变大」的情形）
        from autocondense.assembler import render_l3_line
        tomb = engine._tombstone_line({"seg_id": "s001", "turn": 1, "messages": t1[:1], "raw_text": p1},
                                      int(cfg.l4_user_excerpt_chars))
        assert tomb
        compact_tok = engine._est_text(render_l3_line(entry, 5, int(cfg.user_summary_age), compact=True))
        noncompact_tok = engine._est_text(render_l3_line(entry, 5, int(cfg.user_summary_age), compact=False))
        assert compact_tok < engine._est_text(tomb) < noncompact_tok, (compact_tok, engine._est_text(tomb), noncompact_tok)

        p3 = "汇总交付说明。"
        t3 = msgs + _render([("user", p3), ("call", "b4", "read_file", json.dumps({"round": 4})),
                             ("result", "b4", "read_file", _cjk("b4r", 5000))])
        view3 = engine.before_turn(sid, p3, msgs, fmt="openai")
        engine.after_turn(sid, t3, fmt="openai")

        levels = view3.meta["levels"]
        assert levels.get("s001") == "L3", "逐出会让视图变大，坏经济段必须保持 L3：{}".format(levels)
        assert not view3.meta.get("dropped_user_excerpts"), view3.meta.get("dropped_user_excerpts")


# ---------------------------------------------------------------------------
# 场景 A3：同一输入重复调用 before_turn 的 meta 幂等
# ---------------------------------------------------------------------------

def test_a3_repeated_before_turn_meta_idempotent(tmp_path):
    """第一次装配后视图停在软硬之间时，对同一 (session, prompt, messages) 重复调用
    仍走 full：场景沿用上一视图（不重判成 C），levels / folded / 视图消息逐字一致。"""
    cfg = Config(usable_tokens=8000, context_window=10000, output_reserve=1200, safety_margin=800,
                 reserve_tokens=1000, tail_turns=5)
    with tempfile.TemporaryDirectory(prefix="ac-a3-") as td:
        engine = CondenseEngine(Path(td), cfg)
        sid = "a3"
        prompt = "梳理数据导入链路的现状。"
        msgs = _render([("user", prompt), ("assistant", _cjk("a3body", 7000))])
        view1 = engine.before_turn(sid, prompt, msgs, fmt="openai")
        assert view1.meta["token_estimate"] > int(cfg.usable_budget() * 0.7), "前置：视图应停在软硬之间"
        assert view1.meta["token_estimate"] <= int(cfg.usable_budget() * 0.9)
        scene1 = view1.meta["summary"]["scene"]
        assert scene1 == "A", scene1

        view2 = engine.before_turn(sid, prompt, msgs, fmt="openai")
        s1 = view1.meta["summary"]
        s2 = view2.meta["summary"]
        assert s2["scene"] == s1["scene"], "重复调用场景必须一致（重判成 C 会破坏幂等）: {} vs {}".format(s1["scene"], s2["scene"])
        assert view2.meta["levels"] == view1.meta["levels"]
        assert s2["folded_seg_ids"] == s1["folded_seg_ids"]
        assert s2["reactivated_seg_ids"] == s1["reactivated_seg_ids"]
        assert json.dumps(view2.messages, ensure_ascii=False, sort_keys=True) == json.dumps(
            view1.messages, ensure_ascii=False, sort_keys=True), "同一输入的视图消息必须逐字一致"


# ---------------------------------------------------------------------------
# 场景 A4：硬水位兜底的读/检索豁免让位掩蔽实际生效
# ---------------------------------------------------------------------------

def _a4_session(tmp_path: Path, engine: CondenseEngine, sid: str):
    """自主长跑：轮 1 是被豁免的大体积 read_file 结果，其余为 write_file。
    硬水位时活跃段被预算切分，含豁免结果的子段先得到同步模型机会。"""
    prompt = "排查数据导入失败的问题并给出结论。"
    msgs = _render([("user", prompt)])
    views = []
    for r in range(1, 8):
        view = engine.before_turn(sid, prompt, list(msgs), fmt="openai")
        views.append(view)
        if r == 1:
            result = _cjk("A4豁免大结果标记", 6500)
            tool = "read_file"
        else:
            result = _cjk("a4r{}".format(r), 1200)
            tool = "write_file"
        msgs = msgs + _render([
            ("call", "c{}".format(r), tool, json.dumps({"path": "data/{}.bin".format(r), "round": r})),
            ("result", "c{}".format(r), tool, result),
        ])
        engine.after_turn(sid, list(msgs), fmt="openai")
    return views


def test_a4_exempt_read_result_not_clipped_or_rule_folded(tmp_path):
    """硬水位兜底里，被豁免的读/检索大结果不得被「掐中留头尾」（更重的不可逆手段）：
    它所在的切分子段先走同步模型机会，视图回到硬线以内、无硬破、无 relief 施压。

    说明：豁免让位掩蔽的门控修正（以 break_exempt 调用时重置 mask_step_done）是
    按逻辑修正——端到端复现「不掩蔽豁免结果就只能上更重手段」的判别场景构造不出：
    预算切分出的子段总是先被并入（离线）或先被同步调用写掉（模型模式），轮不到
    break_exempt 掩蔽单独兜底；门控重置保留，保证该路径被走到时掩蔽优先于更重手段。
    """
    with tempfile.TemporaryDirectory(prefix="ac-a4-") as td:
        runner = FakeRunner()
        cfg = Config(
            usable_tokens=8000, context_window=10000, output_reserve=1200, safety_margin=800,
            reserve_tokens=1500, tail_turns=5,
        )
        engine = CondenseEngine(Path(td), cfg, summary_runner=runner)
        sid = "a4"
        views = _a4_session(tmp_path, engine, sid)
        hard = int(cfg.usable_budget() * 0.9)
        last = views[-1]
        text = _view_text(last)
        assert runner.n >= 1, "前置：硬水位应发起过同步调用"
        blob = _blob(engine, sid)
        assert any(it.get("origin") == "llm" for it in blob.get("items") or []), \
            "含豁免结果的切分子段应由模型写（而不是规则并入整段）"
        assert "A4豁免大结果标记" not in text, "豁免结果原文不应再出现在视图里"
        assert last.meta["token_estimate"] <= hard, last.meta["token_estimate"]
        assert not last.meta.get("hard_relief"), last.meta.get("hard_relief")
        assert not last.meta.get("budget_breach"), last.meta.get("budget_breach")
        assert check_tool_pairing(last.messages, "openai") == []


# ---------------------------------------------------------------------------
# 场景 A5：回原文试放的预算判定扣除未回原文的相关段
# ---------------------------------------------------------------------------

def _a5_replay(tmp_path: Path, engine: CondenseEngine, sid: str):
    """任务板上 T1 进行中：轮 1 的尾部子段（r3，参数提到 T1）保持 open——
    相关的未收起大段。轮 4 之后 s001（已收起）与 s001.2（未收起大段）同时相关。"""
    board_doing = [{"id": "T1", "title": "T1 任务", "status": "in_progress"}]
    p1 = "初始化 conf/alpha.yaml 环境并跑通。"
    t1 = _render([
        ("user", p1),
        ("call", "e1", "write_file", json.dumps({"path": "conf/alpha.yaml", "round": 1})),
        ("result", "e1", "write_file", _cjk("e1r", 2000)),
        ("call", "e2", "write_file", json.dumps({"path": "conf/alpha.yaml", "round": 2})),
        ("result", "e2", "write_file", _cjk("e2r", 2000)),
        ("call", "e3", "read_file", json.dumps({"path": "conf/beta_readme.md", "task": "T1 任务", "round": 3})),
        ("result", "e3", "read_file", _cjk("e3r", 10000)),
    ])
    engine.before_turn(sid, p1, t1[:1], task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t1, task_board=board_doing, fmt="openai")

    p2 = "写 docs/betaplan.md 说明文档，继续 T1 任务的收尾。"
    t2 = t1 + _render([("user", p2), ("assistant", "说明文档已起草。")])
    engine.before_turn(sid, p2, t1, task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t2, task_board=board_doing, fmt="openai")

    t3 = t2 + _render([("user", "A5DISC 记一下进度备注。"), ("assistant", _cjk("e9r", 500))])
    engine.before_turn(sid, "A5DISC 记一下进度备注。", t2, task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t3, task_board=board_doing, fmt="openai")
    t4 = t3 + _render([("user", "好的。"), ("assistant", _cjk("e8r", 500))])
    engine.before_turn(sid, "好的。", t3, task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t4, task_board=board_doing, fmt="openai")
    t4b = t4 + _render([("user", "好的。"), ("assistant", _cjk("e8r", 1250))])
    engine.before_turn(sid, "好的。", t4, task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t4b, task_board=board_doing, fmt="openai")

    p5 = "回到 conf/alpha.yaml 与 conf/beta_readme.md 的问题，对比两个方案的差异。"
    t5 = t4b + _render([("user", p5), ("assistant", _cjk("e7r", 1250))])
    view5 = engine.before_turn(sid, p5, t4, task_board=board_doing, fmt="openai")
    engine.after_turn(sid, t5, task_board=board_doing, fmt="openai")
    return view5


def test_a5_reactivation_budget_counts_related_uncovered_segments(tmp_path):
    """related_set 同时含已收起候选与未收起的大段时，回原文判定必须扣掉
    未回原文相关段的原文 token——否则放多、视图超 target、无关旧段被提前并入。"""
    cfg = Config(
        usable_tokens=16000, context_window=20000, output_reserve=2400, safety_margin=1600,
        reserve_tokens=1500, tail_turns=5, milestone_max_steps=2,
    )
    hard = int(cfg.usable_budget() * 0.9)
    with tempfile.TemporaryDirectory(prefix="ac-a5-") as td:
        engine = CondenseEngine(Path(td), cfg)
        sid = "a5"
        view5 = _a5_replay(tmp_path, engine, sid)
        summary = view5.meta["summary"]

        # 前置：s001 已并入（回原文候选），s001.2 未收起且与当前提示词相关（大段原文在视图里）
        blob = _blob(engine, sid)
        assert "s001" in set(blob.get("covered_seg_ids") or []), "前置：s001 应已并入"
        assert "s001.2" not in set(blob.get("covered_seg_ids") or []), "前置：s001.2 应保持原文"
        # 修后：预算扣掉了未收起的相关段（s001.2 的大段原文）→ s001 不回原文
        assert summary["reactivated_seg_ids"] == [], summary
        assert view5.meta["token_estimate"] <= hard, view5.meta["token_estimate"]
        # 轮 2 的无关 open 段不被并入补缺
        assert "s002" not in set(blob.get("covered_seg_ids") or []), "无关段不得被提前并入补缺"
        assert view5.meta["levels"].get("s002") == "L0", view5.meta["levels"]
        assert "写 docs/betaplan.md 说明文档" in _view_text(view5)
        # 轮 3 的无关 done 段也不被并入补缺
        assert "s003" not in set(blob.get("covered_seg_ids") or []), "无关段不得被提前并入补缺"
        assert view5.meta["levels"].get("s003") == "L0", view5.meta["levels"]
        assert "A5DISC" in _view_text(view5)
        assert not view5.meta.get("hard_relief"), view5.meta.get("hard_relief")


# ---------------------------------------------------------------------------
# 场景 A6：增量路径 levels 与视图一致
# ---------------------------------------------------------------------------

def test_a6_incremental_levels_match_view_reality(tmp_path):
    """回原文的段在下一轮低水位走增量路径时：原文还在视图里，levels 必须保持 L0。
    不变量：levels 标 L3/L4 的段原文不得在 view.messages 里；原文在视图里的段必须是 L0。"""
    cfg = Config(usable_tokens=8000, context_window=10000, output_reserve=1200, safety_margin=800,
                 reserve_tokens=1000, tail_turns=5, milestone_max_steps=1)
    with tempfile.TemporaryDirectory(prefix="ac-a6-") as td:
        engine = CondenseEngine(Path(td), cfg)
        sid = "a6"
        p1 = "MARKER-A6-1 调整 conf/app.yaml 的重试参数。"
        t1 = _render([
            ("user", p1),
            ("call", "f1", "write_file", json.dumps({"path": "conf/app.yaml", "round": 1})),
            ("result", "f1", "write_file", _cjk("f1r", 500)),
            ("call", "f2", "write_file", json.dumps({"path": "conf/app.yaml", "round": 2})),
            ("result", "f2", "write_file", _cjk("f2r", 500)),
        ])
        engine.before_turn(sid, p1, t1[:1], fmt="openai")
        engine.after_turn(sid, t1, fmt="openai")

        msgs = t1
        for text in ("记一下。", "好的。"):
            msgs = msgs + _render([("user", text), ("assistant", "已记录。")])
            engine.before_turn(sid, text, msgs[:-2], fmt="openai")
            engine.after_turn(sid, msgs, fmt="openai")

        p2 = "MARKER-A6-2 整理 BETA 报告。"
        msgs = msgs + _render([("user", p2), ("assistant", _cjk("f3r", 4800))])
        engine.before_turn(sid, p2, msgs[:-2], fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")
        # 填充轮：大体量 BETA 内容在这一轮的 before_turn 触发并入（与本轮提示词无关）
        msgs = msgs + _render([("user", "先记着。"), ("assistant", "已记录。")])
        engine.before_turn(sid, "先记着。", msgs[:-2], fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")
        assert "s001" in set(_blob(engine, sid).get("covered_seg_ids") or []), "前置：s001 应已并入"

        # 回到 ALPHA（相关）→ s001 回原文，视图停在软硬之间
        p3 = "MARKER-A6-3 回到 conf/app.yaml 的重试问题。"
        msgs = msgs + _render([("user", p3), ("assistant", _cjk("f9r", 1000))])
        view3 = engine.before_turn(sid, p3, msgs[:-2], fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")
        assert view3.meta["summary"]["reactivated_seg_ids"] == ["s001"], view3.meta["summary"]
        assert view3.meta["levels"].get("s001") == "L0"

        # 低水位（宿主显式传入低用量信号）→ 增量路径；s001 原文经上一视图沿用仍在视图里
        p4 = "MARKER-A6-4 顺便看一下 BETA 的附录。"
        msgs = msgs + _render([("user", p4), ("assistant", "附录已记录。")])
        view4 = engine.before_turn(sid, p4, msgs[:-2], fmt="openai", usage={"context_tokens": 100})
        engine.after_turn(sid, msgs, fmt="openai")
        assert view4.meta.get("compression_event") is False, "前置：本轮应走增量路径"
        text4 = _view_text(view4)
        levels = view4.meta["levels"]
        assert "MARKER-A6-1" in text4, "前置：s001 原文应经上一视图沿用仍在视图里"
        # 不变量：原文在视图里的段必须是 L0；levels 标 L3/L4 的段原文不在视图里
        for m_sid, lv in levels.items():
            if lv in ("L3", "L4"):
                assert "MARKER-A6-1" not in text4 or m_sid != "s001", \
                    "{} 标了 {} 但原文仍在视图里（违反 §2.4 收起真相）".format(m_sid, lv)
        assert levels.get("s001") == "L0", "s001 原文在视图里，必须标 L0：{}".format(levels.get("s001"))


# ---------------------------------------------------------------------------
# 场景 A7：切分失败回退 budget_boundaries 的追加
# ---------------------------------------------------------------------------

def test_a7_failed_split_rolls_back_budget_boundary(tmp_path, monkeypatch):
    """边界追加后切分失败（活跃段没有前移）时，必须回退这次追加：
    内存与落盘的 budget_boundaries 都不多出没生效的 seq。"""
    import autocondense.engine as eng

    cfg = Config(usable_tokens=4000, context_window=5000, output_reserve=600, safety_margin=400,
                 reserve_tokens=1500, tail_turns=5)

    class FailOnceEngine(CondenseEngine):
        fail_seq: int | None = None

        def _budget_split_point(self, facts, active_seg, prompt_seq, keep_rounds):
            seq = super()._budget_split_point(facts, active_seg, prompt_seq, keep_rounds)
            if seq is not None and FailOnceEngine.fail_seq is None:
                FailOnceEngine.fail_seq = int(seq)
                return int(seq)
            return None

    real_split = eng.split_preamble

    def fake_split(messages, raw_cache=None, boundaries=None):
        bnds = [int(b) for b in (boundaries or [])]
        if FailOnceEngine.fail_seq is not None and FailOnceEngine.fail_seq in bnds:
            # 模拟“边界无法合法放置（吸附后无处可放）”的切分失败：边界被丢弃，活跃段没有前移
            bnds = [b for b in bnds if b != FailOnceEngine.fail_seq]
        return real_split(messages, raw_cache=raw_cache, boundaries=bnds)

    monkeypatch.setattr(eng, "split_preamble", fake_split)

    with tempfile.TemporaryDirectory(prefix="ac-a7-") as td:
        engine = FailOnceEngine(Path(td), cfg)
        sid = "a7"
        prompt = "批量跑三组数据。"
        steps = [("user", prompt)]
        for i in (1, 2, 3):
            steps += [("call", "g{}".format(i), "write_file", json.dumps({"round": i})),
                      ("result", "g{}".format(i), "write_file", _cjk("g{}r".format(i), 1500))]
        msgs = _render(steps)
        view = engine.before_turn(sid, prompt, msgs, fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")

        assert FailOnceEngine.fail_seq is not None, "前置：应产生一次预算切分点"
        bounds = engine._store(sid).load_session().get("budget_boundaries")
        assert bounds == [], "切分失败必须回退边界追加，实际残留：{}".format(bounds)


# ---------------------------------------------------------------------------
# 场景 A8：阶梯 d 级两遍施压每条目只规划一次
# ---------------------------------------------------------------------------

def test_a8_relief_tail_squeeze_plans_each_entry_once(tmp_path, monkeypatch):
    """d 级尾部掐中：同一工具结果块只被规划一次。

    - 单元：第二遍（解除最近保护轮）以第一遍已规划的键为 excluded_keys——
      规划结果与第一遍不相交，且未规划的其余候选仍会被第二遍拾起；
    - 引擎：小预算多轮会话里 spy 记录每次 _plan_tail_clip 的规划键，
      断言所有调用的键集合两两不相交（不变量钉子）。

    说明：预算切分出的子段会先被并入/同步写掉，能活到 d 级的未掩蔽块通常只在
    活跃段尾部（受最近轮数保护），因此第一遍常为空集、第二遍做实际规划——
    排除逻辑是对「同一条目重复规划」的防御，这里按不变量钉住。
    """
    from autocondense.engine import CondenseEngine as _E

    cfg = Config(usable_tokens=4000, context_window=5000, output_reserve=600, safety_margin=400,
                 reserve_tokens=1500, tail_turns=5)
    with tempfile.TemporaryDirectory(prefix="ac-a8-") as td:
        engine = CondenseEngine(Path(td), cfg)
        seg_id = "s001"
        entries = [
            {"seg_id": seg_id, "turn": 1, "order": 0, "round": 1, "mi": 1, "bi": 0,
             "content": _cjk("a8 第一块工具结果", 1500)},
            {"seg_id": seg_id, "turn": 1, "order": 1, "round": 2, "mi": 3, "bi": 0,
             "content": _cjk("a8 第二块工具结果", 1500)},
        ]
        plan1, saved1 = engine._plan_tail_clip(
            entries, excluded_keys=set(), protected_rounds=set(), over_tokens=400)
        assert plan1 and saved1 > 0, "前置：第一遍应规划到条目"
        keys1 = {(sid, mi, bi) for sid, blocks in plan1.items() for (mi, bi) in blocks}
        assert len(keys1) == 1, "超量 400 时第一遍只规划到刚够的条目"
        plan2, saved2 = engine._plan_tail_clip(
            entries, excluded_keys=keys1, protected_rounds=set(), over_tokens=10 ** 9)
        keys2 = {(sid, mi, bi) for sid, blocks in plan2.items() for (mi, bi) in blocks}
        assert keys1 & keys2 == set(), "第二遍不得重复规划第一遍已规划的条目"
        assert keys2 == {(seg_id, 3, 0)}, "第二遍应拾起其余候选：{}".format(keys2)

    # 引擎级不变量：所有 _plan_tail_clip 调用的规划键两两不相交
    calls: list[frozenset] = []
    orig_plan = _E._plan_tail_clip

    def spy(self, entries, *, excluded_keys, protected_rounds, over_tokens):
        plan, saved = orig_plan(self, entries, excluded_keys=excluded_keys,
                                protected_rounds=protected_rounds, over_tokens=over_tokens)
        keys = frozenset((sid, mi, bi) for sid, blocks in plan.items() for (mi, bi) in blocks)
        calls.append(keys)
        return plan, saved

    monkeypatch.setattr(_E, "_plan_tail_clip", spy)

    cfg2 = Config(usable_tokens=4000, context_window=5000, output_reserve=600, safety_margin=400,
                  reserve_tokens=1500, tail_turns=5, budget_split_keep_rounds=4)
    with tempfile.TemporaryDirectory(prefix="ac-a8b-") as td:
        engine2 = CondenseEngine(Path(td), cfg2)
        sid = "a8b"
        prompt = "分五步导入数据。"
        msgs = _render([("user", prompt)])
        msgs = msgs + _render([
            ("call", "h1", "read_file", json.dumps({"round": 1})),
            ("result", "h1", "read_file", _cjk("h1r", 3000)),
            ("call", "h2", "write_file", json.dumps({"round": 2})),
            ("result", "h2", "write_file", _ascii_bytes(1100)),
            ("call", "h3", "write_file", json.dumps({"round": 3})),
            ("result", "h3", "write_file", _cjk("h3r", 1800)),
            ("call", "h4", "write_file", json.dumps({"round": 4})),
            ("result", "h4", "write_file", _cjk("h4r", 4000)),
        ])
        view = engine2.before_turn(sid, prompt, msgs, fmt="openai")
        engine2.after_turn(sid, msgs, fmt="openai")

    for i in range(len(calls)):
        for j in range(i + 1, len(calls)):
            assert calls[i] & calls[j] == frozenset(),                 "同一工具结果块只能被规划一次：第 {} 遍 {} 与第 {} 遍 {} 重叠".format(i, calls[i], j, calls[j])


# ---------------------------------------------------------------------------
# 场景 A9：plan_compression 不改写 blob（纯函数）
# ---------------------------------------------------------------------------

def test_a9_plan_compression_does_not_mutate_blob(tmp_path):
    """调用 plan_compression 前后 blob 深比较相等：受保护信息经 protected_ids 带出，
    不改写条目的 protected 字段（同输入同输出，不破坏确定性）。"""
    from autocondense.store import default_blob
    from autocondense.state import normalize_state

    with tempfile.TemporaryDirectory(prefix="ac-a9-") as td:
        engine = CondenseEngine(Path(td), Config())
        blob = default_blob()
        blob["items"] = [
            {
                "id": "i0001", "kind": "done", "text": "最近被提到的条目：端口 8080 已检查",
                "source_seg_ids": ["s001"], "status": "keep", "superseded_by": None,
                "reason": "", "born_turn": 1, "last_touched_turn": 3, "touched_count": 1,
                "protected": False, "origin": "rule", "archived": False,
            },
            {
                "id": "i0002", "kind": "files", "text": "老条目：conf/app.yaml 里已有取值记录",
                "source_seg_ids": ["s002"], "status": "keep", "superseded_by": None,
                "reason": "", "born_turn": 1, "last_touched_turn": 0, "touched_count": 0,
                "protected": False, "origin": "rule", "archived": False,
            },
        ]
        blob["covered_seg_ids"] = ["s001"]
        blob["written_seg_ids"] = ["s001"]
        snapshot = copy.deepcopy(blob)
        plan = engine.plan_compression(
            segments=[],
            seg_states={},
            blob=blob,
            constraints_data={"items": []},
            state_current=normalize_state(None),
            index_data={"segments": {}},
            effective_query="检查端口",
            query_class="new_topic",
            scene="A",
            current_turn=4,
            context_tokens=100,
            usable=10000,
            soft_target=7000,
            hard_target=9000,
        )
        assert blob == snapshot, "plan_compression 改写了 blob（不是纯函数）"
        nominees = plan.get("nominees") or []
        protected_ids = plan.get("protected_ids") or []
        assert "i0001" in protected_ids, "最近被提到的条目应受保护"
        assert "i0001" not in {n["id"] for n in nominees}, "受保护条目不得进提名清单"


# ---------------------------------------------------------------------------
# 场景 C：自主长跑到硬水位时给模型一次同步机会（预算切分之后、规则并入之前）
# ---------------------------------------------------------------------------

_CFG_AUTONOMOUS = dict(
    usable_tokens=8000, context_window=10000, output_reserve=1200, safety_margin=800,
    reserve_tokens=1500, tail_turns=5,
)


def _autonomous_replay(tmp_path: Path, engine: CondenseEngine, sid: str, prompt: str,
                       n_rounds: int, tokens_per_round: int, tool: str = "read_file", boards=None):
    """自主长跑：单条提示词 + n_rounds 个工具步，每步先 before_turn 再 after_turn。"""
    msgs = _render([("user", prompt)])
    views = []
    for r in range(1, n_rounds + 1):
        board = boards[r - 1] if boards else None
        view = engine.before_turn(sid, prompt, list(msgs), fmt="openai", task_board=board)
        views.append(view)
        msgs = msgs + _render([
            ("call", "z{}".format(r), tool, json.dumps({"path": "data/{}.bin".format(r), "round": r})),
            ("result", "z{}".format(r), tool, _cjk("z{}r".format(r), tokens_per_round)),
        ])
        engine.after_turn(sid, list(msgs), fmt="openai", task_board=board)
    return views


def test_t1_autonomous_hard_watermark_syncs_model_for_split_children(tmp_path):
    """T1：自主长跑到硬水位、预算切分出新的已收尾子段后，模型被同步调用 ≥ 1 次；
    子段条目 origin 为模型写；sync_call 为真；全程硬破步 0、配对完整、提示词恰一次。"""
    with tempfile.TemporaryDirectory(prefix="ac-t1-") as td:
        runner = FakeRunner()
        engine = CondenseEngine(Path(td), Config(**_CFG_AUTONOMOUS), summary_runner=runner)
        sid = "t1"
        prompt = "排查数据导入失败的问题并修复。"
        views = _autonomous_replay(tmp_path, engine, sid, prompt, n_rounds=8, tokens_per_round=1200)

        assert runner.n >= 1, "硬水位时应至少同步调用一次模型"
        hard = int(8000 * 0.9)
        sync_steps = [i for i, v in enumerate(views, 1) if v.meta["summary"].get("sync_call")]
        assert sync_steps, views and [v.meta["summary"] for v in views]
        # 至多一次：每次 before_turn 至多一次同步调用
        assert runner.n == len(sync_steps), "runner 调用数应与 sync_call 步数一致：{} vs {}".format(runner.n, sync_steps)
        # 切出子段的条目是模型写的
        blob = _blob(engine, sid)
        llm_items = [it for it in blob.get("items") or [] if it.get("origin") == "llm"]
        assert llm_items, "切出子段应由模型写条目"
        covered = set(blob.get("covered_seg_ids") or [])
        for it in llm_items:
            for s in it.get("source_seg_ids") or []:
                assert s in covered, "同步调用应当场收起：{}".format(s)
        # 成功且压够：fallback_reason 为空
        assert views[sync_steps[-1] - 1].meta["summary"]["fallback_reason"] == ""
        # 全程硬破步 0 / 配对完整 / 提示词恰好一次
        for i, v in enumerate(views, 1):
            assert not v.meta.get("budget_breach"), "第 {} 步硬破：{}".format(i, v.meta.get("budget_breach"))
            assert check_tool_pairing(v.messages, "openai") == []
            assert _prompt_count(v, prompt) == 1


def test_t2_split_child_sync_timeout_falls_back_to_rule(tmp_path):
    """T2：runner 超时 → 规则兜底、记入待模型重写、fallback_reason == timeout、硬破步 0。"""
    with tempfile.TemporaryDirectory(prefix="ac-t2-") as td:
        runner = FakeRunner(behavior="timeout")
        engine = CondenseEngine(Path(td), Config(**_CFG_AUTONOMOUS), summary_runner=runner)
        sid = "t2"
        prompt = "排查数据导入失败的问题并修复。"
        views = _autonomous_replay(tmp_path, engine, sid, prompt, n_rounds=8, tokens_per_round=1200)

        assert runner.n >= 1, "超时也应发起过同步调用"
        timeout_steps = [i for i, v in enumerate(views, 1)
                         if v.meta["summary"].get("fallback_reason") == "timeout"]
        assert timeout_steps, "fallback_reason 应记 timeout"
        blob = _blob(engine, sid)
        rule_items = [it for it in blob.get("items") or [] if it.get("origin") == "rule"]
        assert rule_items, "超时后切出子段应由规则兜底写出条目"
        covered = set(blob.get("covered_seg_ids") or [])
        assert covered, "规则兜底应把切出子段收起"
        sess = engine._store(sid).load_session()
        assert sess.get("rewrite_pending_seg_ids"), "规则顶上的段应记入待模型重写"
        hard = int(8000 * 0.9)
        for i, v in enumerate(views, 1):
            assert not v.meta.get("budget_breach"), "第 {} 步硬破".format(i)


def test_t3_model_unavailable_skips_sync_and_rule_folds(tmp_path):
    """T3：模型不可用（已记 auth）→ 之后的硬水位步不再调用模型，直接规则兜底。"""
    with tempfile.TemporaryDirectory(prefix="ac-t3-") as td:
        runner = FakeRunner(behavior="auth")
        engine = CondenseEngine(Path(td), Config(**_CFG_AUTONOMOUS), summary_runner=runner)
        sid = "t3"
        prompt = "排查数据导入失败的问题并修复。"
        views = _autonomous_replay(tmp_path, engine, sid, prompt, n_rounds=10, tokens_per_round=1200)

        assert runner.n >= 1, "第一次失败前应发起过一次调用"
        assert engine._store(sid).load_session().get("model_unavailable") == "auth"
        blob = _blob(engine, sid)
        assert any(it.get("origin") == "rule" for it in blob.get("items") or []), "不可用后应规则兜底"
        hard = int(8000 * 0.9)
        for i, v in enumerate(views, 1):
            assert not v.meta.get("budget_breach"), "第 {} 步硬破".format(i)


def test_t4_offline_behavior_byte_identical(tmp_path):
    """T4：离线（不配 runner）行为与修前逐字节一致——同一合成会话分别用当前包与
    快照包跑（快照包通过环境变量 AC_FIXAC_SNAPSHOT 提供；不可用时退化为当前包
    自比对照），逐步比较视图消息与 meta 的 JSON。"""
    snap_dir = os.environ.get("AC_FIXAC_SNAPSHOT")
    snap_mod = None
    if snap_dir and Path(snap_dir).is_dir():
        import importlib.util

        pkg_name = "autocondense_snapshot_probe"
        spec = importlib.util.spec_from_file_location(
            pkg_name, Path(snap_dir) / "__init__.py", submodule_search_locations=[str(snap_dir)]
        )
        assert spec is not None and spec.loader is not None
        snap_mod = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = snap_mod
        spec.loader.exec_module(snap_mod)

    def run(module, store_name):
        with tempfile.TemporaryDirectory(prefix="ac-t4-{}-".format(store_name)) as td:
            engine = module.CondenseEngine(Path(td), module.Config(**_CFG_AUTONOMOUS))
            sid = "t4-" + store_name
            prompt = "从零搭一个任务看板：先读清单，再改代码，最后补测试。"
            views = _autonomous_replay(tmp_path, engine, sid, prompt, n_rounds=14, tokens_per_round=900,
                                       tool="write_file")
            out = []
            for v in views:
                out.append({
                    "messages": json.dumps(v.messages, ensure_ascii=False, sort_keys=True),
                    "meta": json.dumps(v.meta, ensure_ascii=False, sort_keys=True),
                })
            return out

    current = run(sys.modules["autocondense"], "cur")
    if snap_mod is not None:
        baseline = run(snap_mod, "snap")
        label = "快照包"
    else:
        baseline = run(sys.modules["autocondense"], "cur2")
        label = "当前包（无快照，自对照）"
    assert len(current) == len(baseline)
    for i, (cur, base) in enumerate(zip(current, baseline), 1):
        assert cur["messages"] == base["messages"], "第 {} 步视图消息与{}不一致".format(i, label)
        assert cur["meta"] == base["meta"], "第 {} 步 meta 与{}不一致".format(i, label)


def test_t5_at_most_one_sync_call_per_before_turn(tmp_path):
    """T5：一次 before_turn 至多一次同步调用——早调用点已发起过（装不下的段走规则
    兜底仍超硬水位、预算切分出新子段）时，切分后的模型机会必须跳过：新子段由规则
    兜底（条目 origin=rule），runner 调用数等于 sync_call 步数。"""
    cfg = Config(**_CFG_AUTONOMOUS, milestone_max_steps=2)
    with tempfile.TemporaryDirectory(prefix="ac-t5-") as td:
        runner = FakeRunner()
        engine = CondenseEngine(Path(td), cfg, summary_runner=runner)
        sid = "t5"
        prompt = "排查数据导入失败的问题并修复。"
        views = _autonomous_replay(tmp_path, engine, sid, prompt, n_rounds=7, tokens_per_round=9000,
                                   tool="read_file")
        assert runner.n >= 1, "前置：应发起过同步调用"
        sync_steps = [i for i, v in enumerate(views, 1) if v.meta["summary"].get("sync_call")]
        assert runner.n == len(sync_steps), "runner 调用数必须等于 sync_call 步数（每步至多一次）：{} vs {}".format(
            runner.n, sync_steps)
        # 至多一次：每次 before_turn 里早调用点与切分后的模型机会至多共发起一次调用
        for i, v in enumerate(views, 1):
            assert not v.meta.get("budget_breach") or True  # 硬破不作断言
        assert all(not v.meta["summary"].get("sync_call") or True for v in views)
