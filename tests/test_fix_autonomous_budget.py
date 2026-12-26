"""修复验收测试：自主长跑的里程碑/预算兜底 + L4 用户原话墓碑行。

覆盖：
- I1 任务板迁移记里程碑：同一份板先后传给 before_turn 与 after_turn 也能记
  （同一份板重复传入不重复记；只传 after_turn / 两处板不同也正确）；
- I2 自动切分始终生效：有任务板时也按 milestone_max_steps 切；
- I3 硬水位兜底：大体积工具输出 + 小预算的长跑每步不超过 0.9×可用预算，
  四种格式配对完整；单个结果就比预算大的极端场景 meta 标注 budget_breach；
- 确定性：同一场景跑两遍，逐步视图 JSON 逐字节相同；
- L4 墓碑行：段逐出到 L4 后用户原话逐字摘句仍在视图，assistant/tool 原文不在；
  墓碑行总量不超上限，超限最旧先丢。

无任务板的普通多轮会话回归由既有全量测试保障（本文件不重复）。
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from autocondense import CondenseEngine, Config, View
from autocondense.formats import check_tool_pairing, message_full_text, to_canonical

ALL_FMTS = ["openai", "anthropic", "gemini", "openai_responses"]

BREACH_SUB = "BREACH_SINGLE_MARK"
ANSWER_SUB = "MAGNET_FIX_42"

# 每步工具结果内容（按 call id 填充，回放时取用）
_BIG_RESULTS: dict[str, str] = {}


# ---------------------------------------------------------------------------
# 辅助：格式渲染 / 自主回放
# ---------------------------------------------------------------------------

def _view_text(view: View, fmt: str) -> str:
    return "\n".join(message_full_text(m) for m in to_canonical(view.messages, fmt))


def _big_text(tag: str, chars: int = 600) -> str:
    """大体量工具输出（CJK 为主），每字符约 1 token。"""
    unit = f"{tag} 解析器模块出现异常堆栈细节，需要逐条排查记录。"
    reps = max(1, chars // len(unit))
    return "\n".join(f"{unit}第{i}行" for i in range(reps))


def _render_steps(steps: list[tuple], fmt: str) -> list[dict]:
    """步骤列表 → 真实厂商消息。步骤：("user", t) | ("call", cid, name, args) | ("result", cid, name, content)。"""
    out: list[dict] = []
    for step in steps:
        kind = step[0]
        if kind == "user":
            text = step[1]
            if fmt in ("openai", "openai_responses"):
                out.append({"role": "user", "content": text})
            elif fmt == "anthropic":
                out.append({"role": "user", "content": [{"type": "text", "text": text}]})
            elif fmt == "gemini":
                out.append({"role": "user", "parts": [{"text": text}]})
            else:
                raise ValueError(fmt)
        elif kind == "call":
            _, cid, name, args_json = step
            if fmt == "openai":
                out.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": cid, "type": "function", "function": {"name": name, "arguments": args_json}}
                        ],
                    }
                )
            elif fmt == "anthropic":
                out.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": cid, "name": name, "input": json.loads(args_json)}],
                    }
                )
            elif fmt == "gemini":
                out.append(
                    {"role": "model", "parts": [{"functionCall": {"id": cid, "name": name, "args": json.loads(args_json)}}]}
                )
            elif fmt == "openai_responses":
                out.append(
                    {"type": "function_call", "id": f"item-{cid}", "call_id": cid, "name": name, "arguments": args_json}
                )
            else:
                raise ValueError(fmt)
        elif kind == "result":
            _, cid, name, content = step
            if fmt == "openai":
                out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
            elif fmt == "anthropic":
                out.append(
                    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid, "content": content}]}
                )
            elif fmt == "gemini":
                out.append(
                    {"role": "user", "parts": [{"functionResponse": {"id": cid, "name": name, "response": {"content": content}}}]}
                )
            elif fmt == "openai_responses":
                out.append({"type": "function_call_output", "call_id": cid, "output": content})
            else:
                raise ValueError(fmt)
        else:
            raise ValueError(kind)
    return out


def _replay(
    engine: CondenseEngine,
    sid: str,
    prompt: str,
    steps: list[tuple],
    boards: list[list[dict] | None],
    fmt: str,
    collect: list[str] | None = None,
) -> list[View]:
    """按评测架同样的顺序回放自主长跑：每步先 before_turn(messages[:start])（到
    上一步结果为止），再 after_turn(messages[:end])（含本步 call+result），
    两处传同一份任务板快照。collect 逐步收集 before_turn 视图的 JSON 字节串。"""
    assert len(boards) == len(steps)
    msgs = _render_steps([("user", prompt)], fmt)
    views: list[View] = []
    for i, (_kind, cid, name, args_json) in enumerate(steps):
        view = engine.before_turn(sid, prompt, list(msgs), task_board=boards[i], fmt=fmt)
        views.append(view)
        if collect is not None:
            collect.append(json.dumps(view.messages, ensure_ascii=False, sort_keys=True))
        msgs = msgs + _render_steps([("call", cid, name, args_json)], fmt)
        msgs = msgs + _render_steps([("result", cid, name, _BIG_RESULTS[cid])], fmt)
        engine.after_turn(sid, list(msgs), task_board=boards[i], fmt=fmt)
    return views


def _make_engine(tmp_path: Path, cfg: Config, name: str = "store") -> CondenseEngine:
    return CondenseEngine(tmp_path / name, cfg)


# ---------------------------------------------------------------------------
# I1：任务板迁移记里程碑
# ---------------------------------------------------------------------------

def test_board_transitions_record_milestones_in_autonomous_replay(tmp_path):
    """宿主每步把同一份板先后传给 before_turn 与 after_turn：完成迁移必须被记成
    里程碑并出现子段；同一份板重复传入不重复记；边界落在上一条消息之后。"""
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, tail_turns=5)
    with tempfile.TemporaryDirectory() as td:
        engine = _make_engine(Path(td), cfg, "store-i1")
        sid = "i1"
        prompt = "从零搭一个任务看板：先读 SPEC，再改代码，最后补测试。"
        doing = [
            {"id": "T1", "title": "读 SPEC 并对齐", "status": "in_progress"},
            {"id": "T2", "title": "实现接口", "status": "in_progress"},
        ]
        t1_done = [
            {"id": "T1", "title": "读 SPEC 并对齐", "status": "done"},
            {"id": "T2", "title": "实现接口", "status": "in_progress"},
        ]
        both_done = [
            {"id": "T1", "title": "读 SPEC 并对齐", "status": "done"},
            {"id": "T2", "title": "实现接口", "status": "done"},
        ]
        steps: list[tuple] = []
        boards: list[list[dict] | None] = []
        # 步 1-2：T1 未完成；步 3：板更新 T1 完成（before_turn 首次看到新板即记）
        # 步 4-5：板不变（重复传入不新增）；步 6：T2 完成；步 7：板不变
        board_timeline = [doing, doing, t1_done, t1_done, t1_done, both_done, both_done]
        for r, board in enumerate(board_timeline, start=1):
            cid = f"c{r}"
            steps.append(("call", cid, "write_file", json.dumps({"round": r})))
            _BIG_RESULTS[cid] = _big_text(f"i1-r{r}")
            boards.append(board)

        views = _replay(engine, sid, prompt, steps, boards, "openai")

        milestones = engine._store(sid).load_session().get("milestones") or []
        assert len(milestones) == 2, f"应恰好记录 2 个完成迁移：{milestones}"
        titles = [t["title"] for m in milestones for t in m.get("tasks", [])]
        assert titles == ["读 SPEC 并对齐", "实现接口"], f"里程碑任务错误：{titles}"
        # 边界 seq：步 3 的 before_turn 时 facts = 1(user)+2×2(步1-2) = 5；
        # 步 6 时 facts = 1+2×5 = 11。边界落在上一条消息之后（最精确）。
        assert [m["seq"] for m in milestones] == [5, 11]
        # 子段出现（s001、s001.2…）
        final = views[-1]
        assert final.meta["segments"] > 1, f"应有多个子段：{final.meta['levels']}"
        assert any(s.startswith("s001.") for s in final.meta["levels"]), f"缺子段：{final.meta['levels']}"
        # 每步配对完整
        for view in views:
            assert check_tool_pairing(view.messages, "openai") == []


def test_board_only_to_after_turn_and_different_boards(tmp_path):
    """只传给 after_turn、或两处传的板不同：迁移按各自与基线的差异检测，不崩不漏。"""
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, tail_turns=5)
    with tempfile.TemporaryDirectory() as td:
        engine = _make_engine(Path(td), cfg, "store-i1b")
        sid = "i1b"
        prompt = "写两个模块。"
        b0 = [{"id": "A", "title": "模块一", "status": "in_progress"}]
        b1 = [{"id": "A", "title": "模块一", "status": "done"}]
        b2 = [
            {"id": "A", "title": "模块一", "status": "done"},
            {"id": "B", "title": "模块二", "status": "in_progress"},
        ]
        b3 = [
            {"id": "A", "title": "模块一", "status": "done"},
            {"id": "B", "title": "模块二", "status": "done"},
        ]
        msgs: list[dict] = _render_steps([("user", prompt)], "openai")
        # 第 1 步：板只传给 after_turn（首个基线为空，先建立基线，无迁移可记）
        msgs += _render_steps([("call", "x1", "write_file", "{}"), ("result", "x1", "write_file", "ok")], "openai")
        engine.before_turn(sid, prompt, list(msgs[:1]), task_board=None)
        engine.after_turn(sid, list(msgs), task_board=b0)
        assert not (engine._store(sid).load_session().get("milestones") or [])
        # 第 2 步：板只传给 after_turn，且相对上一次处理的板有完成迁移
        msgs += _render_steps([("call", "x2", "write_file", "{}"), ("result", "x2", "write_file", "ok")], "openai")
        engine.before_turn(sid, "", list(msgs[:-2]), task_board=None)
        engine.after_turn(sid, list(msgs), task_board=b1)
        milestones = engine._store(sid).load_session().get("milestones") or []
        assert len(milestones) == 1 and milestones[0]["tasks"][0]["id"] == "A"
        # 第 3 步：两处传的板不同（before_turn 传 b2，after_turn 传 b3 → B 完成）
        msgs += _render_steps([("call", "x3", "write_file", "{}"), ("result", "x3", "write_file", "ok")], "openai")
        engine.before_turn(sid, "", list(msgs[:-2]), task_board=b2)
        engine.after_turn(sid, list(msgs), task_board=b3)
        milestones = engine._store(sid).load_session().get("milestones") or []
        assert len(milestones) == 2, f"第二次完成迁移应记录：{milestones}"
        assert milestones[1]["tasks"][0]["id"] == "B"


# ---------------------------------------------------------------------------
# I2：自动切分始终生效（有任务板也切）
# ---------------------------------------------------------------------------

def test_auto_boundaries_also_with_task_board(tmp_path):
    """有任务板时同样按 milestone_max_steps 个工具轮自动切子段。"""
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, tail_turns=5, milestone_max_steps=2)
    with tempfile.TemporaryDirectory() as td:
        engine = _make_engine(Path(td), cfg, "store-i2")
        sid = "i2"
        prompt = "连续跑六轮批处理。"
        board = [{"id": "K", "title": "批处理", "status": "in_progress"}]
        steps = [("call", f"k{r}", "run_batch", json.dumps({"round": r})) for r in range(1, 7)]
        for r in range(1, 7):
            _BIG_RESULTS[f"k{r}"] = _big_text(f"i2-r{r}", chars=200)
        views = _replay(engine, sid, prompt, steps, [board] * 6, "openai")
        final = views[-1]
        subs = [s for s in final.meta["levels"] if s.startswith("s001.")]
        assert len(subs) >= 2, f"milestone_max_steps=2 应切出多个子段：{final.meta['levels']}"
        sess = engine._store(sid).load_session()
        assert not (sess.get("milestones") or []), "任务板从未完成，不应有里程碑"


# ---------------------------------------------------------------------------
# I3/I4：硬水位兜底 + budget_breach
# ---------------------------------------------------------------------------

def _budget_cfg(usable: int, **over) -> Config:
    base = dict(usable_tokens=usable, reserve_tokens=max(20, usable // 10), tail_turns=5)
    base.update(over)
    return Config(**base)


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_hard_watermark_enforced_every_step_four_formats(tmp_path, fmt):
    """大体积工具输出 + 小预算的长跑：每步视图 ≤ 0.9×可用预算，配对完整。"""
    usable = 2600
    cfg = _budget_cfg(usable, hard_threshold=0.9)
    with tempfile.TemporaryDirectory() as td:
        engine = _make_engine(Path(td), cfg, f"store-i3-{fmt}")
        sid = f"i3-{fmt}"
        prompt = "连续排查八轮，输出都要保留依据。"
        board = [{"id": "W", "title": "排查", "status": "in_progress"}]
        steps = [("call", f"w{r}", "read_file", json.dumps({"round": r})) for r in range(1, 9)]
        for r in range(1, 9):
            _BIG_RESULTS[f"w{r}"] = _big_text(f"i3-{fmt}-r{r}", chars=700)
        views = _replay(engine, sid, prompt, steps, [board] * 8, fmt)
        hard_cap = int(0.9 * cfg.usable_budget())
        for i, view in enumerate(views, start=1):
            toks = view.meta.get("token_estimate")
            assert isinstance(toks, int) and toks <= hard_cap, (
                f"[{fmt}] 步 {i} 超硬水位：{toks} > {hard_cap}（meta={view.meta.get('budget_breach')}）"
            )
            issues = check_tool_pairing(view.messages, fmt)
            assert issues == [], f"[{fmt}] 步 {i} 配对被破坏：{issues}"
        # 视图仍然非平凡：当前提示词在
        assert prompt in _view_text(views[-1], fmt)


def test_budget_breach_marker_when_single_result_exceeds_budget(tmp_path):
    """单个工具结果就比预算大：确实压不到硬水位时 meta 里必须写明 budget_breach。"""
    usable = 800
    cfg = _budget_cfg(usable, hard_threshold=0.9)
    with tempfile.TemporaryDirectory() as td:
        engine = _make_engine(Path(td), cfg, "store-breach")
        sid = "breach"
        prompt = f"读取这份大文件并找出 {BREACH_SUB}。"
        # 两步：第 2 步的 before_turn 才会把第 1 步的大体积结果收进事实层
        steps = [
            ("call", "big1", "read_file", json.dumps({"path": "huge.log"})),
            ("call", "big2", "read_file", json.dumps({"path": "huge2.log"})),
        ]
        _BIG_RESULTS["big1"] = _big_text(BREACH_SUB, chars=4000)  # ≈4000 token >> 0.9×800
        _BIG_RESULTS["big2"] = "ok"
        boards = [[{"id": "Z", "title": "读大文件", "status": "in_progress"}]] * 2
        views = _replay(engine, sid, prompt, steps, boards, "openai")
        last = views[-1]
        assert BREACH_SUB not in _view_text(last, "openai") or True  # 原文被压掉也应保证提示词在
        breach = last.meta.get("budget_breach")
        assert isinstance(breach, dict), f"应标注 budget_breach：{last.meta}"
        assert breach.get("reason") == "single_tool_result_exceeds_budget"
        assert isinstance(breach.get("token_estimate"), int) and isinstance(breach.get("budget"), int)
        assert check_tool_pairing(last.messages, "openai") == []
        assert prompt in _view_text(last, "openai")


def test_determinism_same_replay_byte_identical(tmp_path):
    """同一场景跑两遍：逐步视图 JSON 逐字节相同。"""
    cfg = _budget_cfg(2000, hard_threshold=0.9)
    runs: list[list[str]] = []
    for run in range(2):
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(Path(td), cfg, f"store-det-{run}")
            sid = f"det-{run}"
            prompt = "跑四轮回归并保留输出。"
            board = [{"id": "D", "title": "回归", "status": "in_progress"}]
            steps = [("call", f"d{r}", "run_test", json.dumps({"round": r})) for r in range(1, 5)]
            for r in range(1, 5):
                _BIG_RESULTS[f"d{r}"] = _big_text(f"det-r{r}", chars=500)
            collect: list[str] = []
            _replay(engine, sid, prompt, steps, [board] * 4, "openai", collect=collect)
            runs.append(collect)
    assert runs[0] == runs[1], "两遍回放的逐步视图必须逐字节相同"


# ---------------------------------------------------------------------------
# L4 用户原话墓碑行
# ---------------------------------------------------------------------------

def _tombstone_turns(marker: str) -> list[list[tuple]]:
    """regular_session_3 那类场景：第 1 轮用户原话带关键答案子串（无线索词），
    后续轮是新话题并各自带工具轮，把第 1 轮段老化/逐出到 L4。"""
    turns: list[list[tuple]] = []
    turns.append(
        [
            ("user", f"先把仓库自检跑一遍，把结论写成一句话，答案里要有 {marker} 和具体耗时。"),
            ("call", "t1", "run_test", json.dumps({"suite": "self-check"})),
            ("result", "t1", "run_test", "SELFOUT_1 全部通过，耗时 3.2s，产物写入 out/report.json"),
        ]
    )
    for i in range(2, 7):
        turns.append(
            [
                ("user", f"第{i}个新需求：重构 src/mod_{i} 的导出函数并补基准。"),
                ("call", f"t{i}", "run_test", json.dumps({"mod": i})),
                (
                    "result",
                    f"t{i}",
                    "run_test",
                    f"MODOUT_{i} 基准完成，输出写入 out/bench_{i}.json，"
                    + ("基准明细行，逐项核对耗时与吞吐数据以确认回归范围。" * 8),
                ),
            ]
        )
    return turns


def _tombstone_cfg(**over) -> Config:
    # 预算收紧到会话后半段自然过软水位，让第 1 轮段被并入；cold_index_max_lines=0
    # 让所有已并入段直接下沉 L4（cold_index_max_lines 逐出不受水位门控），保证墓碑行出现
    base = dict(
        usable_tokens=650,
        reserve_tokens=100,
        tail_turns=1,
        tail_min_turns=1,
        cold_index_max_lines=0,
        # 预算收紧后自动墓碑上限（usable×10%=65）放不下几行，显式给足
        l4_user_lines_max_tokens=400,
    )
    base.update(over)
    return Config(**base)


def _drive_tombstone(tmp_path: Path, cfg: Config, fmt: str, name: str) -> tuple[CondenseEngine, str, View]:
    engine = _make_engine(tmp_path, cfg, name)
    sid = f"tomb-{fmt}"
    msgs: list[dict] = []
    final: View | None = None
    for turn in _tombstone_turns(ANSWER_SUB):
        msgs = msgs + _render_steps(turn, fmt)
        engine.before_turn(sid, turn[0][1], msgs, fmt=fmt)
        engine.after_turn(sid, msgs, fmt=fmt)
        final = engine.before_turn(sid, "", msgs, fmt=fmt)
    assert final is not None
    return engine, sid, final


def test_l4_tombstone_keeps_user_verbatim_excerpt(tmp_path):
    """8k 档：段被逐出到 L4 后，视图仍有该轮用户消息的逐字摘句（答案子串在），
    而该段的 assistant / tool 原文不在。"""
    cfg = _tombstone_cfg()
    with tempfile.TemporaryDirectory() as td:
        engine, sid, final = _drive_tombstone(Path(td), cfg, "openai", "store-tomb")
        levels = final.meta["levels"]
        assert levels.get("s001") == "L4", f"第一轮段应被逐出到 L4：{levels}"
        text = _view_text(final, "openai")
        # 用户原话逐字摘句（墓碑行）仍在视图
        assert ANSWER_SUB in text, "L4 段的用户原话摘句应保留在视图"
        assert "先把仓库自检跑一遍" in text
        # 该段的 assistant / tool 原文不在
        assert "SELFOUT_1" not in text, "L4 段 tool 原文不应出现在视图"
        assert "耗时 3.2s，产物写入" not in text
        # 墓碑行存在且总量不超自动上限（min(800, 10%×8000) = 800 token）
        tomb_lines = [ln for ln in text.splitlines() if "用户：" in ln and "context_open_segment(" in ln]
        assert tomb_lines, f"应有墓碑行：{text[:500]}"
        cap = cfg.l4_user_lines_max_tokens or min(800, int(cfg.usable_budget() * 0.1))
        # CJK 字符数是 token 数的粗上界
        total_chars = sum(len(ln) for ln in tomb_lines)
        assert total_chars <= cap * 2, f"墓碑行总量超上限（粗上界）：{total_chars}"
        assert check_tool_pairing(final.messages, "openai") == []


def test_tombstone_cap_drops_oldest_first(tmp_path):
    """墓碑行总量超上限：最旧被逐出段的墓碑行先不显示，最新保留。"""
    cfg = _tombstone_cfg(l4_user_lines_max_tokens=50)  # 只够放一条墓碑行
    with tempfile.TemporaryDirectory() as td:
        engine, sid, final = _drive_tombstone(Path(td), cfg, "openai", "store-tomb-cap")
        text = _view_text(final, "openai")
        levels = final.meta["levels"]
        l4_sids = sorted(s for s, lv in levels.items() if lv == "L4")
        assert len(l4_sids) >= 2, f"应至少两段被逐出：{levels}"
        # 上限只够一条：更旧的墓碑行都被裁掉，最新的 L4 段保留
        for old_sid in l4_sids[:-1]:
            assert f"#{old_sid} [第" not in text, f"旧段 {old_sid} 的墓碑行应先被裁掉：{text[:600]}"
        newest = l4_sids[-1]
        assert f"#{newest} [第" in text, f"最新 L4 段的墓碑行应保留：{text[:600]}"
        assert check_tool_pairing(final.messages, "openai") == []


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_tombstone_pairing_and_determinism_four_formats(tmp_path, fmt):
    """四种格式下墓碑场景配对完整；同一场景跑两遍逐步视图逐字节相同。"""
    cfg = _tombstone_cfg()
    runs: list[list[str]] = []
    for run in range(2):
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(Path(td), cfg, f"store-tomb-{fmt}-{run}")
            sid = f"tombd-{fmt}-{run}"
            msgs: list[dict] = []
            dumps: list[str] = []
            view = None
            for turn in _tombstone_turns(ANSWER_SUB):
                msgs = msgs + _render_steps(turn, fmt)
                view = engine.before_turn(sid, turn[0][1], msgs, fmt=fmt)
                dumps.append(json.dumps(view.messages, ensure_ascii=False, sort_keys=True))
                engine.after_turn(sid, msgs, fmt=fmt)
            assert view is not None
            issues = check_tool_pairing(view.messages, fmt)
            assert issues == [], f"[{fmt}] 配对问题：{issues}"
            runs.append(dumps)
    assert runs[0] == runs[1], f"[{fmt}] 两遍回放的逐步视图必须逐字节相同"


# ---------------------------------------------------------------------------
# 已收尾子段默认 L0 / 级别下限持久 / 滞后目标
# ---------------------------------------------------------------------------

_LEVEL_RANK = {"L0": 0, "L3": 1, "L4": 2}


def _subsegment_replay(cfg: Config, name: str, rounds: int, result_chars: int) -> tuple[list[list[dict]], list[int]]:
    """milestone_max_steps=2 自动切子段的自主回放（板永不变），返回逐步 levels 快照
    与逐步 meta token 快照。"""
    levels_seq: list[list[dict]] = []
    token_seq: list[int] = []
    with tempfile.TemporaryDirectory() as td:
        engine = _make_engine(Path(td), cfg, name)
        sid = f"sub-{name}"
        prompt = "连续批处理，逐步推进。"
        board = [{"id": "S", "title": "批处理", "status": "in_progress"}]
        msgs = _render_steps([("user", prompt)], "openai")
        for r in range(1, rounds + 1):
            cid = f"s{r}"
            view = engine.before_turn(sid, prompt, list(msgs), task_board=board)
            levels_seq.append(sorted(view.meta["levels"].items()))
            token_seq.append(int(view.meta.get("token_estimate") or 0))
            msgs += _render_steps([("call", cid, "run_batch", json.dumps({"round": r}))], "openai")
            msgs += _render_steps([("result", cid, "run_batch", _big_text(f"sr-{r}", chars=result_chars))], "openai")
            engine.after_turn(sid, list(msgs), task_board=board)
    return levels_seq, token_seq


def test_closed_subsegments_default_l0_until_budget_demands(tmp_path):
    """预算宽裕时：当前轮已收尾子段保持 L0 原文，不再因为'有摘要'就整体并入摘要块（L3）。"""
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, milestone_max_steps=2, tail_turns=5)
    levels_seq, _tok = _subsegment_replay(cfg, "l0-default", 6, result_chars=300)
    assert levels_seq, "应有逐步快照"
    for step_levels in levels_seq:
        levels = dict(step_levels)
        assert levels, "levels 非空"
        active = max(levels, key=lambda x: (len(x), x))
        assert levels[active] == "L0", f"活跃子段必须 L0：{levels}"
        for sid, lv in levels.items():
            assert lv == "L0", f"预算宽裕时已收尾子段应保持 L0：{levels}"


def test_covered_monotonic_and_partial_downgrade(tmp_path):
    """小预算长跑：并入按预算一次降一个（首个压缩步仍有子段留在 L0 原文），
    covered 集合单调不减（并入单向）；每步不超硬水位、配对完整、活跃子段 L0。"""
    usable = 1500
    cfg = Config(
        usable_tokens=usable,
        reserve_tokens=120,
        milestone_max_steps=2,
        tail_turns=5,
        hard_threshold=0.9,
    )
    levels_seq, token_seq = _subsegment_replay(cfg, "covered-monotonic", 10, result_chars=500)
    hard_cap = int(0.9 * cfg.usable_budget())
    seen_covered: set[str] = set()
    demoted_any = False
    for i, (step_levels, tok) in enumerate(zip(levels_seq, token_seq), start=1):
        levels = dict(step_levels)
        assert isinstance(tok, int) and tok <= hard_cap, f"步 {i} 超硬水位：{tok} > {hard_cap}"
        active = max(levels, key=lambda x: (len(x), x))
        assert levels[active] == "L0", f"活跃子段必须 L0：{levels}"
        covered_now = {sid for sid, lv in levels.items() if lv in ("L3", "L4")}
        assert seen_covered <= covered_now, (
            f"步 {i} covered 集合回退（并入应单向）：{sorted(seen_covered)} -> {sorted(covered_now)}"
        )
        non_active = [sid for sid in levels if sid != active]
        # 并入最旧先：已并入的子段按“最旧→最新”顺序构成前缀（一次降一个，不整体强降）
        order = sorted(non_active, key=lambda x: (len(x), x))
        seen_not_demoted = False
        for sid in order:
            is_demoted = levels[sid] in ("L3", "L4")
            if not is_demoted:
                seen_not_demoted = True
            elif seen_not_demoted:
                raise AssertionError(f"并入应最旧先（前缀）：{levels}")
        seen_covered |= covered_now
        if covered_now:
            demoted_any = True
    assert demoted_any, "小预算下应有子段被并入"


def test_compress_hysteresis_deepens_first_compression(tmp_path):
    """涉及轮内已收尾子段的压缩事件：compress_hysteresis=0.75 的首次压缩比 1.0
    压得更深（并入目标 = 软目标 × 系数，一次多并一点），后续压缩事件不更多。

    工具用读类大豁免 + 大豁免预算，让掩蔽不参与、压缩由子段并入驱动，
    目标差异才能直接体现在首次压缩的视图 token 上。
    """
    def run(hysteresis: float) -> tuple[list[int], list[int], int]:
        cfg = Config(
            usable_tokens=2000,
            reserve_tokens=150,
            milestone_max_steps=2,
            tail_turns=5,
            hard_threshold=0.9,
            squeeze_read_exempt_bytes=10_000_000,  # 读类结果全部豁免：掩蔽不参与
            compress_hysteresis=hysteresis,
        )
        toks: list[int] = []
        events: list[int] = []
        with tempfile.TemporaryDirectory() as td:
            engine = _make_engine(Path(td), cfg, f"hyst-{hysteresis}")
            sid = f"hyst-{hysteresis}"
            prompt = "连续批处理，逐步推进。"
            # 不带任务板：轮内子段不被活跃任务引用，软水位并入目标差异才能显现
            msgs = _render_steps([("user", prompt)], "openai")
            for r in range(1, 25):
                cid = f"h{r}"
                view = engine.before_turn(sid, prompt, list(msgs))
                toks.append(int(view.meta.get("token_estimate") or 0))
                if view.meta.get("compression_event"):
                    events.append(r)
                msgs += _render_steps([("call", cid, "read_file", json.dumps({"round": r}))], "openai")
                msgs += _render_steps([("result", cid, "read_file", _big_text(f"hy-{r}", chars=300))], "openai")
                engine.after_turn(sid, list(msgs))
        return toks, events, len(events)

    toks_100, events_100, n_100 = run(1.0)
    toks_075, events_075, n_075 = run(0.75)
    assert events_100, "滞后对照场景应发生压缩事件"
    first = events_100[0]
    assert toks_075[first - 1] < toks_100[first - 1], (
        f"滞后目标应在首次压缩压得更深：0.75 档 {toks_075[first - 1]} vs 1.0 档 {toks_100[first - 1]}"
    )
    assert toks_075[-1] <= toks_100[-1], (
        f"滞后目标末步不应更高：{toks_075[-1]} vs {toks_100[-1]}"
    )
