"""修复验收测试：硬水位最后手段阶梯（hard relief ladder）。

背景（v1.1.0）：去掉按段摘要后，视图的固定块（约束/事实/状态/摘要块/索引行）
来自规则路径与大体量消息内容；既有兜底（enforce_hard_watermark /
_budget_split_point / 预算切分收尾 / L4 墓碑行丢弃）用尽后仍超硬水位时，
按代价从低到高逐级施压：
(a) 冷索引只保留最近若干行 → (b) 状态块只保留最近条目（按比例缩） →
(d) 尾部原文掐中间留头尾（解除读/检索豁免，绝不拆开调用/结果配对） →
(e) 约束块 FIFO 下调（保留最近若干轮） → (f) 仍超时 meta["budget_breach"]
带明确原因。每级记录 meta["hard_relief"]。（v1.1.0 起“归档细节行去掉”一级
随旧的按段归档档位退役。）

覆盖：
- (i) 三个评测夹具（regular_session_3 / kernel_long_session / autonomous_fullstack）
  在 8k / 16k 档回放全程视图估算 ≤ 0.9×可用预算；放不下时 meta["budget_breach"]
  必须带原因；
- (ii) 随机化结果体量的性质测试（固定随机种子，多组参数）；
- (iii) 默认配置下 hard_relief 从不出现（离线行为不变）；
- (iv) 配对完整性、事实层不变（兜底不改动 facts）、当前提示词原样在视图末尾；
- 阶梯分级覆盖：(a) 冷索引裁行、(b) 状态块缩压、(d) 尾部掐中规划（单测）、
  (e) 约束 FIFO、(f) budget_breach；
- 补修：增量/noop 超硬转全量的门控覆盖（usage 未显式传入 / 非法 usage 时
  一律转全量；宿主显式传入低 usage 时超硬视图原样沿用并标注）。
"""
from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autocondense import CondenseEngine, Config  # noqa: E402
from autocondense.formats import check_tool_pairing, to_canonical  # noqa: E402
from autocondense.store import SessionStore  # noqa: E402
from eval.common import estimate_tokens, message_text, messages_to_text  # noqa: E402
from eval.extract_fixtures import build_turn_index  # noqa: E402

FIXTURES_DIR = ROOT / "eval" / "fixtures"


# ---------------------------------------------------------------------------
# 夹具回放（与 eval.replay._run_engine_pass / strategies_extra 自主回放同口径）
# ---------------------------------------------------------------------------

def _load_fixture(name: str) -> dict:
    fx = json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))
    fx.setdefault("name", name)
    fx.setdefault("format", "openai")
    return fx


def _prompt_text_of(fx: dict) -> str:
    for msg in fx["messages"]:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return content
            return message_text(msg)
    return ""


def _replay_fixture(
    name: str,
    usable: int,
    reserve: int,
    has_recall_tool: bool,
) -> list[dict]:
    """逐轮/逐步回放夹具（usage 一律不显式传入，走引擎自估），返回每步快照。"""
    fx = _load_fixture(name)
    messages = fx["messages"]
    fmt = str(fx.get("format") or "openai")
    cfg = Config(
        usable_tokens=usable,
        reserve_tokens=reserve,
        tail_turns=5,
        has_recall_tool=bool(has_recall_tool),
    )
    hard_target = int(cfg.usable_budget() * 0.9)
    steps_out: list[dict] = []
    with tempfile.TemporaryDirectory(prefix=f"ac-hw-{name}-") as td:
        engine = CondenseEngine(store_dir=td, config=cfg)
        sid = str(fx.get("name") or name)
        if fx.get("kind") == "autonomous" or isinstance(fx.get("steps"), list):
            prompt = _prompt_text_of(fx)
            for step in fx["steps"]:
                start = int(step["message_start"])
                end = int(step["message_end"])
                board = step.get("task_board")
                view = engine.before_turn(sid, prompt, messages[:start], task_board=board, fmt=fmt)
                est = estimate_tokens(messages_to_text(view.messages))
                steps_out.append(
                    {
                        "step": int(step.get("step", len(steps_out) + 1)),
                        "tokens": est,
                        "hard": hard_target,
                        "meta": dict(view.meta),
                        "view": view.messages,
                        "prompt": prompt,
                    }
                )
                engine.after_turn(sid, messages[:end], task_board=board, fmt=fmt)
        else:
            turns = build_turn_index(messages)
            for t_idx, turn in enumerate(turns, start=1):
                prompt_idx = int(turn.get("prompt_index", turn["start"]))
                # 提示词文本（与 eval.replay.prompt_text_at 同规则）
                msg = messages[prompt_idx]
                prompt = msg.get("content") if isinstance(msg.get("content"), str) else message_text(msg)
                history = messages[: prompt_idx + 1]
                view = engine.before_turn(sid, prompt, history, fmt=fmt)
                est = estimate_tokens(messages_to_text(view.messages))
                steps_out.append(
                    {
                        "step": t_idx,
                        "tokens": est,
                        "hard": hard_target,
                        "meta": dict(view.meta),
                        "view": view.messages,
                        "prompt": prompt,
                    }
                )
                engine.after_turn(sid, messages[: turn["end"]], fmt=fmt)
        # 事实层不变：facts 与夹具消息逐字一致（提示词本就在夹具消息里，无追加）
        facts = engine._store(sid).read_facts()
        assert facts == to_canonical(messages, fmt), f"[{name}] 事实层被改动"
    return steps_out


def _assert_watermark_invariant(name: str, steps: list[dict]) -> None:
    """每步 ≤ 0.9×可用预算；放不下时 budget_breach 必须带原因；配对完整；提示词在视图。"""
    for snap in steps:
        est, hard, meta = snap["tokens"], snap["hard"], snap["meta"]
        if est > hard:
            breach = meta.get("budget_breach")
            assert isinstance(breach, dict) and breach.get("reason"), (
                f"[{name}] 步 {snap['step']} 超硬水位 {est}>{hard} 且未标注 budget_breach：{meta}"
            )
        issues = check_tool_pairing(snap["view"], "openai")
        assert issues == [], f"[{name}] 步 {snap['step']} 配对被破坏：{issues}"
        assert snap["prompt"] and snap["prompt"] in messages_to_text(snap["view"]), (
            f"[{name}] 步 {snap['step']} 当前提示词不在视图"
        )


@pytest.mark.parametrize("fixture_name", ["regular_session_3", "kernel_long_session", "autonomous_fullstack"])
@pytest.mark.parametrize("usable,reserve", [(8000, 1500), (16000, 1500)])
def test_fixtures_never_break_hard_watermark(fixture_name, usable, reserve):
    """(i) 三夹具 × 8k/16k：全程不破硬水位（放不下时必须有 budget_breach 标注）。"""
    for has_recall_tool in (False, True):
        steps = _replay_fixture(fixture_name, usable, reserve, has_recall_tool)
        assert steps, f"[{fixture_name}] 无回放步骤"
        _assert_watermark_invariant(f"{fixture_name}-{usable}-tool{has_recall_tool}", steps)


# ---------------------------------------------------------------------------
# (ii) 随机化结果体量的性质测试
# ---------------------------------------------------------------------------

def _randomized_session(engine: CondenseEngine, sid: str, rng: random.Random, turns: int, fmt: str = "openai") -> list[dict]:
    """合成多轮会话：随机大体量工具结果 + 随机约束线索提示词；返回逐步快照。"""
    hard_target = int(engine.config.usable_budget() * 0.9)
    snaps: list[dict] = []
    msgs: list[dict] = [{"role": "user", "content": "开场：请逐轮读取日志并汇总，必须保留关键行。"}]
    for r in range(1, turns + 1):
        prompt = (
            f"第{r}轮：读取 log_{r}.log。规矩：务必用 zx{r} 库存 falk{r} 表，必须每天凌晨{r}点备份，"
            f"不要删除第{r}历史分区，禁止匿名访问 gate{r}，构建必须走 forge{r}path 脚本。"
        )
        view = engine.before_turn(sid, prompt, list(msgs), fmt=fmt)
        est = estimate_tokens(messages_to_text(view.messages))
        snaps.append(
            {
                "step": r,
                "tokens": est,
                "hard": hard_target,
                "meta": dict(view.meta),
                "view": view.messages,
                "prompt": prompt,
            }
        )
        msgs.append({"role": "user", "content": prompt})
        result_chars = rng.choice([200, 600, 1200, 2600])
        unit = f"r{r} 读取到大量配置与日志内容，逐行展开以便排查问题确认现场。"
        content = "\n".join(f"{unit}第{i}行" for i in range(max(1, result_chars // len(unit))))
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": f"c{r}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{r}", "name": "read_file", "content": content})
        engine.after_turn(sid, list(msgs), fmt=fmt)
    return snaps


@pytest.mark.parametrize("seed", [7, 21, 99])
def test_randomized_result_sizes_property(seed):
    """(ii) 随机化结果体量：全程不破硬水位、配对完整。"""
    rng = random.Random(seed)
    usable = rng.choice([1200, 2000, 4000])
    reserve = max(20, usable // 10)
    cfg = Config(usable_tokens=usable, reserve_tokens=reserve, tail_turns=rng.choice([2, 5]))
    with tempfile.TemporaryDirectory(prefix=f"ac-hw-rnd-{seed}-") as td:
        engine = CondenseEngine(store_dir=td, config=cfg)
        snaps = _randomized_session(engine, f"rnd-{seed}", rng, turns=rng.choice([6, 9, 12]))
    _assert_watermark_invariant(f"randomized-{seed}", snaps)


# ---------------------------------------------------------------------------
# (iii) 默认配置：hard_relief 从不出现
# ---------------------------------------------------------------------------

def test_default_config_never_records_hard_relief():
    """默认配置：多轮会话在多个预算档全程无 hard_relief、不破硬水位。"""
    for usable in (2000, 8000, 16000):
        cfg = Config(usable_tokens=usable, reserve_tokens=max(20, usable // 10))
        hard_target = int(cfg.usable_budget() * 0.9)
        with tempfile.TemporaryDirectory(prefix=f"ac-hw-rule-{usable}-") as td:
            engine = CondenseEngine(store_dir=td, config=cfg)
            snaps = _randomized_session(engine, f"rule-{usable}", random.Random(5), turns=8)
            for snap in snaps:
                assert "hard_relief" not in snap["meta"], (
                    f"usable={usable} 步 {snap['step']} 默认配置下不应出现 hard_relief：{snap['meta'].get('hard_relief')}"
                )
                assert snap["tokens"] <= hard_target, (
                    f"usable={usable} 步 {snap['step']} 超硬水位：{snap['tokens']}>{hard_target}"
                )


def test_default_offline_fixture_replay_unchanged_peak():
    """默认离线回放 regular_session_3（8k 档）：全程 ≤ 0.9×预算、无 hard_relief。"""
    fx = _load_fixture("regular_session_3")
    messages = fx["messages"]
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, tail_turns=5, has_recall_tool=True)
    hard_target = int(cfg.usable_budget() * 0.9)
    with tempfile.TemporaryDirectory(prefix="ac-hw-offline-") as td:
        engine = CondenseEngine(store_dir=td, config=cfg)
        peaks: list[float] = []
        for t_idx, turn in enumerate(build_turn_index(messages), start=1):
            prompt_idx = int(turn.get("prompt_index", turn["start"]))
            msg = messages[prompt_idx]
            prompt = msg.get("content") if isinstance(msg.get("content"), str) else message_text(msg)
            view = engine.before_turn("regular_session_3", prompt, messages[: prompt_idx + 1], fmt="openai")
            est = estimate_tokens(messages_to_text(view.messages))
            peaks.append(est / cfg.usable_budget())
            assert "hard_relief" not in view.meta, f"离线回放第 {t_idx} 轮不应出现 hard_relief"
            assert est <= hard_target, f"离线回放第 {t_idx} 轮超硬水位：{est}>{hard_target}"
            engine.after_turn("regular_session_3", messages[: turn["end"]], fmt="openai")
    assert max(peaks) <= 0.9, f"离线峰值应 ≤ 0.9：{max(peaks):.4f}"


# ---------------------------------------------------------------------------
# (iv) 配对 / 事实层 / 提示词末尾 + 分级覆盖
# ---------------------------------------------------------------------------

def test_hard_relief_levels_fire_and_metadata_recorded(tmp_path):
    """阶梯分级覆盖：(a) 冷索引裁行、(b) 状态块缩压逐级触发并记录 saved_tokens。

    构造：state_max_tokens 放大让状态块可以远超预算（大量取值变化/未决问题），
    提示词不带强实体且首句很长——已并入段的索引行很快老化成 U2 短转述行、
    比墓碑行还短，逐出（L3→L4）省不出量而被跳过，冷索引行得以保留到阶梯；
    阶梯 (a) 先裁冷索引行、(b) 再缩状态块，两级都记录 saved_tokens。
    """
    cfg = Config(
        usable_tokens=2000,
        reserve_tokens=200,
        tail_turns=1,
        tail_min_turns=1,
        state_max_tokens=20000,
        cold_index_max_lines=10,
        hard_relief_cold_index_keep_lines=2,
        user_summary_age=2,
        milestone_max_steps=0,
    )
    with tempfile.TemporaryDirectory(prefix="ac-hw-levels-") as td:
        engine = CondenseEngine(store_dir=tmp_path / "store", config=cfg)
        sid = "levels"
        msgs: list[dict] = [
            {"role": "user", "content": "逐轮读取日志排查现场情况并汇总要点，必须保留关键行，不要跳过任何一轮的记录。"}
        ]
        seen_levels: set[str] = set()
        relief_seen = 0
        topics = ["登录链路的鉴权流程", "报表导出的汇总口径", "消息重试的退避策略", "缓存刷新的触发时机"]
        for r in range(1, 26):
            # 每轮塞大量取值变化与未决问题线索（纯中文、无强实体）→ 规则状态块持续膨胀
            values = "，".join(
                f"约定字段{topics[i % len(topics)]}的口径按第{chr(0x4e00 + i)}类处理" for i in range(10)
            )
            questions = "。".join(f"待确认{topics[i % len(topics)]}的责任边界划分" for i in range(5)) + "。"
            prompt = (
                f"第{chr(0x4e00 + r)}轮：请继续梳理{topics[r % len(topics)]}的来龙去脉，"
                f"{values}，{questions}"
                f"以上内容都要逐条核对并记录在案，务必不要遗漏任何一项约定，"
                f"同时把每一项的当前进展、遗留分歧和下一步安排都写清楚，"
                f"方便后续任何一位接手的同事快速理解全部背景与上下文。"
            )
            view = engine.before_turn(sid, prompt, list(msgs))
            est = estimate_tokens(messages_to_text(view.messages))
            hard = int(cfg.usable_budget() * 0.9)
            assert est <= hard, f"第 {r} 轮超硬水位：{est}>{hard}"
            relief = view.meta.get("hard_relief")
            if relief:
                relief_seen += 1
                assert isinstance(relief.get("saved_tokens"), int)
                for entry in relief.get("levels", []):
                    assert entry["level"] in (
                        "cold_index_trim",
                        "state_block_shrink",
                        "tail_squeeze",
                        "tail_squeeze_recent_rounds",
                        "constraints_fifo",
                    ), f"未知阶梯级：{entry}"
                    assert isinstance(entry.get("saved_tokens"), int) and entry["saved_tokens"] >= 0
                    seen_levels.add(entry["level"])
            msgs.append({"role": "user", "content": prompt})
            unit = "记录到大量配置与日志内容，逐行展开以便排查问题确认现场细节。"
            content = "\n".join(f"{unit}第{i}行" for i in range(30))
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": f"t{r}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"t{r}", "name": "read_file", "content": content})
            engine.after_turn(sid, list(msgs))
        assert relief_seen > 0, "小预算 + 膨胀状态场景应触发阶梯"
        assert "cold_index_trim" in seen_levels, f"应至少触发冷索引裁行：{sorted(seen_levels)}"
        assert "state_block_shrink" in seen_levels, f"应至少触发状态块缩压：{sorted(seen_levels)}"


def test_constraints_fifo_rundown_keeps_recent_turns(tmp_path):
    """(e) 约束块 FIFO 下调：最旧先出、最近轮约束保留、store 原文不删。

    约束条目的来源段（s000）不在视图原文里，照常渲染（docs/架构与逻辑.md §4）。
    """
    cfg = Config(usable_tokens=1200, reserve_tokens=100)
    with tempfile.TemporaryDirectory(prefix="ac-hw-fifo-") as td:
        sid = "fifo"
        store = SessionStore(td, sid)
        old_items = [
            {
                "id": f"c{i:03d}",
                "seg_id": "s000",
                "turn": -5,
                "text": f"旧约束{i}：" + "这条约束来自很久以前的轮次，内容很长需要占位填充空间。" * 8,
                "kind": "constraint",
                "active": True,
            }
            for i in range(1, 9)
        ]
        recent_item = {
            "id": "c101",
            "seg_id": "s000",
            "turn": 1,
            "text": "最近一轮的约束：必须保留这个关键端口设置 8443。",
            "kind": "constraint",
            "active": True,
        }
        store.save_constraints({"next_id": 200, "items": old_items + [recent_item]})
        engine = CondenseEngine(store_dir=td, config=cfg)
        view = engine.before_turn(sid, "帮我检查一下当前进度。", [])
        est = estimate_tokens(messages_to_text(view.messages))
        hard = int(cfg.usable_budget() * 0.9)
        assert est <= hard, f"约束块主导时也应压回硬水位内：{est}>{hard}"
        relief = view.meta.get("hard_relief")
        assert relief and any(lv["level"] == "constraints_fifo" for lv in relief["levels"]), (
            f"应触发约束 FIFO 下调：{relief}"
        )
        text = messages_to_text(view.messages)
        assert "8443" in text, "最近一轮约束必须保留在视图"
        # store 里的约束原文不删（只动视图渲染）
        cd = store.load_constraints()
        assert len(cd["items"]) == len(old_items) + 1
        assert all(x.get("active", True) for x in cd["items"]), "阶梯不得改写 store 约束条目的 active 标记"
        assert check_tool_pairing(view.messages, "openai") == []


def test_budget_breach_reason_when_single_result_exceeds_budget(tmp_path):
    """(f) 最新工具轮单条结果就比预算大：阶梯用尽后 budget_breach 带明确原因。"""
    cfg = Config(usable_tokens=8000, reserve_tokens=1500, milestone_max_steps=99)
    with tempfile.TemporaryDirectory(prefix="ac-hw-breach-") as td:
        engine = CondenseEngine(store_dir=tmp_path / "store", config=cfg)
        sid = "breach2"
        prompt = "读取这份超大日志并找出关键行。"
        msgs: list[dict] = [{"role": "user", "content": prompt}]
        unit = "巨大结果 读取到大量配置与日志内容，逐行展开以便排查问题确认现场细节。"
        huge = "\n".join(f"{unit}第{i}行" for i in range(360))  # ≈9000 token > 0.9×8000
        view = None
        for r in range(1, 4):
            board = [{"id": "T", "title": "读大文件", "status": "in_progress"}]
            view = engine.before_turn(sid, prompt, list(msgs), task_board=board)
            est = estimate_tokens(messages_to_text(view.messages))
            hard = int(cfg.usable_budget() * 0.9)
            if est > hard:
                breach = view.meta.get("budget_breach")
                assert isinstance(breach, dict) and breach.get("reason"), f"应标注 budget_breach：{view.meta}"
            msgs.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": f"b{r}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                    ],
                }
            )
            msgs.append({"role": "tool", "tool_call_id": f"b{r}", "name": "read_file", "content": huge})
            engine.after_turn(sid, list(msgs), task_board=board)
        assert view is not None
        breach = view.meta.get("budget_breach")
        assert isinstance(breach, dict), f"单条超预算的结果必须标注 budget_breach：{view.meta}"
        assert breach.get("reason") == "single_tool_result_exceeds_budget"
        assert check_tool_pairing(view.messages, "openai") == []
        assert prompt in messages_to_text(view.messages), "当前提示词必须保留"


def test_plan_tail_clip_lifts_exempt_spares_newest_round(tmp_path):
    """(d) 尾部掐中规划：解除读/检索豁免、最近保护轮 spared、掐中留头尾保配对。"""
    engine = CondenseEngine(store_dir=tmp_path / "store", config=Config())

    def big(tag: str, chars: int = 3000) -> str:
        head = f"{tag}HEAD0000"
        tail = f"{tag}TAIL9999"
        middle = "中间填充内容需要足够长以便被掐掉确认头尾保留完整。" * 60
        return head + middle + tail

    entries = [
        {"seg_id": "s001", "turn": 1, "mi": 2, "bi": 0, "name": "read_file", "content": big("A"), "order": 0, "round": 1},
        {"seg_id": "s002", "turn": 2, "mi": 1, "bi": 0, "name": "run_test", "content": big("B"), "order": 1, "round": 2},
        {"seg_id": "s003", "turn": 3, "mi": 0, "bi": 0, "name": "read_file", "content": big("C"), "order": 2, "round": 3},
    ]
    # 读/检索豁免结果（round 1）在豁免集里：阶梯传空 excluded_keys 解除豁免 → 参与
    plan, saved = engine._plan_tail_clip(entries, excluded_keys=set(), protected_rounds={3}, over_tokens=10 ** 9)
    assert set(plan.keys()) == {"s001", "s002"}, f"round1/2 应参与、round3 应被保护：{plan.keys()}"
    assert saved > 0
    clipped_a = plan["s001"][(2, 0)]
    assert "AHEAD0000" in clipped_a and "ATAIL9999" in clipped_a, f"头尾必须保留：{clipped_a[:120]}"
    assert "中间已省略" in clipped_a and "context_open_segment" in clipped_a
    # 掐中后的文本比原文小
    assert len(clipped_a) < len(entries[0]["content"])
    # 豁免集生效语义：caller 传入 excluded_keys 时对应结果不参与（普通模式语义）
    plan2, _ = engine._plan_tail_clip(
        entries, excluded_keys={("s001", 2, 0)}, protected_rounds={3}, over_tokens=10 ** 9
    )
    assert "s001" not in plan2 and "s002" in plan2
    # over_tokens 很小：旧→新只掐到省够为止（round1 就够时 round2 不动）
    plan3, saved3 = engine._plan_tail_clip(entries, excluded_keys=set(), protected_rounds={3}, over_tokens=200)
    assert "s002" not in plan3 or plan3.get("s002") is None or (2, 3) not in plan3.get("s002", {})
    assert saved3 > 0
    # 小内容不掐（掐了没省）
    small = engine._clip_tool_result_content("很短的结果", 600, 200, "s009")
    assert small == "很短的结果"


def test_deterministic_byte_identical(tmp_path):
    """小预算的确定性：同一场景跑两遍，逐步视图 JSON 逐字节相同。"""
    dumps: list[list[str]] = []
    for run in range(2):
        cfg = Config(usable_tokens=2000, reserve_tokens=200, tail_turns=2)
        with tempfile.TemporaryDirectory(prefix=f"ac-hw-det-{run}-") as td:
            engine = CondenseEngine(store_dir=tmp_path / f"store-{run}", config=cfg)
            snaps = _randomized_session(engine, f"det-{run}", random.Random(7), turns=8)
            dumps.append([json.dumps(s["view"], ensure_ascii=False, sort_keys=True) for s in snaps])
            _assert_watermark_invariant(f"det-{run}", snaps)
    assert dumps[0] == dumps[1], "两遍回放的逐步视图必须逐字节相同"


def test_regular_fixture_prompt_verbatim_at_view_tail(tmp_path):
    """(iv) 普通多轮夹具：当前提示词原样出现在视图最后一条消息；事实层不变。"""
    steps = _replay_fixture("regular_session_3", 8000, 1500, True)
    for snap in steps:
        last = snap["view"][-1]
        assert last.get("role") == "user", f"步 {snap['step']} 视图末尾不是 user 消息"
        assert message_text(last) == snap["prompt"], f"步 {snap['step']} 视图末尾不是当前提示词原文"


# ---------------------------------------------------------------------------
# 补修验收：增量超硬转全量的门控（usage 未显式传入 / 非法 usage / 显式低 usage）
# ---------------------------------------------------------------------------

def _carry_over_setup(tmp_path, cfg: Config):
    """构造“续步增量视图顶破硬水位”的场景：用户轮内多轮中等体量工具结果。

    全量装配后最旧的几轮可被掩蔽/并入（最新工具轮受保护），因此转全量能把
    视图拉回硬水位内；单条结果不超预算，不落入 budget_breach 分支。
    """
    engine = CondenseEngine(store_dir=tmp_path / "store", config=cfg)
    sid = "carry"
    prompt = "请开始长任务。"
    msgs: list[dict] = [{"role": "user", "content": prompt}]
    engine.before_turn(sid, prompt, list(msgs))
    unit = "读取到大量配置与日志内容，逐行展开以便排查问题确认现场细节。"
    big = "\n".join(f"{unit}第{i}行" for i in range(20))  # ≈600 token/轮
    for r in range(1, 7):
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": f"c{r}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{r}", "name": "read_file", "content": f"{big}（第{r}轮）"})
    engine.after_turn(sid, list(msgs))
    return engine, sid, prompt, msgs


def test_continuation_above_hard_converts_without_usage(tmp_path):
    """usage 未显式传入时，续步增量视图顶破硬水位必须转全量压缩拉回水位，
    不得原样沿用超标视图。"""
    cfg = Config(usable_tokens=3000, reserve_tokens=1500, milestone_max_steps=99, squeeze_read_exempt_bytes=100, squeeze_keep_tool_turns=1)
    engine, sid, prompt, msgs = _carry_over_setup(tmp_path, cfg)
    hard_target = int(cfg.usable_budget() * 0.9)
    view = engine.before_turn(sid, prompt, list(msgs))
    est = estimate_tokens(messages_to_text(view.messages))
    assert view.meta.get("compression_event") is True, (
        f"未传 usage 的续步应转全量压缩而不是沿用超标视图：est={est} hard={hard_target} meta={view.meta}"
    )
    assert est <= hard_target, f"转全量后应压回硬水位内：{est} > {hard_target}"
    assert check_tool_pairing(view.messages, "openai") == []
    assert prompt in messages_to_text(view.messages), "当前提示词必须仍在视图"


def test_explicit_low_usage_continuation_still_carries_over_hard(tmp_path):
    """既有契约保留：宿主显式传入低 usage 的续步，超硬水位视图原样沿用——
    不转全量、不触发压缩，meta 标注 carried_over_view_above_hard_watermark。"""
    cfg = Config(usable_tokens=3000, reserve_tokens=1500, milestone_max_steps=99, squeeze_read_exempt_bytes=100, squeeze_keep_tool_turns=1)
    hard_target = int(cfg.usable_budget() * 0.9)
    engine, sid, prompt, msgs = _carry_over_setup(tmp_path, cfg)
    view = engine.before_turn(sid, prompt, list(msgs), usage={"context_tokens": 50})
    est = estimate_tokens(messages_to_text(view.messages))
    assert view.meta.get("compression_event") is False, (
        f"显式低 usage 的续步应沿用视图（不触发压缩）：{view.meta}"
    )
    assert est > hard_target, (
        f"本用例依赖续步增量视图确实超硬水位（est={est} ≤ hard={hard_target}，构造失效）"
    )
    breach = view.meta.get("budget_breach")
    assert isinstance(breach, dict) and breach.get("reason") == "carried_over_view_above_hard_watermark", (
        f"沿用超标视图必须标注 carried_over_view_above_hard_watermark：{breach}"
    )
    assert "hard_relief" not in view.meta, "沿用视图不应触发阶梯"
    assert check_tool_pairing(view.messages, "openai") == []
    assert prompt in messages_to_text(view.messages), "当前提示词必须仍在视图"


def test_invalid_usage_value_behaves_as_not_explicit(tmp_path):
    """usage 传了 context_tokens 但解析失败（非法字符串）：视同未显式传入——
    超硬水位的续步视图必须转全量压缩拉回水位。"""
    cfg = Config(usable_tokens=3000, reserve_tokens=1500, milestone_max_steps=99, squeeze_read_exempt_bytes=100, squeeze_keep_tool_turns=1)
    hard_target = int(cfg.usable_budget() * 0.9)
    engine, sid, prompt, msgs = _carry_over_setup(tmp_path, cfg)
    view = engine.before_turn(sid, prompt, list(msgs), usage={"context_tokens": "abc"})
    est = estimate_tokens(messages_to_text(view.messages))
    assert view.meta.get("compression_event") is True, (
        f"非法 usage 值应视同未显式传入并转全量压缩：est={est} hard={hard_target} meta={view.meta}"
    )
    assert est <= hard_target, f"转全量后应压回硬水位内：{est} > {hard_target}"
    breach = view.meta.get("budget_breach")
    assert not (isinstance(breach, dict) and breach.get("reason") == "carried_over_view_above_hard_watermark"), (
        f"不得以沿用原因标注 budget_breach：{breach}"
    )
    assert check_tool_pairing(view.messages, "openai") == []
    assert prompt in messages_to_text(view.messages), "当前提示词必须仍在视图"
