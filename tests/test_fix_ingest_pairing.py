"""修复验收测试：事实层摄入与工具配对（fix_ingest_pairing）。

覆盖五个修复点，四种消息格式（openai / anthropic / gemini / openai_responses）：

1. 事实层前缀比较改用消息身份比较（忽略 responses_item 等纯透传键）：
   引擎代注入的提示词与宿主回传的同一条消息身份相同，不再丢提示词、不再重复历史。
2. 提示词后面跟着宿主注入的 user 消息时：不追加重复提示词，视图把提示词排到
   尾部 user 消息的最后，注入消息原样保留。
3. 任何来源的里程碑边界都不得落在一次工具调用与其结果之间（记录时回移、
   切分时吸附），压缩后视图内工具配对完整、里程碑子段仍然存在。
4. noop 轮次 View.meta 用本轮识别结果刷新 task_event / active_task。
5. 前缀失配可见：View.meta["fact_ingest"] 记录 prefix_mismatch /
   prompt_forced_after_mismatch；正常轮次不写该键。

本文件自包含：不依赖 eval/ 目录，不与其他测试文件共用辅助模块。
"""
from __future__ import annotations

import json
from pathlib import Path

from autocondense import CondenseEngine, Config
from autocondense.formats import (
    check_tool_pairing,
    message_text,
    to_canonical,
)

ALL_FMTS = ["openai", "anthropic", "gemini", "openai_responses"]

_SYNTH_HEADERS = ("【常驻约束】", "【已归档】", "【索引】", "【工作状态】", "【状态增量】", "【暂停任务】")


# ---------------------------------------------------------------------------
# 通用辅助（自包含）
# ---------------------------------------------------------------------------

def _engine(tmp_path: Path, name: str = "store", **cfg_over) -> CondenseEngine:
    base = dict(
        usable_tokens=2600,
        context_window=3200,
        output_reserve=300,
        safety_margin=300,
        soft_threshold=0.6,
        hard_threshold=0.85,
        reserve_tokens=400,
    )
    base.update(cfg_over)
    return CondenseEngine(tmp_path / name, Config(**base))


def _user_msg(fmt: str, text: str) -> dict:
    if fmt in ("openai", "openai_responses"):
        return {"role": "user", "content": text}
    if fmt == "anthropic":
        return {"role": "user", "content": [{"type": "text", "text": text}]}
    if fmt == "gemini":
        return {"role": "user", "parts": [{"text": text}]}
    raise ValueError(fmt)


def _assistant_msg(fmt: str, text: str) -> dict:
    if fmt in ("openai", "openai_responses"):
        return {"role": "assistant", "content": text}
    if fmt == "anthropic":
        return {"role": "assistant", "content": [{"type": "text", "text": text}]}
    if fmt == "gemini":
        return {"role": "model", "parts": [{"text": text}]}
    raise ValueError(fmt)


def _real_user_texts(view_messages: list[dict], fmt: str) -> list[str]:
    """视图中的“真实用户消息”文本列表（剔除引擎合成块与工具结果信封）。"""
    out: list[str] = []
    for m in to_canonical(view_messages, fmt):
        if m.get("role") != "user":
            continue
        blocks = m.get("content", []) or []
        if blocks and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
            continue
        text = message_text(m)
        if any(text.startswith(h) for h in _SYNTH_HEADERS):
            continue
        out.append(text)
    return out


def _fact_user_texts(facts: list[dict]) -> list[str]:
    return [message_text(m) for m in facts if m.get("role") == "user"]


# ---------------------------------------------------------------------------
# 修复 1：responses_item 等透传键不再破坏事实层前缀比较
# ---------------------------------------------------------------------------

def test_fix1_engine_injected_prompt_survives_all_formats(tmp_path):
    """before(P1,[]) → after(hist1) → before(P2,hist1)：P2 必须进视图末尾。

    三轮下来事实层条数等于宿主历史消息条数（代追加的提示词算宿主后来回传的
    同一条）；P1 在事实层只出现一次；正常轮次 meta 不写 fact_ingest。
    """
    for fmt in ALL_FMTS:
        engine = _engine(tmp_path, name=f"fix1-{fmt}")
        sid = f"fix1-{fmt}"
        p1, p2, p3 = "第一条提示词 P1", "第二条提示词 P2", "第三条提示词 P3"

        # 第 1 轮：宿主没把提示词放进 messages，引擎代注入
        v1 = engine.before_turn(sid, p1, [], fmt=fmt)
        assert _real_user_texts(v1.messages, fmt)[-1] == p1, f"[{fmt}] 第 1 轮提示词丢失"
        hist1 = [_user_msg(fmt, p1), _assistant_msg(fmt, "回复 1")]
        engine.after_turn(sid, hist1, fmt=fmt)
        facts = engine._store(sid).read_facts()
        assert len(facts) == len(hist1), f"[{fmt}] 第 1 轮后事实层 {len(facts)} 条 != 历史消息 {len(hist1)} 条"

        # 第 2 轮：宿主回传第 1 轮历史 + 新提示词（引擎代注入的 P1 由宿主原样回传）
        hist2 = hist1 + [_user_msg(fmt, p2), _assistant_msg(fmt, "回复 2")]
        v2 = engine.before_turn(sid, p2, hist1, fmt=fmt)
        texts = _real_user_texts(v2.messages, fmt)
        assert texts[-1] == p2, f"[{fmt}] P2 不在视图末尾：{texts!r}"
        assert texts.count(p1) == 1, f"[{fmt}] P1 在视图里出现 {texts.count(p1)} 次"
        assert v2.meta.get("fact_ingest") is None, f"[{fmt}] 正常轮次不应写 fact_ingest：{v2.meta.get('fact_ingest')}"
        facts = engine._store(sid).read_facts()
        # hist1(2 条) + 引擎代注入的 P2（宿主下一轮回传的同一条）
        assert len(facts) == len(hist1) + 1, f"[{fmt}] 事实层 {len(facts)} 条 != 历史消息 {len(hist1) + 1} 条"
        assert _fact_user_texts(facts).count(p1) == 1, f"[{fmt}] P1 在事实层重复"

        # 第 2 轮收尾：宿主把 P2 并进历史回传 → 事实层等于宿主历史条数
        engine.after_turn(sid, hist2, fmt=fmt)
        facts = engine._store(sid).read_facts()
        assert len(facts) == len(hist2), f"[{fmt}] 收尾后事实层 {len(facts)} 条 != 历史 {len(hist2)} 条"

        # 第 3 轮：同样的流程再走一遍，仍然幂等
        v3 = engine.before_turn(sid, p3, hist2, fmt=fmt)
        texts = _real_user_texts(v3.messages, fmt)
        assert texts[-1] == p3, f"[{fmt}] P3 不在视图末尾：{texts!r}"
        facts = engine._store(sid).read_facts()
        assert len(facts) == len(hist2) + 1, f"[{fmt}] 事实层 {len(facts)} 条 != 历史 {len(hist2) + 1} 条"
        assert _fact_user_texts(facts).count(p1) == 1, f"[{fmt}] P1 在事实层重复"
        assert _fact_user_texts(facts).count(p2) == 1, f"[{fmt}] P2 在事实层重复"


def test_fix1_responses_idempotent_on_repeated_history(tmp_path):
    """openai_responses 下重复回传同一历史不追加、身份比较忽略 responses_item。"""
    fmt = "openai_responses"
    engine = _engine(tmp_path, name="fix1-resp")
    sid = "fix1-resp"
    p1 = "排查 echo.py 的解析崩溃"
    v = engine.before_turn(sid, p1, [], fmt=fmt)
    assert _real_user_texts(v.messages, fmt)[-1] == p1
    hist = [_user_msg(fmt, p1), _assistant_msg(fmt, "已定位")]
    engine.after_turn(sid, hist, fmt=fmt)
    n1 = len(engine._store(sid).read_facts())
    engine.after_turn(sid, hist, fmt=fmt)  # 重复回传同一历史
    n2 = len(engine._store(sid).read_facts())
    assert n2 == n1, f"重复回传同一历史后事实层从 {n1} 涨到 {n2}"
    assert _fact_user_texts(engine._store(sid).read_facts()).count(p1) == 1


# ---------------------------------------------------------------------------
# 修复 1b：Responses 折叠增补按差量消息追加（合并感知对齐）
# ---------------------------------------------------------------------------

def _fold_base_items(p1: str) -> list[dict]:
    """脚本同款 Responses 历史：user → reasoning → function_call → output → assistant。"""
    return [
        {"role": "user", "content": p1},
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "先读文件"}]},
        {"type": "function_call", "call_id": "x1", "name": "read_file", "arguments": '{"path": "echo.py"}'},
        {"type": "function_call_output", "call_id": "x1", "output": "def parse(): ..."},
        {"role": "assistant", "content": "已定位"},
    ]


def _assistant_texts(facts: list[dict]) -> list[str]:
    return [message_text(m) for m in facts if m.get("role") == "assistant"]


def test_fix1b_responses_folding_growth_delta_append(tmp_path):
    """回归用例五步：facts 依次 1 → 4 → 5 → 7 → 7（幂等）。

    折叠增补只追加差量消息（旧消息 + 差量 = 宿主完整消息），历史继续增长时
    事实层只增长对应条数；同一份历史重复传入事实层不变；assistant 文本在
    事实层各出现一次；四种格式导出后工具配对完整。
    """
    fmt = "openai_responses"
    engine = _engine(tmp_path, name="fix1c", usable_tokens=80000, reserve_tokens=1500)
    sid = "fix1c"
    p1 = "排查 echo.py 的解析崩溃"

    engine.before_turn(sid, p1, [], fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == 1, f"步骤1 期望 1 条事实：{len(facts)}"

    engine.after_turn(sid, _fold_base_items(p1), fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == 4, f"步骤2 期望 4 条事实：{len(facts)}"

    # 步骤3：历史尾部追加一条 assistant（规范化折叠进上一条 assistant 消息）
    step3 = _fold_base_items(p1) + [{"role": "assistant", "content": "收尾"}]
    engine.after_turn(sid, step3, fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == 5, f"步骤3 期望 5 条事实（差量算 1 条）：{len(facts)}"
    assert _assistant_texts(facts).count("收尾") == 1, f"差量文本重复：{_assistant_texts(facts)!r}"
    # 旧消息仍是单独的“已定位”，差量是单独的“收尾”，内容不重复
    assert "已定位收尾" not in _assistant_texts(facts), "折叠后的整条消息被重复入库"

    # 步骤4：历史再增长两条（新 user 轮 + assistant）
    grown = step3 + [
        {"role": "user", "content": "第三轮：写文档"},
        {"role": "assistant", "content": "文档写完"},
    ]
    engine.after_turn(sid, grown, fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == 7, f"步骤4 期望 7 条事实：{len(facts)}"

    # 步骤5：同一份历史重复传入 → 幂等
    engine.after_turn(sid, grown, fmt=fmt)
    facts2 = engine._store(sid).read_facts()
    assert len(facts2) == 7, f"步骤5 幂等被破坏：{len(facts2)}"
    texts = _assistant_texts(facts2)
    for t in ("已定位", "收尾", "文档写完"):
        assert texts.count(t) == 1, f"assistant 文本 {t!r} 在事实层出现 {texts.count(t)} 次：{texts!r}"

    # 四种格式导出后工具配对完整（差量消息与旧消息是两条 canonical 消息）
    from autocondense.formats import check_tool_pairing, from_canonical

    for f in ALL_FMTS:
        issues = check_tool_pairing(from_canonical(facts2, f), f)
        assert issues == [], f"[{f}] 事实层导出后工具配对被破坏：{issues}"

    # 视图：宿主格式里各 assistant 文本恰好一次（旧消息与差量是两条独立 item），
    # 无前缀失配标记
    view = engine.before_turn(sid, "第四轮：继续", grown, fmt=fmt)
    assert view.meta.get("fact_ingest") is None, f"正常折叠不应报前缀失配：{view.meta.get('fact_ingest')}"
    va_texts = [
        str(it.get("content") or "")
        for it in view.messages
        if isinstance(it, dict) and it.get("role") == "assistant"
    ]
    for t in ("已定位", "收尾", "文档写完"):
        assert va_texts.count(t) == 1, f"视图 assistant 文本 {t!r} 出现 {va_texts.count(t)} 次：{va_texts!r}"
    v_texts = _real_user_texts(view.messages, fmt)
    assert v_texts[-1] == "第四轮：继续"
    assert v_texts.count(p1) == 1 and v_texts.count("第三轮：写文档") == 1


def test_fix1b_folding_delta_with_tool_call(tmp_path):
    """差量是 tool_call 块：宿主先追加 assistant 文本、之后才追加 function_call
    与它的结果；结果到达前事实层以悬空 tool_call 结尾是合法状态，不能被破坏。"""
    fmt = "openai_responses"
    engine = _engine(tmp_path, name="fix1d", usable_tokens=80000, reserve_tokens=1500)
    sid = "fix1d"
    p1 = "读取并总结 spec.md"
    h_a = [{"role": "user", "content": p1}, {"role": "assistant", "content": "先看文件再说。"}]
    engine.before_turn(sid, p1, [], fmt=fmt)
    engine.after_turn(sid, h_a, fmt=fmt)
    assert len(engine._store(sid).read_facts()) == 2

    # 追加 function_call item → 规范化折叠进上一条 assistant 消息 → 差量是 tool_call 块
    h_b = h_a + [{"type": "function_call", "call_id": "c9", "name": "read_file", "arguments": "{}"}]
    engine.after_turn(sid, h_b, fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == 3, f"差量应只加 1 条：{len(facts)}"
    last_blocks = facts[-1].get("content") or []
    calls = [b for b in last_blocks if isinstance(b, dict) and b.get("type") == "tool_call"]
    assert facts[-1].get("role") == "assistant" and calls, f"差量消息丢失 tool_call 块：{facts[-1]!r}"
    assert str(calls[0].get("id") or "") == "c9", "tool_call id 被改变"
    # 悬空 tool_call 结尾是合法中间状态（尚未被应答；导出后检查）
    from autocondense.formats import check_tool_pairing, from_canonical

    dangling = check_tool_pairing(from_canonical(facts, fmt), fmt)
    assert len(dangling) == 1 and "c9" in dangling[0] and "没有结果" in dangling[0], f"悬空状态异常：{dangling!r}"

    # 结果到达：旧消息 + 差量 + 结果，配对完整；重复传入幂等
    h_c = h_b + [{"type": "function_call_output", "call_id": "c9", "output": "文件内容"}]
    engine.after_turn(sid, h_c, fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == 4, f"结果应只追加 1 条：{len(facts)}"
    assert check_tool_pairing(from_canonical(facts, fmt), fmt) == [], "结果到达后配对不完整"
    engine.after_turn(sid, h_c, fmt=fmt)
    assert len(engine._store(sid).read_facts()) == 4, "重复传入同一历史不幂等"


def test_fix1b_double_folding_amend(tmp_path):
    """连续两次增补（先追加“收尾”，之后又追加“总结”）：每次差量各 1 条，文本不重复。"""
    fmt = "openai_responses"
    engine = _engine(tmp_path, name="fix1e", usable_tokens=80000, reserve_tokens=1500)
    sid = "fix1e"
    p1 = "排查 echo.py 的解析崩溃"
    engine.before_turn(sid, p1, [], fmt=fmt)
    engine.after_turn(sid, _fold_base_items(p1), fmt=fmt)
    base_len = len(engine._store(sid).read_facts())

    step1 = _fold_base_items(p1) + [{"role": "assistant", "content": "收尾"}]
    engine.after_turn(sid, step1, fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == base_len + 1
    step2 = step1 + [{"role": "assistant", "content": "总结"}]
    engine.after_turn(sid, step2, fmt=fmt)
    facts = engine._store(sid).read_facts()
    assert len(facts) == base_len + 2, f"第二次增补应再差量 1 条：{len(facts)}"
    texts = _assistant_texts(facts)
    for t in ("已定位", "收尾", "总结"):
        assert texts.count(t) == 1, f"{t!r} 出现 {texts.count(t)} 次：{texts!r}"
    assert "收尾总结" not in texts and "已定位收尾" not in texts, "折叠后的整条消息被重复入库"
    engine.after_turn(sid, step2, fmt=fmt)
    assert len(engine._store(sid).read_facts()) == base_len + 2, "重复传入不幂等"
    from autocondense.formats import check_tool_pairing, from_canonical

    for f in ALL_FMTS:
        assert check_tool_pairing(from_canonical(facts, f), f) == [], f"[{f}] 配对被破坏"


# ---------------------------------------------------------------------------
# 修复 2：提示词后面跟着宿主注入的 user 消息时不重复
# ---------------------------------------------------------------------------

def test_fix2_prompt_with_trailing_injected_user_message(tmp_path):
    """[prompt, injected] 场景：视图里用户原话恰好一次、末条 user 是提示词、
    注入消息逐字保留；下一轮回传全量历史时事实层不重复、无前缀失配。"""
    prompt = "检查 src/app.py；必须使用 pnpm。"
    injected = "【系统提醒】注意保留 logs/ 目录"
    for fmt in ALL_FMTS:
        engine = _engine(tmp_path, name=f"fix2-{fmt}")
        sid = f"fix2-{fmt}"
        hist = [_user_msg(fmt, prompt), _user_msg(fmt, injected)]
        v1 = engine.before_turn(sid, prompt, hist, fmt=fmt)
        texts = _real_user_texts(v1.messages, fmt)
        assert texts.count(prompt) == 1, f"[{fmt}] 用户原话在视图出现 {texts.count(prompt)} 次：{texts!r}"
        assert texts[-1] == prompt, f"[{fmt}] 视图末条真实 user 消息不是提示词：{texts[-1]!r}"
        assert injected in texts, f"[{fmt}] 注入消息在视图里丢失"
        # 注入消息文本逐字保留（含位置：在提示词之前）
        assert texts.index(injected) < texts.index(prompt), f"[{fmt}] 注入消息应保留在提示词之前：{texts!r}"
        assert v1.meta.get("fact_ingest") is None, f"[{fmt}] 正常轮次不应写 fact_ingest"
        facts = engine._store(sid).read_facts()
        assert _fact_user_texts(facts).count(prompt) == 1, f"[{fmt}] 事实层被追加了一份重复提示词"
        assert len(facts) == 2, f"[{fmt}] 事实层应只有宿主传入的 2 条：{len(facts)}"

        # 下一轮：宿主回传 [prompt, injected, assistant, 新提示词]
        hist2 = hist + [_assistant_msg(fmt, "好的，已检查。"), _user_msg(fmt, "再看看 src/util.py")]
        v2 = engine.before_turn(sid, "再看看 src/util.py", hist2, fmt=fmt)
        texts2 = _real_user_texts(v2.messages, fmt)
        assert texts2[-1] == "再看看 src/util.py", f"[{fmt}] 新提示词不在视图末尾：{texts2!r}"
        assert texts2.count(prompt) == 1, f"[{fmt}] 旧提示词在视图出现 {texts2.count(prompt)} 次"
        facts2 = engine._store(sid).read_facts()
        assert len(facts2) == len(hist2), f"[{fmt}] 事实层 {len(facts2)} 条 != 历史消息 {len(hist2)} 条（重复或失配）"
        assert _fact_user_texts(facts2).count(prompt) == 1, f"[{fmt}] 事实层提示词重复"
        assert v2.meta.get("fact_ingest") is None, f"[{fmt}] 出现前缀失配：{v2.meta.get('fact_ingest')}"


def test_fix2_prompt_completely_absent_still_appended(tmp_path):
    """提示词完全不在 messages 里时，维持代追加行为（事实层和视图各一份原文）。"""
    for fmt in ALL_FMTS:
        engine = _engine(tmp_path, name=f"fix2b-{fmt}")
        sid = f"fix2b-{fmt}"
        prompt = "单独的提示词：跑一遍全量回归。"
        v = engine.before_turn(sid, prompt, [], fmt=fmt)
        assert _real_user_texts(v.messages, fmt)[-1] == prompt, f"[{fmt}] 代追加提示词丢失"
        facts = engine._store(sid).read_facts()
        assert _fact_user_texts(facts).count(prompt) == 1, f"[{fmt}] 代追加提示词在事实层缺失或重复"


# ---------------------------------------------------------------------------
# 修复 3：里程碑边界不切裂 tool_call / tool_result
# ---------------------------------------------------------------------------

def _fix3_turn_steps(tag: str) -> list[tuple]:
    """一轮：user → call(tag1) → result(tag1) → assistant → reasoning → 悬空 call(pc)。"""
    return [
        ("user", f"重写解析器 {tag}"),
        ("call", f"{tag}-c1", "run_test", json.dumps({"round": 1})),
        ("result", f"{tag}-c1", "run_test", f"{tag} 第 1 轮回归输出"),
        ("assistant", "第一块完成"),
        ("reasoning", "下一步执行第 2 轮测试"),
        ("call", f"{tag}-pc", "run_test", json.dumps({"round": 2})),
    ]


def test_fix3_milestone_boundary_keeps_tool_pair(tmp_path):
    """facts 以悬空 tool_call 结尾时 after_turn + 任务板完成迁移：
    边界不得切开调用/结果；压缩后四种格式配对完整且里程碑子段仍然存在。"""
    for fmt in ALL_FMTS:
        tag = fmt[:4]
        engine = _engine(tmp_path, name=f"fix3-{fmt}")
        sid = f"fix3-{fmt}"
        board1 = [{"id": "t1", "title": "重写解析器", "status": "in_progress", "goal": "重写解析器", "next_step": "回归"}]
        steps = _fix3_turn_steps(tag)
        msgs = _render(fmt, steps)
        engine.before_turn(sid, steps[0][1], msgs[:1], task_board=board1, fmt=fmt)
        # 关键：facts 以悬空 tool_call 结尾时就调用 after_turn，且该次记录完成迁移
        engine.after_turn(
            sid,
            msgs,
            task_board=[{"id": "t1", "title": "重写解析器", "status": "done", "goal": "", "next_step": ""}],
            fmt=fmt,
        )
        milestones = engine._store(sid).load_session().get("milestones") or []
        assert milestones, f"[{fmt}] 里程碑没有被记录"
        # 下一轮宿主补上结果，水位触发压缩
        steps2 = steps + [("result", f"{tag}-pc", "run_test", f"{tag}-pc 的回归输出结果")]
        msgs2 = _render(fmt, steps2)
        view = engine.before_turn(sid, "", msgs2, usage={"context_tokens": 9000}, fmt=fmt)
        # R9：视图里不允许出现孤立调用/孤立结果
        issues = check_tool_pairing(view.messages, fmt)
        assert issues == [], f"[{fmt}] 视图工具配对被破坏：{issues}"
        # 里程碑子段仍然存在（边界没有被整体丢弃）
        assert view.meta["segments"] >= 2, f"[{fmt}] 里程碑子段丢失：segments={view.meta['segments']}"
        # 每个事实层子段也不允许以孤立 tool_result 开头
        facts = engine._store(sid).read_facts()
        from autocondense.segmenter import segments_from_facts

        segs = segments_from_facts(facts, boundaries=[m["seq"] for m in milestones])
        assert len(segs) >= 2, f"[{fmt}] 事实层切分丢失里程碑子段：{[s['seg_id'] for s in segs]}"
        for seg in segs:
            first = seg["messages"][0]
            blocks = first.get("content", []) or []
            is_pure_result = first.get("role") == "tool" or all(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks
            )
            assert not is_pure_result, f"[{fmt}] 子段 {seg['seg_id']} 以孤立 tool_result 开头"


def _render(fmt: str, steps: list[tuple]) -> list[dict]:
    """把步骤列表渲染成对应格式的消息（user/assistant/reasoning/call/result）。"""
    out: list[dict] = []
    for i, step in enumerate(steps):
        kind = step[0]
        if kind == "user":
            out.append(_user_msg(fmt, step[1]))
        elif kind == "assistant":
            out.append(_assistant_msg(fmt, step[1]))
        elif kind == "reasoning":
            if fmt == "openai":
                out.append({"role": "assistant", "content": None, "reasoning_content": step[1]})
            elif fmt == "anthropic":
                out.append({"role": "assistant", "content": [{"type": "thinking", "thinking": step[1], "signature": f"sig-{i:02d}"}]})
            elif fmt == "gemini":
                out.append({"role": "model", "parts": [{"thought": True, "text": step[1], "thoughtSignature": f"sig-{i:02d}"}]})
            else:
                out.append({"type": "reasoning", "summary": [{"type": "summary_text", "text": step[1]}], "encrypted_content": f"enc-{i:02d}"})
        elif kind == "call":
            _, cid, name, args_json = step
            if fmt == "openai":
                out.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args_json}}],
                    }
                )
            elif fmt == "anthropic":
                out.append({"role": "assistant", "content": [{"type": "tool_use", "id": cid, "name": name, "input": json.loads(args_json)}]})
            elif fmt == "gemini":
                out.append({"role": "model", "parts": [{"functionCall": {"id": cid, "name": name, "args": json.loads(args_json)}}]})
            else:
                out.append({"type": "function_call", "id": f"item-{cid}", "call_id": cid, "name": name, "arguments": args_json})
        elif kind == "result":
            _, cid, name, content = step
            if fmt == "openai":
                out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
            elif fmt == "anthropic":
                out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid, "content": content}]})
            elif fmt == "gemini":
                out.append({"role": "user", "parts": [{"functionResponse": {"id": cid, "name": name, "response": {"content": content}}}]})
            else:
                out.append({"type": "function_call_output", "call_id": cid, "output": content})
        else:
            raise ValueError(kind)
    return out


def test_fix3_split_preamble_snap_boundary_between_call_and_result():
    """split_preamble 对落在调用与结果之间的边界做吸附；无处吸附时跳过。"""
    from autocondense.segmenter import segments_from_facts

    facts = [
        {"role": "user", "content": [{"type": "text", "text": "开干"}]},
        {"role": "assistant", "content": [{"type": "tool_call", "id": "c1", "name": "t", "arguments": {}}]},
        {"role": "tool", "content": [{"type": "tool_result", "tool_call_id": "c1", "name": "t", "content": "ok", "is_error": False}]},
        {"role": "assistant", "content": [{"type": "text", "text": "小结"}]},
    ]
    # 边界 2 正好落在 call(1) 与 result(2) 之间 → 吸附到 result 之后（3）
    segs = segments_from_facts(facts, boundaries=[2])
    assert [s["seg_id"] for s in segs] == ["s001", "s001.2"]
    assert segs[0]["end_seq"] == 3, f"边界应吸附到 result 之后：end_seq={segs[0]['end_seq']}"
    for seg in segs:
        first = seg["messages"][0]
        assert first.get("role") != "tool", f"子段 {seg['seg_id']} 以孤立 tool_result 开头"
    # 结果不在切分范围内（悬空调用无结果）→ 边界跳过，不产生子段
    facts_pending = facts[:2]
    segs2 = segments_from_facts(facts_pending, boundaries=[2])
    assert len(segs2) == 1, "无法合法放置的边界应被跳过"


# ---------------------------------------------------------------------------
# 修复 4：noop 轮次 meta 的 task_event / active_task 用本轮识别结果刷新
# ---------------------------------------------------------------------------

def test_fix4_noop_round_refreshes_task_event(tmp_path):
    """cancel 之后说“继续刚才的任务”，在 noop 轮次里 meta.task_event == "resume"。"""
    cfg_over = dict(usable_tokens=3000, soft_threshold=0.65, reserve_tokens=20, tail_turns=5)
    engine = _engine(tmp_path, name="fix4", **cfg_over)
    sid = "fix4"
    board = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    p1 = "修复登录 bug：请检查 src/login.py。"
    msgs = [_user_msg("openai", p1)]
    engine.before_turn(sid, p1, msgs, task_board=board)
    msgs.append({"role": "assistant", "content": "处理中。"})
    engine.after_turn(sid, msgs, task_board=board)
    p2 = "不做了，取消吧。"
    msgs.append(_user_msg("openai", p2))
    v2 = engine.before_turn(sid, p2, msgs, task_board=board)
    assert v2.meta["task_event"] == "cancel"
    msgs.append({"role": "assistant", "content": "好的，已取消。"})
    engine.after_turn(sid, msgs, task_board=board)
    # 宿主先把新提示词并进历史回传（事实层已包含），再 before_turn → noop 轮
    p3 = "回到刚才修复登录 bug 的任务，继续做。"
    msgs.append(_user_msg("openai", p3))
    engine.after_turn(sid, msgs, task_board=board)
    v3 = engine.before_turn(sid, p3, msgs, task_board=board, usage={"context_tokens": 2000})
    assert v3.meta["task_event"] == "resume", f"noop 轮 meta.task_event 应为本轮识别结果 resume：{v3.meta['task_event']}"
    assert v3.meta["active_task"] is not None and v3.meta["active_task"]["title"] == "修复登录 bug"


# ---------------------------------------------------------------------------
# 修复 5：前缀失配可见
# ---------------------------------------------------------------------------

def test_fix5_prefix_mismatch_visible_in_meta(tmp_path):
    """宿主历史与事实层前缀失配时 meta.fact_ingest 记录失配诊断；策略不变（只追加）。"""
    engine = _engine(tmp_path, name="fix5")
    sid = "fix5"
    p1 = "初始提示词：检查 conf/a.yaml。"
    hist1 = [_user_msg("openai", p1), {"role": "assistant", "content": "完成。"}]
    engine.before_turn(sid, p1, hist1)
    engine.after_turn(sid, hist1)
    facts_before = engine._store(sid).read_facts()
    assert len(facts_before) == 2

    # 宿主中途改了第一条消息（违反只追加）：检测到失配并可见；事实层不缩短
    changed = [_user_msg("openai", "被宿主改写的初始提示词"), {"role": "assistant", "content": "完成。"}, _user_msg("openai", "后续新消息")]
    v = engine.before_turn(sid, "", changed)
    info = v.meta.get("fact_ingest")
    assert isinstance(info, dict) and info.get("status") == "prefix_mismatch", f"应写 prefix_mismatch：{info!r}"
    assert info["first_diff_seq"] == 0
    assert info["incoming"] == len(changed)
    assert info["existing"] == 2
    facts = engine._store(sid).read_facts()
    assert len(facts) == 5, f"永不缩短策略被改变：{len(facts)}"
    assert message_text(facts[0]) == p1, "旧事实被改写"


def test_fix5_prompt_forced_after_mismatch(tmp_path):
    """提示词被“永不缩短”分支挡掉时强制追加，并写 prompt_forced_after_mismatch。"""
    engine = _engine(tmp_path, name="fix5b")
    sid = "fix5b"
    p1 = "第一轮提示词 ALPHA。"
    hist1 = [_user_msg("openai", p1), {"role": "assistant", "content": "好。"}]
    engine.before_turn(sid, p1, hist1)
    engine.after_turn(sid, hist1)
    # 宿主回传变短的历史（前缀完全匹配 → 无新事实可追加），换一个全新提示词
    p2 = "第二轮全新提示词 BETA。"
    v = engine.before_turn(sid, p2, hist1[:1])
    info = v.meta.get("fact_ingest")
    assert isinstance(info, dict) and info.get("status") == "prompt_forced_after_mismatch", f"应强制追加提示词：{info!r}"
    facts = engine._store(sid).read_facts()
    assert facts[-1].get("role") == "user" and message_text(facts[-1]) == p2, "提示词没有被强制追加进事实层"
    assert _real_user_texts(v.messages, "openai")[-1] == p2, "提示词没有出现在视图末尾"
    # 只追加：旧事实原样保留
    assert message_text(facts[0]) == p1 and len(facts) == 3
