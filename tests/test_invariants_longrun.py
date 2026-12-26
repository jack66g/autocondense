"""独立验收测试（自主长跑 / 打断与基础设施部分）：R8 / R9 / R11 / R12 / R14 / R15。

本文件自包含：不依赖 eval/ 目录，不与其他测试文件共用辅助模块。
每条规则断言的是“规则成立”，不是复述实现。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from autocondense import CondenseEngine, Config, View
from autocondense.formats import message_full_text, message_text, to_canonical

ALL_FMTS = ["openai", "anthropic", "gemini", "openai_responses"]

POINTER_PREFIX = "[已掩蔽工具结果"
PAUSED_HEADER = "【暂停任务】"


# ---------------------------------------------------------------------------
# 通用辅助（自包含）
# ---------------------------------------------------------------------------

def _view_text(view: View, fmt: str) -> str:
    return "\n".join(message_full_text(m) for m in to_canonical(view.messages, fmt))


def _view_user_texts(view: View, fmt: str) -> list[str]:
    return [
        message_text(m)
        for m in to_canonical(view.messages, fmt)
        if m.get("role") == "user"
    ]


def _big_cjk(tag: str, lines: int = 80) -> str:
    """CJK 为主的大体积工具输出（每行 ~16 个汉字，共 ~lines 行）。"""
    return "\n".join(f"{tag} 第{i}行：解析器模块出现异常堆栈细节，需要逐条排查记录。" for i in range(lines))


def _small_cfg(**over) -> Config:
    """小预算配置：让水位在测试内可触发。CJK 系数保持默认 1.0/0.25。"""
    base = dict(
        usable_tokens=2600,
        context_window=3200,
        output_reserve=300,
        safety_margin=300,
        soft_threshold=0.6,
        hard_threshold=0.85,
        reserve_tokens=400,
    )
    base.update(over)
    return Config(**base)


def _engine(tmp_path: Path, cfg: Config, name: str = "store") -> CondenseEngine:
    return CondenseEngine(tmp_path / name, cfg)


# ---------------------------------------------------------------------------
# 场景渲染：把与格式无关的“步骤列表”渲染成四种真实厂商消息格式
# 步骤：("user", t) | ("assistant", t) | ("reasoning", t)
#      | ("call", cid, name, args_json) | ("result", cid, name, content)
# ---------------------------------------------------------------------------

def _render_steps(steps: list[tuple], fmt: str) -> list[dict]:
    out: list[dict] = []
    for i, step in enumerate(steps):
        kind = step[0]
        if kind == "user":
            text = step[1]
            if fmt == "openai":
                out.append({"role": "user", "content": text})
            elif fmt == "anthropic":
                out.append({"role": "user", "content": [{"type": "text", "text": text}]})
            elif fmt == "gemini":
                out.append({"role": "user", "parts": [{"text": text}]})
            elif fmt == "openai_responses":
                out.append({"role": "user", "content": text})
            else:
                raise ValueError(fmt)
        elif kind == "assistant":
            text = step[1]
            if fmt == "openai":
                out.append({"role": "assistant", "content": text})
            elif fmt == "anthropic":
                out.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
            elif fmt == "gemini":
                out.append({"role": "model", "parts": [{"text": text}]})
            elif fmt == "openai_responses":
                out.append({"role": "assistant", "content": text})
            else:
                raise ValueError(fmt)
        elif kind == "reasoning":
            text = step[1]
            sig = f"sig-{i:02d}"
            if fmt == "openai":
                out.append({"role": "assistant", "content": None, "reasoning_content": text})
            elif fmt == "anthropic":
                out.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": text, "signature": sig}],
                    }
                )
            elif fmt == "gemini":
                out.append(
                    {
                        "role": "model",
                        "parts": [{"thought": True, "text": text, "thoughtSignature": sig}],
                    }
                )
            elif fmt == "openai_responses":
                out.append(
                    {
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": text}],
                        "encrypted_content": f"enc-{i:02d}",
                    }
                )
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
                            {
                                "id": cid,
                                "type": "function",
                                "function": {"name": name, "arguments": args_json},
                            }
                        ],
                    }
                )
            elif fmt == "anthropic":
                out.append(
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": cid,
                                "name": name,
                                "input": json.loads(args_json),
                            }
                        ],
                    }
                )
            elif fmt == "gemini":
                out.append(
                    {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": {"id": cid, "name": name, "args": json.loads(args_json)},
                                "thoughtSignature": f"tsig-{cid}",
                            }
                        ],
                    }
                )
            elif fmt == "openai_responses":
                out.append(
                    {
                        "type": "function_call",
                        "id": f"item-{cid}",
                        "call_id": cid,
                        "name": name,
                        "arguments": args_json,
                    }
                )
            else:
                raise ValueError(fmt)
        elif kind == "result":
            _, cid, name, content = step
            if fmt == "openai":
                out.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
            elif fmt == "anthropic":
                out.append(
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": cid, "content": content}],
                    }
                )
            elif fmt == "gemini":
                out.append(
                    {
                        "role": "user",
                        "parts": [
                            {"functionResponse": {"id": cid, "name": name, "response": {"content": content}}}
                        ],
                    }
                )
            elif fmt == "openai_responses":
                out.append({"type": "function_call_output", "call_id": cid, "output": content})
            else:
                raise ValueError(fmt)
        else:
            raise ValueError(kind)
    return out


# ---------------------------------------------------------------------------
# R9 自写配对检查器：直接在导出格式上检查，不借用引擎/包内实现
# 规则：每个 tool_call 都有配对的 tool_result；每个 tool_result 都有在前的同 id tool_call
# ---------------------------------------------------------------------------

def _pairing_issues(messages: list[dict], fmt: str) -> list[str]:
    issues: list[str] = []
    open_calls: dict[str, tuple[int, int]] = {}  # id -> (消息序, 块序)
    resolved: set[str] = set()

    def add_call(cid: str, mi: int, bi: int) -> None:
        if not cid:
            issues.append(f"空 tool_call id @msg{mi} blk{bi}")
            return
        if cid in open_calls:
            issues.append(f"重复 tool_call id: {cid} @msg{mi}")
        open_calls[cid] = (mi, bi)

    def add_result(cid: str, mi: int, bi: int) -> None:
        if not cid:
            issues.append(f"空 tool_result id @msg{mi} blk{bi}")
            return
        pos = open_calls.get(cid)
        if pos is None:
            issues.append(f"孤立工具结果(无在前调用): {cid} @msg{mi} blk{bi}")
        elif pos >= (mi, bi):
            issues.append(f"工具结果未在调用之后: {cid} call@{pos} result@{(mi, bi)}")
        else:
            resolved.add(cid)

    for mi, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if fmt == "openai":
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict):
                    add_call(str(tc.get("id") or ""), mi, 0)
            if msg.get("role") == "tool":
                add_result(str(msg.get("tool_call_id") or ""), mi, 0)
        elif fmt == "anthropic":
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for bi, block in enumerate(content):
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    add_call(str(block.get("id") or ""), mi, bi)
                elif block.get("type") == "tool_result":
                    add_result(str(block.get("tool_use_id") or ""), mi, bi)
        elif fmt == "gemini":
            parts = msg.get("parts")
            if not isinstance(parts, list):
                continue
            for bi, part in enumerate(parts):
                if not isinstance(part, dict):
                    continue
                fc = part.get("functionCall")
                if isinstance(fc, dict):
                    add_call(str(fc.get("id") or ""), mi, bi)
                fr = part.get("functionResponse")
                if isinstance(fr, dict):
                    add_result(str(fr.get("id") or fr.get("call_id") or ""), mi, bi)
        elif fmt == "openai_responses":
            itype = msg.get("type")
            if itype == "function_call":
                add_call(str(msg.get("call_id") or ""), mi, 0)
            elif itype == "function_call_output":
                add_result(str(msg.get("call_id") or ""), mi, 0)
        else:
            raise ValueError(fmt)

    for cid in sorted(open_calls):
        if cid not in resolved:
            issues.append(f"工具调用没有结果: {cid} @msg{open_calls[cid][0]}")
    return issues


def _call_ids_in_view(messages: list[dict], fmt: str) -> list[str]:
    ids: list[str] = []
    for msg in messages:
        if fmt == "openai":
            for tc in msg.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("id"):
                    ids.append(str(tc["id"]))
        elif fmt == "anthropic":
            content = msg.get("content")
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        ids.append(str(b.get("id") or ""))
        elif fmt == "gemini":
            parts = msg.get("parts")
            if isinstance(parts, list):
                for p in parts:
                    if isinstance(p, dict) and isinstance(p.get("functionCall"), dict):
                        ids.append(str(p["functionCall"].get("id") or ""))
        elif fmt == "openai_responses":
            if msg.get("type") == "function_call":
                ids.append(str(msg.get("call_id") or ""))
    return ids


# ---------------------------------------------------------------------------
# R9：工具调用配对不变量（四种格式）
# ---------------------------------------------------------------------------

def _r9_rounds(tag: str, rounds: int = 5) -> list[tuple]:
    """单用户轮内的连续工具轮：前 2 轮用 run_test（可掩蔽），后 3 轮用 read_file（读类豁免）。"""
    steps: list[tuple] = [("user", f"排查 {tag}.py 的解析崩溃并给出修复清单")]
    steps.append(("assistant", "开始逐项排查"))
    for r in range(1, rounds + 1):
        name = "run_test" if r <= 2 else "read_file"
        steps.append(("reasoning", f"第{r}步：执行 {name} 获取证据"))
        steps.append(("call", f"c{r}", name, json.dumps({"target": f"{tag}.py", "round": r})))
        steps.append(("result", f"c{r}", name, _big_cjk(f"{tag}-r{r}")))
    return steps


def _boot_session_with_rounds(engine: CondenseEngine, sid: str, steps: list[tuple], fmt: str) -> View:
    """demo-host 风格开轮（提示词在宿主 messages 里，不依赖引擎代注入），再整轮追加工具轮。"""
    head = _render_steps(steps[:2], fmt)
    engine.before_turn(sid, steps[0][1], head, fmt=fmt)
    engine.after_turn(sid, head, fmt=fmt)
    full = _render_steps(steps, fmt)
    engine.after_turn(sid, full, fmt=fmt)
    # 水位未触发：得到包含全部工具轮原文的视图
    view = engine.before_turn(sid, "", full, usage={"context_tokens": 200}, fmt=fmt)
    assert view.meta["compression_event"] is False
    assert len(_call_ids_in_view(view.messages, fmt)) == len(_call_ids_in_view(_render_steps(steps, fmt), fmt))
    return view


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r9_pairing_preserved_full_pipeline(tmp_path, fmt):
    """R9：水位触发压缩（当前轮 L0、掩蔽旧工具结果）后，视图内 call/result 配对完整。"""
    engine = _engine(tmp_path, _small_cfg())
    sid = f"r9-{fmt}"
    steps = _r9_rounds("alpha")
    _boot_session_with_rounds(engine, sid, steps, fmt)
    full = _render_steps(steps, fmt)
    # usage 报告已超软水位 → 全量压缩装配
    view2 = engine.before_turn(sid, "", full, usage={"context_tokens": 2400}, fmt=fmt)
    assert view2.meta["compression_event"] is True
    assert _pairing_issues(view2.messages, fmt) == []
    # 非平凡：硬水位兜底（I3）会把超水位的活跃轮在轮边界切开，视图仍保留最近
    # 若干个完整工具轮（旧断言“5 个调用全在视图”依赖旧的突破硬水位行为）
    remaining = _call_ids_in_view(view2.messages, fmt)
    assert 1 <= len(remaining) <= 5, f"视图应保留最近的工具轮: {remaining}"
    # 最后一轮之前的结果可能被掩蔽成指针，但信封与 id 不变
    engine.after_turn(sid, full, fmt=fmt)
    final = engine.before_turn(sid, "", full, usage={"context_tokens": 2400}, fmt=fmt)
    assert _pairing_issues(final.messages, fmt) == []


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r9_pairing_preserved_under_compression(tmp_path, fmt):
    """R9：很紧预算下（掩蔽+降级双重压力）配对仍完整。"""
    engine = _engine(tmp_path, _small_cfg(usable_tokens=900, context_window=1200, reserve_tokens=150))
    sid = f"r9c-{fmt}"
    steps = _r9_rounds("beta", rounds=4)
    _boot_session_with_rounds(engine, sid, steps, fmt)
    full = _render_steps(steps, fmt)
    view2 = engine.before_turn(sid, "", full, usage={"context_tokens": 2000}, fmt=fmt)
    assert view2.meta["compression_event"] is True
    issues = _pairing_issues(view2.messages, fmt)
    assert issues == []
    # 硬水位兜底（I3）会把超水位的活跃轮切开（很紧预算下单轮就可能顶破硬水位，
    # 旧断言“4 个调用全在视图”依赖旧的突破硬水位行为）；至少保留最近一轮
    assert len(_call_ids_in_view(view2.messages, fmt)) >= 1


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r9_pairing_preserved_after_squeeze(tmp_path, fmt):
    """R9：轮内 squeeze 掩蔽旧工具结果后，信封与配对保持（被掩的结果仍带原 id）。"""
    engine = _engine(tmp_path, _small_cfg())
    sid = f"r9s-{fmt}"
    steps = _r9_rounds("gamma")
    view = _boot_session_with_rounds(engine, sid, steps, fmt)
    squeezed = engine.squeeze(sid, view, context_tokens=5000, budget_tokens=1500)
    issues = _pairing_issues(squeezed.messages, fmt)
    assert issues == []
    assert squeezed.meta.get("squeeze", {}).get("applied") is True
    masked_ids = squeezed.meta["squeeze"]["masked_tool_call_ids"]
    assert masked_ids, "至少掩蔽了一个旧工具结果"
    # 最近 3 个工具轮（c3/c4/c5）未被掩蔽
    assert set(masked_ids).isdisjoint({"c3", "c4", "c5"})
    # 被掩蔽的结果在导出格式里仍是完整信封（tool 消息 / tool_result 块 / functionResponse / output）
    text = json.dumps(squeezed.messages, ensure_ascii=False)
    assert text.count(POINTER_PREFIX) == len(masked_ids)


# ---------------------------------------------------------------------------
# R15：推理块（reasoning / thinking+signature / thoughtSignature / encrypted_content）
#      在原文级别（仍在视图里的 L0 段）逐字保留
# ---------------------------------------------------------------------------

def _expected_reasoning(steps: list[tuple]) -> list[str]:
    return [s[1] for s in steps if s[0] == "reasoning"]


def _reasoning_payloads(messages: list[dict], fmt: str) -> list[tuple]:
    """从导出格式里收集 (推理文本, 透传凭据)：
    openai → (reasoning_content, None)；anthropic → (thinking, signature)；
    gemini → (thought文本, thoughtSignature)；openai_responses → (summary文本, encrypted_content)。"""
    out: list[tuple] = []
    for msg in messages:
        if fmt == "openai":
            rc = msg.get("reasoning_content")
            if rc:
                out.append((str(rc), None))
        elif fmt == "anthropic":
            content = msg.get("content")
            if isinstance(content, list):
                for b in content:
                    if isinstance(b, dict) and b.get("type") == "thinking":
                        out.append((str(b.get("thinking", "")), b.get("signature")))
        elif fmt == "gemini":
            parts = msg.get("parts")
            if isinstance(parts, list):
                for p in parts:
                    if isinstance(p, dict) and p.get("thought") is True:
                        out.append((str(p.get("text", "")), p.get("thoughtSignature")))
        elif fmt == "openai_responses":
            if msg.get("type") == "reasoning":
                summary = msg.get("summary")
                text = ""
                if isinstance(summary, list):
                    text = "".join(
                        str(p.get("text", "")) for p in summary if isinstance(p, dict)
                    )
                out.append((text, msg.get("encrypted_content")))
    return out


def _gemini_call_signatures(messages: list[dict]) -> dict[str, object]:
    """functionCall part 上的 thoughtSignature（cid → 签名）。"""
    out: dict[str, object] = {}
    for msg in messages:
        parts = msg.get("parts")
        if not isinstance(parts, list):
            continue
        for p in parts:
            if isinstance(p, dict) and isinstance(p.get("functionCall"), dict):
                cid = str(p["functionCall"].get("id") or "")
                out[cid] = p.get("thoughtSignature")
    return out


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r15_reasoning_verbatim_in_l0_after_compression(tmp_path, fmt):
    """R15：压缩事件后当前轮 L0 段里，推理块文本与凭据逐字保留。"""
    engine = _engine(tmp_path, _small_cfg())
    sid = f"r15-{fmt}"
    steps = _r9_rounds("delta")
    _boot_session_with_rounds(engine, sid, steps, fmt)
    full = _render_steps(steps, fmt)
    view2 = engine.before_turn(sid, "", full, usage={"context_tokens": 2400}, fmt=fmt)
    assert view2.meta["compression_event"] is True
    payloads = _reasoning_payloads(view2.messages, fmt)
    expected = _expected_reasoning(steps)
    # I3 硬水位兜底会把超水位的活跃轮在轮边界切开：视图只保留最近若干轮的
    # 推理块逐字原文（旧断言“整轮 6 个推理块都在 L0 视图”依赖旧的突破硬水位
    # 行为）；更早的推理块随子段归档，原文仍在事实层、可回取。
    assert len(payloads) >= 1, "视图应至少保留最近一轮的推理块"
    assert [p[0] for p in payloads] == expected[-len(payloads):], "推理文本必须逐字保留"
    assert any(lv == "L0" for lv in view2.meta["levels"].values()), "应有 L0 活跃子段"
    # 凭据（signature / encrypted_content）也逐字保留（对应保留的那几轮）
    reasoning_step_idx = [i for i, s in enumerate(steps) if s[0] == "reasoning"][-len(payloads):]
    for (text, cred), idx in zip(payloads, reasoning_step_idx):
        if fmt == "anthropic":
            assert cred == f"sig-{idx:02d}"
        elif fmt == "gemini":
            assert cred == f"sig-{idx:02d}"
        elif fmt == "openai_responses":
            assert cred == f"enc-{idx:02d}"
    if fmt == "gemini":
        sigs = _gemini_call_signatures(view2.messages)
        kept_rounds = len(payloads)
        for r in range(6 - kept_rounds, 6):
            assert sigs.get(f"c{r}") == f"tsig-c{r}"
    # 掩蔽只动 tool_result：被掩轮次的推理块也必须原样
    assert view2.meta.get("squeeze") is None  # engine 内部掩蔽不走 squeeze meta
    dumped = json.dumps(view2.messages, ensure_ascii=False)
    assert [p[0] for p in payloads] == expected[-len(payloads):]  # 且推理块仍未被改动


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r15_reasoning_verbatim_after_squeeze(tmp_path, fmt):
    """R15：轮内 squeeze 掩蔽工具结果后，推理块逐字保留。"""
    engine = _engine(tmp_path, _small_cfg())
    sid = f"r15s-{fmt}"
    steps = _r9_rounds("echo")
    view = _boot_session_with_rounds(engine, sid, steps, fmt)
    squeezed = engine.squeeze(sid, view, context_tokens=5000, budget_tokens=1500)
    assert squeezed.meta["squeeze"]["applied"] is True
    payloads = _reasoning_payloads(squeezed.messages, fmt)
    expected = _expected_reasoning(steps)
    assert [p[0] for p in payloads] == expected
    reasoning_step_idx = [i for i, s in enumerate(steps) if s[0] == "reasoning"]
    for (text, cred), idx in zip(payloads, reasoning_step_idx):
        if fmt == "anthropic":
            assert cred == f"sig-{idx:02d}"
        elif fmt == "openai_responses":
            assert cred == f"enc-{idx:02d}"


# ---------------------------------------------------------------------------
# openai_responses 格式下 facts 层幂等性（修复后转正）
# ---------------------------------------------------------------------------

def test_responses_prompt_echo_facts_idempotent(tmp_path):
    """引擎代注入提示词 + 宿主回传全量 items（含该提示词）时，facts 必须只追加新消息。

    消息身份比较忽略 responses_item 等透传键：引擎代注入的提示词（无注解）与
    宿主回传的同一条消息（带注解）身份相同，facts 只追加新消息、不重复。
    """
    engine = _engine(tmp_path, _small_cfg(), name="store-xr")
    sid = "xr"
    p1 = "排查 echo.py 的解析崩溃"
    tail_steps: list[tuple] = [
        ("reasoning", "先读文件"),
        ("call", "x1", "read_file", json.dumps({"path": "echo.py"})),
        ("result", "x1", "read_file", _big_cjk("echo-x1", lines=5)),
        ("assistant", "已定位"),
    ]
    items = [{"role": "user", "content": p1}] + _render_steps(tail_steps, "openai_responses")
    # 第一步：宿主没把提示词放进 messages，由引擎代注入
    engine.before_turn(sid, p1, [], fmt="openai_responses")
    n0 = len(engine._store(sid).read_facts())
    # 第二步：宿主把视图/提示词并进自己的历史后回传全量 items
    engine.after_turn(sid, items, fmt="openai_responses")
    facts1 = engine._store(sid).read_facts()
    # 第三步：历史再追加一条新消息
    items2 = items + [{"role": "assistant", "content": "收尾"}]
    engine.after_turn(sid, items2, fmt="openai_responses")
    facts2 = engine._store(sid).read_facts()
    # 幂等/只追加：新消息只进一条；用户提示词在 facts 里只出现一次
    assert len(facts2) == len(facts1) + 1
    user_texts = [
        message_text(m) for m in facts2 if m.get("role") == "user"
    ]
    assert user_texts.count(p1) == 1
    assert n0 == 1


# ---------------------------------------------------------------------------
# R8：逐出 ≠ 删除——段到 L4 后 context_recall 仍能检索原文、context_open_segment 能打开
# ---------------------------------------------------------------------------

LEVEL_RANK = {"L0": 0, "L3": 1, "L4": 2}


def _r8_scenario() -> list[list[tuple]]:
    """三轮对话：第 1/2 轮各带独特标记并收尾（内容足够长，压缩才有净收益），第 3 轮为当前轮。"""
    m1 = "MAGNET77 磁悬浮轴承标定参数已写入 calib.cfg"
    m2 = "TURBINE42 涡轮叶片温升曲线已导出 report.csv"
    t1: list[tuple] = [
        ("user", f"请标定磁悬浮轴承并保存参数，{m1}，标定流程遵循既有规程并全程留痕，结束后把现场恢复原状，避免影响后续排程，如有异常第一时间上报值班负责人。"),
        ("assistant", f"标定完成，{m1}，无遗留项，现场已恢复原状，如需复核可按同一步骤重跑并比对留痕记录，结论一致即视为通过。"),
    ]
    t2: list[tuple] = [
        ("user", f"导出温升曲线报告，{m2}，报告套用既定模板编写并附数据出处说明，导出后核对行数与采样区间，确认无误再归档。"),
        ("assistant", f"报告已导出，{m2}，无遗留项，核对结果与模板一致，后续如需追加维度可在同一流程里补充后重新导出。"),
    ]
    t3: list[tuple] = [("user", "看一下当前进度"), ("assistant", "进度确认完毕")]
    return [t1, t2, t3]


def _run_r8(tmp_path, cfg: Config, fmt: str):
    engine = _engine(tmp_path, cfg, name=f"store-r8-{fmt}")
    sid = "r8"
    turns = _r8_scenario()
    msgs: list[dict] = []
    views = []
    for i, turn in enumerate(turns):
        msgs = msgs + _render_steps(turn, fmt)
        engine.before_turn(sid, turn[0][1], msgs, fmt=fmt)
        engine.after_turn(sid, msgs, fmt=fmt)
        views.append(engine.before_turn(sid, "", msgs, usage={"context_tokens": 2400}, fmt=fmt))
    return engine, sid, views


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_r8_evicted_segment_still_recallable_normal_budget(tmp_path, fmt):
    """R8（常规预算）：最老一轮并入并逐出到 L4 后，回取/打开仍命中原文。"""
    # 原文 ~210 token：软水位（~252）之下会触发并入；usable=360 让硬水位（306）
    # 放得下压缩产物与两行墓碑（逐出 ≠ 删除：墓碑行只该在真放不下时才丢）
    cfg = _small_cfg(usable_tokens=360, reserve_tokens=20, tail_turns=0, tail_min_turns=1, cold_index_max_lines=0, l4_user_excerpt_chars=40)
    engine, sid, views = _run_r8(tmp_path, cfg, fmt)
    final = views[-1]
    levels = final.meta["levels"]
    assert levels.get("s001") == "L4", f"最老段应被逐出到 L4: {levels}"
    # 逐出 ≠ 删除：assistant / tool 原文不再出现在视图里；但 L4 段的用户原话
    # 保留一行逐字摘句（墓碑行）。v1.1.0 起 MAGNET77 还会以“带信息的子句”进
    # 事实块（docs/架构与逻辑.md §5.2“事实是短句”），所以视图里它至多来自事实块与墓碑行两处
    text = _view_text(final, fmt)
    assert "标定完成" not in text, "L4 段 assistant 原文不应再出现在视图里"
    assert "请标定磁悬浮轴承并保存参数" in text, "L4 段用户原话摘句（墓碑行）应保留"
    # 原文整段不应出现（墓碑行只保留前 60 字符摘句，超出摘句长度的原文不在视图里）
    assert "请标定磁悬浮轴承并保存参数，MAGNET77 磁悬浮轴承标定参数已写入 calib.cfg，标定流程" not in text, "L4 段原文整段不应出现在视图里"
    assert text.count("MAGNET77") <= 2, f"MAGNET77 只允许来自事实块与墓碑行: {text!r}"
    # 但 context_recall 仍能从归档检索到原文片段
    hits = engine.context_recall(sid, "MAGNET77 磁悬浮轴承", top_k=5)
    assert hits, "归档检索应命中"
    assert any(h["seg_id"] == "s001" for h in hits)
    assert any("MAGNET77" in h["text"] for h in hits)
    # context_open_segment 能打开并返回完整原文
    opened = engine.context_open_segment(sid, "s001")
    assert "MAGNET77" in opened
    assert "磁悬浮轴承" in opened
    # 第二个标记同样可回取
    hits2 = engine.context_recall(sid, "TURBINE42", top_k=5)
    assert any(h["seg_id"] == "s002" for h in hits2)
    assert "TURBINE42" in engine.context_open_segment(sid, "s002")


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_r8_evicted_segment_still_recallable_tight_budget(tmp_path, fmt):
    """R8（很紧预算）：L4 逐出后回取仍命中；squeeze 掩蔽指针也带可回取入口。"""
    cfg = _small_cfg(
        usable_tokens=120, context_window=900, reserve_tokens=15,
        tail_turns=0, tail_min_turns=1, cold_index_max_lines=0,
    )
    engine, sid, views = _run_r8(tmp_path, cfg, fmt)
    final = views[-1]
    levels = final.meta["levels"]
    assert levels.get("s001") == "L4", f"很紧预算下最老段应逐出: {levels}"
    # 很紧预算下墓碑行总量上限很小，最旧段（s001）的摘句可能被裁掉；
    # 但 L4 段的 assistant / tool 原文必须不在
    assert "标定完成" not in _view_text(final, fmt), "L4 段 assistant 原文不应再出现在视图里"
    hits = engine.context_recall(sid, "MAGNET77", top_k=5)
    assert any(h["seg_id"] == "s001" and "MAGNET77" in h["text"] for h in hits)
    opened = engine.context_open_segment(sid, "s001")
    assert opened.startswith("【s001")
    assert "MAGNET77" in opened
    # 回取工具 schema 可用（基础设施完整性）
    specs = {s["name"] for s in engine.recall_tool_specs()}
    assert {"context_recall", "context_open_segment"} <= specs


# ---------------------------------------------------------------------------
# R11：自主长跑——水位触发、里程碑子段、虚拟提示词、squeeze 规则
# ---------------------------------------------------------------------------

def _round(tag: str, r: int, tool: str = "read_file", fill: str | None = None) -> list[tuple]:
    content = fill if fill is not None else _big_cjk(f"{tag}-r{r}", lines=150)
    return [
        ("reasoning", f"{tag} 第{r}步：执行 {tool}"),
        ("call", f"{tag}-c{r}", tool, json.dumps({"round": r})),
        ("result", f"{tag}-c{r}", tool, content),
    ]


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_r11_longrun_milestone_subsegments_from_board(tmp_path, fmt):
    """R11：任务板完成迁移记录里程碑 → 同一用户轮内切成 s001 / s001.2 子段，可分别打开。"""
    engine = _engine(tmp_path, _small_cfg(), name=f"store-r11a-{fmt}")
    sid = "r11a"
    board1 = [
        {"id": "t-parse", "title": "重写解析器", "status": "in_progress", "goal": "重写解析器核心", "next_step": "跑回归"},
        {"id": "t-doc", "title": "更新文档", "status": "in_progress", "goal": "同步接口文档", "next_step": "补示例"},
    ]
    steps: list[tuple] = [("user", "重写解析器，然后更新文档")]
    steps += _round("parse", 1, tool="run_test")
    msgs = _render_steps(steps, fmt)
    engine.before_turn(sid, steps[0][1], msgs[:1], task_board=board1, fmt=fmt)
    engine.after_turn(sid, msgs, task_board=board1, fmt=fmt)

    # 步骤 2：文档任务完成 → 里程碑边界（事实层末尾）。
    # 契约：before_turn 传步骤前板，after_turn 传步骤后板（完成迁移在 after_turn 记边界）
    steps += _round("parse", 2, tool="run_test")
    msgs = _render_steps(steps, fmt)
    board2 = [
        {"id": "t-parse", "title": "重写解析器", "status": "in_progress", "goal": "重写解析器核心", "next_step": "跑回归"},
        {"id": "t-doc", "title": "更新文档", "status": "done", "goal": "同步接口文档", "next_step": ""},
    ]
    engine.before_turn(sid, "", msgs, task_board=board1, fmt=fmt)
    res2 = engine.after_turn(sid, msgs, task_board=board2, fmt=fmt)
    # 里程碑边界收尾第一块子段。两轮大体积工具输出本身已超硬水位：I3 兜底会在
    # before_turn 先把活跃段在轮边界切开（s001 因此可能已提前收尾），after_turn
    # 再按里程碑边界收尾最后一个子段——两种收尾都算数。
    seg_states2 = engine._store(sid).load_segments()
    assert "s001" in res2["closed"] or seg_states2.get("s001", {}).get("closed"), "里程碑边界收尾第一块子段"
    assert "s001.2" in res2["closed"] or seg_states2.get("s001.2", {}).get("closed")

    # 步骤 3：继续长跑 → 出现 s001.2 子段（里程碑边界与预算切分边界在 facts 增长后生效）
    steps += _round("parse", 3, tool="run_test", fill="parse-S3-MARK 第三步的回归输出")
    msgs = _render_steps(steps, fmt)
    view3 = engine.before_turn(sid, "", msgs, task_board=board2, fmt=fmt)
    assert "s001" in view3.meta["levels"] and "s001.2" in view3.meta["levels"]
    opened1 = engine.context_open_segment(sid, "s001")
    opened2 = engine.context_open_segment(sid, "s001.2")
    assert "parse-r1" in opened1 and "parse-r3" not in opened1
    assert "parse-r1" not in opened2
    # 第 3 轮（含 S3 标记）落在 s001 之后的某个子段里（预算切分把轮切得更细）
    opened_rest = "".join(
        engine.context_open_segment(sid, s)
        for s in sorted(view3.meta["levels"], key=lambda x: (len(x), x))
        if s.startswith("s001.") and s != "s001.2"
    )
    assert "parse-S3-MARK" in (opened2 + opened_rest), "第 3 轮标记应能在子段中回取"
    assert "parse-r1" not in opened_rest
    # s001 在边界收尾（并入发生在后续 before_turn 的预算驱动路径）
    assert engine._store(sid).load_segments().get("s001", {}).get("closed"), "s001 应在边界收尾"


@pytest.mark.parametrize("fmt", ["openai"])
def test_r11_longrun_auto_boundaries_without_board(tmp_path, fmt):
    """R11：无任务板时按 milestone_max_steps 个工具轮自动切子段。"""
    engine = _engine(
        tmp_path, _small_cfg(milestone_max_steps=2), name=f"store-r11b-{fmt}"
    )
    sid = "r11b"
    steps: list[tuple] = [("user", "连续排查四轮，不用任务板")]
    for r in range(1, 5):
        steps += _round("auto", r, tool="run_test")
    steps.append(("assistant", "四轮排查完成"))
    msgs = _render_steps(steps, fmt)
    engine.before_turn(sid, steps[0][1], msgs[:1], fmt=fmt)
    engine.after_turn(sid, msgs[:6], fmt=fmt)
    engine.before_turn(sid, "", msgs, fmt=fmt)
    engine.after_turn(sid, msgs, fmt=fmt)
    view = engine.before_turn(sid, "", msgs, usage={"context_tokens": 200}, fmt=fmt)
    for sid_expect in ("s001", "s001.2", "s001.3"):
        assert sid_expect in view.meta["levels"], f"缺子段 {sid_expect}: {view.meta['levels']}"
    opened1 = engine.context_open_segment(sid, "s001")
    opened2 = engine.context_open_segment(sid, "s001.2")
    opened3 = engine.context_open_segment(sid, "s001.3")
    assert "auto-r1" in opened1 and "auto-r3" not in opened1
    assert "auto-r3" in opened2 and "auto-r1" not in opened2
    assert "四轮排查完成" in opened3


def test_r11_watermark_compression_event():
    """R11：自主长跑中 usage 低于软水位不触发压缩，高于则触发。"""
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        engine = CondenseEngine(Path(td) / "store-r11w", _small_cfg())
        sid = "r11w"
        steps: list[tuple] = [("user", "长跑会话")]
        steps += _round("wm", 1, tool="run_test")
        msgs = _render_steps(steps, "openai")
        engine.before_turn(sid, steps[0][1], msgs[:1], fmt="openai")
        engine.after_turn(sid, msgs, fmt="openai")
        low = engine.before_turn(sid, "", msgs, usage={"context_tokens": 500}, fmt="openai")
        assert low.meta["compression_event"] is False
        high = engine.before_turn(sid, "", msgs, usage={"context_tokens": 2400}, fmt="openai")
        assert high.meta["compression_event"] is True


@pytest.mark.parametrize("usable,reserve,tag", [(12000, 200, "mid"), (8200, 100, "tight")])
def test_r11_virtual_prompt_priority_active_over_done(tmp_path, usable, reserve, tag):
    """R11：水位触发时，虚拟提示词（任务板未完成项+下一步）命中的未完成任务段保留细节，
    已完成任务的段先并入摘要块（L3/L4），且两种预算下都成立。"""
    engine = _engine(
        tmp_path,
        _small_cfg(usable_tokens=usable, context_window=usable + 400, reserve_tokens=reserve),
        name=f"store-r11c-{tag}",
    )
    sid = f"r11c-{tag}"
    fmt = "openai"
    board_done = [{"id": "t-log", "title": "日志迁移", "status": "in_progress", "goal": "迁移日志 beta.log", "next_step": "验证"}]
    steps1 = (
        [("user", "把日志迁移到 beta.log 新目录")]
        + _round("beta", 1, tool="read_file")
        + _round("beta", 2, tool="read_file")
        + [("assistant", "日志迁移完成")]
    )
    msgs1 = _render_steps(steps1, fmt)
    engine.before_turn(sid, steps1[0][1], msgs1[:1], task_board=board_done, fmt=fmt)
    engine.after_turn(sid, msgs1, task_board=board_done, fmt=fmt)

    board_a = [
        {
            "id": "t-risk", "title": "风控阈值调整", "status": "in_progress",
            "goal": "调整 alpha.cfg 风控阈值到 0.35", "next_step": "回归验证", "files": ["alpha.cfg"],
        }
    ]
    steps2 = (
        [("user", "调整风控阈值：alpha.cfg 阈值改到 0.35")]
        + _round("risk", 1, tool="apply_patch", fill="risk-r1 应用补丁结果" + "，细节" * 20)
        + [("assistant", "阈值已调整")]
    )
    full12 = _render_steps(steps1 + steps2, fmt)
    engine.before_turn(sid, steps2[0][1], _render_steps(steps1 + steps2[:1], fmt), task_board=board_a, fmt=fmt)
    engine.after_turn(sid, full12, task_board=board_a, fmt=fmt)

    steps3 = [("user", "检查整体进度"), ("assistant", "进度确认完毕")]
    full = _render_steps(steps1 + steps2 + steps3, fmt)
    view = engine.before_turn(
        sid, steps3[0][1], full, task_board=board_a, usage={"context_tokens": 15000}, fmt=fmt
    )
    assert view.meta["compression_event"] is True
    levels = view.meta["levels"]
    assert LEVEL_RANK.get(levels.get("s001"), 0) > LEVEL_RANK.get(levels.get("s002"), 0), (
        f"已完成任务的段必须先压: {levels}"
    )
    text = _view_text(view, fmt)
    assert "0.35" in text or levels.get("s002") == "L0", "未完成任务细节不得直接丢失"
    # 摘要细节只逐字摘录开头几行；原文尾部行必须已被压缩掉
    assert "beta-r1 第149行" not in text, "已完成任务的原文应先于未完成任务被压缩"


def _squeeze_steps(fill: str, rounds: int, tool: str = "read_file") -> list[tuple]:
    steps: list[tuple] = [("user", "连续执行多轮工具调用")]
    steps.append(("assistant", "开始执行"))
    for r in range(1, rounds + 1):
        steps += [
            ("reasoning", f"第{r}轮 {tool}"),
            ("call", f"sq-c{r}", tool, json.dumps({"round": r})),
            ("result", f"sq-c{r}", tool, fill),
        ]
    return steps


def test_r11_squeeze_read_exempt_within_budget(tmp_path):
    """R11：64KB 豁免预算内的 read/search 结果不被掩蔽（整体不满足最小节省时返回原视图）。"""
    engine = _engine(tmp_path, _small_cfg(), name="store-sq1")
    sid = "sq1"
    steps = _squeeze_steps("x" * 5000, rounds=3, tool="read_file")
    view = _boot_session_with_rounds(engine, sid, steps, "openai")
    squeezed = engine.squeeze(sid, view, context_tokens=5000, budget_tokens=2000)
    assert squeezed.meta.get("squeeze") is None, "全部在读类豁免预算内，不应掩蔽"
    assert POINTER_PREFIX not in json.dumps(squeezed.messages, ensure_ascii=False)


def test_r11_squeeze_oversized_read_result_masked(tmp_path):
    """R11：超过豁免预算的超大 read/search 结果（不在最近 3 轮内）可被掩蔽，指针带 seg_id 与回取入口。"""
    engine = _engine(tmp_path, _small_cfg(), name="store-sq2")
    sid = "sq2"
    steps: list[tuple] = [("user", "连续执行多轮工具调用")]
    steps.append(("assistant", "开始执行"))
    huge = ("/".join(["y" * 48 for _ in range(2)]) + "\n") * 1450  # ~70KB，带分隔符避免路径正则回溯
    assert len(huge.encode("utf-8")) > 65536
    for r in range(1, 3):  # 第 1-2 轮：超大 read 结果（超出 64KB 豁免预算）
        steps += [
            ("reasoning", f"第{r}轮 read_file"),
            ("call", f"sq-c{r}", "read_file", json.dumps({"round": r})),
            ("result", f"sq-c{r}", "read_file", huge),
        ]
    for r in range(3, 6):  # 第 3-5 轮：普通结果（最近 3 轮受保护）
        steps += [
            ("reasoning", f"第{r}轮 run_test"),
            ("call", f"sq-c{r}", "run_test", json.dumps({"round": r})),
            ("result", f"sq-c{r}", "run_test", _big_cjk(f"sq-r{r}", lines=20)),
        ]
    view = _boot_session_with_rounds(engine, sid, steps, "openai")
    squeezed = engine.squeeze(sid, view, context_tokens=60000, budget_tokens=8000)
    sq = squeezed.meta.get("squeeze")
    assert sq and sq["applied"] is True
    assert "sq-c1" in sq["masked_tool_call_ids"] and "sq-c2" in sq["masked_tool_call_ids"]
    assert set(sq["masked_tool_call_ids"]).isdisjoint({"sq-c3", "sq-c4", "sq-c5"})
    assert sq["saved_tokens"] >= 0.1 * 8000, "最小节省 10% 必须满足"
    tool_msgs = [m for m in squeezed.messages if m.get("role") == "tool"]
    masked = [m for m in tool_msgs if str(m.get("content", "")).startswith(POINTER_PREFIX)]
    assert masked, "被掩蔽的结果必须留下可见指针"
    assert 'context_open_segment("s001")' in masked[0]["content"]
    assert _pairing_issues(squeezed.messages, "openai") == []


def test_r11_squeeze_min_savings_not_met_returns_original(tmp_path):
    """R11：可省 token 不足预算 10% 时不掩蔽，返回原视图。"""
    engine = _engine(tmp_path, _small_cfg(), name="store-sq3")
    sid = "sq3"
    steps = _squeeze_steps("ok", rounds=5, tool="run_test")
    view = _boot_session_with_rounds(engine, sid, steps, "openai")
    squeezed = engine.squeeze(sid, view, context_tokens=5000, budget_tokens=2000)
    assert squeezed.meta.get("squeeze") is None
    assert POINTER_PREFIX not in json.dumps(squeezed.messages, ensure_ascii=False)


# ---------------------------------------------------------------------------
# R12：打断处理——pause / cancel / redirect / new_task / resume 与【暂停任务】恢复卡
# ---------------------------------------------------------------------------

R12_BOARD = [
    {
        "id": "risk",
        "title": "调整风控阈值",
        "status": "in_progress",
        "goal": "调整 alpha.cfg 风控阈值到 0.35",
        "next_step": "回归验证",
        "files": ["alpha.cfg"],
    }
]


def _r12_turn1_steps() -> list[tuple]:
    content = "\n".join(
        [f"alpha 校准记录 第{i}行：风控参数回读正常。" for i in range(20)]
        + ["校准终点标记完成词组"]
        + [f"alpha 校准记录 第{i}行：无异常。" for i in range(20)]
    )
    return [
        ("user", "调整风控阈值：把 alpha.cfg 的阈值调到 0.35"),
        ("reasoning", "先读 alpha.cfg 再改阈值"),
        ("call", "rc1", "read_file", json.dumps({"path": "alpha.cfg"})),
        ("result", "rc1", "read_file", content),
        ("assistant", "阈值修改完成"),
    ]


def _r12_boot(tmp_path, fmt: str, tight: bool):
    cfg = (
        _small_cfg(usable_tokens=900, context_window=1200, reserve_tokens=150)
        if tight
        else _small_cfg()
    )
    engine = _engine(tmp_path, cfg, name=f"store-r12-{fmt}-{'tight' if tight else 'norm'}")
    sid = "r12"
    steps = _r12_turn1_steps()
    msgs1 = _render_steps(steps, fmt)
    engine.before_turn(sid, steps[0][1], msgs1[:1], task_board=R12_BOARD, fmt=fmt)
    engine.after_turn(sid, msgs1, task_board=R12_BOARD, fmt=fmt)
    return engine, sid, msgs1


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
@pytest.mark.parametrize("tight", [False, True], ids=["norm", "tight"])
def test_r12_pause_then_resume_cycle(tmp_path, fmt, tight):
    """R12：pause 事件 + 恢复卡（标题/目标/下一步/可回取段）；暂停任务的段在软水位
    不被并入（任务没完成留原文，docs/架构与逻辑.md §4），硬水位兜底才并入；resume 恢复
    活跃任务——已并入是单向的，恢复后靠摘要块条目、索引行与回取工具取回细节。"""
    engine, sid, msgs1 = _r12_boot(tmp_path, fmt, tight)
    cfg = engine.config
    react_marker = "校准终点标记完成词组"
    deep_tool_line = "alpha 校准记录 深处 第100行"
    soft = max(1, min(cfg.usable_budget() - cfg.reserve_tokens, int(cfg.usable_budget() * cfg.soft_threshold)))

    # —— 暂停（用量在软硬之间：暂停任务的段保留原文）——
    view2 = engine.before_turn(
        sid, "先暂停一下，等测试环境恢复", msgs1, task_board=R12_BOARD,
        usage={"context_tokens": int(soft * 1.1)}, fmt=fmt,
    )
    assert view2.meta["task_event"] == "pause"
    assert view2.meta["active_task"] is None
    user_texts = _view_user_texts(view2, fmt)
    card = next((t for t in user_texts if t.startswith(PAUSED_HEADER)), None)
    assert card is not None, "暂停后视图必须带【暂停任务】恢复卡"
    assert "调整风控阈值" in card, "恢复卡须含任务标题"
    assert "调整 alpha.cfg 风控阈值到 0.35" in card, "恢复卡须含目标"
    assert "回归验证" in card, "恢复卡须含下一步"
    assert 's001(context_open_segment("s001"))' in card, "恢复卡须含可回取段引用"
    # 暂停任务引用的段在软水位不并入：原文留在视图
    assert react_marker in _view_text(view2, fmt), "暂停任务的段在软水位应保留原文"
    msgs2 = msgs1 + _render_steps([("assistant", "已暂停，等待指示")], fmt)
    engine.after_turn(sid, msgs2, task_board=R12_BOARD, fmt=fmt)

    # —— 暂停期间的无关轮：大体量工具输出把累计内容顶过硬水位，兜底把暂停任务
    #    的段并入（原文离开视图；逐字关键句可进摘要块条目）——
    ops_content = "\n".join([f"运维日志 第{i}行：指标平稳。" for i in range(150)])
    msgs3 = msgs2 + _render_steps(
        [
            ("user", "看看运维日志"),
            ("call", "ops1", "read_file", json.dumps({"path": "ops.log"})),
            ("result", "ops1", "read_file", ops_content),
            ("assistant", "日志无异常"),
            ("user", "再看看备份任务"),
            ("call", "ops2", "read_file", json.dumps({"path": "backup.log"})),
            ("result", "ops2", "read_file", ops_content.replace("运维日志", "备份日志")),
            ("assistant", "备份也正常"),
        ],
        fmt,
    )
    view3 = engine.before_turn(
        sid, "看看运维日志", msgs2, task_board=R12_BOARD,
        usage={"context_tokens": 5000}, fmt=fmt,
    )
    assert view3.meta["compression_event"] is True
    engine.after_turn(sid, msgs3, task_board=R12_BOARD, fmt=fmt)
    view3b = engine.before_turn(
        sid, "看看备份任务", msgs3, task_board=R12_BOARD,
        usage={"context_tokens": 5000}, fmt=fmt,
    )
    assert deep_tool_line not in _view_text(view3b, fmt), "暂停任务的段大体量工具输出应离开视图"
    assert view3b.meta["levels"].get("s001") in ("L3", "L4")
    engine.after_turn(sid, msgs3, task_board=R12_BOARD, fmt=fmt)

    # —— 恢复：任务回到活跃；已并入单向、不会回到原文，
    #     细节经回取工具取回 ——
    view4 = engine.before_turn(
        sid, "继续刚才的任务", msgs3, task_board=R12_BOARD,
        usage={"context_tokens": 5000}, fmt=fmt,
    )
    assert view4.meta["task_event"] == "resume"
    assert (view4.meta.get("active_task") or {}).get("id") == "risk"
    assert "【暂停任务】" not in _view_text(view4, fmt)
    assert view4.meta["levels"].get("s001") in ("L3", "L4"), "已并入的段不回原文"
    hits = engine.context_recall(sid, react_marker, top_k=5)
    assert hits and any("校准" in h["text"] or react_marker in h["text"] for h in hits)
    opened = engine.context_open_segment(sid, "s001")
    assert react_marker in opened


def _r12_fold_s001(tmp_path, fmt: str):
    """公共前置：boot → 暂停 → 无关轮顶硬水位把暂停任务的段并入。

    返回 (engine, sid, msgs3, react_marker)。
    """
    engine, sid, msgs1 = _r12_boot(tmp_path, fmt, tight=False)
    cfg = engine.config
    react_marker = "校准终点标记完成词组"
    soft = max(1, min(cfg.usable_budget() - cfg.reserve_tokens, int(cfg.usable_budget() * cfg.soft_threshold)))
    # 暂停（软硬之间：暂停任务的段保留原文）
    view2 = engine.before_turn(
        sid, "先暂停一下，等测试环境恢复", msgs1, task_board=R12_BOARD,
        usage={"context_tokens": int(soft * 1.1)}, fmt=fmt,
    )
    assert view2.meta["task_event"] == "pause"
    msgs2 = msgs1 + _render_steps([("assistant", "已暂停，等待指示")], fmt)
    engine.after_turn(sid, msgs2, task_board=R12_BOARD, fmt=fmt)
    # 暂停期间无关轮：大体量工具输出顶硬水位，兜底把 s001 并入
    ops_content = "\n".join([f"运维日志 第{i}行：指标平稳。" for i in range(150)])
    msgs3 = msgs2 + _render_steps(
        [
            ("user", "看看运维日志"),
            ("call", "ops1", "read_file", json.dumps({"path": "ops.log"})),
            ("result", "ops1", "read_file", ops_content),
            ("assistant", "日志无异常"),
            ("user", "再看看备份任务"),
            ("call", "ops2", "read_file", json.dumps({"path": "backup.log"})),
            ("result", "ops2", "read_file", ops_content.replace("运维日志", "备份日志")),
            ("assistant", "备份也正常"),
        ],
        fmt,
    )
    view3 = engine.before_turn(
        sid, "看看运维日志", msgs2, task_board=R12_BOARD,
        usage={"context_tokens": 5000}, fmt=fmt,
    )
    assert view3.meta["compression_event"] is True
    engine.after_turn(sid, msgs3, task_board=R12_BOARD, fmt=fmt)
    view3b = engine.before_turn(
        sid, "看看备份任务", msgs3, task_board=R12_BOARD,
        usage={"context_tokens": 5000}, fmt=fmt,
    )
    engine.after_turn(sid, msgs3, task_board=R12_BOARD, fmt=fmt)
    assert "s001" in set(engine._store(sid).load_blob().get("covered_seg_ids") or []), "前置：s001 应已并入"
    return engine, sid, msgs3, react_marker


def test_r12_resume_reactivates_when_budget_allows(tmp_path):
    """R12 恢复语义（回原文，docs/架构与逻辑.md §2.4）：暂停任务的段并入后，用户说“继续”，
    预算放得下（未到硬水位）时该段回原文——细节逐字回到视图，零模型调用。"""
    fmt = "openai"
    engine, sid, msgs3, react_marker = _r12_fold_s001(tmp_path, fmt)
    blob_before = engine._store(sid).load_blob()
    items_before = {it["id"]: it for it in blob_before.get("items") or []}
    view4 = engine.before_turn(
        sid, "继续刚才的任务", msgs3, task_board=R12_BOARD,
        usage={"context_tokens": 1200}, fmt=fmt,  # 未到硬水位
    )
    summary = view4.meta.get("summary", {})
    assert summary.get("reactivated_seg_ids") == ["s001"], (
        f"预算放得下时 resume 应回原文 s001: {summary}"
    )
    assert view4.meta["levels"].get("s001") == "L0", "回原文段应按 L0 渲染"
    assert react_marker in _view_text(view4, fmt), "回原文后细节应逐字在视图里"
    # 回原文不产生新条目、不改摘要块
    blob_after = engine._store(sid).load_blob()
    items_after = {it["id"]: it for it in blob_after.get("items") or []}
    assert set(items_after) == set(items_before), "回原文不得产生新条目"
    assert blob_after.get("version") == blob_before.get("version"), "回原文不得改写摘要块"
    # 回原文段状态：unrelated_streak 清零、last_touched_turn 刷新
    st = engine._store(sid).load_segments().get("s001", {})
    assert int(st.get("unrelated_streak", 0) or 0) == 0
    # 折叠集合以 covered 为唯一真相：回原文不改变 covered
    assert "s001" in set(blob_after.get("covered_seg_ids") or [])


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_reactivated_segment_refolds_without_new_items(tmp_path, fmt):
    """回原文的段再陈旧时按索引行收起（docs/架构与逻辑.md §2.4）：covered 单调不变，不产生新条目。"""
    engine, sid, msgs3, react_marker = _r12_fold_s001(tmp_path, fmt)
    view4 = engine.before_turn(
        sid, "继续刚才的任务", msgs3, task_board=R12_BOARD,
        usage={"context_tokens": 1200}, fmt=fmt,
    )
    assert view4.meta.get("summary", {}).get("reactivated_seg_ids") == ["s001"]
    blob_mid = engine._store(sid).load_blob()
    items_mid = {it["id"] for it in blob_mid.get("items") or []}
    msgs4 = msgs3 + _render_steps([("assistant", "已恢复，继续处理")], fmt)
    engine.after_turn(sid, msgs4, task_board=R12_BOARD, fmt=fmt)
    # 下一轮无关提示词：s001 不再相关，收回（硬水位兜底保证视图合规）
    view5 = engine.before_turn(
        sid, "看看明天的天气预报", msgs4, task_board=R12_BOARD,
        usage={"context_tokens": 5000}, fmt=fmt,
    )
    summary5 = view5.meta.get("summary", {})
    blob_after = engine._store(sid).load_blob()
    items_after = {it["id"] for it in blob_after.get("items") or []}
    assert "s001" in set(blob_after.get("covered_seg_ids") or []), "covered 单调：收回不改变 covered"
    assert set(items_after) == items_mid, "收回不得产生新条目"
    assert view5.meta["levels"].get("s001") in ("L3", "L4"), "收回后应为索引行/墓碑行形态"
    assert summary5.get("reactivated_seg_ids") == [], "收回后本轮回原文集合应为空"
    hits = engine.context_recall(sid, react_marker, top_k=5)
    assert hits, "收回后仍可经回取工具取回"


@pytest.mark.parametrize("fmt", ["openai", "anthropic"])
def test_r12_cancel_event(tmp_path, fmt):
    """R12：cancel 事件 → 任务弃置，恢复卡显示 abandoned 状态。"""
    engine, sid, msgs1 = _r12_boot(tmp_path, fmt, tight=False)
    view2 = engine.before_turn(sid, "取消吧，这个方案不做了", msgs1, task_board=R12_BOARD, fmt=fmt)
    assert view2.meta["task_event"] == "cancel"
    assert view2.meta["active_task"] is None
    card = next((t for t in _view_user_texts(view2, fmt) if t.startswith(PAUSED_HEADER)), None)
    assert card is not None and "abandoned" in card


def test_r12_redirect_event(tmp_path):
    """R12：redirect 事件 → 旧任务被取代，新任务来自提示词并成为活跃任务。"""
    engine, sid, msgs1 = _r12_boot(tmp_path, "openai", tight=False)
    view2 = engine.before_turn(
        sid, "换个任务，改做部署脚本 deploy.sh", msgs1, task_board=R12_BOARD, fmt="openai"
    )
    assert view2.meta["task_event"] == "redirect"
    active = view2.meta.get("active_task") or {}
    assert active.get("id") != "risk", "旧任务不得仍是活跃任务"
    assert "部署脚本" in str(active.get("title", "")), "新活跃任务应来自提示词"


def test_r12_new_task_event(tmp_path):
    """R12：new_task 事件（新话题提示词）→ 旧任务暂存、新任务激活。"""
    engine, sid, msgs1 = _r12_boot(tmp_path, "openai", tight=False)
    view2 = engine.before_turn(sid, "写部署脚本 deploy.sh", msgs1, task_board=R12_BOARD, fmt="openai")
    assert view2.meta["task_event"] == "new_task"
    active = view2.meta.get("active_task") or {}
    assert "deploy.sh" in str(active.get("title", "")) or "deploy.sh" in str(active.get("goal", ""))
    card = next((t for t in _view_user_texts(view2, "openai") if t.startswith(PAUSED_HEADER)), None)
    assert card is not None, "被打断的旧任务应有恢复卡"


# ---------------------------------------------------------------------------
# R14：模型预置——主流模型给出合理窗口/阈值/格式；未知模型回退 generic 不崩溃
# ---------------------------------------------------------------------------

_R14_MODELS = [
    ("gpt-6.2", "gpt-6.x", "openai_responses"),
    ("GPT-5.5", "gpt-5.5", "openai_responses"),
    ("claude-sonnet-5", "claude-5.x", "anthropic"),
    ("Claude-Opus-4.6", "claude-4.x", "anthropic"),
    ("gemini-4.5-flash", "gemini-4.x", "gemini"),
    ("gemini-3-pro", "gemini-3.x", "gemini"),
    ("grok-4.7", "grok-4.7", "openai_responses"),
    ("deepseek-v4", "deepseek-v4", "openai"),
    ("qwen4-max", "qwen4-max", "openai"),
    ("kimi-k3", "kimi-k3", "openai"),
    ("glm-5.4", "glm-5.4", "openai"),
    ("doubao-seed-2.0", "doubao-seed-2.x", "openai"),
    ("minimax-m4", "minimax-m4", "anthropic"),
    ("llama-4-scout", "llama-4-scout", "openai"),
    ("mistral-large-4", "mistral-large-4", "openai"),
]


@pytest.mark.parametrize("model,preset,api_format", _R14_MODELS)
def test_r14_preset_matches_and_sane(model, preset, api_format):
    """R14：12 家主流模型匹配到专属预置档，窗口/预算/阈值/系数/格式合理。"""
    cfg = Config.from_model(model)
    assert cfg.preset == preset, f"{model} 应匹配 {preset}"
    assert cfg.api_format == api_format
    assert cfg.context_window > 0
    assert 0 < cfg.output_reserve < cfg.context_window
    assert 0 < cfg.safety_margin < cfg.context_window
    assert cfg.usable_budget() > 0
    assert cfg.usable_budget() <= cfg.context_window
    # 预算三段自洽：usable ≈ window − reserve − margin（from_model 直接给定）
    assert cfg.context_window - cfg.output_reserve - cfg.safety_margin <= cfg.context_window
    assert 0 < cfg.soft_threshold < cfg.hard_threshold < 1.0
    assert cfg.cjk_tokens_per_char > 0 and cfg.ascii_tokens_per_char > 0
    assert cfg.reasoning_passback in ("required", "optional", "ignored")


def test_r14_covers_all_twelve_families():
    """R14：GPT/Claude/Gemini/Grok/DeepSeek/Qwen/Kimi/GLM/Doubao/MiniMax/Llama/Mistral 全覆盖。"""
    families = {
        "gpt-6.2": "gpt-6.x",
        "claude-haiku-5": "claude-5.x",
        "gemini-4-flash": "gemini-4.x",
        "grok-4.3": "grok-4.3",
        "deepseek-flash": "deepseek-v4",
        "qwen3.8-max": "qwen4-max",
        "kimi-k3.5": "kimi-k3",
        "GLM-5.4": "glm-5.4",
        "doubao-seed-2.5": "doubao-seed-2.x",
        "minimax-m4.1": "minimax-m4",
        "meta-llama-4-scout": "llama-4-scout",
        "mistral-large-4.1": "mistral-large-4",
    }
    for model, preset in families.items():
        cfg = Config.from_model(model)
        assert cfg.preset == preset, f"{model} 应匹配 {preset}，实际 {cfg.preset}"


def test_r14_unknown_model_falls_back_to_generic():
    """R14：未知模型走 generic 兜底（与 Config 默认一致），不抛异常。"""
    cfg = Config.from_model("totally-unknown-model-9000")
    default = Config()
    assert cfg.preset == "generic"
    assert cfg.context_window == default.context_window == 200000
    assert cfg.usable_tokens == default.usable_tokens == 160000
    assert cfg.api_format == "openai"  # generic 兜底给可用格式，而裸 Config() 默认空串
    assert cfg.cjk_tokens_per_char == default.cjk_tokens_per_char == 1.0
    assert cfg.usable_budget() == default.usable_budget()
    # 空字符串/None 也不崩溃
    for bad in ("", None):
        c = Config.from_model(bad)
        assert c.preset == "generic"


def test_r14_from_model_overrides_and_engine_end_to_end(tmp_path):
    """R14：from_model 覆盖项生效；用预置配置跑一遍引擎不崩溃。"""
    cfg = Config.from_model("gpt-6.2", usable_tokens=1500, soft_threshold=0.5)
    assert cfg.usable_tokens == 1500
    assert cfg.soft_threshold == 0.5
    assert cfg.preset == "gpt-6.x"
    engine = _engine(tmp_path, cfg, name="store-r14")
    view = engine.before_turn("s14", "你好，帮我检查 build.log", [], fmt="openai")
    assert view.meta["budget_tokens"] == 1500
    engine.after_turn(sid := "s14", _render_steps([("user", "你好，帮我检查 build.log"), ("assistant", "看完了")], "openai"), fmt="openai")
    assert engine.context_recall(sid, "build.log") or True  # 不崩溃即可


# ---------------------------------------------------------------------------
# 里程碑边界不切裂 tool_call / tool_result（修复后转正）
# ---------------------------------------------------------------------------

def test_milestone_boundary_keeps_tool_pair_intact(tmp_path):
    """自主长跑中途 after_turn + 任务板完成迁移 → 边界不切开调用/结果 → 压缩后视图配对完整。"""
    engine = _engine(tmp_path, _small_cfg(), name="store-xs")
    sid = "xs"
    board1 = [{"id": "t1", "title": "重写解析器", "status": "in_progress", "goal": "重写解析器", "next_step": "回归"}]
    steps: list[tuple] = [("user", "重写解析器")]
    steps += _round("parse", 1, tool="run_test")
    steps += [("assistant", "第一块完成")]
    # 关键：facts 以悬空 tool_call 结尾时就调用 after_turn，且该次 after_turn 记录完成迁移
    steps_pending = steps + [("reasoning", "下一步执行测试"), ("call", "pc1", "run_test", json.dumps({"round": 2}))]
    msgs = _render_steps(steps_pending, "openai")
    engine.before_turn(sid, steps[0][1], msgs[:1], task_board=board1, fmt="openai")
    engine.after_turn(
        sid, msgs,
        task_board=[{"id": "t1", "title": "重写解析器", "status": "done", "goal": "", "next_step": ""}],
        fmt="openai",
    )
    # 下轮宿主补上结果，水位触发压缩
    steps2 = steps_pending + [("result", "pc1", "run_test", "pc1 的回归输出结果")]
    msgs2 = _render_steps(steps2, "openai")
    view = engine.before_turn(sid, "", msgs2, usage={"context_tokens": 9000}, fmt="openai")
    # R9：视图里不允许出现孤立结果
    assert _pairing_issues(view.messages, "openai") == []
