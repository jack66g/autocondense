"""核心多轮规则不变量审计测试（R1-R7、R10、R13）。

自包含：不依赖其他测试文件的辅助模块；场景全部用构造消息（真实工具调用/
结果、文件路径、标识符），不依赖 eval/ 目录。

规则出处（项目负责人定义）：
- R1  当前用户提示词永不压缩：视图最后一条真实 user 消息逐字等于传入 prompt。
- R2  提示词优先级高于软水位：强关联旧段超软水位仍保原文；视图永不超过硬水位。
- R3  降级顺序（v1.1.0）：掩旧工具结果 → 无关已收尾 L0 并入 L3（最旧先，
      连击 streak 高者优先）→ 相关 L0 并入 → 最后 L3→L4 逐出。
- R4  连续互不相干提示词 → 旧段更快降级（无关连击）。
- R5  老化按轮计；尾部窗口（默认 5 轮）内保持原文。
- R6  历史用户消息参与压缩（U0/U1/U2 阈值放宽）但当前轮不压；
      用户原话约束经常驻约束块与摘要逐字保留。
- R7  摘要只生成一次且不可变（同一 seg_id 摘要在多次 before_turn 间不变）。
- R10 事实层只追加、不改输入：before_turn/squeeze/after_turn 深比较前后相等。
- R13 确定性与前缀稳定：同输入两次运行逐字节相同；两次压缩事件之间只追加。
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from autocondense import CondenseEngine, Config, View
from autocondense.formats import (
    FMT_ANTHROPIC,
    FMT_GEMINI,
    FMT_OPENAI,
    FMT_OPENAI_RESPONSES,
    message_text,
    to_canonical,
)
from autocondense.tokens import estimate_messages_tokens

ALL_FMTS = [FMT_OPENAI, FMT_ANTHROPIC, FMT_GEMINI, FMT_OPENAI_RESPONSES]

# 引擎合成块（user 角色但不是真实用户消息）的头部
_SYNTH_HEADERS = (
    "【常驻约束】",
    "【会话事实】",
    "【会话摘要】",
    "【索引】",
    "【工作状态】",
    "【状态增量】",
    "【暂停任务】",
)

_POINTER_PREFIX = "[已掩蔽工具结果"


# ---------------------------------------------------------------------------
# 消息构造（四种格式各一轮：user 提示词 → 工具调用 → 工具结果 → 助手结语）
# ---------------------------------------------------------------------------

def _user_only(fmt: str, text: str) -> list[dict]:
    """只构造一条 user 消息（宿主注入场景用）。"""
    if fmt == FMT_OPENAI:
        return [{"role": "user", "content": text}]
    if fmt == FMT_ANTHROPIC:
        return [{"role": "user", "content": [{"type": "text", "text": text}]}]
    if fmt == FMT_GEMINI:
        return [{"role": "user", "parts": [{"text": text}]}]
    return [{"role": "user", "content": text}]


def _turn_messages(
    fmt: str,
    t: int,
    prompt: str,
    tool_content: str = "",
    reply: str = "",
    tool_name: str = "run_batch",
    tool_path: str = "",
) -> list[dict]:
    """一轮完整消息（含开头的 user 提示词）。"""
    path = tool_path or f"src/mod{t}.py"
    if fmt == FMT_OPENAI:
        return [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{t}",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps({"path": path})},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"call_{t}", "name": tool_name, "content": tool_content},
            {"role": "assistant", "content": reply},
        ]
    if fmt == FMT_ANTHROPIC:
        return [
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"开始处理第{t}轮"},
                    {"type": "tool_use", "id": f"tu_{t}", "name": tool_name, "input": {"path": path}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": f"tu_{t}", "content": tool_content}],
            },
            {"role": "assistant", "content": [{"type": "text", "text": reply}]},
        ]
    if fmt == FMT_GEMINI:
        return [
            {"role": "user", "parts": [{"text": prompt}]},
            {
                "role": "model",
                "parts": [{"functionCall": {"id": f"fc_{t}", "name": tool_name, "args": {"path": path}}}],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": f"fc_{t}",
                            "name": tool_name,
                            "response": {"content": tool_content},
                        }
                    }
                ],
            },
            {"role": "model", "parts": [{"text": reply}]},
        ]
    # FMT_OPENAI_RESPONSES
    return [
        {"role": "user", "content": prompt},
        {
            "type": "function_call",
            "call_id": f"fc_{t}",
            "name": tool_name,
            "arguments": json.dumps({"path": path}),
        },
        {"type": "function_call_output", "call_id": f"fc_{t}", "output": tool_content},
        {"role": "assistant", "content": reply},
    ]


# ---------------------------------------------------------------------------
# 视图读取辅助
# ---------------------------------------------------------------------------

def _canon(view: View, fmt: str) -> list[dict]:
    return to_canonical(view.messages, fmt)


def _view_text(view: View, fmt: str) -> str:
    """视图全部可读文本（定位块/标记用）。"""
    from autocondense.formats import message_full_text

    return "\n".join(message_full_text(m) for m in _canon(view, fmt))


def _real_user_texts(view: View, fmt: str) -> list[str]:
    """视图中的“真实用户消息”文本列表（剔除合成块与工具结果信封）。"""
    out: list[str] = []
    for m in _canon(view, fmt):
        if m.get("role") != "user":
            continue
        blocks = m.get("content", []) or []
        if blocks and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
            continue  # anthropic 工具结果信封
        text = message_text(m)
        if any(text.startswith(h) for h in _SYNTH_HEADERS):
            continue  # 引擎合成块
        out.append(text)
    return out


def _synth_block(view: View, fmt: str, header: str) -> str:
    """提取指定合成块（如【会话摘要】/【索引】）的正文（到下一个合成块为止）。"""
    text = _view_text(view, fmt)
    start = text.find(header)
    if start < 0:
        return ""
    rest = text[start + len(header):]
    end = len(rest)
    for h in _SYNTH_HEADERS:
        pos = rest.find(h)
        if 0 <= pos < end:
            end = pos
    return rest[:end]


# ---------------------------------------------------------------------------
# 会话规划与驱动
# ---------------------------------------------------------------------------

def _plan_histories(fmt: str, steps: list[dict], include_prompt: bool = True) -> list[list[dict]]:
    """计算每一步 before_turn 时宿主传入的消息列表（不含本轮助手输出）。"""
    histories: list[list[dict]] = []
    messages: list[dict] = []
    for i, step in enumerate(steps, start=1):
        prompt = step["prompt"]
        turn_msgs = _turn_messages(
            fmt,
            i,
            prompt,
            step.get("tool", f"TOOL_RESULT_{i} " + ("数据" * 200)),
            step.get("reply", f"第{i}轮处理完成：已更新 {step.get('tool_path', f'src/mod{i}.py')} 的内容。"),
            step.get("tool_name", "run_batch"),
            step.get("tool_path", ""),
        )
        hist = list(messages)
        if include_prompt:
            hist = hist + [turn_msgs[0]]
        for extra in step.get("extra_user") or []:
            hist = hist + _user_only(fmt, extra)
        histories.append(hist)
        messages = messages + turn_msgs
        for extra in step.get("extra_user") or []:
            messages = messages + _user_only(fmt, extra)
    return histories


def _drive(
    store_dir,
    fmt: str,
    steps: list[dict],
    config: Config,
    session_id: str = "audit",
    include_prompt: bool = True,
):
    """按步驱动引擎：before_turn → 追加本轮助手输出 → after_turn（→ 可选 squeeze）。

    返回 records：每步 {"prompt", "view", "messages_after", "engine"}。
    """
    engine = CondenseEngine(store_dir, config)
    messages: list[dict] = []
    records: list[dict] = []
    for i, step in enumerate(steps, start=1):
        prompt = step["prompt"]
        turn_msgs = _turn_messages(
            fmt,
            i,
            prompt,
            step.get("tool", f"TOOL_RESULT_{i} " + ("数据" * 200)),
            step.get("reply", f"第{i}轮处理完成：已更新 {step.get('tool_path', f'src/mod{i}.py')} 的内容。"),
            step.get("tool_name", "run_batch"),
            step.get("tool_path", ""),
        )
        board = step.get("board")
        hist = list(messages)
        if include_prompt:
            hist = hist + [turn_msgs[0]]
        for extra in step.get("extra_user") or []:
            hist = hist + _user_only(fmt, extra)
        view = engine.before_turn(session_id, prompt, hist, board, step.get("usage"), fmt)
        messages = messages + turn_msgs
        for extra in step.get("extra_user") or []:
            messages = messages + _user_only(fmt, extra)
        engine.after_turn(session_id, messages, board, fmt)
        sq = step.get("squeeze")
        if sq:
            view = engine.squeeze(session_id, view, sq[0], sq[1])
        records.append({"prompt": prompt, "view": view, "messages_after": list(messages)})
    records[-1]["engine"] = engine
    return records


def _final_usable(fmt: str, steps: list[dict], ratio: float, include_prompt: bool = True) -> int:
    """按最后一步 before_turn 的估算 token 与目标水位比率推 usable_tokens。"""
    hist = _plan_histories(fmt, steps, include_prompt)[-1]
    est = estimate_messages_tokens(to_canonical(hist, fmt), cjk=1.0, ascii=0.25)
    return max(200, int(est / ratio))


def _band_config(usable: int, **overrides) -> Config:
    values = dict(
        usable_tokens=usable,
        reserve_tokens=10,
        tail_turns=5,
        tail_min_turns=2,
        constraint_max_tokens=2000,
        state_max_tokens=500,
        milestone_max_steps=12,
        prompt_aware=True,
        prompt_priority=True,
        related_top_k=3,
    )
    values.update(overrides)
    return Config(**values)


# ---------------------------------------------------------------------------
# 多轮会话剧本（不相关连击 / 回指 / 续接 / 用户纠正）
# ---------------------------------------------------------------------------

def _mixed_plan() -> list[dict]:
    return [
        {
            "prompt": "请排查 src/auth_service.py 里端口 9001 的登录超时问题，AUTH_MARKER_001",
            "tool": "AUTH_TOOL_001 " + ("日志行" * 300) + " 端口 9001 timeout=30s",
            "reply": "已定位 src/auth_service.py 的超时根因并修复。",
            "tool_path": "src/auth_service.py",
        },
        {
            "prompt": "帮我把 conf/deploy_beta.yaml 的镜像标签改成 v2_3_1，BETA_MARKER_002",
            "tool": "BETA_TOOL_002 " + ("配置行" * 300) + " image_tag=v2_3_1",
            "reply": "conf/deploy_beta.yaml 的镜像标签已更新为 v2_3_1。",
            "tool_path": "conf/deploy_beta.yaml",
        },
        {
            "prompt": "再看一下 src/auth_service.py，端口 9001 当时的超时根因是什么？AUTH_MARKER_003",
            "tool": "AUTH_TOOL_003 " + ("追溯行" * 300) + " timeout=30s",
            "reply": "src/auth_service.py 端口 9001 的超时根因已复核。",
            "tool_path": "src/auth_service.py",
        },
        {
            "prompt": "在 src/report_gen.py 里加一个导出 CSV 的开关，REPO_MARKER_004",
            "tool": "REPO_TOOL_004 " + ("代码行" * 300) + " csv_switch=on",
            "reply": "src/report_gen.py 的导出开关已加好。",
            "tool_path": "src/report_gen.py",
        },
        {
            "prompt": "错了，超时阈值不是 30 秒而是 9527 毫秒，改成 9527，CORRECTION_MARKER_005",
            "tool": "CORR_TOOL_005 " + ("修改行" * 300) + " timeout_ms=9527",
            "reply": "超时阈值已按 9527 毫秒修正。",
            "tool_path": "src/auth_service.py",
        },
    ]


# ---------------------------------------------------------------------------
# R1：当前用户提示词永不压缩
# ---------------------------------------------------------------------------

BANDS = {
    "ample": 0.40,     # 充裕：全程低于软水位
    "soft": 0.78,      # 刚过软水位 0.7
    "near_hard": 0.85, # 逼近硬水位 0.9
    "over_hard": 0.97, # 超硬水位
}


@pytest.mark.parametrize("fmt", ALL_FMTS)
@pytest.mark.parametrize("band", list(BANDS.keys()))
def test_r1_current_prompt_verbatim_across_budgets(tmp_path, fmt, band):
    """R1：任何预算、任何格式下，视图最后一条真实 user 消息逐字等于传入 prompt。"""
    steps = _mixed_plan()
    usable = _final_usable(fmt, steps, BANDS[band])
    config = _band_config(usable)
    records = _drive(tmp_path, fmt, steps, config)
    for rec in records:
        texts = _real_user_texts(rec["view"], fmt)
        assert texts, "视图里没有任何真实用户消息"
        assert texts[-1] == rec["prompt"], (
            f"[{fmt}/{band}] 视图最后一条真实 user 消息被压缩或改写：\n"
            f"期望: {rec['prompt']!r}\n实际: {texts[-1]!r}"
        )


@pytest.mark.parametrize(
    "fmt",
    [
        pytest.param(FMT_OPENAI),
        pytest.param(FMT_ANTHROPIC),
        pytest.param(FMT_GEMINI),
        pytest.param(FMT_OPENAI_RESPONSES),
    ],
)
def test_r1_prompt_survives_when_excluded_from_messages(tmp_path, fmt):
    """R1：宿主不把 prompt 放进 messages 时（引擎代为追加），提示词同样逐字保留。"""
    steps = _mixed_plan()
    usable = _final_usable(fmt, steps, BANDS["over_hard"], include_prompt=False)
    config = _band_config(usable)
    records = _drive(tmp_path, fmt, steps, config, include_prompt=False)
    for rec in records:
        texts = _real_user_texts(rec["view"], fmt)
        assert texts and texts[-1] == rec["prompt"], f"[{fmt}] 提示词未被逐字保留"


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r1_prompt_survives_squeeze(tmp_path, fmt):
    """R1：轮内 squeeze 掩蔽旧工具结果后，提示词仍逐字在视图末尾。"""
    steps = _mixed_plan()
    hist = _plan_histories(fmt, steps)[-1]
    est = estimate_messages_tokens(to_canonical(hist, fmt), cjk=1.0, ascii=0.25)
    config = _band_config(_final_usable(fmt, steps, 0.5))
    records = _drive(tmp_path, fmt, steps, config)
    view = records[-1]["view"]
    squeezed = records[-1]["engine"].squeeze("audit", view, est, int(est * 0.7))
    texts = _real_user_texts(squeezed, fmt)
    assert texts and texts[-1] == steps[-1]["prompt"], f"[{fmt}] squeeze 后提示词被破坏"
    # squeeze 确实掩蔽了旧工具结果（非空转）
    assert _POINTER_PREFIX in _view_text(squeezed, fmt), "squeeze 未产生掩蔽指针（测试空转）"


# ---------------------------------------------------------------------------
# R10：事实层只追加、不改输入
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r10_inputs_not_mutated_and_facts_append_only(tmp_path, fmt):
    """R10：before_turn / after_turn / squeeze 深比较不改 messages/task_board；
    facts.jsonl 旧内容始终是新内容的前缀（只追加）。"""
    steps = _mixed_plan()
    usable = _final_usable(fmt, steps, BANDS["soft"])
    config = _band_config(usable)
    engine = CondenseEngine(tmp_path, config)
    messages: list[dict] = []
    facts_prev = b""
    facts_path = None
    for i, step in enumerate(steps, start=1):
        turn_msgs = _turn_messages(
            fmt, i, step["prompt"], step.get("tool", "T" * 300), step.get("reply", f"第{i}轮完成。"),
            step.get("tool_name", "run_batch"), step.get("tool_path", ""),
        )
        board = [
            {"id": f"task_{i}", "title": f"任务{i}", "status": "done" if i % 2 else "in_progress"},
        ] if i in (1, 3) else None
        hist = messages + [turn_msgs[0]]
        hist_snap = copy.deepcopy(hist)
        board_snap = copy.deepcopy(board)
        view = engine.before_turn("audit", step["prompt"], hist, board, None, fmt)
        assert hist == hist_snap, f"[{fmt}] before_turn 修改了传入 messages（第{i}步）"
        assert board == board_snap, f"[{fmt}] before_turn 修改了传入 task_board（第{i}步）"
        view_snap = copy.deepcopy(view.messages)
        engine.after_turn("audit", messages + turn_msgs, board, fmt)
        assert (messages + turn_msgs) == hist_snap + turn_msgs[1:], (
            f"[{fmt}] after_turn 修改了传入 messages（第{i}步）"
        )
        assert board == board_snap, f"[{fmt}] after_turn 修改了传入 task_board（第{i}步）"
        # facts.jsonl 只追加
        if facts_path is None:
            for p in Path(tmp_path).rglob("facts.jsonl"):
                facts_path = p
                break
        if facts_path is not None:
            data = facts_path.read_bytes()
            assert data.startswith(facts_prev), f"[{fmt}] facts.jsonl 旧内容被改写（第{i}步）"
            facts_prev = data
        messages = messages + turn_msgs
    # squeeze 同样不改输入（给足上下文确保 squeeze 路径真的执行）
    extra_prompt = "补一步：确认 src/report_gen.py 的导出开关。"
    final_hist = messages + _user_only(fmt, extra_prompt)
    view = engine.before_turn("audit", extra_prompt, final_hist, None, None, fmt)
    snap = copy.deepcopy(final_hist)
    squeezed = engine.squeeze("audit", view, 100000, 50000)
    assert final_hist == snap, f"[{fmt}] squeeze 修改了传入 messages"
    assert squeezed.messages == view.messages or _POINTER_PREFIX in _view_text(squeezed, fmt)


# ---------------------------------------------------------------------------
# R2：提示词优先级高于软水位；视图永不超过硬水位
# ---------------------------------------------------------------------------

def _r2_plan() -> list[dict]:
    """7 轮：第 1 轮主题 A（src/auth_service.py），2-6 轮无关大段，第 7 轮回指主题 A。"""
    steps = [
        {
            "prompt": "请修复 src/auth_service.py 里端口 9001 的登录超时，AUTH_MARKER_001",
            "tool": "AUTH 执行记录：" + ("步骤日志" * 240) + " timeout=30s",
            "reply": "src/auth_service.py 的登录超时已修复。",
            "tool_path": "src/auth_service.py",
        }
    ]
    for i in range(2, 7):
        steps.append(
            {
                "prompt": f"处理第{i}个独立需求：更新 conf/topic_{i}.yaml 的参数 offset_{i}，UNREL_MARKER_{i:03d}",
                "tool": f"TOPIC{i} 执行记录：" + ("过程日志" * 240) + f" offset_{i}=ok",
                "reply": f"conf/topic_{i}.yaml 的参数已更新。",
                "tool_path": f"conf/topic_{i}.yaml",
            }
        )
    steps.append(
        {
            "prompt": "再看一下 src/auth_service.py，端口 9001 当时的超时修复方案是什么？AUTH_MARKER_007",
            "tool": "AUTH 复核记录：" + ("回溯日志" * 240),
            "reply": "已复核 src/auth_service.py 的修复方案。",
            "tool_path": "src/auth_service.py",
        }
    )
    return steps


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r2_related_segment_kept_over_soft_but_capped_at_hard(tmp_path, fmt):
    """R2：超软水位时强关联旧段保留原文细节（L0）；视图不超过硬水位 0.9。"""
    steps = _r2_plan()
    usable = _final_usable(fmt, steps, 0.97)  # 超硬水位：压缩必须发生
    config = _band_config(usable)
    records = _drive(tmp_path, fmt, steps, config)
    view = records[-1]["view"]
    meta = view.meta
    # 1) 相关旧段（第 1 轮）保持 L0，原文细节（用户消息标记）仍在视图里
    assert meta["levels"].get("s001") == "L0", (
        f"[{fmt}] 提示词强关联的旧段未被保留原文：levels={meta['levels']}"
    )
    assert "AUTH_MARKER_001" in _view_text(view, fmt), f"[{fmt}] 相关段用户原话标记丢失"
    # 2) 硬水位上限：视图估算不得超过 0.9*usable
    hard_target = max(1, int(usable * 0.9))
    assert meta["token_estimate"] <= hard_target, (
        f"[{fmt}] 视图超硬水位：{meta['token_estimate']} > {hard_target}"
    )
    # 3) 压缩确实发生（非空转）：存在掩蔽指针或有段被降级
    downgraded = [sid for sid, lv in meta["levels"].items() if sid != "s007" and lv != "L0"]
    assert _POINTER_PREFIX in _view_text(view, fmt) or downgraded, (
        f"[{fmt}] 超硬水位但没有任何压缩动作"
    )


# ---------------------------------------------------------------------------
# R3：降级顺序
# ---------------------------------------------------------------------------

def _r3_plan(final_related: bool) -> list[dict]:
    """6 个无关已收尾大段（turns 1-6）+ 第 7 轮提示词（可相关/无关）。"""
    steps = []
    for i in range(1, 7):
        steps.append(
            {
                "prompt": f"第{i}项任务：调整 src/pkg_{i}/handler.py 的批次大小 batch_{i}，PKG_MARKER_{i:03d}",
                "tool": f"PKG{i} 批处理输出：" + ("批记录" * 250) + f" batch_{i}=done",
                "reply": f"src/pkg_{i}/handler.py 的批次大小已调整。",
                "tool_path": f"src/pkg_{i}/handler.py",
                "tool_name": "run_batch",
            }
        )
    if final_related:
        prompt = "回头核对 src/pkg_1/handler.py 的批次大小 batch_1 当前取值，PKG_MARKER_007"
        path = "src/pkg_1/handler.py"
    else:
        prompt = "新建 src/omega_final/launcher.py 的启动脚本，OMEGA_MARKER_007"
        path = "src/omega_final/launcher.py"
    steps.append(
        {
            "prompt": prompt,
            "tool": "OMEGA 输出：" + ("启动记录" * 250),
            "reply": "src/omega_final/launcher.py 已就绪。",
            "tool_path": path,
            "tool_name": "run_batch",
        }
    )
    return steps


def _r3_config(usable: int) -> Config:
    # tail_turns=50 让预算尾窗装下全部旧段，降级完全由 run_downgrade 的阶梯决定
    return _band_config(
        usable,
        tail_turns=50,
        tail_min_turns=2,
    )


@pytest.mark.parametrize("fmt", ALL_FMTS)
@pytest.mark.parametrize("mode,div", [("mask_only", 0.90), ("fold_only", 1.3)])
def test_r3_mask_before_segment_downgrade(tmp_path, fmt, mode, div):
    """R3 前半：先掩旧工具结果，掩无可掩才并入段；无关段按最旧优先并入（L3），不跳级。"""
    steps = _r3_plan(final_related=False)
    usable = _final_usable(fmt, steps, div)
    config = _r3_config(usable)
    records = _drive(tmp_path, fmt, steps, config)
    view = records[-1]["view"]
    levels = view.meta["levels"]
    text = _view_text(view, fmt)
    old_sids = [f"s{i:03d}" for i in range(1, 7)]
    if mode == "mask_only":
        # 预算缺口可全靠掩蔽填平：所有旧段保持 L0，且确实发生了掩蔽
        assert all(levels.get(s) == "L0" for s in old_sids), f"[{fmt}/{mode}] 掩蔽未先行，段被提前并入：{levels}"
        assert _POINTER_PREFIX in text, f"[{fmt}/{mode}] 没有掩蔽指针"
    else:
        # 掩蔽不够：最旧的无关段先并入 L3（原文离开视图、索引行还在）；
        # 并入的段按最旧优先；留至少一个 L0 段证明未全部压光
        assert levels.get("s001") == "L3", f"[{fmt}/{mode}] 最旧无关段未先并入 L3：{levels}"
        folded = [s for s in old_sids if levels.get(s) == "L3"]
        assert folded == sorted(folded), f"[{fmt}/{mode}] 并入不是最旧优先：{folded}"
        assert levels.get("s006") == "L0", f"[{fmt}/{mode}] 最新无关段也被并入（档位过深）：{levels}"
        assert "【索引】" in text, f"[{fmt}/{mode}] 已并入段没有索引行"


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r3_related_downgraded_only_after_unrelated_exhausted(tmp_path, fmt):
    """R3 后半：相关段被并入的前提是无关段已全部并入（L3+）。"""
    steps = _r3_plan(final_related=True)
    # 极深压缩：必须动到相关段
    usable = _final_usable(fmt, steps, 10.0)
    config = _r3_config(usable)
    records = _drive(tmp_path, fmt, steps, config)
    levels = records[-1]["view"].meta["levels"]
    old_unrelated = [f"s{i:03d}" for i in range(2, 7)]
    related = "s001"
    assert levels.get(related) in ("L3", "L4"), (
        f"[{fmt}] 该预算下相关段也应参与并入（场景未触达相关段阶梯）：{levels}"
    )
    bad = [s for s in old_unrelated if levels.get(s) == "L0"]
    assert not bad, f"[{fmt}] 相关段已并入但无关段仍保留原文在 {bad}（降级顺序违例）：{levels}"
    assert levels.get("s007") == "L0", f"[{fmt}] 当前轮段被并入：{levels}"


# ---------------------------------------------------------------------------
# R4：连续互不相干提示词 → 旧段更快降级
# ---------------------------------------------------------------------------

_LEVEL_RANK = {"L0": 0, "L3": 1, "L4": 2}


def _r4_steps_unrelated() -> list[dict]:
    # R4 场景用大体量纯文字回复（工具输出很小、掩蔽省不出量），
    # 让“并入”成为唯一的压缩手段，专测连击 streak 对并入次序的影响
    steps = [
        {
            "prompt": "请修复 src/auth_service.py 里端口 9001 的登录超时问题，AUTH_MARKER_001",
            "tool": "AUTH 执行记录：timeout=30s",
            "reply": "src/auth_service.py 的登录超时已修复。" + ("过程记录" * 100),
            "tool_path": "src/auth_service.py",
        }
    ]
    for i in range(2, 6):
        steps.append(
            {
                "prompt": f"独立任务{i}：更新 src/feat_{i}/planview_{i}.yaml 的开关 flag_{i}，FEAT_MARKER_{i}",
                "tool": f"FEAT{i} 输出：flag_{i}=ok",
                "reply": f"src/feat_{i}/planview_{i}.yaml 已更新。" + ("过程记录" * 100),
                "tool_path": f"src/feat_{i}/planview_{i}.yaml",
            }
        )
    return steps


def _r4_steps_related() -> list[dict]:
    base = _r4_steps_unrelated()[:1]
    for i in range(2, 6):
        base.append(
            {
                "prompt": (
                    f"再看一下 src/auth_service.py 端口 9001 登录超时的修复记录，"
                    f"补充核对第{i}次，AUTH_FOLLOWUP_{i}"
                ),
                "tool": f"AUTH 复核{i}：已核对",
                "reply": f"第{i}次复核 src/auth_service.py 完成。" + ("复核记录" * 100),
                "tool_path": "src/auth_service.py",
            }
        )
    return base


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r4_unrelated_streak_ages_segments_faster(tmp_path, fmt):
    """R4：预算自然增长下，互不相干连击让旧段并入（L3，原文离开视图）；
    持续相关的会话里旧段保持原文（相关段不被并入）。"""
    cfg_base = dict(tail_turns=1, tail_min_turns=1, related_top_k=5)
    plan_a = _r4_steps_unrelated()
    plan_b = _r4_steps_related()
    # usable = 全量估算 / 0.85 → 软水位 ≈ 全量的 0.7/0.85 ≈ 82%，会话后半段自然过软水位
    usable = _final_usable(fmt, plan_a, 0.85)
    config = _band_config(usable, **cfg_base)
    recs_a = _drive(tmp_path / "a", fmt, plan_a, config)
    recs_b = _drive(tmp_path / "b", fmt, plan_b, config)
    lv_a5 = recs_a[4]["view"].meta["levels"]
    lv_b5 = recs_b[4]["view"].meta["levels"]
    assert any(r["view"].meta["compression_event"] for r in recs_a), "场景未触发任何压缩事件"
    # 连击：旧段在连续无关提示词下被并入（原文离开视图、索引行保留）
    assert lv_a5.get("s001") == "L3", f"[{fmt}] 连击后旧段未并入 L3：{lv_a5}"
    states_a = recs_a[-1]["engine"]._store("audit").load_segments()
    assert states_a["s001"]["unrelated_streak"] >= 1, "连击场景未记录 unrelated_streak"
    # 相关跟进：s001 持续被触及，保持原文
    assert lv_b5.get("s001") == "L0", f"[{fmt}] 持续相关的旧段被并入：{lv_b5}"
    states_b = recs_b[-1]["engine"]._store("audit").load_segments()
    assert states_b["s001"]["unrelated_streak"] == 0, "持续相关会话不应累计 streak"
    assert _LEVEL_RANK.get(lv_a5.get("s001"), 0) > _LEVEL_RANK.get(lv_b5.get("s001"), 0), (
        f"[{fmt}] 连击会话没有比相关会话压缩得更狠：A={lv_a5} B={lv_b5}"
    )


# ---------------------------------------------------------------------------
# R5：老化按轮计；尾部窗口（默认 5 轮）内保持原文
# ---------------------------------------------------------------------------

def _r5_steps(heavy_turn3: bool) -> list[dict]:
    steps = []
    for i in range(1, 8):
        n_tools = 11 if (heavy_turn3 and i == 3) else 1
        steps.append(
            {
                "prompt": f"第{i}轮独立需求：调整 src/zone_{i}/dialpad_{i}.ini 的参数 zone_{i}_param，ZONE_MARKER_{i:02d}",
                "tool": f"ZONE{i} 输出：" + ("设置行" * 40) + " ok",
                "reply": f"src/zone_{i}/dialpad_{i}.ini 已调整。",
                "tool_path": f"src/zone_{i}/dialpad_{i}.ini",
                "tool_name": "apply_setting",
                "n_tool_rounds": n_tools,
            }
        )
    return steps


def _drive_r5(store_dir, fmt: str, steps: list[dict], config: Config):
    """R5 专用驱动：支持一轮内多个工具调用轮（heavy_turn3），其余同 _drive。"""
    engine = CondenseEngine(store_dir, config)
    messages: list[dict] = []
    records: list[dict] = []
    for i, step in enumerate(steps, start=1):
        prompt = step["prompt"]
        n = int(step.get("n_tool_rounds", 1))
        turn_msgs = []
        for k in range(n):
            tid = f"c{i}_{k}"
            if fmt == FMT_OPENAI:
                turn_msgs.extend(
                    [
                        {"role": "user", "content": prompt} if k == 0 else None,
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": tid,
                                    "type": "function",
                                    "function": {
                                        "name": "apply_setting",
                                        "arguments": json.dumps({"path": step.get("tool_path", ""), "k": k}),
                                    },
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": tid, "name": "apply_setting", "content": step.get("tool", "")},
                    ]
                )
            elif fmt == FMT_ANTHROPIC:
                turn_msgs.extend(
                    [
                        {"role": "user", "content": [{"type": "text", "text": prompt}]} if k == 0 else None,
                        {
                            "role": "assistant",
                            "content": [{"type": "tool_use", "id": tid, "name": "apply_setting", "input": {"k": k}}],
                        },
                        {
                            "role": "user",
                            "content": [{"type": "tool_result", "tool_use_id": tid, "content": step.get("tool", "")}],
                        },
                    ]
                )
            elif fmt == FMT_GEMINI:
                turn_msgs.extend(
                    [
                        {"role": "user", "parts": [{"text": prompt}]} if k == 0 else None,
                        {
                            "role": "model",
                            "parts": [
                                {"functionCall": {"id": tid, "name": "apply_setting", "args": {"k": k}}}
                            ],
                        },
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "functionResponse": {
                                        "id": tid,
                                        "name": "apply_setting",
                                        "response": {"content": step.get("tool", "")},
                                    }
                                }
                            ],
                        },
                    ]
                )
            else:
                turn_msgs.extend(
                    [
                        {"role": "user", "content": prompt} if k == 0 else None,
                        {
                            "type": "function_call",
                            "call_id": tid,
                            "name": "apply_setting",
                            "arguments": json.dumps({"k": k}),
                        },
                        {"type": "function_call_output", "call_id": tid, "output": step.get("tool", "")},
                    ]
                )
        turn_msgs = [m for m in turn_msgs if m is not None]
        reply = {"role": "assistant", "content": step.get("reply", "done")}
        if fmt == FMT_ANTHROPIC:
            reply = {"role": "assistant", "content": [{"type": "text", "text": step.get("reply", "done")}]}
        elif fmt == FMT_GEMINI:
            reply = {"role": "model", "parts": [{"text": step.get("reply", "done")}]}
        turn_msgs.append(reply)
        hist = messages + [turn_msgs[0]]
        view = engine.before_turn("audit", prompt, hist, None, step.get("usage"), fmt)
        messages = messages + turn_msgs
        engine.after_turn("audit", messages, None, fmt)
        records.append({"prompt": prompt, "view": view, "messages_after": list(messages)})
    return records


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r5_tail_window_by_budget_and_min_turns(tmp_path, fmt):
    """R5（预算尾部窗口）：从最新往旧按预算装轮；
    短对话（轻内容）保留更多轮，大工具输出的轮吃掉预算只保留更少轮；
    预算再紧也至少保留 ``tail_min_turns`` 轮原文。"""
    steps_light = _r5_steps(heavy_turn3=False)
    steps_heavy = _r5_steps(heavy_turn3=True)
    # usable 取轻会话全量估算 / 0.75：软水位 ≈ 全量的 93%，轻会话只并入最旧一两轮；
    # 重会话（第 3 轮 4 个工具轮）内容约为轻会话 2 倍，同样的预算只装得下最近两三轮，
    # 且两轮重内容仍装得进硬水位（最少 2 轮的下限在软水位档不被击穿）
    usable = _final_usable(fmt, steps_light, 0.75)
    config = _band_config(usable, milestone_max_steps=0, tail_turns=0, tail_min_turns=2)
    recs_l = _drive_r5(tmp_path / "light", fmt, steps_light, config)
    recs_h = _drive_r5(tmp_path / "heavy", fmt, steps_heavy, config)
    assert any(r["view"].meta["compression_event"] for r in recs_l + recs_h), "场景未触发任何压缩事件"

    def l0_turns(levels: dict) -> set[int]:
        return {int(sid.split(".")[0][1:]) for sid, lv in levels.items() if lv == "L0"}

    lv7 = recs_l[6]["view"].meta["levels"]
    l0_light = l0_turns(lv7)
    # 轻会话：多轮留在原文窗口内（软目标装得下就尽量装）
    assert len(l0_light) >= 4, f"[{fmt}] 轻会话尾窗轮数过少：{lv7}"
    assert "ZONE_MARKER_07" in _view_text(recs_l[6]["view"], fmt), f"[{fmt}] 最新轮原文丢失"
    # 重会话：大工具输出吃掉预算，窗口内轮数变少
    l0_heavy = l0_turns(recs_h[6]["view"].meta["levels"])
    assert len(l0_heavy) < len(l0_light), (
        f"[{fmt}] 大工具输出没有让尾窗变少：light={sorted(l0_light)} heavy={sorted(l0_heavy)}"
    )
    # 两种会话都至少保留 tail_min_turns=2 轮原文（含当前轮）
    assert len(l0_heavy) >= 2, f"[{fmt}] 预算紧张时未保住最少 2 轮原文：{recs_h[6]['view'].meta['levels']}"
    assert lv7.get("s007") == "L0", f"[{fmt}] 当前轮段被并入：{lv7}"


# ---------------------------------------------------------------------------
# R6：历史用户消息参与压缩（U0/U1/U2 放宽），当前轮不压；约束逐字保留
# ---------------------------------------------------------------------------

def _r6_rule_prompt() -> str:
    return (
        "必须使用 utf8 编码输出所有结果，AUTH_RULE_MARKER 不要动 conf/auth.yaml 的端口配置，"
        "也不要删除 logs/auth_trace.log 的历史日志，后续所有脚本都要先备份再修改，"
        "测试结果统一写入 out/auth_report.txt 并保持追加模式，不要覆盖旧报告内容，"
        "并且所有改动必须先在沙箱环境跑一轮冒烟测试再合入主分支，违反就全部回滚，"
        "另外每天的巡检结果要同步到 ops/daily_report.md 的固定段落里。"
    )


def _r6_steps() -> list[dict]:
    steps = [
        {
            "prompt": _r6_rule_prompt(),
            "tool": "AUTH 设置输出：" + ("配置行" * 80) + " utf8=ok",
            "reply": "conf/auth.yaml 已按要求检查完毕。",
            "tool_path": "conf/auth.yaml",
        }
    ]
    for i in range(2, 8):
        steps.append(
            {
                "prompt": f"第{i}轮新需求：更新 src/hub_{i}/gauge_{i}.json 的字段 hub_{i}_field，HUB_MARKER_{i}",
                "tool": f"HUB{i} 输出：" + ("字段行" * 80) + " ok",
                "reply": f"src/hub_{i}/gauge_{i}.json 已更新。",
                "tool_path": f"src/hub_{i}/gauge_{i}.json",
            }
        )
    return steps


_R6_CONFIG = dict(
    tail_turns=1,          # 第 2 轮起 s001 即出尾窗，便于观察并入后的索引行老化
    user_summary_age=4,
)


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r6_history_user_messages_graduated_but_rules_kept(tmp_path, fmt):
    """R6：并入段的用户原话在索引行按 age 放宽为摘句→转述；当前轮永不压；
    用户约束句经常驻约束块逐字保留；约束句在任何轮都逐字在。"""
    steps = _r6_steps()
    # usable = 全量估算 / 1.05 → 软水位 ≈ 全量的 2/3，会话末段自然过软水位，s001 并入
    usable = _final_usable(fmt, steps, 1.05)
    config = _band_config(usable, **_R6_CONFIG)
    engine = CondenseEngine(tmp_path, config)
    messages: list[dict] = []
    records: list[dict] = []
    fold_turn: int | None = None
    for i, step in enumerate(steps, start=1):
        turn_msgs = _turn_messages(
            fmt, i, step["prompt"], step.get("tool", "T" * 200), step.get("reply", "完成。"),
            "apply_setting", step.get("tool_path", ""),
        )
        hist = messages + [turn_msgs[0]]
        view = engine.before_turn("audit", step["prompt"], hist, None, None, fmt)
        messages = messages + turn_msgs
        engine.after_turn("audit", messages, None, fmt)
        lv = dict(view.meta["levels"])
        if fold_turn is None and lv.get("s001") in ("L3", "L4"):
            fold_turn = i
        records.append({"prompt": step["prompt"], "view": view, "levels": lv})

    # s001 并入摘要块，条目是用户原话的逐字子串（带来源段号）
    blob = engine._store("audit").load_blob()
    assert "s001" in blob.get("covered_seg_ids", []), f"[{fmt}] s001 未并入摘要块：{blob.get('covered_seg_ids')}"
    s001_items = [it for it in blob.get("items", []) if "s001" in (it.get("source_seg_ids") or [])]
    assert s001_items, f"[{fmt}] s001 没有产生任何摘要块条目"
    raw1 = _r6_rule_prompt()
    # 条目必须逐字摘自段原文（从事实层重切出 s001 的原文做逐字校验）
    from autocondense.segmenter import segments_from_facts

    seg1_raw = ""
    for seg in segments_from_facts(engine._store("audit").read_facts()):
        if seg["seg_id"] == "s001":
            seg1_raw = seg.get("raw_text", "")
            break
    assert seg1_raw
    for it in s001_items:
        assert it["text"] in seg1_raw, f"[{fmt}] 条目不是段原文逐字子串：{it['text'][:60]}"
    assert any(it["text"] in raw1 for it in s001_items), f"[{fmt}] 没有条目来自用户原话"
    assert fold_turn is not None

    # 并入当轮：索引行带核心句或转述 + 回取指针（不同格式的并入时点略有差异，
    # age < user_summary_age 渲染 U1 摘句、之后渲染 U2 转述，两者都合法）；
    # v1.1.0 紧凑格式：行尾指针写成 〔sNNN〕，取回工具名只在块首说明一次
    rec_fold = records[fold_turn - 1]
    index_fold = _synth_block(rec_fold["view"], fmt, "【索引】")
    assert "- s001 | 第1轮" in index_fold, f"[{fmt}] 索引行缺少 s001：{index_fold[:200]}"
    assert ("请求摘句" in index_fold) or ("转述：" in index_fold), (
        f"[{fmt}] 索引行既无 U1 摘句也无 U2 转述：{index_fold[:300]}"
    )
    assert "〔s001〕" in index_fold, f"[{fmt}] 索引行缺回取指针：{index_fold[:300]}"
    # 常驻约束块逐字保留约束句
    text_fold = _view_text(rec_fold["view"], fmt)
    assert "【常驻约束】" in text_fold, f"[{fmt}] 常驻约束块缺失"
    assert "必须使用 utf8 编码输出所有结果，AUTH_RULE_MARKER 不要动 conf/auth.yaml 的端口配置" in text_fold, (
        f"[{fmt}] 约束句未逐字保留"
    )

    # 末轮（age ≥ user_summary_age）→ U2 一行转述
    lv_last = records[-1]["levels"]
    text_last = _view_text(records[-1]["view"], fmt)
    assert lv_last.get("s001") in ("L3", "L4"), f"[{fmt}] s001 末轮应为 L3+：{lv_last}"
    assert "转述：" in text_last, f"[{fmt}] U2 级未按转述渲染"
    # 约束句在任何轮都逐字在（常驻约束块不受压缩影响）
    assert "必须使用 utf8 编码输出所有结果" in text_last, f"[{fmt}] 约束句在 U2 阶段丢失"

    # 当前轮永不压：每轮 active 段都是 L0，当前提示词逐字在
    for idx, rec in enumerate(records):
        active_sid = f"s{idx + 1:03d}"
        assert rec["levels"].get(active_sid) == "L0", f"[{fmt}] 第{idx + 1}轮当前段被压：{rec['levels']}"
        assert _real_user_texts(rec["view"], fmt)[-1] == rec["prompt"], f"[{fmt}] 第{idx + 1}轮提示词不逐字"


# ---------------------------------------------------------------------------
# R7：并入单向且幂等（已并入的段不回原文、条目不再改写）
# ---------------------------------------------------------------------------

def _r7_steps() -> list[dict]:
    steps = [
        {
            "prompt": "请修复 src/billing_service.py 的发票金额 rounding 问题，BILL_MARKER_001",
            "tool": "BILL 输出：" + ("金额行" * 80) + " rounding=half_up",
            "reply": "src/billing_service.py 的 rounding 已修复。",
            "tool_path": "src/billing_service.py",
        },
        {
            "prompt": "新任务：给 src/notify_gate/alerter.py 加上重试间隔 jitter，NOTE_MARKER_002",
            "tool": "NOTE 输出：" + ("重试行" * 80) + " jitter=on",
            "reply": "src/notify_gate/alerter.py 已加 jitter。",
            "tool_path": "src/notify_gate/alerter.py",
        },
        {
            "prompt": "把 src/notify_gate/alerter.py 的重试改成指数退避，NOTE_MARKER_003",
            "tool": "NOTE2 输出：" + ("退避行" * 80) + " backoff=exp",
            "reply": "重试已改为指数退避。",
            "tool_path": "src/notify_gate/alerter.py",
        },
        {
            "prompt": "决定采用方案 B：用消息队列缓冲 src/notify_gate/alerter.py 的告警，NOTE_MARKER_004",
            "tool": "NOTE3 输出：" + ("队列行" * 80) + " queue=on",
            "reply": "告警已改为消息队列缓冲。",
            "tool_path": "src/notify_gate/alerter.py",
        },
    ]
    return steps


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r7_fold_is_once_and_immutable(tmp_path, fmt):
    """R7：段并入摘要块是单向的——covered 集合单调增长、不回退；条目并入后不再改写；
    重复 before_turn（noop）不产生新条目；重启引擎（重读磁盘）状态一致。"""
    steps = _r7_steps()
    # usable = 全量估算 / 1.05 → 软水位 ≈ 全量的 2/3，会话末段自然过软水位
    usable = _final_usable(fmt, steps, 1.05)
    config = _band_config(usable, tail_turns=1, tail_min_turns=1)
    engine = CondenseEngine(tmp_path, config)
    messages: list[dict] = []
    store = engine._store("audit")
    covered_after_fold: set[str] | None = None
    items_snapshot: list[dict] | None = None
    for i, step in enumerate(steps, start=1):
        turn_msgs = _turn_messages(
            fmt, i, step["prompt"], step.get("tool", "T" * 200), step.get("reply", "完成。"),
            "apply_setting", step.get("tool_path", ""),
        )
        hist = messages + [turn_msgs[0]]
        view = engine.before_turn("audit", step["prompt"], hist, None, None, fmt)
        if i == 3:
            # 同一输入重复调用一次：covered 与条目都不变
            view_again = engine.before_turn("audit", step["prompt"], hist, None, None, fmt)
            assert _canon(view_again, fmt) == _canon(view, fmt), f"[{fmt}] 重复 before_turn 视图发生变化"
        messages = messages + turn_msgs
        engine.after_turn("audit", messages, None, fmt)
        blob = store.load_blob()
        covered = set(blob.get("covered_seg_ids") or [])
        if covered_after_fold is not None:
            assert covered_after_fold <= covered, f"[{fmt}] covered 集合回退（并入不单向）：{covered_after_fold} -> {covered}"
        if covered:
            covered_after_fold = covered
        if covered_after_fold and items_snapshot is None:
            items_snapshot = copy.deepcopy(blob.get("items") or [])
        if items_snapshot is not None:
            current = {it["id"]: it for it in (blob.get("items") or [])}
            for it in items_snapshot:
                got = current.get(it["id"])
                assert got is not None, f"[{fmt}] 条目 {it['id']} 被删除"
                assert got["text"] == it["text"] and got["kind"] == it["kind"], (
                    f"[{fmt}] 条目 {it['id']} 在后续轮次被改写"
                )

    assert covered_after_fold, f"[{fmt}] 整个会话没有任何段并入摘要块"
    # 重启引擎（新实例、重读磁盘）：covered 与条目不变
    engine2 = CondenseEngine(tmp_path, config)
    extra_prompt = "补一条：确认 src/notify_gate/alerter.py 的队列开关。"
    engine2.before_turn("audit", extra_prompt, messages + _user_only(fmt, extra_prompt), None, None, fmt)
    blob2 = store.load_blob()
    assert covered_after_fold <= set(blob2.get("covered_seg_ids") or []), f"[{fmt}] 重启后 covered 集合回退（应单调不减）"
    blob2_items = {it["id"]: it for it in (blob2.get("items") or [])}
    for it in items_snapshot:
        got = blob2_items.get(it["id"])
        assert got is not None and got["text"] == it["text"] and got["kind"] == it["kind"], (
            f"[{fmt}] 重启后旧条目 {it['id']} 被改写或删除"
        )


# ---------------------------------------------------------------------------
# R13：确定性与前缀稳定
# ---------------------------------------------------------------------------

def _dump_view(view: View, fmt: str) -> str:
    """视图逐字节序列化（messages + meta，键排序，无时间戳）。"""
    return json.dumps(
        {"messages": _canon(view, fmt), "meta": view.meta},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r13_same_input_same_view_bytes(tmp_path, fmt):
    """R13：同一输入在两个全新 store 上跑，每一步视图逐字节相同（含 meta）。"""
    steps = _mixed_plan()
    usable = _final_usable(fmt, steps, BANDS["soft"])
    config = _band_config(usable)
    recs_a = _drive(tmp_path / "run1", fmt, steps, config)
    recs_b = _drive(tmp_path / "run2", fmt, steps, config)
    assert len(recs_a) == len(recs_b)
    for i, (ra, rb) in enumerate(zip(recs_a, recs_b)):
        da, db = _dump_view(ra["view"], fmt), _dump_view(rb["view"], fmt)
        assert da == db, f"[{fmt}] 第{i + 1}步两次运行视图不一致（确定性破坏）"


def _cross_process_run(hash_seed: int) -> str:
    """子进程跑一段含压缩事件的会话，返回最终视图的 JSON（供跨进程比对）。"""
    import os
    import subprocess
    import sys

    script = r"""
import json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ".")
from autocondense import CondenseEngine, Config

cfg = Config(usable_tokens=2600, reserve_tokens=10, tail_turns=5, tail_min_turns=2)
eng = CondenseEngine(Path(tempfile.mkdtemp()), cfg)
def turn(i, marker, path):
    return [
        {"role": "user", "content": f"处理任务{i}：修改 {path} 的参数 {marker}"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function",
             "function": {"name": "run_batch", "arguments": "{\"path\": \"%s\"}" % path}}],
        },
        {"role": "tool", "tool_call_id": f"c{i}", "name": "run_batch",
         "content": f"{marker} 输出：" + ("日志" * 300)},
        {"role": "assistant", "content": f"{path} 已更新完成。"},
    ]
msgs = []
paths = ["src/alpha_one.py", "src/bravo_two.py", "src/charlie_three.py",
         "src/delta_four.py", "src/echo_five.py"]
for i, p in enumerate(paths, 1):
    tm = turn(i, f"K{i}", p)
    v = eng.before_turn("s", tm[0]["content"], msgs + [tm[0]], None, None, "openai")
    msgs = msgs + tm
    eng.after_turn("s", msgs, None, "openai")
from autocondense.formats import to_canonical
print(json.dumps({"messages": to_canonical(v.messages, "openai"), "meta": v.meta},
                 ensure_ascii=False, sort_keys=True, separators=(",", ":")))
"""
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(hash_seed)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(Path(__file__).resolve().parent.parent),
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"子进程失败(seed={hash_seed}): {proc.stderr[-500:]}"
    return proc.stdout.strip()


def test_r13_deterministic_across_hash_seeds(tmp_path):
    """R13：不同 PYTHONHASHSEED（集合迭代顺序不同）下视图逐字节相同。"""
    out1 = _cross_process_run(1)
    out2 = _cross_process_run(2)
    assert out1 == out2, "不同哈希种子下视图不一致（set/dict 迭代顺序泄漏进视图）"


@pytest.mark.parametrize("fmt", ALL_FMTS)
def test_r13_prefix_only_appends_between_compression_events(tmp_path, fmt):
    """R13：两次压缩事件之间，视图前缀只追加（canonical 前缀性质）。"""
    steps = _mixed_plan()
    usable = _final_usable(fmt, steps, BANDS["soft"])  # 前几轮低于软水位 → 增量追加
    config = _band_config(usable)
    records = _drive(tmp_path, fmt, steps, config)
    incremental_pairs = 0
    for prev, cur in zip(records, records[1:]):
        if cur["view"].meta.get("compression_event"):
            continue  # 压缩事件允许重排
        prev_canon = _canon(prev["view"], fmt)
        cur_canon = _canon(cur["view"], fmt)
        assert len(prev_canon) <= len(cur_canon) and cur_canon[: len(prev_canon)] == prev_canon, (
            f"[{fmt}] 增量步破坏前缀稳定：prev={len(prev_canon)} cur={len(cur_canon)}"
        )
        incremental_pairs += 1
    assert incremental_pairs >= 1, "场景中没有增量步（无法验证前缀稳定）"
