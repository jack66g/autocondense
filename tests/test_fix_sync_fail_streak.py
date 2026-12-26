"""修复验收测试：硬水位同步调用的连续失败熔断（summary_sync_max_fail_streak）。

背景：故障注入实测（假服务持续返回坏 JSON / 截断 / 乱码）里，单批上限调小后
每个任务批数更多、失败后对半拆批重试更多，一个任务挂起的时间更长，期间视图更
容易顶到硬水位 → 每一轮都再同步调用一次、再失败、再规则兜底：60 步里对硬水位
同步调用了 22 次，服务端请求 284 次。同步调用是「让用户当场等」的那一次，连续
失败时不应反复让用户陪等。

修法（docs/架构与逻辑.md §8 / §17）：会话数据记 ``sync_fail_streak``（随
session.json 落盘，崩溃 / 重启后延续）——同步调用失败（timeout / parse /
truncated / bad_response / http / internal_error）加一；任一模型结果成功（同步
调用成功，或后台任务提交 done / 推进批次）清零。连续失败达到
``summary_sync_max_fail_streak``（默认 3；0 = 关闭熔断）后，本会话不再发起同步
调用，直接走规则兜底，``fallback_reason`` 记 ``sync_fail_streak``、``sync_call``
保持假（没有发起就没有等待）；熔断期间后台任务照常生成与执行，成功一次即解除。

覆盖：
- 连续失败 3 次后第 4 次起不再调用；之后的步 fallback_reason == "sync_fail_streak"
  且 sync_call 为假；全程无硬破步、视图合法；
- 任一模型结果成功（后台任务提交 done）即清零，下一次到硬水位再次同步调用；
- 熔断状态随 session.json 落盘，新引擎实例打开同一 store 后延续；
- summary_sync_max_fail_streak=0 关闭熔断，每次到硬水位都调用；
- auth / quota 失败仍走「模型不可用」，不计入熔断；
- 配置默认值、from_dict / to_dict 往返与非负校验。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autocondense import CondenseEngine, Config, SummaryRunnerError  # noqa: E402
from autocondense.formats import content_text  # noqa: E402


def _text_of(message: dict) -> str:
    """视图消息的纯文本：OpenAI 形态（content 为 str）与 canonical 形态（块列表）都支持。"""
    content = message.get("content")
    if isinstance(content, str):
        return content
    return content_text(content or [])


# ---------------------------------------------------------------------------
# 基础设施（与本目录其他测试文件同样的宿主节奏：before_turn / after_turn / 任务循环）
# ---------------------------------------------------------------------------
class FakeRunner:
    """可编程假 runner：script 依次消费；Exception 抛出、其余原样返回。"""

    def __init__(self, script=None, default=None):
        self.script = list(script or [])
        self.default = default
        self.calls: list[dict] = []

    def __call__(self, job: dict):
        self.calls.append(job)
        if self.script:
            item = self.script.pop(0)
        elif self.default is not None:
            item = self.default
        else:
            item = make_llm_answer(job)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(job)
        return item


def make_llm_answer(job, *, goal="完成检查"):
    """按任务请求构造合法结果：每个覆盖段一条 done 条目 + 逐字事实。"""
    user = json.loads(job["request"]["user"])
    segs = user["segments"]
    n = len(segs)
    items: list[dict] = []
    facts: list[dict] = []
    covered: list[str] = []
    for s in segs:
        sid = s["seg_id"]
        items.append(
            {
                "id": f"n-{sid}",
                "kind": "done",
                "text": f"{sid} 的检查已完成，端口 8080，结果写入 out.log",
                "source_seg_ids": [sid],
                "status": "keep",
            }
        )
        covered.append(sid)
        msgs = s.get("user_messages") or []
        if msgs and len(msgs[0]) >= 8:
            facts.append({"text": msgs[0][:12], "source_seg_id": sid, "kind": "fact"})
    return {
        "items": items,
        "facts": facts,
        "state_delta": {
            "goal": goal, "task_progress": [], "next_step": "",
            "value_changes": [], "open_questions": [], "entities": [],
        },
        "coverage": {"seg_ids": covered, "complete": len(covered) == n},
    }


def run_pending_jobs(engine, sid, runner, limit=60):
    """宿主任务循环：取任务 → 执行 → 交结果，返回每次 submit 的返回值。"""
    out = []
    for _ in range(limit):
        job = engine.take_summary_job(sid)
        if job is None:
            break
        try:
            answer = runner(job)
            out.append(engine.submit_summary_result(sid, job["job_id"], answer))
        except Exception as exc:  # noqa: BLE001 - 与宿主一致：异常转 error 提交
            out.append(engine.submit_summary_result(sid, job["job_id"], None, error=str(exc)))
    return out


class Host:
    """最小宿主：before_turn / after_turn 驱动 + 摘要任务循环。"""

    def __init__(self, engine, sid):
        self.eng = engine
        self.sid = sid
        self.msgs: list[dict] = []

    def turn(self, user, assistant, *, runner=None):
        self.msgs.append({"role": "user", "content": user})
        kw: dict = {}
        if runner is not None:
            kw["summary_runner"] = runner
        view = self.eng.before_turn(self.sid, user, self.msgs, **kw)
        self.msgs.append({"role": "assistant", "content": assistant})
        result = self.eng.after_turn(self.sid, self.msgs)
        return view, result


def _big_assistant(tag, tokens_hint=1600):
    """大体量纯文字回复（无工具调用，掩蔽不了），把水位真实顶上去。"""
    n = max(40, int(tokens_hint // 18))
    return "。".join(f"{tag}巡检记录{i:04d}：各项指标平稳，未发现异常，无需处理" for i in range(n)) + "。"


def _user_prompt(i):
    return f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。"


_CFG = dict(
    usable_tokens=1200,
    reserve_tokens=60,
    tail_turns=0,
    tail_min_turns=2,
    summary_min_job_tokens=10**9,  # 关闭任务节流的自动阈值：是否发后台任务由用例自控
)


def _engine(tmp_path, name, runner=None, **cfg_over):
    cfg = Config(**{**_CFG, **cfg_over})
    return CondenseEngine(tmp_path / name, cfg, summary_runner=runner)


def _session(engine, sid):
    return engine._store(sid).load_session()


def _assert_views_legal(engine, sid, views, prompts, hard):
    """每步视图不超硬水位、当步提示词在视图里、消息非空（docs/架构与逻辑.md §1 底线）。"""
    assert len(views) == len(prompts), "步数与提示词数不一致"
    for i, (view, prompt) in enumerate(zip(views, prompts), start=1):
        tokens = int(view.meta.get("token_estimate", 0))
        assert tokens <= hard, f"步 {i} 硬破：{tokens} > {hard}"
        texts = [_text_of(m) for m in view.messages]
        assert texts, f"步 {i} 视图为空"
        assert any(prompt in t for t in texts), f"步 {i} 当前提示词不在视图"
        assert int(view.meta.get("summary", {}).get("sync_call", 0)) in (0, 1)


# ---------------------------------------------------------------------------
# 1. 连续失败 3 次后第 4 次起不再调用；之后的步记 sync_fail_streak 且不发起
# ---------------------------------------------------------------------------
def test_streak_trips_after_three_fails(tmp_path):
    runner = FakeRunner(default=SummaryRunnerError("timeout", "假服务超时"))
    # 构造时配 runner（模型模式：软到硬之间未写段保持原文，视图才会顶到硬水位）；
    # 宿主不执行后台任务（不取任务），runner.calls 只含硬水位同步调用。
    engine = _engine(tmp_path, "sf1", runner=runner)
    sid = "sf1"
    host = Host(engine, sid)
    hard = int(engine.config.usable_budget() * float(engine.config.hard_threshold))

    views, prompts = [], []
    for i in range(1, 9):  # 8 轮：第 2 轮起每轮 before_turn 顶硬水位
        view, _res = host.turn(_user_prompt(i), _big_assistant(f"a{i}"), runner=runner)
        views.append(view)
        prompts.append(_user_prompt(i))

    assert len(runner.calls) == 3, (
        f"连续失败 3 次后应不再发起同步调用，实际发起 {len(runner.calls)} 次"
    )
    streak = int(_session(engine, sid).get("sync_fail_streak") or 0)
    assert streak == 3, f"熔断计数应落盘为 3，实际 {streak}"

    # 熔断生效的步：fallback_reason == "sync_fail_streak" 且 sync_call 为假
    tripped = [
        v for v in views
        if str((v.meta.get("summary") or {}).get("fallback_reason") or "") == "sync_fail_streak"
    ]
    assert tripped, "熔断生效后应有步记 fallback_reason == sync_fail_streak"
    for v in tripped:
        summ = v.meta.get("summary") or {}
        assert not summ.get("sync_call"), "熔断期间不得记 sync_call（没有发起就没有等待）"
    # 熔断之前失败的步：sync_call 为真（发起过即为真），fallback_reason 记失败类别
    failed = [
        v for v in views
        if str((v.meta.get("summary") or {}).get("fallback_reason") or "") == "timeout"
    ]
    assert failed and all((v.meta.get("summary") or {}).get("sync_call") for v in failed), (
        "熔断之前的同步失败应 sync_call 为真且 fallback_reason == timeout"
    )
    _assert_views_legal(engine, sid, views, prompts, hard)


# ---------------------------------------------------------------------------
# 2. 任一模型结果成功（后台任务提交 done）即清零，下一次到硬水位再次同步调用
# ---------------------------------------------------------------------------
def _manual_job(engine, sid, *, job_id="j-manual-done"):
    """手工构造一条与当前摘要块版本对齐的后台升级任务（批 = 已收尾的非活跃段，
    全部记入已写快照——规则兜底早已把未写段写掉，这条任务按「重写已写段」的
    升级路径提交成功），绕开水位 / 升级时机，聚焦「后台任务成功提交 → 熔断清零」。"""
    store = engine._store(sid)
    memo = engine._memo_for(sid)
    session = store.load_session()
    blob = store.load_blob()
    written = engine._blob_written_set(blob)
    seg_map = engine._load_job_segments(store, memo, session)
    seg_states = store.load_segments()
    active_sid = max(seg_map.values(), key=lambda s: int(s["start_seq"]))["seg_id"]
    seg_ids = sorted(
        sid
        for sid, seg in seg_map.items()
        if sid != active_sid and bool(seg_states.get(sid, {}).get("closed"))
    )
    assert seg_ids, "前置：应有已收尾的非活跃段可供任务覆盖"
    turn = int(session.get("turn", 0) or 0) or 1
    job = engine._make_job_dict(
        job_id=job_id,
        batches=[seg_ids],
        batch_index=0,
        segments_by_id=seg_map,
        blob=blob,
        facts=store.read_facts(),
        current_turn=turn,
        task_state={},
        nominees=[],
        protected_ids=[],
        reason="soft_watermark",
        pressure=0.8,
        base_blob_version=int(blob.get("version", 0)),
        created_turn=turn,
    )
    job["pre_written_seg_ids"] = sorted(set(written) | set(seg_ids), key=lambda x: (len(x), x))
    store.save_summary_job(job)
    return job


def test_success_clears_streak_and_resumes_sync(tmp_path):
    sync = FakeRunner(default=SummaryRunnerError("timeout", "同步超时"))
    bg = FakeRunner(default=None)  # 后台 runner 正常（只在手工任务上执行）
    engine = _engine(tmp_path, "sf2", runner=bg, summary_min_job_tokens=20)
    sid = "sf2"
    host = Host(engine, sid)

    for i in range(1, 5):  # 前 4 轮：同步失败 3 次 → 熔断（自动生成的后台任务不执行，不影响计数）
        host.turn(_user_prompt(i), _big_assistant(f"b{i}"), runner=sync)
    assert len(sync.calls) == 3, f"前置：应恰好失败 3 次，实际 {len(sync.calls)}"
    assert int(_session(engine, sid).get("sync_fail_streak") or 0) == 3

    v5, _res = host.turn(_user_prompt(5), _big_assistant("b5"), runner=sync)
    assert len(sync.calls) == 3, "熔断期间不得再发起同步调用"
    assert str((v5.meta.get("summary") or {}).get("fallback_reason") or "") == "sync_fail_streak"

    _manual_job(engine, sid)  # 一条与当前摘要块版本对齐的后台任务
    submits = run_pending_jobs(engine, sid, bg)
    assert submits and submits[-1]["state"] == "done", f"前置：后台任务应提交成功（{submits}）"
    streak = int(_session(engine, sid).get("sync_fail_streak") or 0)
    assert streak == 0, f"任一模型结果成功后熔断计数应清零，实际 {streak}"

    v6, _res = host.turn(_user_prompt(6), _big_assistant("b6"), runner=sync)
    assert len(sync.calls) == 4, "清零后下一次到硬水位应再次发起同步调用"
    summ6 = v6.meta.get("summary") or {}
    assert summ6.get("sync_call"), "再次发起的同步调用应记 sync_call 为真"


# ---------------------------------------------------------------------------
# 3. 熔断状态随 session.json 落盘：新引擎实例打开同一 store 后延续
# ---------------------------------------------------------------------------
def test_streak_persists_across_engine_instances(tmp_path):
    root = tmp_path / "sf3"
    runner1 = FakeRunner(default=SummaryRunnerError("timeout", "超时"))
    cfg = Config(**{**_CFG, "summary_min_job_tokens": 10**9})
    engine1 = CondenseEngine(root, cfg, summary_runner=runner1)  # 宿主不执行后台任务
    sid = "sf3"
    host = Host(engine1, sid)
    for i in range(1, 6):  # 跑到熔断（3 次失败 + 第 4 个硬水位不再调用）
        host.turn(_user_prompt(i), _big_assistant(f"c{i}"), runner=runner1)
    assert len(runner1.calls) == 3
    assert int(_session(engine1, sid).get("sync_fail_streak") or 0) == 3

    runner2 = FakeRunner(default=SummaryRunnerError("timeout", "超时"))
    engine2 = CondenseEngine(root, Config(**{**_CFG, "summary_min_job_tokens": 10**9}), summary_runner=runner2)
    u6 = _user_prompt(6)
    host2_msgs = [dict(m) for m in engine2._store(sid).read_facts()]
    host2_msgs.append({"role": "user", "content": u6})
    view = engine2.before_turn(sid, u6, host2_msgs, summary_runner=runner2)
    assert len(runner2.calls) == 0, "熔断状态应随 session.json 延续：新实例不得再发起同步调用"
    summ = view.meta.get("summary") or {}
    assert str(summ.get("fallback_reason") or "") == "sync_fail_streak"
    assert not summ.get("sync_call")


# ---------------------------------------------------------------------------
# 4. summary_sync_max_fail_streak=0 关闭熔断：每次到硬水位都调用
# ---------------------------------------------------------------------------
def test_zero_disables_the_breaker(tmp_path):
    runner = FakeRunner(default=SummaryRunnerError("timeout", "超时"))
    engine = _engine(tmp_path, "sf4", runner=runner, summary_sync_max_fail_streak=0)  # 宿主不执行后台任务
    sid = "sf4"
    host = Host(engine, sid)
    for i in range(1, 7):
        host.turn(_user_prompt(i), _big_assistant(f"d{i}"), runner=runner)
    assert len(runner.calls) > 3, f"关闭熔断后每个硬水位步都应发起调用，实际仅 {len(runner.calls)} 次"
    streak = int(_session(engine, sid).get("sync_fail_streak") or 0)
    assert streak == len(runner.calls), "关闭熔断时计数照常累加（不清零也不截停）"


# ---------------------------------------------------------------------------
# 4b. summary_sync_max_fail_streak=None 同样关闭熔断（None = 未设置 = 按 0 处理）
# ---------------------------------------------------------------------------
def test_none_disables_the_breaker(tmp_path):
    runner = FakeRunner(default=SummaryRunnerError("timeout", "超时"))
    engine = _engine(tmp_path, "sf4b", runner=runner, summary_sync_max_fail_streak=None)  # 宿主不执行后台任务
    sid = "sf4b"
    host = Host(engine, sid)
    for i in range(1, 7):
        host.turn(_user_prompt(i), _big_assistant(f"n{i}"), runner=runner)
    assert len(runner.calls) > 3, f"None 关闭熔断后每个硬水位步都应发起调用，实际仅 {len(runner.calls)} 次"
    streak = int(_session(engine, sid).get("sync_fail_streak") or 0)
    assert streak == len(runner.calls), "关闭熔断时计数照常累加（不清零也不截停）"


# ---------------------------------------------------------------------------
# 5. auth / quota 失败仍走「模型不可用」，不计入熔断
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["auth", "quota"])
def test_auth_quota_still_marks_unavailable(tmp_path, kind):
    runner = FakeRunner(default=SummaryRunnerError(kind, f"假服务 {kind}"))
    engine = _engine(tmp_path, f"sf5_{kind}", runner=runner)  # 宿主不执行后台任务
    sid = f"sf5_{kind}"
    host = Host(engine, sid)
    for i in range(1, 5):
        host.turn(_user_prompt(i), _big_assistant(f"e{i}"), runner=runner)
    assert len(runner.calls) == 1, f"{kind} 失败应走「模型不可用」只调用一次，实际 {len(runner.calls)}"
    session = _session(engine, sid)
    assert str(session.get("model_unavailable") or "") == kind
    assert int(session.get("sync_fail_streak") or 0) == 0, "auth / quota 不计入熔断计数"


# ---------------------------------------------------------------------------
# 6. 配置默认值、往返与非负校验
# ---------------------------------------------------------------------------
def test_config_field_defaults_and_validation():
    assert Config().summary_sync_max_fail_streak == 3, "默认应为 3（连续失败 3 次熔断）"
    assert Config(summary_sync_max_fail_streak=0).summary_sync_max_fail_streak == 0
    assert Config(summary_sync_max_fail_streak="5").summary_sync_max_fail_streak == 5
    restored = Config.from_dict(Config(summary_sync_max_fail_streak=7).to_dict())
    assert restored.summary_sync_max_fail_streak == 7
    assert Config.from_dict({}).summary_sync_max_fail_streak == 3
    with pytest.raises(ValueError):
        Config(summary_sync_max_fail_streak=-1)
    with pytest.raises(ValueError):
        Config(summary_sync_max_fail_streak=True)  # bool 是 int 子类，显式拒绝
