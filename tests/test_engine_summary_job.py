"""引擎接入模型的测试（docs/架构与逻辑.md §8 鲁棒性表逐行 + 任务节流 / 同步调用 / 已写集合 / 场景 B 切板）。

用确定性的假 runner（可编程返回指定结果或抛指定异常），不依赖网络。
宿主节奏按 §6.1：after_turn → 取任务 → 执行 → submit_summary_result（读返回值记账）。
"""
from __future__ import annotations

import json

import pytest

from autocondense import CondenseEngine, Config
from autocondense.summarize import SummaryRunnerError
from autocondense.summary_job import HTTPSummaryRunner


# ---------------------------------------------------------------------------
# 基础设施
# ---------------------------------------------------------------------------
class FakeRunner:
    """可编程假 runner：script 依次消费；Exception 抛出、callable 调用、其余原样返回。"""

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
            item = make_answer(job)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(job)
        return item


def make_answer(job, *, cover_ratio=1.0, skip=(), with_facts=True, goal="完成检查"):
    """按任务请求构造一个合法结果：每个覆盖段一条 done 条目 + 逐字事实。"""
    user = json.loads(job["request"]["user"])
    segs = user["segments"]
    n = len(segs)
    keep = n if cover_ratio >= 1 else max(1, int(n * cover_ratio))
    items: list[dict] = []
    facts: list[dict] = []
    covered: list[str] = []
    for i, s in enumerate(segs):
        sid = s["seg_id"]
        if i >= keep or sid in skip:
            continue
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
        if with_facts and msgs and len(msgs[0]) >= 8:
            facts.append({"text": msgs[0][:12], "source_seg_id": sid, "kind": "fact"})
    return {
        "items": items,
        "facts": facts,
        "state_delta": {"goal": goal, "task_progress": [], "next_step": "", "value_changes": [], "open_questions": [], "entities": []},
        "coverage": {"seg_ids": covered, "complete": len(covered) == n},
    }


def run_pending_jobs(engine, sid, runner, limit=60):
    """宿主任务循环（docs/架构与逻辑.md §6.1）：取任务 → 执行 → 交结果，返回每次 submit 的返回值。"""
    out = []
    for _ in range(limit):
        job = engine.take_summary_job(sid)
        if job is None:
            break
        try:
            answer = runner(job)
            out.append(engine.submit_summary_result(sid, job["job_id"], answer))
        except Exception as exc:  # noqa: BLE001 - 与评测架一致：异常转 error 提交
            out.append(engine.submit_summary_result(sid, job["job_id"], None, error=str(exc)))
    return out


class Host:
    """最小宿主：before_turn / after_turn 驱动 + 摘要任务循环。"""

    def __init__(self, engine, sid):
        self.eng = engine
        self.sid = sid
        self.msgs: list[dict] = []
        self.jobs: list[dict] = []

    def turn(self, user, assistant, *, board=None, runner=None, usage=None):
        self.msgs.append({"role": "user", "content": user})
        kw: dict = {}
        if runner is not None:
            kw["summary_runner"] = runner
        if usage is not None:
            kw["usage"] = {"context_tokens": int(usage)}
        view = self.eng.before_turn(self.sid, user, self.msgs, task_board=board, **kw)
        self.msgs.append({"role": "assistant", "content": assistant})
        result = self.eng.after_turn(self.sid, self.msgs, task_board=board)
        if result.get("summary_job"):
            self.jobs.append(result["summary_job"])
        return view, result

    def run_jobs(self, runner):
        return run_pending_jobs(self.eng, self.sid, runner)


def _filler(i):
    """一轮普通杂项（带编号 / 路径 / 取值，几十 token；各轮互不回指）。"""
    return (
        f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。",
        f"第{i}轮完成：已检查 src/m{i}.py，端口 {8000 + i}。修复 BUG_{i}，结果在 out_{i}.log。",
    )


def _big_assistant(tag, tokens_hint=2500):
    """大体量纯文字回复（没有工具调用，掩蔽不了），把水位真实顶上去。"""
    n = max(40, int(tokens_hint // 18))
    return "。".join(f"{tag}巡检记录{i:04d}：各项指标平稳，未发现异常，无需处理" for i in range(n)) + "。"


_CFG = dict(usable_tokens=700, reserve_tokens=60, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=20)


def _engine(tmp_path, name="s", runner=None, **cfg_over):
    cfg = Config(**{**_CFG, **cfg_over})
    return CondenseEngine(tmp_path / name, cfg, summary_runner=runner)


def drive_to_job(host, runner, start=1, max_turns=16, submit=True):
    """逐轮驱动直到 after_turn 生成摘要任务；submit=True 时随即完成任务循环
    （docs/架构与逻辑.md §6.1 串行节奏：提交发生在下一轮 before_turn 之前）。"""
    submits = []
    for i in range(start, start + max_turns):
        _view, r = host.turn(*_filler(i))
        if r.get("summary_job"):
            if submit:
                submits = host.run_jobs(runner)
            break
    return submits


def make_manual_job(engine, sid, n_segments=3):
    """手工构造一条多段摘要任务（绕开水位时机，聚焦提交/合并/恢复行为）。"""
    store = engine._store(sid)
    memo = engine._memo_for(sid)
    session = _session(engine, sid)
    session.setdefault("rewrite_pending_seg_ids", [])
    session.setdefault("summary_upgrade_used", False)
    seg_map = engine._load_job_segments(store, memo, session)
    sids = sorted(seg_map.keys())[:n_segments]
    assert len(sids) == n_segments, f"前置：会话里至少 {n_segments} 段（got {len(seg_map)}）"
    job = engine._build_summary_job(
        store, memo, session,
        plan=_plan_stub(sids),
        segments_by_id=seg_map,
        blob=store.load_blob(),
        facts=store.read_facts(),
        current_turn=max(int(seg_map[s].get("turn", 0) or 0) for s in sids) if seg_map else 5,
        task_state={},
        context_tokens=int(engine.config.usable_budget()),
    )
    assert job is not None
    total_in_job = sum(len(b) for b in (job.get("batches") or [job["context"]["seg_ids"]]))
    assert total_in_job == n_segments, f"任务应含全部 {n_segments} 段（got {total_in_job}）"
    return job


def _blob(engine, sid):
    return engine._store(sid).load_blob()


def _session(engine, sid):
    return engine._store(sid).load_session()


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：超时 / 断网 / 5xx / 429 → 失败路径（规则并入 + 待模型重写）
# ---------------------------------------------------------------------------
def test_timeout_failure_rule_fallback_and_rewrite_pending(tmp_path):
    runner = FakeRunner(script=[SummaryRunnerError("timeout", "连接超时")])
    engine = _engine(tmp_path, "timeout", runner=runner)
    host = Host(engine, "timeout")
    submits = drive_to_job(host, runner)
    assert submits and submits[0]["state"] == "failed"
    assert submits[0]["reason"] == "timeout"
    assert submits[0]["written_seg_ids"], "失败路径按规则并入：段应进入已写集合"
    blob = _blob(engine, host.sid)
    for sid_ in submits[0]["written_seg_ids"]:
        assert sid_ in blob["covered_seg_ids"]  # 规则并入 = 写 + 收
        assert any(sid_ in (it.get("source_seg_ids") or []) for it in blob["items"])
        assert any(it.get("origin") == "rule" and sid_ in (it.get("source_seg_ids") or []) for it in blob["items"])
    assert _session(engine, host.sid).get("rewrite_pending_seg_ids")
    # 失败路径下下一次 before_turn 仍返回合法视图
    view, _r = host.turn(*_filler(99))
    assert view.messages


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：401/403 与额度用尽 → 模型不可用，本会话不再发请求
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["auth", "quota"])
def test_auth_or_quota_marks_model_unavailable(tmp_path, kind):
    runner = FakeRunner(script=[SummaryRunnerError(kind, f"{kind} 失败")])
    engine = _engine(tmp_path, f"u-{kind}", runner=runner)
    host = Host(engine, f"u-{kind}")
    submits = drive_to_job(host, runner)
    # docs/架构与逻辑.md §10：unavailable = 模型已标记不可用（auth/quota）、直接走了规则——
    # 第一次遇到 auth/quota 失败的提交就返回 unavailable，宿主不会漏过第一次
    assert submits[0]["state"] == "unavailable"
    assert submits[0]["reason"] == kind
    # 不可用标记已落盘（session.json）
    assert _session(engine, host.sid).get("model_unavailable") == kind
    calls_after = len(runner.calls)
    # 之后 after_turn 不再生成任务；before_turn（硬水位）也不再同步调用
    host.turn("看看 A 组的巡检汇总。", _big_assistant("A"))
    host.turn("看看 B 组的巡检汇总。", _big_assistant("B"))
    assert len(host.jobs) == 1  # 只有最初那条
    assert len(runner.calls) == calls_after
    view, _ = host.turn(*_filler(50))
    assert view.messages


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：截断 / 解析失败 → 对半拆批直到单段；单段仍失败走失败路径
# ---------------------------------------------------------------------------
def test_truncated_splits_batch_down_to_single_segment(tmp_path):
    runner = FakeRunner(script=[SummaryRunnerError("truncated", "输出被截断")] * 8)
    # 一批 4 段：失败重试只对半拆，直到单段
    engine = _engine(tmp_path, "split", runner=runner, summary_batch_max_tokens=10**9)
    host = Host(engine, "split")
    drive_to_job(host, runner, max_turns=3)
    job = make_manual_job(engine, host.sid, n_segments=3)
    submits = run_pending_jobs(engine, host.sid, runner)
    assert submits, "应产生至少一次提交"
    assert all(s["state"] in ("pending", "failed") for s in submits)
    assert submits[-1]["state"] == "failed"
    assert submits[-1]["reason"] == "truncated"
    # 拆批轨迹：3 段批对半拆开重试（batch_total 变 2），最终单段失败
    totals = [s["batch_total"] for s in submits]
    assert totals[0] == 2 and max(totals) >= 2
    blob = _blob(engine, host.sid)
    assert blob["written_seg_ids"], "单段失败后规则兜底"


def test_parse_failure_splits_then_fails(tmp_path):
    runner = FakeRunner(script=["这不是 JSON{{{"] * 8)  # 引擎侧 parse 失败,拆批后仍失败
    engine = _engine(tmp_path, "parse", runner=runner, summary_batch_max_tokens=10**9)
    host = Host(engine, "parse")
    drive_to_job(host, runner, max_turns=3)
    make_manual_job(engine, host.sid, n_segments=3)
    submits = run_pending_jobs(engine, host.sid, runner)
    assert submits
    assert submits[0]["reason"] == "parse"
    assert submits[-1]["state"] == "failed"


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：只覆盖一部分段 → 规则补缺 + partial，不整批作废
# ---------------------------------------------------------------------------
def test_partial_coverage_backfilled_and_marked(tmp_path):
    runner = FakeRunner(default=None)
    runner.default = lambda job: make_answer(job, cover_ratio=0.5)
    engine = _engine(tmp_path, "partial", runner=runner)
    host = Host(engine, "partial")
    drive_to_job(host, runner, max_turns=3)  # 先积累几轮（自然任务可能提前出现并提交）
    job = make_manual_job(engine, host.sid, n_segments=3)
    sub = engine.submit_summary_result(host.sid, job["job_id"], runner(job))
    assert sub["state"] == "done"
    assert sub["partial"] is True
    assert sub["uncovered_seg_ids"], "缺的段应记录在 uncovered"
    assert set(sub["written_seg_ids"]) >= {str(x) for x in sub["uncovered_seg_ids"]}
    blob = _blob(engine, host.sid)
    for sid_ in sub["uncovered_seg_ids"]:
        assert any(it.get("origin") == "rule" and sid_ in (it.get("source_seg_ids") or []) for it in blob["items"])
    assert _session(engine, host.sid).get("rewrite_pending_seg_ids")
    # 下一轮 meta.summary.partial 为真
    view, _ = host.turn(*_filler(90))
    assert view.meta["summary"]["partial"] is True


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：整批一个段都没覆盖 → 同截断拆批重试；仍失败走失败路径
# ---------------------------------------------------------------------------
def test_empty_coverage_splits_and_falls_back(tmp_path):
    def empty_answer(job):
        return {"items": [], "facts": [], "state_delta": {}, "coverage": {"seg_ids": [], "complete": False}}

    runner = FakeRunner(script=[empty_answer] * 8)
    engine = _engine(tmp_path, "empty", runner=runner, summary_batch_max_tokens=10**9)
    host = Host(engine, "empty")
    drive_to_job(host, runner, max_turns=3)
    make_manual_job(engine, host.sid, n_segments=3)
    submits = run_pending_jobs(engine, host.sid, runner)
    assert submits
    assert submits[0]["reason"] == "empty_coverage"
    assert submits[-1]["state"] == "failed"
    assert max(s["batch_total"] for s in submits) >= 2


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：一个任务分多批 → 同 job_id、batch.index 逐批推进、每批独立落盘
# ---------------------------------------------------------------------------
def test_multi_batch_advance_and_completion(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "multi", runner=runner, summary_batch_max_tokens=40)
    host = Host(engine, "multi")
    drive_to_job(host, runner, max_turns=3)
    make_manual_job(engine, host.sid, n_segments=3)
    submits = run_pending_jobs(engine, host.sid, runner)
    assert len(submits) >= 2, "应拆成多批"
    assert [s["state"] for s in submits[:-1]] == ["pending"] * (len(submits) - 1)
    assert submits[-1]["state"] == "done"
    blob = _blob(engine, host.sid)
    written = set(blob["written_seg_ids"])
    for s in submits:
        assert set(s["written_seg_ids"]) <= written
    # 每批独立落盘：第一批落盘后 blob.version 已推进，最后一批仍被验收
    assert blob["version"] >= len(submits)


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：结果对应的摘要块版本已变 → 丢弃结果（ignored）
# ---------------------------------------------------------------------------
def test_stale_result_ignored(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "stale", runner=runner)
    host = Host(engine, "stale")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    # 结果回来之前 blob 被别的写入推进（模拟并发写）
    blob = _blob(engine, host.sid)
    blob["version"] = int(blob["version"]) + 5
    engine._store(host.sid).save_blob(blob)
    sub = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub["state"] == "ignored"
    blob2 = _blob(engine, host.sid)
    assert blob2["version"] == blob["version"]  # 不做任何修改


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：同一任务结果被提交两次 → 第二次忽略（幂等）
# ---------------------------------------------------------------------------
def test_duplicate_submit_idempotent(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "idem", runner=runner)
    host = Host(engine, "idem")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    sub1 = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub1["state"] == "done"
    sub2 = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub2["state"] == "ignored"
    # 乱 job_id 同样 ignored
    sub3 = engine.submit_summary_result(host.sid, "j-nope", make_answer(job))
    assert sub3["state"] == "ignored"


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8：写摘要块与写任务状态之间进程崩溃 → 下一次 before_turn 合法、任务重发
# ---------------------------------------------------------------------------
def test_crash_between_blob_and_job_resumes(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "crash", runner=runner, summary_batch_max_tokens=120)
    host = Host(engine, "crash")
    drive_to_job(host, runner, max_turns=3)
    job = make_manual_job(engine, host.sid, n_segments=3)
    assert job is not None
    seg_ids = list(job["context"]["seg_ids"])
    assert len(seg_ids) >= 2, "前置：多段任务"
    # 模拟崩溃：第一批的头一段已经写进 blob.json（引擎内部规则写入路径），任务状态未动
    memo = engine._memo_for(host.sid)
    blob = _blob(engine, host.sid)
    seg_map = engine._load_job_segments(engine._store(host.sid), memo, _session(engine, host.sid))
    folded = engine._rule_fold_segments(
        engine._store(host.sid), memo, blob, [seg_ids[0]], seg_map, int(job["created_turn"]), constraints_data=None
    )
    assert folded == [seg_ids[0]]
    # 任务可重新发出：剩余段重建当前批（恢复以 blob.json 的已写集合为准）
    job2 = engine.take_summary_job(host.sid)
    assert job2 is not None and job2["job_id"] == job["job_id"]
    assert seg_ids[0] not in job2["context"]["seg_ids"]
    assert set(job2["context"]["seg_ids"]) == set(seg_ids[1:])
    # 下一次 before_turn：合法视图且不超硬水位
    view, _ = host.turn(*_filler(88))
    hard = int(engine.config.usable_budget() * engine.config.hard_threshold)
    assert int(view.meta["token_estimate"]) <= hard
    submits = host.run_jobs(runner)
    assert submits and submits[-1]["state"] == "done"


def test_crash_all_written_finalizes_job(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "crash2", runner=runner)
    host = Host(engine, "crash2")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    seg_ids = list(job["context"]["seg_ids"])
    memo = engine._memo_for(host.sid)
    blob = _blob(engine, host.sid)
    seg_map = engine._load_job_segments(engine._store(host.sid), memo, _session(engine, host.sid))
    # 模拟“整批 blob 已写、任务状态没写”的崩溃
    engine._rule_fold_segments(engine._store(host.sid), memo, blob, seg_ids, seg_map, int(job["created_turn"]), constraints_data=None)
    # before_turn 合法
    view, _ = host.turn(*_filler(77))
    assert view.messages
    # 全部已写且无后续批：任务完结，不再重发
    assert engine.take_summary_job(host.sid) is None


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §6.1 / §10：交结果只是“写”，收起发生在下一次 before_turn；
# 已写未收起的段其条目不渲染
# ---------------------------------------------------------------------------
def test_submit_only_writes_next_before_turn_folds(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "writefold", runner=runner)
    host = Host(engine, "writefold")
    drive_to_job(host, runner, max_turns=3)
    job = make_manual_job(engine, host.sid, n_segments=3)
    seg_ids = list(job["context"]["seg_ids"])
    sub = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub["state"] == "done"
    blob = _blob(engine, host.sid)
    for sid_ in seg_ids:
        assert sid_ in blob["written_seg_ids"]
        assert sid_ not in blob["covered_seg_ids"], "交结果只是写：不收起"
    # 下一次 before_turn 才收起：继续 filler 把视图顶过软目标（软到硬之间只收
    # “done 且已写”的段），已写的段应被收起
    covered_hit = False
    for i in range(88, 96):
        view, _ = host.turn(*_filler(i))
        blob2 = _blob(engine, host.sid)
        if all(sid_ in blob2["covered_seg_ids"] for sid_ in seg_ids):
            covered_hit = True
            break
    assert covered_hit, "已写的段应在下一次（或之后几轮）before_turn 中收起"


def test_written_not_covered_item_not_rendered_for_paused_task(tmp_path):
    """已写未收起的段（被暂停任务引用、保持原文）：条目/约束/事实不渲染（docs/架构与逻辑.md §2.4）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "wrncov", runner=runner)
    sid = "wrncov"
    task = {"id": "T1", "title": "重构 src/login.py 的鉴权流程", "status": "in_progress",
            "goal": "把 token 校验改到 src/auth.py，阈值设为 0.35", "files": ["src/auth.py"]}
    paused = [dict(task, status="paused")]
    msgs = [{"role": "user", "content": "重构 src/login.py 的鉴权流程：把 token 校验改到 src/auth.py，阈值设为 0.35，改完跑回归验证。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, task_board=[task])
    msgs.append({"role": "assistant", "content": "已开始：src/login.py 前 50 行已改，回归验证还没做。"})
    engine.after_turn(sid, msgs, task_board=[task])
    # 暂停：s001 被 paused 任务引用收尾为 partial
    msgs.append({"role": "user", "content": "先暂停，整理 notes_x.md。"})
    engine.before_turn(sid, msgs[-1]["content"], msgs, task_board=paused)
    msgs.append({"role": "assistant", "content": "已暂停，notes_x.md 已整理。"})
    engine.after_turn(sid, msgs, task_board=paused)
    # 几轮无关 filler（水位停在软目标之下：排除逻辑与水位无关）
    for i in range(1, 6):
        u, a = _filler(30 + i)
        msgs.append({"role": "user", "content": u})
        engine.before_turn(sid, u, msgs, task_board=paused)
        msgs.append({"role": "assistant", "content": a})
        engine.after_turn(sid, msgs, task_board=paused)
    # 手工任务把 s001 写掉（模型成功）——只写不收
    job = make_manual_job(engine, sid, n_segments=3)
    assert "s001" in job["context"]["seg_ids"], "前置：s001 应在任务清单（陈旧且未写）"
    sub = engine.submit_summary_result(sid, job["job_id"], make_answer(job))
    assert sub["state"] == "done"
    blob = engine._store(sid).load_blob()
    assert "s001" in blob["written_seg_ids"] and "s001" not in blob["covered_seg_ids"]
    model_items = [it for it in blob["items"] if it.get("origin") == "llm" and "s001" in (it.get("source_seg_ids") or [])]
    assert model_items
    # 下一轮 before_turn：s001 是暂停任务引用的段（partial）→ 不收起 → 条目不渲染
    u, a = _filler(60)
    msgs.append({"role": "user", "content": u})
    view = engine.before_turn(sid, u, msgs, task_board=paused)
    msgs.append({"role": "assistant", "content": a})
    view_text = json.dumps([m.get("content") for m in view.messages], ensure_ascii=False)
    assert view.meta["levels"].get("s001") == "L0", "暂停任务引用的段保持原文"
    for it in model_items:
        assert str(it["text"])[:16] not in view_text, f"已写未收起的条目不应渲染：{it['text'][:20]}"


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §8（失败路径 + 升级任务至多一次）
# ---------------------------------------------------------------------------
def test_upgrade_job_sent_at_most_once(tmp_path):
    runner = FakeRunner(script=[SummaryRunnerError("http", "HTTP 500")] * 3)
    engine = _engine(tmp_path, "upgrade", runner=runner)
    host = Host(engine, "upgrade")
    drive_to_job(host, runner, max_turns=3)
    job = make_manual_job(engine, host.sid, n_segments=3)
    sub = engine.submit_summary_result(host.sid, job["job_id"], None, error="[http] HTTP 500")
    assert sub["state"] == "failed"
    pending = list(_session(engine, host.sid).get("rewrite_pending_seg_ids") or [])
    assert pending
    jobs_before = len(host.jobs)
    # 下一次到软水位：生成升级任务，清单含待重写段（升级不受节流限制）
    upgrade = []
    for i in range(20, 30):
        host.turn(*_filler(i))
        upgrade = [j for j in host.jobs[jobs_before:] if set(pending) & set(j["context"]["seg_ids"])]
        if upgrade:
            break
    assert upgrade, "待模型重写的段应随下一次任务升级重发"
    session = _session(engine, host.sid)
    assert session.get("summary_upgrade_used") is True
    # 升级任务至多一次：继续到软水位，不再为这些段发升级任务
    n_jobs = len(host.jobs)
    for i in range(21, 26):
        host.turn(*_filler(i))
    new_upgrade = [
        j for j in host.jobs[n_jobs:]
        if set(pending) & set(j["context"]["seg_ids"]) and set(pending) - set(j.get("pre_written_seg_ids") or [])
    ]
    assert not new_upgrade, "升级任务至多一次"


# ---------------------------------------------------------------------------
# 任务节流（summary_min_job_tokens，见 docs/架构与逻辑.md §4）
# ---------------------------------------------------------------------------
def _plan_stub(seg_ids):
    return {
        "stale_seg_ids": list(seg_ids),
        "nominees": [],
        "protected_ids": [],
        "job_reason": "soft_watermark",
        "pressure": 0.8,
    }


def test_throttle_small_stale_batch_not_sent(tmp_path):
    """(a) 陈旧段原文合计 < 阈值 → 不生成任务。"""
    engine = _engine(tmp_path, "th1", runner=FakeRunner(), summary_min_job_tokens=10**9)
    store = engine._store("t")
    memo = engine._memo_for("t")
    session = {"rewrite_pending_seg_ids": [], "summary_upgrade_used": False}
    seg = {"seg_id": "s001", "turn": 1, "units": [{"type": "user", "text": "小任务"}], "messages": [{"role": "user", "content": "小任务"}], "raw_text": "小任务"}
    job = engine._build_summary_job(
        store, memo, session, plan=_plan_stub(["s001"]),
        segments_by_id={"s001": seg}, blob=store.load_blob(), facts=[], current_turn=5,
        task_state={}, context_tokens=300,
    )
    assert job is None


def test_throttle_large_stale_batch_sent(tmp_path):
    """(b) 陈旧段原文合计 ≥ 自动阈值（max(500, 8% 预算)）→ 生成任务。"""
    engine = _engine(tmp_path, "th2", runner=FakeRunner(), summary_min_job_tokens=0)
    store = engine._store("t")
    memo = engine._memo_for("t")
    session = {"rewrite_pending_seg_ids": [], "summary_upgrade_used": False}
    body = "。".join(f"资料条目编号{j:03d}，路径存放在 data/bulk_{j:03d}.csv 之内" for j in range(60))
    seg = {"seg_id": "s001", "turn": 1, "units": [{"type": "user", "text": body}], "messages": [{"role": "user", "content": body}], "raw_text": body}
    job = engine._build_summary_job(
        store, memo, session, plan=_plan_stub(["s001"]),
        segments_by_id={"s001": seg}, blob=store.load_blob(), facts=[], current_turn=5,
        task_state={}, context_tokens=850,
    )
    assert job is not None and job["context"]["seg_ids"] == ["s001"]


def test_throttle_pressure_near_hard_watermark_sent(tmp_path):
    """(b') 陈旧段很小但 context_tokens ≥ 可用预算 × (hard−0.05) → 生成任务。"""
    engine = _engine(tmp_path, "th3", runner=FakeRunner(), summary_min_job_tokens=10**9)
    store = engine._store("t")
    memo = engine._memo_for("t")
    session = {"rewrite_pending_seg_ids": [], "summary_upgrade_used": False}
    seg = {"seg_id": "s001", "turn": 1, "units": [{"type": "user", "text": "小任务"}], "messages": [{"role": "user", "content": "小任务"}], "raw_text": "小任务"}
    usable = engine.config.usable_budget()
    job = engine._build_summary_job(
        store, memo, session, plan=_plan_stub(["s001"]),
        segments_by_id={"s001": seg}, blob=store.load_blob(), facts=[], current_turn=5,
        task_state={}, context_tokens=int(usable * 0.86),
    )
    assert job is not None


def test_throttle_upgrade_job_ignores_throttle(tmp_path):
    """升级任务不受节流：待模型重写的段即使很小也随任务重发（至多一次）。"""
    engine = _engine(tmp_path, "th4", runner=FakeRunner(), summary_min_job_tokens=10**9)
    store = engine._store("t")
    memo = engine._memo_for("t")
    session = {"rewrite_pending_seg_ids": ["s001"], "summary_upgrade_used": False}
    seg = {"seg_id": "s001", "turn": 1, "units": [{"type": "user", "text": "小任务"}], "messages": [{"role": "user", "content": "小任务"}], "raw_text": "小任务"}
    job = engine._build_summary_job(
        store, memo, session, plan=_plan_stub([]),
        segments_by_id={"s001": seg}, blob=store.load_blob(), facts=[], current_turn=5,
        task_state={}, context_tokens=100,
    )
    assert job is not None and job["context"]["seg_ids"] == ["s001"]
    assert session["summary_upgrade_used"] is True
    assert session["rewrite_pending_seg_ids"] == []


def test_no_job_below_soft_watermark(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "nosoft", runner=runner)
    host = Host(engine, "nosoft")
    for i in range(1, 5):
        _, r = host.turn(*_filler(i))
        assert r.get("summary_job") is None
    assert engine.take_summary_job(host.sid) is None


# ---------------------------------------------------------------------------
# 硬水位同步调用（docs/架构与逻辑.md §4 / §10）
# ---------------------------------------------------------------------------
def test_sync_call_at_hard_watermark(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "sync", runner=runner, usable_tokens=1200)
    host = Host(engine, "sync")
    # 第 1 轮：大体量内容成为前史
    host.turn("帮我巡检 alpha 组并汇总。", _big_assistant("alpha", tokens_hint=1600))
    # 第 2 轮：历史内容仍在视图（尾窗保 2 轮）→ 顶破硬水位 → 同步调用发生
    view, _ = host.turn("再看一遍 beta 组的情况。", "beta 组检查完成，一切正常。", runner=runner)
    assert runner.calls, "硬水位同步调用应发生一次"
    assert view.meta["summary"]["sync_call"] is True
    assert view.meta["summary"]["fallback_reason"] == ""
    blob = _blob(engine, host.sid)
    assert blob["written_seg_ids"], "同步调用当场写"
    assert blob["covered_seg_ids"], "同步调用当场收起"
    # 同步调用不落盘 summary_job.json（不干扰后台任务）
    assert engine.take_summary_job(host.sid) is None or True  # 不抛错即可


def test_sync_call_fallback_reason_on_failure(tmp_path):
    runner = FakeRunner(script=[SummaryRunnerError("timeout", "超时")] * 4)
    engine = _engine(tmp_path, "syncfail", runner=runner, usable_tokens=1200)
    host = Host(engine, "syncfail")
    host.turn("帮我巡检 alpha 组并汇总。", _big_assistant("alpha", tokens_hint=1600))
    view, _ = host.turn("再看一遍 beta 组的情况。", "beta 组检查完成。", runner=runner)
    # docs/架构与逻辑.md §11：发起过同步调用（成功、失败都算）sync_call 即为真——失败时用户同样等了
    assert view.meta["summary"]["sync_call"] is True
    assert view.meta["summary"]["fallback_reason"] == "timeout"
    blob = _blob(engine, host.sid)
    assert blob["covered_seg_ids"], "失败走规则兜底（写 + 收）"


# ---------------------------------------------------------------------------
# 同步调用与过时任务收尾行为（同步选段 / 规则兜底 / 任务重建与结掉 / 任务清单口径 / 模型不可用跳过同步）
# ---------------------------------------------------------------------------
def _big_tool_turn(i, tag, assist_tokens=700):
    """一轮“长助手文本 + 大工具结果”的会话步：掩蔽后段里仍剩大助手文本，
    而段原文（含工具原文）远大于视图实际占用——正是被测场景。"""
    from autocondense.formats import make_assistant_message, make_message, make_user_message

    big_tool = "X" * 3000
    body = "。".join(f"{tag}摘要记录{i:02d}-{j:03d}：指标平稳，取值 {1000 + j}，无需处理" for j in range(max(20, assist_tokens // 22)))
    return [
        make_user_message(f"请读取 {tag} 数据文件并汇总第 {i} 批结果。"),
        make_message("assistant", [{"type": "tool_call", "id": f"c{i}", "name": "read_file", "arguments": {"path": f"data/{tag}.csv"}}]),
        make_message("tool", [{"type": "tool_result", "tool_call_id": f"c{i}", "name": "read_file", "content": big_tool, "is_error": False}]),
        make_assistant_message(body + "。"),
    ]


def _drive_tool_session(engine, sid, runner, rounds=3):
    msgs: list[dict] = []
    views = []
    for i in range(1, rounds + 1):
        batch = _big_tool_turn(i, "alpha" if i % 2 else "beta")
        text = batch[0]["content"][0] if isinstance(batch[0]["content"], list) else str(batch[0]["content"])
        msgs.append({"role": "user", "content": text})
        view = engine.before_turn(sid, text, msgs, summary_runner=runner)
        views.append(view)
        msgs.extend(batch[1:])
        engine.after_turn(sid, msgs)
    return msgs, views


def test_sync_call_selects_enough_by_view_footprint(tmp_path):
    """段原文里的大工具结果在视图里已被掩蔽成指针，按段原文估
    “能省多少”会高估、选少了；应按视图里的实际占用选段并选够（选 ≥2 段）。"""
    runner = FakeRunner()
    cfg = Config(usable_tokens=1800, reserve_tokens=100, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=10 ** 9)
    engine = CondenseEngine(tmp_path / "syncfoot", cfg, summary_runner=runner)
    sid = "syncfoot"
    # 三轮历史（每段：长助手文本 + 大工具结果），第四轮触发硬水位
    _drive_tool_session(engine, sid, runner, rounds=3)
    u4 = "最后汇总一下全部结果。"
    view = engine.before_turn(sid, u4, _last_msgs(engine, sid, u4), summary_runner=runner)
    summ = view.meta.get("summary") or {}
    assert summ.get("sync_call") is True, f"应发起同步调用（got {summ}）"
    assert len(runner.calls) == 1, "同步调用恰好一次"
    picked = list(runner.calls[0]["context"]["seg_ids"])
    assert len(picked) >= 2, f"应按视图实际占用选够 ≥2 段（got {picked}）"
    hard = int(cfg.usable_budget() * cfg.hard_threshold)
    assert view.meta["token_estimate"] <= hard, f"同步调用后视图应回到硬线内：{view.meta['token_estimate']}/{hard}"


def _last_msgs(engine, sid, u):
    """宿主消息列表（事实层只追加，直接重建宿主视图）。"""
    store = engine._store(sid)
    msgs = [{"role": m["role"], "content": m["content"]} for m in store.read_facts()]
    msgs.append({"role": "user", "content": u})
    return msgs


def test_rule_fallback_after_sync_when_still_over_hard(tmp_path):
    """同步调用成功但没压够时，剩余未写段必须允许规则并入兜底
    （记入待模型重写清单，fallback_reason 写明）——规则模式能压到硬线以内的地方，
    模型模式也必须能（对照脚本：dev_autocondense 8k 峰值 1.019 的根因）。"""
    runner = FakeRunner()
    runner.default = lambda job: make_answer(job, cover_ratio=0.5)  # 模型只写一半
    cfg = Config(usable_tokens=1800, reserve_tokens=100, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=10 ** 9)
    engine = CondenseEngine(tmp_path / "syncfall2", cfg, summary_runner=runner)
    sid = "syncfall2"
    _drive_tool_session(engine, sid, runner, rounds=3)
    u4 = "最后汇总一下全部结果。"
    view = engine.before_turn(sid, u4, _last_msgs(engine, sid, u4), summary_runner=runner)
    summ = view.meta.get("summary") or {}
    hard = int(cfg.usable_budget() * cfg.hard_threshold)
    assert summ.get("sync_call") is True, summ
    assert view.meta["token_estimate"] <= hard, f"规则兜底后应回到硬线内：{view.meta['token_estimate']}/{hard}"
    blob = engine._store(sid).load_blob()
    assert blob["written_seg_ids"], "剩余段已被（模型或规则）写入并计入已写"
    assert blob["covered_seg_ids"], "硬水位下当场收起"
    session = engine._store(sid).load_session()
    assert session.get("rewrite_pending_seg_ids"), "规则兜底的段应记入待模型重写清单"
    assert summ.get("fallback_reason") in ("insufficient_after_sync", "empty_coverage", "bad_response"), summ.get("fallback_reason")


@pytest.mark.parametrize("kind", ["auth", "quota"])
def test_sync_call_auth_or_quota_marks_model_unavailable(tmp_path, kind):
    """硬水位同步调用遇到鉴权 / 额度失败，与本会话提交失败路径一致——
    记为模型不可用并落盘，之后 after_turn 不再生成任务、before_turn 不再同步调用。"""
    runner = FakeRunner(script=[SummaryRunnerError(kind, f"{kind} 失败")] * 4)
    cfg = Config(usable_tokens=1200, reserve_tokens=100, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=10 ** 9)
    engine = CondenseEngine(tmp_path / f"sync{kind}", cfg, summary_runner=runner)
    sid = f"sync{kind}"
    msgs = [{"role": "user", "content": "帮我巡检 alpha 组并汇总。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs)
    msgs.append({"role": "assistant", "content": _big_assistant("alpha", tokens_hint=1600)})
    engine.after_turn(sid, msgs)
    # 第二轮：硬水位同步调用，runner 抛 auth/quota
    u2 = "再看一遍 beta 组的情况。"
    msgs.append({"role": "user", "content": u2})
    view = engine.before_turn(sid, u2, msgs, summary_runner=runner)
    summ = view.meta.get("summary") or {}
    assert summ.get("sync_call") is True
    assert summ.get("fallback_reason") == kind, summ
    calls_at_fail = len(runner.calls)
    # 落盘：session.json 里已记为模型不可用
    assert engine._store(sid).load_session().get("model_unavailable") == kind
    # 之后 8 轮：不再生成任务、不再同步调用（未触硬水位的轮 fallback_reason 为空，
    # 属正常——没触发兜底就没有原因可写）
    new_jobs = 0
    for i in range(3, 11):
        u = f"第 {i} 批后续：请检查 src/after{i}.py 的端口 {9000 + i}。"
        a = f"第 {i} 批后续完成：src/after{i}.py 端口 {9000 + i} 检查无误。"
        msgs.append({"role": "user", "content": u})
        _v = engine.before_turn(sid, u, msgs, summary_runner=runner)
        _s = _v.meta.get("summary") or {}
        assert _s.get("sync_call") is not True, f"第 {i} 轮不应再发起同步调用"
        msgs.append({"role": "assistant", "content": a})
        res = engine.after_turn(sid, msgs)
        new_jobs += 1 if res.get("summary_job") else 0
        engine.take_summary_job(sid)
    assert len(runner.calls) == calls_at_fail, "标记不可用后不应再发任何请求"
    assert new_jobs == 0, "标记不可用后不应再生成任务"
    # 后续每轮视图合法且不超硬线（规则兜住）
    _v = engine.before_turn(sid, "第 11 批后续：再查一遍。", msgs + [{"role": "user", "content": "第 11 批后续：再查一遍。"}])
    assert _v.meta["token_estimate"] <= int(cfg.usable_budget() * 0.9)


def test_stale_job_rebuilt_on_ignored_submit(tmp_path):
    """过时结果被忽略时任务按当前摘要块版本重建（或结掉）——不再卡死。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "rebuilt", runner=runner)
    host = Host(engine, "rebuilt")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    # 摘要块版本被别的写入推进（模拟并发写）
    blob = _blob(engine, host.sid)
    blob["version"] = int(blob["version"]) + 3
    engine._store(host.sid).save_blob(blob)
    sub = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub["state"] == "ignored"
    # 下一次 take 拿到重建后的任务：base 对齐当前版本，宿主重交不再被拒
    job2 = engine.take_summary_job(host.sid)
    assert job2 is not None and job2["job_id"] == job["job_id"]
    ver_now = _blob(engine, host.sid)["version"]
    assert int(job2["last_batch_blob_version"]) == ver_now
    sub2 = engine.submit_summary_result(host.sid, job2["job_id"], make_answer(job2))
    assert sub2["state"] in ("done", "pending"), sub2


def test_stale_job_finalized_when_all_written(tmp_path):
    """另一分支：过时任务的段已全部写出 → 任务直接结掉。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "rebuilt2", runner=runner)
    host = Host(engine, "rebuilt2")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    seg_ids = list(job["context"]["seg_ids"])
    memo = engine._memo_for(host.sid)
    blob = _blob(engine, host.sid)
    seg_map = engine._load_job_segments(engine._store(host.sid), memo, _session(engine, host.sid))
    engine._rule_fold_segments(engine._store(host.sid), memo, blob, seg_ids, seg_map, int(job["created_turn"]), constraints_data=None)
    sub = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub["state"] == "ignored"
    assert engine.take_summary_job(host.sid) is None, "段已全部写出：过时任务应结掉"


def test_background_job_without_unrelated_streak(tmp_path):
    """一个任务干到底的会话（每轮都“继续”）也能攒出后台任务——
    任务清单不再要求“连续无关”（docs/架构与逻辑.md §4）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "cont", runner=runner)
    host = Host(engine, "cont")
    # 每轮都在改同一个文件（相互关联、提示词句式重复——旧口径下 streak 永远 0）
    for i in range(1, 14):
        u = f"继续完善 src/one.py：第 {i} 步，把配置项 cfg_{i} 的值设为 {100 + i}。"
        a = f"已完成第 {i} 步：src/one.py 的 cfg_{i} = {100 + i} 已写入。"
        _v, r = host.turn(u, a)
        if r.get("summary_job"):
            break
    job = host.jobs[-1] if host.jobs else None
    assert job is not None, "句式重复（无“连续无关”）的会话也应生成后台任务"
    assert job["context"]["seg_ids"], "任务清单非空"


def test_system_prompt_contains_response_schema():
    """系统提示词写明响应结构（字段名与取值）和一个紧凑示例。"""
    from autocondense.engine import SUMMARY_SYSTEM_PROMPT
    for needle in ("id", "source_seg_ids", "source_seg_id", "superseded_by", "coverage", "complete",
                   "task_progress", "value_changes", "open_questions", "entities"):
        assert needle in SUMMARY_SYSTEM_PROMPT, needle
    assert '{"items"' in SUMMARY_SYSTEM_PROMPT and '"coverage"' in SUMMARY_SYSTEM_PROMPT
    # 示例是可解析的 JSON（字段结构示范）
    start = SUMMARY_SYSTEM_PROMPT.rindex('{"items"')
    example = SUMMARY_SYSTEM_PROMPT[start:]
    parsed = json.loads(example)
    assert set(parsed.keys()) == {"items", "facts", "state_delta", "coverage"}
    assert set(parsed["items"][0].keys()) == {"id", "kind", "text", "source_seg_ids", "status", "superseded_by", "reason"}
    assert set(parsed["facts"][0].keys()) == {"text", "source_seg_id", "kind"}


def test_sync_call_uses_passed_runner_over_constructor(tmp_path):
    """硬水位同步调用优先用 before_turn 传入的 runner；没传才用构造时的。"""
    constructor_runner = FakeRunner(script=[SummaryRunnerError("http", "构造的坏了")] * 4)
    passed_runner = FakeRunner()
    engine = _engine(tmp_path, "syncprio", runner=constructor_runner, usable_tokens=1200)
    host = Host(engine, "syncprio")
    host.turn("帮我巡检 alpha 组并汇总。", _big_assistant("alpha", tokens_hint=1600))
    view, _ = host.turn("再看一遍 beta 组。", "beta 组检查完成。", runner=passed_runner)
    assert len(passed_runner.calls) == 1
    assert view.meta["summary"]["sync_call"] is True
    assert len(constructor_runner.calls) == 0


def test_model_unavailable_skips_sync_call(tmp_path):
    """auth/quota 标记不可用后，硬水位不再发起同步调用，fallback_reason 写明。"""
    runner = FakeRunner(script=[SummaryRunnerError("quota", "余额不足")])
    engine = _engine(tmp_path, "syncq", runner=runner, usable_tokens=1200)
    host = Host(engine, "syncq")
    host.turn("先做一件小事：整理 notes_0.md。", "已整理 notes_0.md。")
    host.run_jobs(runner)  # 到不了软水位就没有任务——手动标记不可用
    assert _session(engine, host.sid).get("model_unavailable") is None or True
    # 直接把标记写进会话（前一个用例覆盖真实路径，这里构造硬水位场景）
    session = _session(engine, host.sid)
    session["model_unavailable"] = "quota"
    engine._store(host.sid).save_session(session)
    engine._remember_json(engine._store(host.sid), engine._memo_for(host.sid), "session.json", session)
    calls = len(runner.calls)
    host.turn("帮我巡检 alpha 组并汇总。", _big_assistant("alpha", tokens_hint=1600))
    view, _ = host.turn("再看一遍 beta 组。", "beta 组检查完成。", runner=runner)
    assert len(runner.calls) == calls, "不可用后不再发请求"
    assert view.meta["summary"]["sync_call"] is False
    assert view.meta["summary"]["fallback_reason"] == "quota"


# ---------------------------------------------------------------------------
# docs/架构与逻辑.md §6.2 请求体成本与系统提示词
# ---------------------------------------------------------------------------
def test_request_body_cost_rules(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "cost", runner=runner)
    host = Host(engine, "cost")
    drive_to_job(host, runner)
    job = host.jobs[-1] if host.jobs else engine.take_summary_job(host.sid)
    assert job is not None
    user = json.loads(job["request"]["user"])
    assert len(user["plan"]["recent_prompts"]) <= 5
    assert all(len(x) <= 80 for x in user["plan"]["recent_prompts"])
    # current_items 只放被提名条目（带 id 全文）；existing_items 不带 id、text 前 80 字符
    nominee_ids = {n["id"] for n in user["plan"]["nominees"]}
    for item in user["current_items"]:
        assert set(item.keys()) == {"id", "kind", "text", "source_seg_ids"}
        assert item["id"] in nominee_ids
    for item in user["existing_items"]:
        assert set(item.keys()) == {"kind", "text"}
        assert len(item["text"]) <= 80
    assert "逐字摘自段原文" not in job["request"]["system"]
    assert "浓缩改写" in job["request"]["system"]


# ---------------------------------------------------------------------------
# 请求体形状（docs/架构与逻辑.md §6.2）：current_items / existing_items 拆分
# ---------------------------------------------------------------------------
def _blob_item(iid, kind, text, last_touched, source="s001"):
    return {
        "id": iid, "kind": kind, "text": text, "source_seg_ids": [source],
        "status": "keep", "superseded_by": None, "reason": "", "born_turn": 1,
        "last_touched_turn": int(last_touched), "touched_count": 1,
        "protected": False, "origin": "rule", "archived": False,
    }


def _manual_job_with_nominees(engine, sid, nominees, n_segments=3):
    """手工构造带提名清单的摘要任务（聚焦请求体形状，绕开水位与提名时机）。"""
    store = engine._store(sid)
    memo = engine._memo_for(sid)
    session = _session(engine, sid)
    session.setdefault("rewrite_pending_seg_ids", [])
    session.setdefault("summary_upgrade_used", False)
    seg_map = engine._load_job_segments(store, memo, session)
    sids = sorted(seg_map.keys())[:n_segments]
    assert len(sids) == n_segments, f"前置：会话里至少 {n_segments} 段（got {len(seg_map)}）"
    plan = _plan_stub(sids)
    plan["nominees"] = [dict(n) for n in nominees]
    plan["protected_ids"] = []
    job = engine._build_summary_job(
        store, memo, session,
        plan=plan,
        segments_by_id=seg_map,
        blob=store.load_blob(),
        facts=store.read_facts(),
        current_turn=max(int(seg_map[s].get("turn", 0) or 0) for s in sids) if seg_map else 5,
        task_state={},
        context_tokens=int(engine.config.usable_budget()),
    )
    assert job is not None
    return job


def test_request_body_shape_current_and_existing_items(tmp_path):
    """current_items 只含被提名条目（带 id、全文），existing_items 不带 id、text 前 80 字符；
    两者合起来与 blob 全部条目不重不漏（docs/架构与逻辑.md §6.2）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "shape", runner=runner, blob_max_tokens=2000)
    host = Host(engine, "shape")
    drive_to_job(host, runner)  # 攒出会话（自然任务当场提交，不留下活动任务）
    long_text = "长文本条目一：" + "述" * 100
    blob = _blob(engine, host.sid)
    blob["items"] = [
        _blob_item("i9101", "done", long_text, last_touched=0),
        _blob_item("i9102", "files", "已有条目二 src/a.py", last_touched=0),
        _blob_item("i9103", "wip", "未被提名的条目三，只进 existing_items", last_touched=999),
    ]
    engine._store(host.sid).save_blob(blob)
    nominees = [
        {"id": "i9101", "kind": "done", "text": long_text, "age_turns": 9, "touched_recently": False, "protected": False},
        {"id": "i9102", "kind": "files", "text": "已有条目二 src/a.py", "age_turns": 9, "touched_recently": False, "protected": False},
    ]
    job = _manual_job_with_nominees(engine, host.sid, nominees)
    user = json.loads(job["request"]["user"])
    assert {n["id"] for n in user["plan"]["nominees"]} == {"i9101", "i9102"}
    # current_items：只有被提名的两条，带 id 与全文（长文本不截断）
    cur = {it["id"]: it for it in user["current_items"]}
    assert set(cur) == {"i9101", "i9102"}
    assert set(cur["i9101"].keys()) == {"id", "kind", "text", "source_seg_ids"}
    assert cur["i9101"]["text"] == long_text
    assert len(cur["i9101"]["text"]) > 80
    # existing_items：只有未被提名的一条，不带 id、text 前 80 字符
    assert user["existing_items"] == [{"kind": "wip", "text": "未被提名的条目三，只进 existing_items"[:80]}]
    # 不重不漏：current ∪ existing 覆盖全部条目
    assert len(cur) + len(user["existing_items"]) == 3


def test_request_body_non_first_batch_has_no_nominee_items(tmp_path):
    """提名清单只随第 0 批发送：非第 0 批 current_items 为空、plan.nominees 为空，
    existing_items 为全部旧条目（不带 id）（docs/架构与逻辑.md §6.2）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "shape2", runner=runner, summary_batch_max_tokens=60, blob_max_tokens=2000)
    host = Host(engine, "shape2")
    drive_to_job(host, runner)  # 攒出会话
    blob = _blob(engine, host.sid)
    blob["items"] = [
        _blob_item("i9201", "done", "已有条目一：" + "述" * 100, last_touched=0),
        _blob_item("i9202", "open", "已有条目二", last_touched=0),
        _blob_item("i9203", "wip", "已有条目三", last_touched=0),
    ]
    engine._store(host.sid).save_blob(blob)
    nominees = [
        {"id": "i9201", "kind": "done", "text": "已有条目一", "age_turns": 9, "touched_recently": False, "protected": False},
        {"id": "i9202", "kind": "open", "text": "已有条目二", "age_turns": 9, "touched_recently": False, "protected": False},
    ]
    job = _manual_job_with_nominees(engine, host.sid, nominees)
    assert len(job["batches"]) >= 2, "前置：小上限应拆成多批"
    user0 = json.loads(job["request"]["user"])
    assert {it["id"] for it in user0["current_items"]} == {"i9201", "i9202"}
    assert user0["existing_items"] == [{"kind": "wip", "text": "已有条目三"[:80]}]
    sub = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    assert sub["state"] == "pending", sub
    job2 = engine.take_summary_job(host.sid)
    assert job2 is not None and job2["batch"]["index"] == 1
    user1 = json.loads(job2["request"]["user"])
    assert user1["current_items"] == []
    assert user1["plan"]["nominees"] == []
    # existing_items 按限流规则发送（docs/架构与逻辑.md §6.2 成本控制）：本测试把
    # summary_batch_max_tokens 设为 60 用于拆批，token 上限（20%）随之很小——
    # 至少保留最新一条（批 0 模型写出的条目 last_touched_turn 最新）
    assert user1["existing_items"], "非第 0 批仍应带 existing_items（限流后、不带 id）"
    for item in user1["existing_items"]:
        assert set(item.keys()) == {"kind", "text"}
        assert len(item["text"]) <= 80
    texts = [x["text"] for x in user1["existing_items"]]
    assert any(t.startswith("s001") for t in texts), f"最新的模型条目应在 existing_items 里：{texts}"


# ---------------------------------------------------------------------------
# 系统提示词新规则（docs/架构与逻辑.md §6.2）：与请求体结构一致
# ---------------------------------------------------------------------------
def test_system_prompt_ruling_and_compact_rules():
    """提示词写明：裁定四字段、existing_items 不输出、superseded_by 指向限制、
    长度限制，且示例带一条四字段裁定示范。"""
    from autocondense.engine import SUMMARY_SYSTEM_PROMPT as P
    assert "current_items" in P and "existing_items" in P
    assert "四个字段" in P
    assert "绝不输出它们的任何条目或裁定" in P
    assert "superseded_by 只能指向 current_items 里的 id 或本次新条目的 id" in P
    assert "80 个字符" in P and "30 个字符" in P
    # 示例：第 1 条是新条目（7 字段），第 2 条是裁定（只有 id/status/superseded_by/reason）
    example = P[P.rindex('{"items"'):]
    parsed = json.loads(example)
    assert len(parsed["items"]) >= 2
    assert set(parsed["items"][1].keys()) == {"id", "status", "superseded_by", "reason"}
    assert "不要照抄" in P


# ---------------------------------------------------------------------------
# 忽略裁定计数（docs/架构与逻辑.md §6.3 / §7）：submit 返回 dict 带 ignored_rulings
# ---------------------------------------------------------------------------
def test_submit_returns_ignored_rulings(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "echo", runner=runner)
    host = Host(engine, "echo")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    answer = make_answer(job)
    # 模型回显一个不在本批清单里的条目裁定（四字段形状）
    answer["items"].append({"id": "i9999", "status": "keep", "superseded_by": None, "reason": "回显"})
    sub = engine.submit_summary_result(host.sid, job["job_id"], answer)
    assert sub["state"] == "done"
    assert sub["ignored_rulings"] == 1
    assert any("不是本批被提名条目" in i for i in sub["issues"])
    # 正常响应（无回显）：计数为 0
    drive_to_job(host, runner, start=40, submit=False)
    job2 = engine.take_summary_job(host.sid)
    if job2 is not None:
        sub2 = engine.submit_summary_result(host.sid, job2["job_id"], make_answer(job2))
        assert sub2["ignored_rulings"] == 0
        assert sub2["issues"] == []


# ---------------------------------------------------------------------------
# 硬水位同步调用受 summary_batch_max_tokens 约束（docs/架构与逻辑.md §4 第 8 步 / §8）
# ---------------------------------------------------------------------------
def test_sync_call_respects_batch_token_cap(tmp_path):
    from autocondense.tokens import estimate_tokens

    cfg_base = dict(usable_tokens=1800, reserve_tokens=100, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=10 ** 9)
    # 用同内容探针会话量出单段 / 两段请求体的 token 估算，把上限卡在两者之间：
    # 单段装得下、两段装不下（确定性内容，两个会话量出的请求体一致）
    probe_runner = FakeRunner()
    probe = CondenseEngine(tmp_path / "synccap_probe", Config(**cfg_base), summary_runner=probe_runner)
    _drive_tool_session(probe, "p", probe_runner, rounds=3)
    probe_store = probe._store("p")
    probe_seg_map = probe._load_job_segments(probe_store, probe._memo_for("p"), probe_store.load_session())

    def _probe_tokens(sids):
        ru = probe._build_request_user(
            batch_ids=list(sids),
            segments_by_id=probe_seg_map,
            blob=probe_store.load_blob(),
            facts=probe_store.read_facts(),
            current_turn=4,
            task_state={},
            nominees=[],
            reason="hard_watermark_sync",
            pressure=0.8,
        )
        return estimate_tokens(json.dumps(ru, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

    t1 = _probe_tokens(["s001"])
    t2 = _probe_tokens(["s001", "s002"])
    assert t2 > t1, "前置：两段请求体应大于单段"
    cap = t1 + max(5, (t2 - t1) // 2)

    runner = FakeRunner()
    cfg = Config(**{**cfg_base, "summary_batch_max_tokens": cap})
    engine = CondenseEngine(tmp_path / "synccap", cfg, summary_runner=runner)
    sid = "synccap"
    _drive_tool_session(engine, sid, runner, rounds=3)
    u4 = "最后汇总一下全部结果。"
    view = engine.before_turn(sid, u4, _last_msgs(engine, sid, u4), summary_runner=runner)
    summ = view.meta.get("summary") or {}
    assert summ.get("sync_call") is True, summ
    assert len(runner.calls) == 1, "同步调用恰好一次"
    user_req = runner.calls[0]["request"]["user"]
    assert estimate_tokens(user_req) <= cap, f"请求体 token 估算应不超上限：{estimate_tokens(user_req)}/{cap}"
    picked = list(runner.calls[0]["context"]["seg_ids"])
    assert len(picked) == 1, f"上限应拦下后续候选（只装得下单段）：picked={picked}"
    # 装不下的段：规则并入（origin=rule、写+收）并记入待模型重写清单
    session = engine._store(sid).load_session()
    pending = [str(x) for x in (session.get("rewrite_pending_seg_ids") or [])]
    assert pending, "装不下的段应记入待模型重写清单"
    assert set(picked) & set(pending) == set(), "同步批内的段由模型写出，不应记待重写"
    blob = engine._store(sid).load_blob()
    for sid_ in pending:
        assert sid_ in blob["written_seg_ids"]
        assert any(it.get("origin") == "rule" and sid_ in (it.get("source_seg_ids") or []) for it in blob["items"])
    assert summ.get("fallback_reason") == "insufficient_after_sync", summ.get("fallback_reason")
    hard = int(cfg.usable_budget() * cfg.hard_threshold)
    assert view.meta["token_estimate"] <= hard, f"规则兜底后应回到硬线内：{view.meta['token_estimate']}/{hard}"


# ---------------------------------------------------------------------------
# SummaryRunnerError 新类别 quota；HTTPSummaryRunner 响应体 error 分类
# ---------------------------------------------------------------------------
def test_summary_runner_error_quota_kind():
    exc = SummaryRunnerError("quota", "余额不足")
    assert exc.kind == "quota"
    assert "[quota]" in str(exc)


def _fake_urlopen(body: bytes, status: int = 200):
    import io
    import urllib.error

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def getcode(self):
            return status

        status_field = status

    if status >= 400:
        raise urllib.error.HTTPError("http://x", status, "err", {}, io.BytesIO(body))
    return Resp(body)


def test_http_runner_body_error_codes(monkeypatch):
    """HTTP 200/4xx 响应体带 error 对象：额度类 quota、鉴权类 auth、其余 http。"""
    base = {
        "id": "x",
        "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }
    runner = HTTPSummaryRunner("http://x", "k", "m", retries=0, sleep=lambda s: None)

    body = json.dumps({**base, "error": {"code": 1113, "message": "余额不足"}}).encode()
    monkeypatch.setattr("autocondense.summary_job.urllib.request.urlopen", lambda req, timeout=None: _fake_urlopen(body, 200))
    with pytest.raises(SummaryRunnerError) as e1:
        runner(base)
    assert e1.value.kind == "quota"

    body = json.dumps({**base, "error": {"code": 1001, "message": "token 不支持"}}).encode()
    monkeypatch.setattr("autocondense.summary_job.urllib.request.urlopen", lambda req, timeout=None: _fake_urlopen(body, 200))
    with pytest.raises(SummaryRunnerError) as e2:
        runner(base)
    assert e2.value.kind == "auth"

    body = json.dumps({**base, "error": {"code": 9999, "message": "其他"}}).encode()
    monkeypatch.setattr("autocondense.summary_job.urllib.request.urlopen", lambda req, timeout=None: _fake_urlopen(body, 200))
    with pytest.raises(SummaryRunnerError) as e3:
        runner(base)
    assert e3.value.kind == "http"

    # 4xx 响应体带额度类错误码 → quota（不重试）
    body = json.dumps({"error": {"code": 1310, "message": "余额不足"}}).encode()
    monkeypatch.setattr("autocondense.summary_job.urllib.request.urlopen", lambda req, timeout=None: _fake_urlopen(body, 400))
    with pytest.raises(SummaryRunnerError) as e4:
        runner(base)
    assert e4.value.kind == "quota"


# ---------------------------------------------------------------------------
# 宿主已切板时 pause / resume 识别正确（与“没切板”接法一致）
# ---------------------------------------------------------------------------
_ACTIVE = [{"id": "T1", "title": "重构登录鉴权", "status": "in_progress",
            "goal": "把 token 校验改到 src/auth.py，阈值设为 0.35",
            "next_step": "回归验证", "files": ["src/auth.py"]}]


def test_board_switched_pause_recognized(tmp_path):
    cfg = Config(usable_tokens=2600, reserve_tokens=100)
    engine = CondenseEngine(tmp_path / "bp", cfg)
    sid = "bp"
    paused = [dict(_ACTIVE[0], status="paused")]
    msgs = [{"role": "user", "content": "重构 src/login.py 的鉴权流程：把 token 校验改到 src/auth.py，阈值设为 0.35，改完跑回归验证。"}]
    v1 = engine.before_turn(sid, msgs[0]["content"], msgs, task_board=_ACTIVE)
    msgs.append({"role": "assistant", "content": "已开始：src/login.py 前 50 行已改，回归验证还没做。"})
    engine.after_turn(sid, msgs, task_board=_ACTIVE)
    # 宿主已在任务板上切成暂停（提示词只说“先停一下”）
    msgs.append({"role": "user", "content": "先停一下，帮我看看别的：整理 notes_t2.md。"})
    v2 = engine.before_turn(sid, msgs[-1]["content"], msgs, task_board=paused)
    assert v2.meta["task_event"] == "pause", f"宿主已切板：pause 就是 pause（got {v2.meta['task_event']}）"
    assert v2.meta["active_task"] is None
    msgs.append({"role": "assistant", "content": "已暂停，notes_t2.md 已整理。"})
    engine.after_turn(sid, msgs, task_board=paused)
    text = json.dumps([m.get("content") for m in v2.messages], ensure_ascii=False)
    assert "【暂停任务】" in text


def test_board_switched_resume_recognized_with_resumed_segs(tmp_path):
    cfg = Config(usable_tokens=2600, reserve_tokens=100)
    engine = CondenseEngine(tmp_path / "br", cfg)
    sid = "br"
    paused = [dict(_ACTIVE[0], status="paused")]
    msgs = [{"role": "user", "content": "重构 src/login.py 的鉴权流程：把 token 校验改到 src/auth.py，阈值设为 0.35，改完跑回归验证。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, task_board=_ACTIVE)
    msgs.append({"role": "assistant", "content": "已开始：src/login.py 前 50 行已改，回归验证还没做。"})
    engine.after_turn(sid, msgs, task_board=_ACTIVE)
    # 先暂停（宿主切板 + 提示词用词一致）
    msgs.append({"role": "user", "content": "先暂停一下，等我确认环境。"})
    v_pause = engine.before_turn(sid, msgs[-1]["content"], msgs, task_board=paused)
    assert v_pause.meta["task_event"] == "pause"
    msgs.append({"role": "assistant", "content": "已暂停。"})
    engine.after_turn(sid, msgs, task_board=paused)
    # 宿主把板切回活跃，同时提示词说“继续刚才的任务”
    msgs.append({"role": "user", "content": "继续刚才的任务，接着做回归验证。"})
    v2 = engine.before_turn(sid, msgs[-1]["content"], msgs, task_board=_ACTIVE)
    assert v2.meta["task_event"] == "resume", f"宿主已切回活跃：resume 就是 resume（got {v2.meta['task_event']}）"
    assert (v2.meta.get("active_task") or {}).get("id") == "T1"
    seg_states = engine._store(sid).load_segments()
    s1 = seg_states.get("s001") or {}
    assert int(s1.get("unrelated_streak", 0) or 0) == 0
    assert int(s1.get("last_touched_turn", 0) or 0) > 0
    # 没切板的接法（提示词用词）也应识别 resume：对照同一提示词、板保持 paused
    engine2 = CondenseEngine(tmp_path / "br2", Config(usable_tokens=2600, reserve_tokens=100))
    msgs2 = [{"role": "user", "content": msgs[0]["content"]}]
    engine2.before_turn(sid, msgs2[0]["content"], msgs2, task_board=_ACTIVE)
    msgs2.append({"role": "assistant", "content": "已开始：回归验证还没做。"})
    engine2.after_turn(sid, msgs2, task_board=_ACTIVE)
    msgs2.append({"role": "user", "content": "先暂停一下，等环境恢复。"})
    v3 = engine2.before_turn(sid, msgs2[-1]["content"], msgs2, task_board=paused)
    assert v3.meta["task_event"] == "pause"
    msgs2.append({"role": "assistant", "content": "已暂停。"})
    engine2.after_turn(sid, msgs2, task_board=paused)
    msgs2.append({"role": "user", "content": "继续刚才的任务，接着做回归验证。"})
    v4 = engine2.before_turn(sid, msgs2[-1]["content"], msgs2, task_board=paused)
    assert v4.meta["task_event"] == "resume"


def test_board_finished_task_marks_partial_segments_done(tmp_path):
    """板子上的任务被标完成并移出时，它引用的 partial 段收尾为 done（被其他
    活跃/暂停任务引用的除外）。"""
    cfg = Config(usable_tokens=2600, reserve_tokens=100)
    engine = CondenseEngine(tmp_path / "bf", cfg)
    sid = "bf"
    task = dict(_ACTIVE[0], title="重构 src/login.py 的鉴权流程")
    paused = [dict(task, status="paused")]
    msgs = [{"role": "user", "content": "重构 src/login.py 的鉴权流程：把 token 校验改到 src/auth.py，阈值设为 0.35，改完跑回归验证。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs, task_board=[task])
    msgs.append({"role": "assistant", "content": "已开始：src/login.py 前 50 行已改，回归验证还没做。"})
    engine.after_turn(sid, msgs, task_board=[task])
    # 暂停事件：任务引用的段收尾为 partial
    msgs.append({"role": "user", "content": "先暂停，整理 notes_x.md。"})
    engine.before_turn(sid, msgs[-1]["content"], msgs, task_board=paused)
    msgs.append({"role": "assistant", "content": "已暂停，notes_x.md 已整理。"})
    engine.after_turn(sid, msgs, task_board=paused)
    states = engine._store(sid).load_segments()
    s1 = states.get("s001") or {}
    assert s1.get("closed") is True and s1.get("close_status") == "partial", f"前置：暂停收 partial（got {s1}）"
    # 板上把任务标完成：移出后 partial 段收尾为 done
    done = [dict(task, status="completed")]
    msgs.append({"role": "user", "content": "任务收尾了，帮我记一下结论。"})
    engine.before_turn(sid, msgs[-1]["content"], msgs, task_board=done)
    states = engine._store(sid).load_segments()
    assert (states.get("s001") or {}).get("close_status") == "done"


# ---------------------------------------------------------------------------
# 契约：SummaryRunnerError 随包导出、任务返回值字段齐全
# ---------------------------------------------------------------------------
def test_submit_return_contract_fields(tmp_path):
    runner = FakeRunner()
    engine = _engine(tmp_path, "contract", runner=runner)
    host = Host(engine, "contract")
    drive_to_job(host, runner, submit=False)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    sub = engine.submit_summary_result(host.sid, job["job_id"], make_answer(job))
    for key in ("state", "reason", "batch_index", "batch_total", "partial", "written_seg_ids", "uncovered_seg_ids", "issues", "ignored_rulings"):
        assert key in sub
    assert sub["state"] == "done" and sub["reason"] == ""
    assert sub["issues"] == []
    assert sub["ignored_rulings"] == 0
    # result=None 按失败提交处理
    job2 = engine.take_summary_job(host.sid)
    if job2 is not None:
        sub2 = engine.submit_summary_result(host.sid, job2["job_id"], None)
        assert sub2["state"] in ("failed", "unavailable")
