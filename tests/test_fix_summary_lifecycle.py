"""摘要任务生命周期缺陷修复的回归测试（docs/架构与逻辑.md §6 / §7 / §8 / §10）。

覆盖摘要任务从生成、提交、合并、落盘、批间推进、崩溃恢复到硬水位同步调用的全链路：
- 正常提交路径的工作状态 / 事实落盘与落盘顺序（blob → constraints → state → summary_job）；
- 旧批结果重放的忽略（stale_batch）与批间收起不触发过时丢弃；
- 升级任务拆批后的恢复与提名清单保留；
- keep 裁定刷新提名年龄基准、superseded_by 不落悬空指针；
- 响应解析的未配平花括号救回、段文本按预算截断；
- 硬水位同步调用的内部错误快照恢复、装不下段的按需兜底；
- 请求体 existing_items 限流、auth/quota 首次提交即 unavailable、回退去重不并进
  已归档条目、HTTPSummaryRunner 响应体上限与错误码全量解析、take_summary_job 落盘节流。

全部用确定性假 runner（可编程返回），不联网。
"""
from __future__ import annotations

import copy
import io
import json
import urllib.error

import pytest

from autocondense import CondenseEngine, Config
from autocondense.engine import find_duplicate_blob_item
from autocondense.formats import make_assistant_message, make_message, make_user_message
from autocondense.store import SessionStore
from autocondense.summary_job import (
    HTTPSummaryRunner,
    parse_summary_response,
    validate_summary_result,
)
from autocondense.summarize import SummaryRunnerError
from autocondense.tokens import estimate_tokens


# ---------------------------------------------------------------------------
# 基础设施（与本目录其他测试文件保持同样的宿主节奏：after_turn → 取任务 → 提交）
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


def make_answer(job, *, cover_ratio=1.0, goal="完成检查"):
    """按任务请求构造合法结果：每个覆盖段一条 done 条目 + 逐字事实。"""
    user = json.loads(job["request"]["user"])
    segs = user["segments"]
    n = len(segs)
    keep = n if cover_ratio >= 1 else max(1, int(n * cover_ratio))
    items: list[dict] = []
    facts: list[dict] = []
    covered: list[str] = []
    for i, s in enumerate(segs):
        sid = s["seg_id"]
        if i >= keep:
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
        if msgs and len(msgs[0]) >= 8:
            facts.append({"text": msgs[0][:12], "source_seg_id": sid, "kind": "fact"})
    return {
        "items": items,
        "facts": facts,
        "state_delta": {"goal": goal, "task_progress": [], "next_step": "", "value_changes": [], "open_questions": [], "entities": []},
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
        self.jobs: list[dict] = []

    def turn(self, user, assistant, *, runner=None, usage=None):
        self.msgs.append({"role": "user", "content": user})
        kw: dict = {}
        if runner is not None:
            kw["summary_runner"] = runner
        if usage is not None:
            kw["usage"] = {"context_tokens": int(usage)}
        view = self.eng.before_turn(self.sid, user, self.msgs, **kw)
        self.msgs.append({"role": "assistant", "content": assistant})
        result = self.eng.after_turn(self.sid, self.msgs)
        if result.get("summary_job"):
            self.jobs.append(result["summary_job"])
        return view, result

    def run_jobs(self, runner):
        return run_pending_jobs(self.eng, self.sid, runner)


def _filler(i):
    """一轮普通杂项（带编号 / 路径 / 取值；各轮互不回指）。"""
    return (
        f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。",
        f"第{i}轮完成：已检查 src/m{i}.py，端口 {8000 + i}。修复 BUG_{i}，结果在 out_{i}.log。",
    )


def _big_assistant(tag, tokens_hint=2500):
    """大体量纯文字回复（无工具调用，掩蔽不了），把水位真实顶上去。"""
    n = max(40, int(tokens_hint // 18))
    return "。".join(f"{tag}巡检记录{i:04d}：各项指标平稳，未发现异常，无需处理" for i in range(n)) + "。"


_CFG = dict(usable_tokens=700, reserve_tokens=60, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=20)


def _engine(tmp_path, name="s", runner=None, **cfg_over):
    cfg = Config(**{**_CFG, **cfg_over})
    return CondenseEngine(tmp_path / name, cfg, summary_runner=runner)


def _plan_stub(seg_ids):
    return {
        "stale_seg_ids": list(seg_ids),
        "nominees": [],
        "protected_ids": [],
        "job_reason": "soft_watermark",
        "pressure": 0.8,
    }


def _blob_item(iid, kind, text, last_touched, source="s001", **over):
    item = {
        "id": iid, "kind": kind, "text": text, "source_seg_ids": [source],
        "status": "keep", "superseded_by": None, "reason": "", "born_turn": 1,
        "last_touched_turn": int(last_touched), "touched_count": 1,
        "protected": False, "origin": "rule", "archived": False,
    }
    item.update(over)
    return item


def _session(engine, sid):
    return engine._store(sid).load_session()


def _blob(engine, sid):
    return engine._store(sid).load_blob()


def _manual_job(engine, sid, *, seg_ids=None, nominees=None, created_turn=None, batches=None, split=False):
    """手工构造一条摘要任务（绕开水位时机，聚焦提交 / 合并 / 恢复行为）。"""
    store = engine._store(sid)
    memo = engine._memo_for(sid)
    session = _session(engine, sid)
    session.setdefault("rewrite_pending_seg_ids", [])
    session.setdefault("summary_upgrade_used", False)
    seg_map = engine._load_job_segments(store, memo, session)
    if seg_ids is None:
        seg_ids = sorted(seg_map.keys())
    missing = [s for s in seg_ids if s not in seg_map]
    assert not missing, f"前置：段不存在 {missing}"
    blob = store.load_blob()
    if created_turn is None:
        created_turn = max(int(seg_map[s].get("turn", 0) or 0) for s in seg_ids)
    if batches is None:
        batches = engine._split_job_batches(seg_ids, seg_map) if split else [list(seg_ids)]
    seq = int(session.get("summary_job_seq", 0) or 0) + 1
    session["summary_job_seq"] = seq
    store.save_session(session)
    job = engine._make_job_dict(
        job_id=f"j-{seq:06d}",
        batches=batches,
        batch_index=0,
        segments_by_id=seg_map,
        blob=blob,
        facts=store.read_facts(),
        current_turn=created_turn,
        task_state={},
        nominees=list(nominees or []),
        protected_ids=[],
        reason="soft_watermark",
        pressure=0.8,
        base_blob_version=int(blob.get("version", 0)),
        created_turn=created_turn,
    )
    job["pre_written_seg_ids"] = sorted(engine._blob_written_set(blob), key=lambda x: (len(x), x))
    store.save_summary_job(job)
    return job


# ---------------------------------------------------------------------------
# 正常提交路径的落盘内容与落盘顺序（blob → constraints → state → summary_job）
# ---------------------------------------------------------------------------
def test_b1_b2_submit_persists_state_facts_and_order(tmp_path, monkeypatch):
    """正常提交路径：模型给的 state_delta 与 facts 都要落盘（不调 before_turn 直接读盘可验），
    且顺序为 blob → constraints → state → summary_job（docs/架构与逻辑.md §8 崩溃行）——
    blob 与任务状态已写、事实未写的崩溃窗口不存在。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b12", runner=runner)
    host = Host(engine, "b12")
    for i in range(1, 4):
        host.turn(*_filler(i))
    job = _manual_job(engine, host.sid, seg_ids=["s001", "s002", "s003"])

    order: list[str] = []
    for name in ("save_blob", "save_constraints", "save_state", "save_summary_job", "save_session"):
        orig = getattr(SessionStore, name)

        def _wrap(self, data, _orig=orig, _name=name):
            order.append(_name)
            return _orig(self, data)

        monkeypatch.setattr(SessionStore, name, _wrap)

    answer = make_answer(job, goal="重写登录模块")
    sub = engine.submit_summary_result(host.sid, job["job_id"], answer)
    assert sub["state"] == "done", sub

    # 落盘顺序：blob → constraints → state → summary_job（session 不在断言链上）
    for name in ("save_blob", "save_constraints", "save_state", "save_summary_job"):
        assert name in order
    assert (
        order.index("save_blob")
        < order.index("save_constraints")
        < order.index("save_state")
        < order.index("save_summary_job")
    ), f"落盘顺序错误：{order}"

    # 不调用 before_turn，直接从磁盘读四个文件
    root = engine._store(host.sid).root
    state = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert state["current"]["goal"] == "重写登录模块", "模型给的工作状态应落盘"
    assert int(state.get("version", 0)) >= 1 and state.get("history")
    constraints = json.loads((root / "constraints.json").read_text(encoding="utf-8"))
    fact_texts = [str(x.get("text") or "") for x in (constraints.get("items") or [])]
    assert any("第1轮" in t for t in fact_texts), f"逐字事实应落盘：{fact_texts}"
    blob_disk = json.loads((root / "blob.json").read_text(encoding="utf-8"))
    assert any("s001 的检查已完成" in str(it.get("text")) for it in blob_disk.get("items") or [])
    assert {"s001", "s002", "s003"} <= set(blob_disk.get("written_seg_ids") or [])
    job_disk = json.loads((root / "summary_job.json").read_text(encoding="utf-8"))
    assert job_disk.get("state") == "done"

    # 新的引擎实例打开同一个 store：读到的工作状态与事实就是模型给的
    engine2 = CondenseEngine(engine._store(host.sid).store_dir, engine.config, summary_runner=FakeRunner())
    st2 = engine2._store(host.sid).load_state()
    assert st2["current"]["goal"] == "重写登录模块"
    cons2 = engine2._store(host.sid).load_constraints()
    assert any("第1轮" in str(x.get("text") or "") for x in (cons2.get("items") or []))


# ---------------------------------------------------------------------------
# 旧批结果重放：ignored / stale_batch，任务保持 pending、批索引不变
# ---------------------------------------------------------------------------
def test_b3_stale_batch_resubmit_ignored(tmp_path):
    """批 0 提交成功推进到批 1 后，同一结果再提交一次 → ignored/stale_batch，
    任务仍在批 1；随后批 1、批 2 正常完成，全程规则兜底 0 次（docs/架构与逻辑.md §8）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b3", runner=runner, summary_batch_max_tokens=1)
    host = Host(engine, "b3")
    for i in range(1, 4):
        host.turn(*_filler(i))
    job = _manual_job(engine, host.sid, split=True)
    assert len(job["batches"]) == 3, "前置：单段一批"
    pending = engine.take_summary_job(host.sid)
    assert pending is not None and pending["job_id"] == job["job_id"]
    answer0 = make_answer(pending)

    sub1 = engine.submit_summary_result(host.sid, job["job_id"], answer0)
    assert sub1["state"] == "pending" and sub1["batch_index"] == 1, sub1
    # 旧批结果重放
    sub2 = engine.submit_summary_result(host.sid, job["job_id"], answer0)
    assert sub2["state"] == "ignored", sub2
    assert sub2["reason"] == "stale_batch"
    # 任务保持 pending、批索引不变
    job1 = engine.take_summary_job(host.sid)
    assert job1 is not None and job1["batch"]["index"] == 1
    sub3 = engine.submit_summary_result(host.sid, job1["job_id"], make_answer(job1))
    assert sub3["state"] == "pending" and sub3["batch_index"] == 2, sub3
    job2 = engine.take_summary_job(host.sid)
    assert job2 is not None and job2["batch"]["index"] == 2
    sub4 = engine.submit_summary_result(host.sid, job2["job_id"], make_answer(job2))
    assert sub4["state"] == "done", sub4
    # 全程规则兜底 0 次
    blob = _blob(engine, host.sid)
    assert not [it for it in blob["items"] if it.get("origin") == "rule"]
    assert not (_session(engine, host.sid).get("rewrite_pending_seg_ids") or [])


# ---------------------------------------------------------------------------
# 批间 blob 版本漂移：正常收起不递增过时校验基准；规则写入仍让旧结果过时
# ---------------------------------------------------------------------------
def test_b4_cover_between_batches_keeps_next_batch_fresh(tmp_path):
    """批 0 提交后做一次会「收起已写段」的 before_turn（只改 covered 状态、
    不触发同步调用与规则写入），再提交批 1 → 被接受（state=pending、batch_index=2），
    不是 ignored（docs/架构与逻辑.md §8 过时校验只对会改变合并结果的变化敏感）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b4a", runner=runner, usable_tokens=1000, summary_batch_max_tokens=1, summary_min_job_tokens=10**9)
    host = Host(engine, "b4a")
    for i in range(1, 4):
        host.turn(*_filler(i))
    job = _manual_job(engine, host.sid, seg_ids=["s001", "s002", "s003"], split=True)
    assert len(job["batches"]) == 3

    def _answer(sid_):
        return {
            "items": [{"id": f"n-{sid_}", "kind": "done", "text": f"{sid_} 的检查已完成，端口 8080", "source_seg_ids": [sid_], "status": "keep"}],
            "facts": [],
            "state_delta": {},
            "coverage": {"seg_ids": [sid_], "complete": True},
        }

    sub0 = engine.submit_summary_result(host.sid, job["job_id"], _answer("s001"))
    assert sub0["state"] == "pending", sub0
    ver0 = _blob(engine, host.sid)["version"]

    # 会「收起已写段」的 before_turn：中等体量一轮把视图顶过软目标（不触发同步调用）
    pad = "。".join(f"巡检记录04-{j:03d}：指标平稳无需处理" for j in range(650 // 16))
    u4 = "第4批巡检：请汇总 alpha_4 组的记录，端口 8004。" + pad
    a4 = "第4批巡检完成：alpha_4 组端口 8004 正常。" + pad
    view = host.turn(u4, a4, runner=runner)[0]
    blob2 = _blob(engine, host.sid)
    assert len(runner.calls) == 0, "收起轮不应触发同步调用"
    assert blob2.get("covered_seg_ids") == ["s001"], f"前置：已写段应被收起（got {blob2.get('covered_seg_ids')}）"
    assert blob2["version"] == ver0, "收起不应递增 blob.version"

    job1 = engine.take_summary_job(host.sid)
    assert job1 is not None and job1["batch"]["index"] == 1
    sub1 = engine.submit_summary_result(host.sid, job1["job_id"], _answer("s002"))
    assert sub1["state"] == "pending" and sub1["batch_index"] == 2, sub1


def test_b4_rule_fold_between_batches_still_stale(tmp_path):
    """对照（钉住保护）：批 0 提交后发生规则兜底写入新条目（版本推进），
    再提交批 1 → 仍被过时校验拒绝（docs/架构与逻辑.md §8）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b4b", runner=runner, summary_batch_max_tokens=1, summary_min_job_tokens=10**9)
    host = Host(engine, "b4b")
    for i in range(1, 5):
        host.turn(*_filler(i))
    job = _manual_job(engine, host.sid, seg_ids=["s001", "s002", "s003"], split=True)

    def _answer(sid_):
        return {
            "items": [{"id": f"n-{sid_}", "kind": "done", "text": f"{sid_} 的检查已完成，端口 8080", "source_seg_ids": [sid_], "status": "keep"}],
            "facts": [],
            "state_delta": {},
            "coverage": {"seg_ids": [sid_], "complete": True},
        }

    sub0 = engine.submit_summary_result(host.sid, job["job_id"], _answer("s001"))
    assert sub0["state"] == "pending"
    # 规则兜底写入任务清单之外的段（s004）：条目内容变化，版本推进
    store = engine._store(host.sid)
    memo = engine._memo_for(host.sid)
    blob = store.load_blob()
    seg_map = engine._load_job_segments(store, memo, _session(engine, host.sid))
    folded = engine._rule_fold_segments(store, memo, blob, ["s004"], seg_map, 4, constraints_data=None)
    assert folded == ["s004"]
    job1 = engine.take_summary_job(host.sid)
    assert job1 is not None and job1["batch"]["index"] == 1
    sub1 = engine.submit_summary_result(host.sid, job1["job_id"], _answer("s002"))
    assert sub1["state"] == "ignored", sub1


# ---------------------------------------------------------------------------
# 升级任务拆批后：每一批都真正调用 runner，重写段最终为模型条目
# ---------------------------------------------------------------------------
def test_b5_upgrade_job_split_batches_all_run(tmp_path):
    """升级任务（重写规则兜底过的段）第一次 truncated 对半拆批后，重建的任务保留
    pre_written_seg_ids：崩溃恢复不把批内段误判为已完成，随后每一批都真正调用了
    runner，最终这 5 段的条目 origin 为模型写（docs/架构与逻辑.md §6.1）。"""
    runner = FakeRunner(script=[SummaryRunnerError("truncated", "输出被截断")])
    engine = _engine(tmp_path, "b5", runner=runner, summary_min_job_tokens=10**9)
    host = Host(engine, "b5")
    for i in range(1, 6):
        host.turn(*_filler(i))
    store = engine._store(host.sid)
    memo = engine._memo_for(host.sid)
    session = _session(engine, host.sid)
    seg_map = engine._load_job_segments(store, memo, session)
    sids = sorted(seg_map.keys())[:5]
    assert len(sids) == 5, f"前置：会话里至少 5 段（got {sorted(seg_map)}）"
    # 这 5 段先规则兜底写掉（升级任务的来源），再记入待重写清单
    blob = store.load_blob()
    folded = engine._rule_fold_segments(store, memo, blob, sids, seg_map, 5, constraints_data=None)
    assert folded == sids
    session["rewrite_pending_seg_ids"] = list(sids)
    session["summary_upgrade_used"] = False
    store.save_session(session)
    job = engine._build_summary_job(
        store, memo, session, plan=_plan_stub([]), segments_by_id=seg_map,
        blob=blob, facts=store.read_facts(), current_turn=5, task_state={},
        context_tokens=int(engine.config.usable_budget()),
    )
    assert job is not None and sorted(job["context"]["seg_ids"]) == sorted(sids)
    assert set(job["pre_written_seg_ids"]) == set(sids), "前置：升级任务的全部段都在已写快照里"

    # 第一次返回 truncated → 对半拆成两批
    sub0 = engine.submit_summary_result(host.sid, job["job_id"], None, error="[truncated] 输出被截断")
    assert sub0["state"] == "pending" and sub0["batch_total"] == 2, sub0

    submits = run_pending_jobs(engine, host.sid, runner)
    assert len(runner.calls) >= 3, f"拆批后每一批都应真正调用 runner（got {len(runner.calls)} 次）"
    assert submits and submits[-1]["state"] == "done", submits
    blob2 = store.load_blob()
    for sid_ in sids:
        assert any(
            it.get("origin") == "llm" and sid_ in (it.get("source_seg_ids") or [])
            for it in blob2["items"]
        ), f"{sid_} 应有模型写的条目"


# ---------------------------------------------------------------------------
# 拆批重建把提名清单带到重建后的第 0 批
# ---------------------------------------------------------------------------
def test_b6_nominees_carried_into_rebuilt_first_batch(tmp_path):
    """带 2 个提名条目的任务第一次 truncated → 拆批；重建后的第 0 批请求体里
    plan.nominees 与 current_items 仍包含这 2 条，后面的批不含
    （docs/架构与逻辑.md §6.2：提名是 blob 级的，只在第一批裁定）。"""
    runner = FakeRunner(script=[SummaryRunnerError("truncated", "输出被截断")])
    engine = _engine(tmp_path, "b6", runner=runner)
    host = Host(engine, "b6")
    for i in range(1, 4):
        host.turn(*_filler(i))
    blob = _blob(engine, host.sid)
    blob["items"] = [
        _blob_item("i9301", "done", "老条目一：端口 8080 已检查", last_touched=0, source="s001"),
        _blob_item("i9302", "open", "老条目二：等待物流答复", last_touched=0, source="s002"),
    ]
    engine._store(host.sid).save_blob(blob)
    nominees = [
        {"id": "i9301", "kind": "done", "text": "老条目一：端口 8080 已检查", "age_turns": 9, "touched_recently": False, "protected": False},
        {"id": "i9302", "kind": "open", "text": "老条目二：等待物流答复", "age_turns": 9, "touched_recently": False, "protected": False},
    ]
    job = _manual_job(engine, host.sid, seg_ids=["s001", "s002", "s003"],
                      nominees=nominees, batches=[["s001", "s002"], ["s003"]])
    sub0 = engine.submit_summary_result(host.sid, job["job_id"], None, error="[truncated] 输出被截断")
    assert sub0["state"] == "pending", sub0

    job1 = engine.take_summary_job(host.sid)
    assert job1 is not None and job1["batch"]["index"] == 0
    user0 = json.loads(job1["request"]["user"])
    assert {n["id"] for n in user0["plan"]["nominees"]} == {"i9301", "i9302"}
    assert {it["id"] for it in user0["current_items"]} == {"i9301", "i9302"}

    sub1 = engine.submit_summary_result(host.sid, job1["job_id"], make_answer(job1))
    assert sub1["state"] == "pending", sub1
    job2 = engine.take_summary_job(host.sid)
    assert job2 is not None and job2["batch"]["index"] == 1
    user1 = json.loads(job2["request"]["user"])
    assert user1["plan"]["nominees"] == []
    assert user1["current_items"] == []


# ---------------------------------------------------------------------------
# keep 裁定视为被提到：刷新提名年龄基准
# ---------------------------------------------------------------------------
def test_b7_keep_ruling_refreshes_nomination_age(tmp_path):
    """模型给出 keep 裁定的条目 last_touched_turn 记为当前轮：第 T 轮裁定 keep 后，
    第 T+age-1 轮不再被提名、第 T+age 轮重新被提名；引擎补的默认 keep（模型没给
    裁定）不算被提到、不刷新（docs/架构与逻辑.md §7）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b7", runner=runner, blob_nominate_age=2, blob_protect_turns=0, summary_min_job_tokens=10**9)
    host = Host(engine, "b7")
    for i in range(1, 4):
        host.turn(*_filler(i))
    blob = _blob(engine, host.sid)
    blob["items"] = [_blob_item("i9401", "done", "老条目：端口 8080 已检查完毕", last_touched=1, source="s001")]
    engine._store(host.sid).save_blob(blob)
    constraints = engine._store(host.sid).load_constraints()
    T = 5
    nom, _prot = engine._blob_nomination(blob, T, {}, constraints)
    assert [n["id"] for n in nom] == ["i9401"], "前置：第 T 轮应被提名"

    nominees = [{"id": "i9401", "kind": "done", "text": "老条目：端口 8080 已检查完毕", "age_turns": 4, "touched_recently": False, "protected": False}]
    job = _manual_job(engine, host.sid, seg_ids=["s002"], nominees=nominees, created_turn=T)
    answer = make_answer(job)
    answer["items"].append({"id": "i9401", "status": "keep", "superseded_by": None, "reason": "确认保留"})
    sub = engine.submit_summary_result(host.sid, job["job_id"], answer)
    assert sub["state"] == "done", sub

    blob2 = _blob(engine, host.sid)
    item = next(it for it in blob2["items"] if it.get("id") == "i9401")
    assert item["last_touched_turn"] == T, "keep 裁定应刷新 last_touched_turn"
    nom_mid, _ = engine._blob_nomination(blob2, T + 1, {}, constraints)
    assert [n["id"] for n in nom_mid] == [], "第 T+age-1 轮不应再被提名"
    nom_again, _ = engine._blob_nomination(blob2, T + 2, {}, constraints)
    assert "i9401" in [n["id"] for n in nom_again], "第 T+age 轮应重新被提名"

    # 对照：模型没给裁定、引擎补的默认 keep 不刷新（条目 id 用高位段避开 blob 自动编号）
    blob3 = _blob(engine, host.sid)
    blob3["items"].append(_blob_item("i98001", "done", "另一条老条目：端口 9090 已检查", last_touched=1, source="s001"))
    engine._store(host.sid).save_blob(blob3)
    nominees2 = [{"id": "i98001", "kind": "done", "text": "另一条老条目：端口 9090 已检查", "age_turns": 4, "touched_recently": False, "protected": False}]
    job2 = _manual_job(engine, host.sid, seg_ids=["s003"], nominees=nominees2, created_turn=T)
    sub2 = engine.submit_summary_result(host.sid, job2["job_id"], make_answer(job2))
    assert sub2["state"] == "done", sub2
    blob4 = _blob(engine, host.sid)
    item2 = next(it for it in blob4["items"] if it.get("id") == "i98001")
    assert item2["last_touched_turn"] == 1, "默认 keep 不应刷新 last_touched_turn"


# ---------------------------------------------------------------------------
# superseded_by 不落悬空指针
# ---------------------------------------------------------------------------
def test_b8_superseded_by_never_dangles(tmp_path):
    """superseded_by 的三种目标合并后要么为 null、要么指向确实存在的条目 id：
    另一条被 dropped 的提名（已删除）、本批新条目临时 id（改写成 blob id）、
    不存在的 id（验收改回 keep）（docs/架构与逻辑.md §5.1 / §6.3）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b8", runner=runner)
    host = Host(engine, "b8")
    for i in range(1, 4):
        host.turn(*_filler(i))
    blob = _blob(engine, host.sid)
    blob["items"] = [
        _blob_item("i9501", "done", "条目一：端口 8080 已检查", last_touched=1, source="s001"),
        _blob_item("i9502", "files", "条目二：配置在 config/app.py", last_touched=1, source="s001"),
        _blob_item("i9503", "open", "条目三：是否支持批量导入", last_touched=1, source="s002"),
        _blob_item("i9504", "wip", "条目四：重构进行中", last_touched=1, source="s002"),
    ]
    engine._store(host.sid).save_blob(blob)
    nominees = [
        {"id": "i9501", "kind": "done", "text": "条目一：端口 8080 已检查", "age_turns": 4, "touched_recently": False, "protected": False},
        {"id": "i9502", "kind": "files", "text": "条目二：配置在 config/app.py", "age_turns": 4, "touched_recently": False, "protected": False},
        {"id": "i9503", "kind": "open", "text": "条目三：是否支持批量导入", "age_turns": 4, "touched_recently": False, "protected": False},
        {"id": "i9504", "kind": "wip", "text": "条目四：重构进行中", "age_turns": 4, "touched_recently": False, "protected": False},
    ]
    job = _manual_job(engine, host.sid, seg_ids=["s002"], nominees=nominees)
    answer = {
        "items": [
            # 目标是本批另一条被 dropped 的提名：合并后 i9502 已删除 → 改回 keep
            {"id": "i9501", "status": "superseded", "superseded_by": "i9502", "reason": "被条目二取代"},
            {"id": "i9502", "status": "dropped", "superseded_by": None, "reason": "过时"},
            # 目标是本批新条目的临时 id：改写成 blob 自己的条目 id
            {"id": "i9503", "status": "superseded", "superseded_by": "n1", "reason": "被新条目取代"},
            # 目标是不存在的 id：validate 改回 keep
            {"id": "i9504", "status": "superseded", "superseded_by": "i9999", "reason": "指向不存在"},
            {"id": "n1", "kind": "done", "text": "s002 的检查已完成，端口 8080，结果写入 out.log", "source_seg_ids": ["s002"], "status": "keep"},
        ],
        "facts": [],
        "state_delta": {},
        "coverage": {"seg_ids": ["s002"], "complete": True},
    }
    sub = engine.submit_summary_result(host.sid, job["job_id"], answer)
    assert sub["state"] == "done", sub
    blob2 = _blob(engine, host.sid)
    ids = {str(it.get("id")) for it in blob2["items"]}
    by_id = {str(it.get("id")): it for it in blob2["items"]}
    for it in blob2["items"]:
        tgt = it.get("superseded_by")
        assert tgt is None or str(tgt) in ids, f"{it.get('id')} 的 superseded_by 悬空：{tgt}"
    assert by_id["i9501"]["status"] == "keep" and by_id["i9501"]["superseded_by"] is None
    assert any("i9501" in i for i in sub["issues"]), "悬空指针应记入 issues"
    assert by_id["i9503"]["status"] == "superseded"
    new_id = by_id["i9503"]["superseded_by"]
    assert new_id in ids and str(new_id).startswith("i") and new_id != "n1"
    assert by_id["i9504"]["status"] == "keep" and by_id["i9504"]["superseded_by"] is None


# ---------------------------------------------------------------------------
# 响应解析：未配平的 { 不放弃，后面完整的 JSON 仍救得回
# ---------------------------------------------------------------------------
def test_b9_parse_survives_unbalanced_brace():
    """'_json_object_spans' 遇到未配平的 '{' 继续向后扫描：两种输入都解析出
    {"items": []}（docs/架构与逻辑.md §8：本可救回的响应不浪费一次调用）。"""
    assert parse_summary_response('前置废话 {oops {"items": []}') == {"items": []}
    assert parse_summary_response('{"items": [{"id": "x" {"items": []}') == {"items": []}


# ---------------------------------------------------------------------------
# 段文本按预算截断（保留前缀），不整段丢成空串
# ---------------------------------------------------------------------------
def test_b10_job_segment_text_truncates_by_budget():
    """首个消息单元超过 12000 字符预算时按剩余预算截断（保留前缀）；后续单元按
    剩余预算继续填，而不是整条丢弃（docs/架构与逻辑.md §6.2）。"""
    concl17 = "结论：全部检查完毕，无遗留问题了。"  # 17 个字符
    seg = {"seg_id": "s001", "turn": 1, "units": [
        {"type": "user", "text": "长" * 12010},
        {"type": "assistant_text", "text": concl17},
    ]}
    out = CondenseEngine._job_segment_text(seg)
    assert len(out) == 12000
    assert out.startswith("长")

    seg2 = {"seg_id": "s001", "turn": 1, "units": [
        {"type": "user", "text": "前" * 11990},
        {"type": "assistant_text", "text": concl17},
    ]}
    out2 = CondenseEngine._job_segment_text(seg2)
    assert len(out2) == 12000
    assert out2.startswith("前" * 11990)
    # 结论句按剩余预算填进尾部（12000 − 11990 − 1 个换行分隔 = 9 个字符），不是整句丢弃
    assert out2.endswith(concl17[:9])


# ---------------------------------------------------------------------------
# 硬水位同步调用：合并阶段的内部错误恢复快照后走规则兜底
# ---------------------------------------------------------------------------
def test_b11_internal_error_restores_snapshot(tmp_path, monkeypatch):
    """monkeypatch 合并函数：先把半成品条目写进 blob 再抛 RuntimeError——
    before_turn 不崩、快照恢复（磁盘与内存里都没有半成品）、段被规则兜底并记入
    待重写、fallback_reason == "internal_error"、异常类型与消息记入 last_error
    （docs/架构与逻辑.md §8）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b11", runner=runner, usable_tokens=1200)
    host = Host(engine, "b11")
    host.turn("帮我巡检 alpha 组并汇总。", _big_assistant("alpha", tokens_hint=1600))

    marker = _blob_item("i99001", "done", "半成品条目", last_touched=1, source="s001", origin="llm")

    def bad_merge(self, *args, **kwargs):
        blob_arg = args[2]
        blob_arg.setdefault("items", []).append(copy.deepcopy(marker))
        raise RuntimeError("boom")

    monkeypatch.setattr(CondenseEngine, "_merge_validated_result", bad_merge)

    u2 = "再看一遍 beta 组的情况。"
    host.msgs.append({"role": "user", "content": u2})
    view = engine.before_turn(host.sid, u2, host.msgs, summary_runner=runner)
    host.msgs.append({"role": "assistant", "content": "beta 组检查完成，一切正常。"})
    engine.after_turn(host.sid, host.msgs)

    summ = view.meta.get("summary") or {}
    assert runner.calls, "前置：硬水位同步调用应发生"
    assert summ.get("fallback_reason") == "internal_error", summ
    assert view.messages, "before_turn 不崩、视图合法"

    blob_now = engine._store(host.sid).load_blob()
    assert all(it.get("id") != "i99001" for it in blob_now.get("items") or []), "磁盘 blob 不含半成品"
    memo_blob = (engine._memo_for(host.sid).get("json_docs", {}).get("blob.json") or {})
    assert all(it.get("id") != "i99001" for it in memo_blob.get("items") or []), "内存 blob 不含半成品"
    assert blob_now == memo_blob, "磁盘与内存里的 blob 一致"
    assert any(it.get("origin") == "rule" for it in blob_now.get("items") or []), "段被规则兜底"
    session = engine._store(host.sid).load_session()
    assert [str(x) for x in (session.get("rewrite_pending_seg_ids") or [])], "兜底段记入待重写"
    last_error = str(session.get("last_error") or "")
    assert "RuntimeError" in last_error and "boom" in last_error, f"异常信息应记入 last_error：{last_error}"


# ---------------------------------------------------------------------------
# 同步调用成功后：装不下的段只在视图仍超硬目标时才规则并入
# ---------------------------------------------------------------------------
def _b12_tool_text(i, tag):
    """真实感的工具输出（带分隔符，索引行不会爆炸）。"""
    return "\n".join(
        f"2026-12-26 10:{j % 60:02d}:{j % 60:02d} level=info worker={tag}{i} message=processed batch {j} rows=128 elapsed=0.{j % 10}s ok"
        for j in range(42)
    )


def _b12_tool_messages(i):
    """一轮「双工具」的宿主消息（真实 OpenAI 形状，轮号可被引擎识别）。"""
    return [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}a", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"data/a{i}.csv"})}},
            {"id": f"c{i}b", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"data/b{i}.csv"})}},
        ]},
        {"role": "tool", "tool_call_id": f"c{i}a", "content": _b12_tool_text(i, "a")},
        {"role": "tool", "tool_call_id": f"c{i}b", "content": _b12_tool_text(i, "b")},
    ]


def _b12_drive(engine, sid, host, runner):
    """攒一个会话：小正文段（s001）、长用户消息段（s002，请求体大、视图占用小）、
    两个双工具段（s003/s004，视图占用大、请求体被 500 字符截断压小）。"""
    host.turn("请汇总第 1 批巡检结果。", "巡检记录01：指标平稳，取值 1001，路径 data/r1.csv，无需处理。", runner=runner)
    host.turn("背景说明02-000：数据源与口径的约定，详见文档。" * 20 + "读取第 2 批数据前请先确认口径。", "已确认口径，等待数据文件。", runner=runner)
    for i in (3, 4):
        u = f"读取第 {i} 批数据文件并核对取值。"
        host.msgs.append({"role": "user", "content": u})
        engine.before_turn(sid, u, host.msgs, summary_runner=runner)
        host.msgs.extend(_b12_tool_messages(i))
        engine.after_turn(sid, host.msgs)


def _b12_req_tokens(engine, sid, sids):
    store = engine._store(sid)
    seg_map = engine._load_job_segments(store, engine._memo_for(sid), store.load_session())
    ru = engine._build_request_user(
        batch_ids=list(sids), segments_by_id=seg_map, blob=store.load_blob(), facts=store.read_facts(),
        current_turn=5, task_state={}, nominees=[], reason="hard_watermark_sync", pressure=0.8,
    )
    return estimate_tokens(json.dumps(ru, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def test_b12_unfitted_segments_kept_when_sync_fits_hard_target(tmp_path):
    """同步调用成功把视图压回硬线以内时，装不下的候选段保持原文：不并入、不记
    待重写、fallback_reason 为空（docs/架构与逻辑.md §8 / §4 第 8 步：不做过度的多压）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b12a", runner=runner, usable_tokens=3000, summary_min_job_tokens=10**9)
    sid = "b12a"
    host = Host(engine, sid)
    _b12_drive(engine, sid, host, runner)

    # 上限卡在「装得下 s001+s003、装不下 s001+s002」：s002 请求体大（长用户消息）、
    # 视图占用小，s003/s004 相反（工具结果在请求体里被截到 500 字符）
    t12, t13 = _b12_req_tokens(engine, sid, ["s001", "s002"]), _b12_req_tokens(engine, sid, ["s001", "s003"])
    t1 = _b12_req_tokens(engine, sid, ["s001"])
    engine.config.summary_batch_max_tokens = t1 + (t12 - t1 + t13 - t1) // 2
    cap = engine.config.summary_batch_max_tokens
    assert t13 <= cap < t12, f"前置：上限应卡在 t13 与 t12 之间（cap={cap}, t12={t12}, t13={t13}）"

    view = host.turn("最后汇总一下全部结果。", "全部汇总完成。", runner=runner)[0]
    summ = view.meta.get("summary") or {}
    hard = int(engine.config.usable_budget() * engine.config.hard_threshold)
    blob = engine._store(sid).load_blob()

    assert len(runner.calls) == 1, "同步调用恰好一次"
    picked = list(runner.calls[0]["context"]["seg_ids"])
    assert picked == ["s001", "s003"], f"同步批应装下 s001 与 s003（got {picked}）"
    assert view.meta["token_estimate"] <= hard, f"同步批已把视图压回硬线内：{view.meta['token_estimate']}/{hard}"
    assert summ.get("fallback_reason") == "", summ
    assert not [str(x) for x in (_session(engine, sid).get("rewrite_pending_seg_ids") or [])]
    assert blob.get("covered_seg_ids") == ["s001", "s003"], f"只有同步批的段被收起（got {blob.get('covered_seg_ids')}）"
    assert set(blob.get("written_seg_ids") or []) == {"s001", "s003"}, "装不下的段保持原文（未写入）"
    assert (view.meta.get("levels") or {}).get("s002") == "L0", "装不下的段保持原文"


def test_b12_unfitted_segments_folded_when_sync_not_enough(tmp_path):
    """对照：同步批没把视图压回硬线以内时，装不下的段照旧规则并入、记入待重写、
    fallback_reason == insufficient_after_sync（docs/架构与逻辑.md §8）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b12b", runner=runner, usable_tokens=1800, summary_min_job_tokens=10**9)
    sid = "b12b"

    def _fat_tool_turn(i):
        # 长助手正文 + 大工具结果：掩蔽后视图里仍剩大正文
        big_tool = "X" * 3000
        body = "。".join(f"摘要记录{i:02d}-{j:03d}：指标平稳，取值 {1000 + j}，无需处理" for j in range(max(20, 700 // 22)))
        return [
            make_user_message(f"请读取数据文件并汇总第 {i} 批结果。"),
            make_message("assistant", [{"type": "tool_call", "id": f"c{i}", "name": "read_file", "arguments": {"path": f"data/bulk_{i}.csv"}}]),
            make_message("tool", [{"type": "tool_result", "tool_call_id": f"c{i}", "name": "read_file", "content": big_tool, "is_error": False}]),
            make_assistant_message(body + "。"),
        ]

    msgs: list[dict] = []
    for i in range(1, 4):
        batch = _fat_tool_turn(i)
        text = batch[0]["content"][0] if isinstance(batch[0]["content"], list) else str(batch[0]["content"])
        msgs.append({"role": "user", "content": text})
        engine.before_turn(sid, text, msgs, summary_runner=runner)
        msgs.extend(batch[1:])
        engine.after_turn(sid, msgs)

    store = engine._store(sid)
    memo = engine._memo_for(sid)
    seg_map = engine._load_job_segments(store, memo, store.load_session())

    def _req_tokens(sids):
        ru = engine._build_request_user(
            batch_ids=list(sids), segments_by_id=seg_map, blob=store.load_blob(), facts=store.read_facts(),
            current_turn=4, task_state={}, nominees=[], reason="hard_watermark_sync", pressure=0.8,
        )
        return estimate_tokens(json.dumps(ru, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

    t1, t12 = _req_tokens(["s001"]), _req_tokens(["s001", "s002"])
    assert t12 > t1
    engine.config.summary_batch_max_tokens = t1 + max(5, (t12 - t1) // 2)

    u4 = "最后汇总一下全部结果。"
    m4 = [{"role": m["role"], "content": m["content"]} for m in store.read_facts()]
    m4.append({"role": "user", "content": u4})
    view = engine.before_turn(sid, u4, m4, summary_runner=runner)
    summ = view.meta.get("summary") or {}
    hard = int(engine.config.usable_budget() * engine.config.hard_threshold)

    assert len(runner.calls) == 1, "同步调用恰好一次"
    picked = list(runner.calls[0]["context"]["seg_ids"])
    assert picked, "同步批非空"
    assert summ.get("fallback_reason") == "insufficient_after_sync", summ
    pending = [str(x) for x in (_session(engine, sid).get("rewrite_pending_seg_ids") or [])]
    assert pending, "装不下的段应记入待模型重写清单"
    assert set(picked) & set(pending) == set(), "同步批内的段由模型写出，不记待重写"
    assert view.meta["token_estimate"] <= hard, f"规则兜底后应回到硬线内：{view.meta['token_estimate']}/{hard}"
    blob = store.load_blob()
    for sid_ in pending:
        assert any(it.get("origin") == "rule" and sid_ in (it.get("source_seg_ids") or []) for it in blob.get("items") or [])


# ---------------------------------------------------------------------------
# existing_items 限流
# ---------------------------------------------------------------------------
def test_b13_existing_items_rate_limited(tmp_path):
    """150 条旧条目时请求体 existing_items 条数 ≤ 上限、按最近优先、总 token 不超
    summary_batch_max_tokens 的 20%；被提名条目仍全文出现在 current_items
    （docs/架构与逻辑.md §6.2 成本控制）。"""
    import autocondense.engine as _eng_mod

    max_count = int(getattr(_eng_mod, "_EXISTING_ITEMS_MAX_COUNT", 60))
    ratio = float(getattr(_eng_mod, "_EXISTING_ITEMS_TOKEN_RATIO", 0.2))
    runner = FakeRunner()
    engine = _engine(tmp_path, "b13", runner=runner, summary_min_job_tokens=10**9)
    host = Host(engine, "b13")
    for i in range(1, 4):
        host.turn(*_filler(i))
    blob = _blob(engine, host.sid)
    items = []
    for n in range(150):
        items.append(_blob_item(f"i{n + 1:04d}", "done", f"条目{n:03d}内容", last_touched=n + 1, source="s001"))
    # 同轮次的两条：创建顺序新的排前面
    items.append(_blob_item("i9101", "done", "同轮旧条目A", last_touched=200, source="s001"))
    items.append(_blob_item("i9102", "done", "同轮旧条目B", last_touched=200, source="s001"))
    # 提名条目（last_touched 最新，不受限流影响）
    items.append(_blob_item("i9103", "files", "被提名的条目：配置在 config/app.py", last_touched=1000, source="s002"))
    blob["items"] = items
    engine._store(host.sid).save_blob(blob)

    nominees = [{"id": "i9103", "kind": "files", "text": "被提名的条目：配置在 config/app.py", "age_turns": 0, "touched_recently": False, "protected": False}]
    job = _manual_job(engine, host.sid, seg_ids=["s002"], nominees=nominees)
    user = json.loads(job["request"]["user"])
    cap = int(int(engine.config.summary_batch_max_tokens) * ratio)

    assert len(user["existing_items"]) <= max_count
    assert len(user["existing_items"]) == max_count, "短条目下条数上限先触发"
    used = 0
    for entry in user["existing_items"]:
        used += estimate_tokens(json.dumps(entry, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    assert used <= cap, f"existing_items 总 token 应 ≤ {cap}（got {used}）"
    # 最近优先：第一条是 last_touched 最高的未提名条目（同轮次里创建更晚的 i9102）
    assert user["existing_items"][0]["text"] == "同轮旧条目B"
    for entry in user["existing_items"]:
        assert set(entry.keys()) == {"kind", "text"}
        assert len(entry["text"]) <= 80
    # 被提名条目全文仍在 current_items
    cur = {it["id"]: it for it in user["current_items"]}
    assert cur["i9103"]["text"] == "被提名的条目：配置在 config/app.py"
    assert {n["id"] for n in user["plan"]["nominees"]} == {"i9103"}


# ---------------------------------------------------------------------------
# auth / quota 失败第一次提交就返回 unavailable
# ---------------------------------------------------------------------------
def test_b14_auth_quota_first_failure_returns_unavailable(tmp_path):
    """auth/quota 失败的提交一律返回 state=unavailable（第一次就是，docs/架构与逻辑.md
    §10），不可用标记落盘，之后不再生成任务。"""
    runner = FakeRunner(script=[SummaryRunnerError("quota", "余额不足")])
    engine = _engine(tmp_path, "b14", runner=runner)
    host = Host(engine, "b14")
    submits = []
    for i in range(1, 17):
        _view, r = host.turn(*_filler(i))
        if r.get("summary_job"):
            submits = host.run_jobs(runner)
            break
    assert submits, "前置：应产生摘要任务"
    assert submits[0]["state"] == "unavailable", submits[0]
    assert submits[0]["reason"] == "quota"
    assert engine._store(host.sid).load_session().get("model_unavailable") == "quota"
    n_jobs = len(host.jobs)
    for i in range(20, 24):
        host.turn(*_filler(i))
    assert len(host.jobs) == n_jobs, "标记不可用后不再生成任务"


# ---------------------------------------------------------------------------
# 回退去重只在「保留且未归档」的条目里找
# ---------------------------------------------------------------------------
def test_b15_dedup_skips_archived_and_superseded(tmp_path):
    """与已归档 / 已被取代条目同键的新内容照常入库并可渲染，不并进不渲染的条目
    （docs/架构与逻辑.md §7 去重 / §5.1）。"""
    text = "重复文本条目：端口 8080 已检查完毕"
    assert find_duplicate_blob_item({"items": [_blob_item("i1", "done", text, last_touched=1, archived=True)]}, text) is None
    assert find_duplicate_blob_item({"items": [_blob_item("i1", "done", text, last_touched=1, status="superseded")]}, text) is None
    assert find_duplicate_blob_item({"items": [_blob_item("i1", "done", text, last_touched=1)]}, text) is not None

    # 引擎路径：与已归档条目同键的模型条目作为新条目入库且可渲染
    runner = FakeRunner()
    engine = _engine(tmp_path, "b15", runner=runner, summary_min_job_tokens=10**9)
    host = Host(engine, "b15")
    for i in range(1, 4):
        host.turn(*_filler(i))
    blob = _blob(engine, host.sid)
    blob["items"] = [_blob_item("i9601", "done", text, last_touched=1, source="s001", archived=True)]
    engine._store(host.sid).save_blob(blob)
    job = _manual_job(engine, host.sid, seg_ids=["s002"])
    answer = {
        "items": [{"id": "n1", "kind": "done", "text": text, "source_seg_ids": ["s002"], "status": "keep"}],
        "facts": [],
        "state_delta": {},
        "coverage": {"seg_ids": ["s002"], "complete": True},
    }
    sub = engine.submit_summary_result(host.sid, job["job_id"], answer)
    assert sub["state"] == "done", sub
    blob2 = _blob(engine, host.sid)
    same_key = [it for it in blob2["items"] if it.get("text") == text]
    assert len(same_key) == 2, "已归档条目保留，新条目照常入库"
    new_ones = [it for it in same_key if not it.get("archived")]
    assert len(new_ones) == 1 and new_ones[0].get("origin") == "llm"
    assert new_ones[0] in engine._blob_renderable_items(blob2), "新条目可渲染"


# ---------------------------------------------------------------------------
# HTTPSummaryRunner：响应体大小上限 + 错误码对完整响应体解析
# ---------------------------------------------------------------------------
def _fake_urlopen(body: bytes, status: int = 200):
    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def getcode(self):
            return status

    if status >= 400:
        raise urllib.error.HTTPError("http://x", status, "err", {}, io.BytesIO(body))
    return Resp(body)


_BASE_CHAT = {
    "id": "x",
    "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
}


def test_b16a_http_runner_body_size_limit(monkeypatch):
    """响应体读取带上限：超限按 bad_response 处理且 detail 含实际长度
    （docs/架构与逻辑.md §10）。"""
    import autocondense.summary_job as _sj

    assert getattr(_sj, "_HTTP_BODY_MAX_BYTES", 0) == 16 * 1024 * 1024
    big = json.dumps({**_BASE_CHAT, "pad": "y" * 4000}).encode("utf-8")
    runner = HTTPSummaryRunner("http://x", "k", "m", retries=0, sleep=lambda s: None)
    monkeypatch.setattr(_sj, "_HTTP_BODY_MAX_BYTES", 1000, raising=False)
    monkeypatch.setattr(
        "autocondense.summary_job.urllib.request.urlopen",
        lambda req, timeout=None: _fake_urlopen(big, 200),
    )
    with pytest.raises(SummaryRunnerError) as ei:
        runner({"request": {"system": "s", "user": "{}"}})
    assert ei.value.kind == "bad_response"
    assert "长度=1001" in ei.value.detail and "上限=1000" in ei.value.detail


def test_b16b_http_runner_error_code_full_body(monkeypatch):
    """4xx 错误码分类对完整响应体解析：错误码在前 200 字符之外也能识别为 quota
    （docs/架构与逻辑.md §8）。"""
    err_body = json.dumps(
        {"pad": "x" * 400, "error": {"code": 1310, "message": "余额不足"}},
        ensure_ascii=False,
    ).encode("utf-8")
    runner = HTTPSummaryRunner("http://x", "k", "m", retries=0, sleep=lambda s: None)
    monkeypatch.setattr(
        "autocondense.summary_job.urllib.request.urlopen",
        lambda req, timeout=None: _fake_urlopen(err_body, 400),
    )
    with pytest.raises(SummaryRunnerError) as ei:
        runner({"request": {"system": "s", "user": "{}"}})
    assert ei.value.kind == "quota", ei.value


# ---------------------------------------------------------------------------
# 两处小清理
# ---------------------------------------------------------------------------
def test_b17a_validate_has_no_protected_special_case():
    """validate 不对 protected_ids 做特判：受保护靠「未提名条目的改写一律忽略」
    保证（受保护条目永不进提名清单，docs/架构与逻辑.md §7）。此处的任务形状
    （同一 id 既在 nominee_ids 又在 protected_ids 里）引擎永远不会构造。"""
    request_user = {
        "plan": {"reason": "soft_watermark"},
        "current_items": [{"id": "i1", "kind": "done", "text": "条目一", "source_seg_ids": ["s001"]}],
        "segments": [{"seg_id": "s001", "turn": 1, "user_messages": ["请检查端口 8080"], "text": "x"}],
    }
    job = {
        "job_id": "j-1",
        "state": "pending",
        "request": {"system": "", "user": json.dumps(request_user, ensure_ascii=False)},
        "context": {"seg_ids": ["s001"], "nominee_ids": ["i1"], "protected_ids": ["i1"]},
        "batch": {"index": 0, "total": 1},
    }
    result = {"items": [{"id": "i1", "status": "dropped", "reason": "不再需要"}], "facts": [], "state_delta": {}, "coverage": {}}
    normalized, issues = validate_summary_result(job, result, segments=request_user["segments"])
    ruling = next(r for r in normalized["items"] if r["id"] == "i1")
    assert ruling["status"] == "dropped", "受保护特判分支已删：裁定按普通提名处理"
    assert not any("受保护" in i for i in issues)


def test_b17b_take_summary_job_skips_session_save_when_unchanged(tmp_path, monkeypatch):
    """take_summary_job 不再无条件写 session.json：崩溃恢复没有改动会话数据时
    不落盘（docs/架构与逻辑.md §6.1）。"""
    runner = FakeRunner()
    engine = _engine(tmp_path, "b17", runner=runner, summary_min_job_tokens=10**9)
    host = Host(engine, "b17")
    for i in range(1, 4):
        host.turn(*_filler(i))
    _manual_job(engine, host.sid, seg_ids=["s001"])

    calls: list[str] = []
    orig = SessionStore.save_session

    def _wrap(self, data):
        calls.append("save")
        return orig(self, data)

    monkeypatch.setattr(SessionStore, "save_session", _wrap)
    job = engine.take_summary_job(host.sid)
    assert job is not None
    assert calls == [], "session 数据无变化时 take_summary_job 不应写 session.json"
    job2 = engine.take_summary_job(host.sid)
    assert job2 is not None
    assert calls == [], "重复取同一任务同样不应写 session.json"
