"""事实层存储、回取与工具 schema 测试。"""
from __future__ import annotations

import json

import pytest

from autocondense import CondenseEngine, Config
from autocondense.formats import (
    make_assistant_message,
    make_message,
    make_user_message,
)
from autocondense.recall import context_recall_from_facts, open_segment_from_facts
from autocondense.store import SessionStore


def _tool_call(cid, name, args):
    return {"type": "tool_call", "id": cid, "name": name, "arguments": args}


def _tool_result(cid, name, content):
    return {"type": "tool_result", "tool_call_id": cid, "name": name, "content": content, "is_error": False}


LONG_RESULT = "x" * 800 + " UNIQUE_TOKEN_XYZ timeout_ms=30000 E_AUTH_401 " + "y" * 800


def _facts_sample():
    return [
        make_user_message("第一轮：修复登录接口的超时问题，端口 8080。"),
        make_message("assistant", [_tool_call("c1", "read_file", {"path": "src/login.py"})]),
        make_message("tool", [_tool_result("c1", "read_file", LONG_RESULT)]),
        make_assistant_message("已定位超时原因。"),
        make_user_message("第二轮：处理支付回调 payment_callback.py。"),
        make_assistant_message("支付回调需要验证 signature verification。"),
        make_user_message("第三轮：随便聊聊天气。"),
        make_assistant_message("今天晴朗。"),
    ]


def test_store_facts_append_idempotent_and_never_shrink(tmp_path):
    store = SessionStore(tmp_path, "sess-1")
    facts = _facts_sample()
    all_facts, appended = store.ingest_facts(facts)
    assert appended == len(facts)
    assert all_facts == facts
    # 重复传同一批：不重复写
    all_facts2, appended2 = store.ingest_facts(facts)
    assert appended2 == 0
    assert all_facts2 == facts
    # 传得更短：永不缩短
    all_facts3, appended3 = store.ingest_facts(facts[:2])
    assert appended3 == 0
    assert all_facts3 == facts
    # 追加更长历史：只写新尾部
    extra = facts + [make_user_message("第四轮"), make_assistant_message("好")]
    all_facts4, appended4 = store.ingest_facts(extra)
    assert appended4 == 2
    assert len(all_facts4) == len(extra)
    # 落盘只有一份 JSONL，每条一行
    lines = store.path("facts.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(extra)
    assert all(json.loads(line)["role"] in ("user", "assistant", "tool", "system") for line in lines)


def test_store_only_writes_under_store_dir_and_session_isolation(tmp_path):
    engine = CondenseEngine(tmp_path / "data", Config())
    sid = "a/b c:会话"
    msgs = [{"role": "user", "content": "你好，请记住：必须用 pnpm。"}]
    view = engine.before_turn(sid, "你好，请记住：必须用 pnpm。", msgs)
    assert view.meta["levels"] == {"s001": "L0"}
    msgs.append({"role": "assistant", "content": "好的，已记住。"})
    engine.after_turn(sid, msgs)
    # 所有产物都在 store_dir 内
    root = tmp_path / "data"
    files = [p for p in root.rglob("*") if p.is_file()]
    assert files
    names = {p.name for p in files}
    # blob.json / summary_job.json 只在发生过并入/生成任务后才落盘（固定块零开销）
    assert {"facts.jsonl", "session.json", "segments.json", "constraints.json", "state.json", "index.json", "last_view.json"} <= names
    for p in files:
        assert str(p.resolve()).startswith(str(root.resolve()))
    # 另一个会话互不影响
    other = engine.context_recall("other-session", "pnpm")
    assert other == []
    assert engine.context_recall(sid, "pnpm")


def test_recall_supports_chinese_english_identifier_and_path(tmp_path):
    facts = _facts_sample()
    # 英文/标识符精确命中
    hits = context_recall_from_facts(facts, "E_AUTH_401", top_k=3)
    assert hits and hits[0]["seg_id"] == "s001"
    assert hits[0]["turn"] == 1
    assert hits[0]["score"] > 0
    assert "E_AUTH_401" in hits[0]["text"]
    # 长文本命中位置在窗口内（不是只截开头）
    hits_long = context_recall_from_facts(facts, "UNIQUE_TOKEN_XYZ", top_k=1)
    assert len(hits_long) == 1
    assert "UNIQUE_TOKEN_XYZ" in hits_long[0]["text"]
    assert len(hits_long[0]["text"]) < len(LONG_RESULT)
    # 中文
    hits_cn = context_recall_from_facts(facts, "支付回调", top_k=3)
    assert hits_cn and hits_cn[0]["seg_id"] == "s002"
    # 中文 + 混合关键词
    hits_cn2 = context_recall_from_facts(facts, "登录超时", top_k=3)
    assert hits_cn2 and hits_cn2[0]["seg_id"] == "s001"
    # 英文短语
    hits_en = context_recall_from_facts(facts, "signature verification", top_k=3)
    assert hits_en and hits_en[0]["seg_id"] == "s002"
    # 路径
    hits_path = context_recall_from_facts(facts, "src/login.py", top_k=3)
    assert hits_path and hits_path[0]["seg_id"] == "s001"
    # 排序按分降序
    scores = [h["score"] for h in hits_cn]
    assert scores == sorted(scores, reverse=True)
    # top_k / 空查询
    assert len(context_recall_from_facts(facts, "登录", top_k=1)) == 1
    assert context_recall_from_facts(facts, "", top_k=5) == []
    assert context_recall_from_facts(facts, "登录", top_k=0) == []
    assert context_recall_from_facts(facts, "完全不存在的词汇zzzz", top_k=5) == []


def test_recall_long_output_windows_snippet_and_segment_dedupe():
    long_tool = (
        "开头。"
        + ("背景说明" * 120)
        + "关键报错：Error executing tool reinforce failed with E_TOOL_9。"
        + "接口 POST /memories/batch 必须只查不写。"
        + "配置文件位于 factory/etc/aikernel/policy.conf，默认禁止外部访问。"
        + ("重复关键词" * 80)
        + "尾部结束。"
    )
    boundary_tool = ("甲" * 470) + " BOUNDARY_HIT_777 " + ("乙" * 600)
    facts = [
        make_user_message("请查看运行日志。"),
        make_message("assistant", [_tool_call("c1", "read_file", {"path": "run.log"})]),
        make_message("tool", [_tool_result("c1", "read_file", long_tool)]),
        make_assistant_message("已查看日志。"),
        make_user_message("请查看另一份输出。"),
        make_message("assistant", [_tool_call("c2", "read_file", {"path": "dump.txt"})]),
        make_message("tool", [_tool_result("c2", "read_file", boundary_tool)]),
        make_assistant_message("已查看输出。"),
    ]

    # 长工具输出里的精确报错/接口/路径都能命中，且 snippet 包含命中词
    for query, marker in [
        ("E_TOOL_9", "E_TOOL_9"),
        ("Error executing tool reinforce", "Error executing tool reinforce"),
        ("POST /memories/batch", "POST /memories/batch"),
        ("factory/etc/aikernel/policy.conf", "factory/etc/aikernel/policy.conf"),
    ]:
        hits = context_recall_from_facts(facts, query, top_k=3)
        assert hits, query
        s001_hits = [h for h in hits if h["seg_id"] == "s001"]
        assert s001_hits, (query, hits)
        assert marker in s001_hits[0]["text"]
        # 不是把整段 2000+ 字原文原样返回
        assert len(s001_hits[0]["text"]) < len(long_tool)

    # 跨窗口边界附近的唯一标识符（约第 470–500 字）也能命中并看到
    hits_boundary = context_recall_from_facts(facts, "BOUNDARY_HIT_777", top_k=3)
    assert hits_boundary and hits_boundary[0]["seg_id"] == "s002"
    assert "BOUNDARY_HIT_777" in hits_boundary[0]["text"]

    # 同段多窗口不重复灌满 top_k：同段最多 2 条
    hits_multi = context_recall_from_facts(facts, "重复关键词", top_k=5)
    seg_ids = [h["seg_id"] for h in hits_multi]
    assert seg_ids and all(sid == "s001" for sid in seg_ids)
    assert len(seg_ids) <= 2


def test_recall_same_segment_tool_call_and_tool_result_both_returned():
    facts = [
        make_user_message("请读取 config.py 并回答端口配置。"),
        make_message("assistant", [_tool_call("c1", "read_file", {"path": "config.py"})]),
        make_message("tool", [_tool_result("c1", "read_file", "读取结果：config.py 中 port = 9090，只查不写。")]),
        make_assistant_message("端口是 9090。"),
    ]
    # 同一段里 tool_call（参数）和 tool_result（答案）是两个独立 chunk，都要能返回
    hits = context_recall_from_facts(facts, "config.py", top_k=5)
    assert len(hits) == 2
    assert all(h["seg_id"] == "s001" for h in hits)
    texts = [h["text"] for h in hits]
    assert any("read_file" in t or '"path"' in t for t in texts)  # tool_call chunk
    assert any("9090" in t for t in texts)  # tool_result chunk
    # 答案在 tool_result 时应排进 top_k（且工具结果略加权，排第一）
    assert "9090" in hits[0]["text"]
    # top_k=1 也必须拿到答案，而不是同段的 tool_call
    top1 = context_recall_from_facts(facts, "config.py", top_k=1)
    assert len(top1) == 1
    assert "9090" in top1[0]["text"]


def test_open_segment_full_text_and_missing(tmp_path):
    facts = _facts_sample()
    text = open_segment_from_facts(facts, "s001")
    assert "【s001 · 第1轮】" in text
    assert "修复登录接口的超时问题" in text
    assert "src/login.py" in text
    assert "UNIQUE_TOKEN_XYZ" in text
    assert "已定位超时原因" in text
    with pytest.raises(KeyError):
        open_segment_from_facts(facts, "s999")


def test_engine_recall_and_tool_specs(tmp_path):
    engine = CondenseEngine(tmp_path, Config())
    sid = "s-rec"
    msgs = [{"role": "user", "content": "请记住：必须使用 pnpm，不要修改 docs 目录。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs)
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"src/a.py"}'}}]})
    msgs.append({"role": "tool", "tool_call_id": "c1", "content": "E_UNIQUE_777 端口 8080"})
    msgs.append({"role": "assistant", "content": "完成"})
    engine.after_turn(sid, msgs)
    hits = engine.context_recall(sid, "E_UNIQUE_777", top_k=5)
    assert hits and hits[0]["seg_id"] == "s001"
    assert set(hits[0].keys()) == {"seg_id", "turn", "text", "score"}
    opened = engine.context_open_segment(sid, "s001")
    assert "E_UNIQUE_777" in opened
    assert "src/a.py" in opened

    specs = engine.recall_tool_specs()
    assert [s["name"] for s in specs] == ["context_recall", "context_open_segment"]
    for spec in specs:
        assert spec["description"]
        assert spec["parameters"]["type"] == "object"
        assert spec["parameters"]["properties"]
        assert isinstance(spec["parameters"]["required"], list)
    assert specs[0]["parameters"]["required"] == ["query"]
    assert specs[1]["parameters"]["required"] == ["seg_id"]
    assert specs[0]["parameters"]["properties"]["top_k"]["type"] == "integer"
    # 返回的是副本，修改不影响下次调用
    specs[0]["name"] = "hacked"
    assert engine.recall_tool_specs()[0]["name"] == "context_recall"
    # 缺失段抛出 KeyError
    with pytest.raises(KeyError):
        engine.context_open_segment(sid, "s404")


# ---------------------------------------------------------------------------
# 摘要块（blob.json）与摘要任务（summary_job.json）存储
# ---------------------------------------------------------------------------

def test_blob_store_atomic_write_recovery_and_determinism(tmp_path):
    """blob.json：原子写（无 .tmp 残留）、重启恢复、同输入确定性。"""
    store = SessionStore(tmp_path, "blob-sess")
    blob = store.load_blob()
    assert blob == {"version": 0, "items": [], "covered_seg_ids": [], "written_seg_ids": [], "updated_turn": 0}
    blob["version"] = 3
    blob["covered_seg_ids"] = ["s001", "s002"]
    blob["items"] = [
        {
            "id": "i0001", "kind": "done", "text": "已完成 src/a.py 的修复",
            "source_seg_ids": ["s001"], "status": "keep", "superseded_by": None,
            "reason": "", "born_turn": 1, "last_touched_turn": 3, "touched_count": 1,
            "protected": False, "origin": "rule", "archived": False,
        }
    ]
    blob["updated_turn"] = 3
    sess_root = store.root
    store.save_blob(blob)
    # 原子写：会话目录里没有 .tmp 残留
    names = {p.name for p in sess_root.iterdir()}
    assert "blob.json" in names
    assert not any(n.endswith(".tmp") for n in names)
    # 重启恢复（新实例重读磁盘）
    blob2 = SessionStore(tmp_path, "blob-sess").load_blob()
    assert json.dumps(blob2, ensure_ascii=False, sort_keys=True) == json.dumps(blob, ensure_ascii=False, sort_keys=True)
    # 确定性：同样内容写两份 store 逐字节相同
    store_b = SessionStore(tmp_path / "b", "blob-sess")
    store_b.save_blob(blob)
    a = (sess_root / "blob.json").read_text(encoding="utf-8")
    b = (store_b.root / "blob.json").read_text(encoding="utf-8")
    assert a == b


def test_summary_job_store_roundtrip(tmp_path):
    """summary_job.json：写入后原样读回；空文档表示无任务。"""
    store = SessionStore(tmp_path, "job-sess")
    assert store.load_summary_job() is None
    job = {
        "job_id": "j-000001",
        "state": "pending",
        "request": {"system": "你是会话上下文压缩器。", "user": "{}"},
        "context": {"seg_ids": ["s001"], "base_blob_version": 0, "nominee_ids": [], "protected_ids": [], "reason": "soft_watermark"},
        "batch": {"index": 0, "total": 1},
        "created_turn": 5,
        "attempts": 0,
        "last_error": "",
    }
    store.save_summary_job(job)
    got = store.load_summary_job()
    assert got == job
    # 原子写：无 .tmp 残留
    assert not any(p.name.endswith(".tmp") for p in store.root.iterdir())
    store.save_summary_job(None)
    assert store.load_summary_job() is None
