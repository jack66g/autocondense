"""报错意图侧通道（context_recall 召回修复）测试。

场景：中文问题问英文报错（查询分词与英文块零重叠 → BM25 得 0 分被排除，
top_k 被逐词复述问题的中文句占满）。侧通道在 BM25 结果之后追加报错密度
最高的工具结果片段与精确 token 命中片段，不挤掉已有命中；查询不含报错
意图词时结果必须与关闭侧通道时逐条完全相同。
"""
from __future__ import annotations

from autocondense import CondenseEngine, Config
from autocondense.formats import make_assistant_message, make_message, make_user_message
from autocondense.recall import _query_has_error_intent, context_recall_from_facts

Q_ZH = "首次运行测试失败时记录的原始报错是什么？"
Q_EN = "AssertionError expected 201 got 400"

TRACEBACK = (
    "============================= test session starts ==============================\n"
    "collected 1 item\n"
    "\n"
    "tests/test_api.py F\n"
    "=================================== FAILURES ===================================\n"
    "___________________________ test_create_user __________________________________\n"
    "    def test_create_user():\n"
    "        resp = create_user({'name': 'alice'})\n"
    ">       assert resp.status_code == 201, 'expected 201, got ' + str(resp.status_code)\n"
    "E       AssertionError: expected 201, got 400\n"
    "\n"
    "tests/test_api.py:42: AssertionError\n"
    "=========================== short test summary info ============================\n"
    "FAILED tests/test_api.py::test_create_user - AssertionError: expected 201, got 400\n"
    "============================ 1 failed in 0.03s =============================\n"
)

ZH_RESTATE = "先跑一次测试复现失败，并记录原始报错；接下来我会修复断言逻辑。"


def _tool_call(cid, name, args):
    return {"type": "tool_call", "id": cid, "name": name, "arguments": args}


def _tool_result(cid, name, content):
    return {"type": "tool_result", "tool_call_id": cid, "name": name, "content": content, "is_error": False}


def _facts_traceback():
    """中文问题 + 英文 traceback 工具结果 + 逐词复述问题的中文助手句。"""
    return [
        make_user_message("帮我把用户创建接口的测试跑起来，先看首次运行结果。"),
        make_message("assistant", [_tool_call("c1", "Bash", {"command": "python -m pytest tests/test_api.py"})]),
        make_message("tool", [_tool_result("c1", "Bash", TRACEBACK)]),
        make_assistant_message(ZH_RESTATE),
    ]


def _recall_pair(facts, query, **kw):
    """返回 (默认=侧通道开启, 关闭=仅 BM25 主通道) 两次结果。"""
    enabled = context_recall_from_facts(facts, query, **kw)
    disabled = context_recall_from_facts(facts, query, enable_side_channels=False, **kw)
    return enabled, disabled


def test_zh_question_recovers_english_traceback():
    facts = _facts_traceback()
    assert _query_has_error_intent(Q_ZH)
    enabled, disabled = _recall_pair(facts, Q_ZH, top_k=5)
    # BM25 主通道（中文查询 vs 英文块零重叠）拿不到英文报错原文
    assert disabled
    assert all("expected 201" not in h["text"] for h in disabled)
    assert all("AssertionError" not in h["text"] for h in disabled)
    # 侧通道补充片段带来答案，且包含异常名与报错详情
    assert enabled
    assert any("AssertionError" in h["text"] and "expected 201, got 400" in h["text"] for h in enabled)
    # 补充片段只追加在 BM25 结果之后，不挤掉已有命中（前缀完全一致）
    assert enabled[: len(disabled)] == disabled
    assert len(enabled) > len(disabled)
    # 补充片段不来自复述问题的中文助手句
    extras = enabled[len(disabled):]
    assert extras and all(ZH_RESTATE not in h["text"] for h in extras)
    # 结果项字段与主通道一致
    assert all(set(h.keys()) == {"seg_id", "turn", "text", "score"} for h in enabled)


def test_en_query_still_hits_and_side_channel_adds_nothing_new():
    facts = _facts_traceback()
    enabled, disabled = _recall_pair(facts, Q_EN, top_k=5)
    # 英文查询 BM25 本来就能命中 traceback（两个窗口都在结果里）
    assert disabled
    assert any("AssertionError" in h["text"] for h in disabled[:2])
    assert any("expected 201, got 400" in h["text"] for h in disabled)
    # 报错块已被 BM25 命中覆盖，侧通道去重后不追加任何新片段
    assert enabled == disabled


def test_no_intent_query_unchanged_by_side_channel():
    facts = _facts_traceback()
    q = "接下来先做什么？"  # 无报错意图词、无精确 token
    assert not _query_has_error_intent(q)
    enabled, disabled = _recall_pair(facts, q, top_k=5)
    assert enabled == disabled
    assert enabled  # BM25 主通道在中文块上有命中
    # 完全无命中的查询也保持一致
    enabled2, disabled2 = _recall_pair(facts, "云云云zzzz", top_k=5)
    assert enabled2 == [] and disabled2 == []
    # 意图词查询若无报错内容、无精确 token，也不凭空制造结果
    facts2 = [
        make_user_message("记录一下：端口配置见 conf/app.yaml。"),
        make_assistant_message("好的，端口配置见 conf/app.yaml，没有别的异常信息。"),
    ]
    enabled3, disabled3 = _recall_pair(facts2, "有没有报错？", top_k=5)
    assert _query_has_error_intent("有没有报错？")
    assert enabled3 == disabled3


def test_exact_token_channel_appends_missed_hit():
    """R3：查询里的端口号在 BM25 top_k 挤满时被漏掉，侧通道按精确匹配补回。"""
    config_text = (
        "listen_port = 9092\nworkers = 4\nlog_level = info\ntimeout = 30\nretries = 3\n"
        "healthcheck = on\ncache_size = 64mb\nfeature_flags = none\nregion = cn-north-1\n"
    )
    facts = [
        make_user_message("先确认服务，崩溃时用的是哪个端口，要查日志。"),
        make_assistant_message("服务崩溃时用的是哪个端口需要确认，先看日志。"),
        make_user_message("第二件事：把测试环境准备好，同样要留意服务崩溃时用的是哪个端口。"),
        make_assistant_message("测试环境准备：服务崩溃时用的是哪个端口，一并查日志。"),
        make_user_message("第三件事：整理结论，注明服务崩溃时用的是哪个端口。"),
        make_assistant_message("结论整理：服务崩溃时用的是哪个端口已列入待办。"),
        make_user_message("第四件事：读一下配置文件。"),
        make_message("assistant", [_tool_call("c2", "read_file", {"path": "conf/app.yaml"})]),
        make_message("tool", [_tool_result("c2", "read_file", config_text)]),
        make_assistant_message("配置已读取：服务崩溃时用的是哪个端口，答案在配置文件里。"),
    ]
    q = "服务崩溃时用的是哪个端口？9092 对吗？"
    assert _query_has_error_intent(q)
    enabled, disabled = _recall_pair(facts, q, top_k=5)
    # 复述句占满 top5，精确端口块被 BM25 挤出
    assert disabled
    assert all("9092" not in h["text"] for h in disabled)
    # 侧通道按精确 token 补回端口块，仍是追加、不挤掉已有命中
    assert enabled[: len(disabled)] == disabled
    assert len(enabled) == len(disabled) + 1
    extra = enabled[-1]
    assert "9092" in extra["text"]
    assert extra["seg_id"] == "s004"


def test_deterministic_same_query_same_result():
    facts = _facts_traceback()
    for query in (Q_ZH, Q_EN):
        r1 = context_recall_from_facts(facts, query, top_k=5)
        r2 = context_recall_from_facts(facts, query, top_k=5)
        assert r1 == r2


def test_engine_context_recall_zh_question_recovers_answer(tmp_path):
    """端到端：engine.context_recall(session_id, 中文问题, top_k=5) 取回英文报错原文。"""
    engine = CondenseEngine(tmp_path, Config())
    sid = "s-fix"
    msgs = [{"role": "user", "content": "帮我把用户创建接口的测试跑起来，先看首次运行结果。"}]
    engine.before_turn(sid, msgs[0]["content"], msgs)
    msgs.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": '{"command":"python -m pytest tests/test_api.py"}'},
                }
            ],
        }
    )
    msgs.append({"role": "tool", "tool_call_id": "c1", "content": TRACEBACK})
    msgs.append({"role": "assistant", "content": ZH_RESTATE})
    engine.after_turn(sid, msgs)
    hits = engine.context_recall(sid, Q_ZH, top_k=5)
    assert hits
    assert any("AssertionError" in h["text"] and "expected 201, got 400" in h["text"] for h in hits)
    assert all(set(h.keys()) == {"seg_id", "turn", "text", "score"} for h in hits)
    # 同一查询两次调用结果完全相同
    assert hits == engine.context_recall(sid, Q_ZH, top_k=5)
