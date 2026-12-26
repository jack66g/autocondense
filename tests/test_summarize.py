"""摘要、约束、状态增量与规则并入测试（按段调模型的旧摘要实现已随 v1.1.0 退役，
按段摘要的“截断检测 / 空内容 / 解析失败”保障由 tests/test_summary_job.py 覆盖）。"""
from __future__ import annotations

import copy
import json


from autocondense.formats import make_assistant_message, make_message, make_user_message
from autocondense.segmenter import segment_messages, segment_raw_text
from autocondense.state import merge_delta, normalize_state, render_state_block
from autocondense.summarize import (
    RuleSummarizer,
    SummaryRunnerError,
    rule_fold_backfill_item,
    rule_fold_items,
    sanitize_summary,
    summary_tokens,
    trim_summary,
    validate_summary,
)
from autocondense.tokens import estimate_tokens


def _segment_from_messages(messages, **extra):
    seg = segment_messages(messages)[0]
    seg.update(extra)
    return seg


def _sample_segment():
    messages = [
        make_user_message("请修复 src/app.py 的 E_CONN_42 报错。必须使用端口 8080，不要修改 docs 目录。"),
        make_message("assistant", [{"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "src/app.py"}}]),
        make_message(
            "tool",
            [
                {
                    "type": "tool_result",
                    "tool_call_id": "c1",
                    "name": "read_file",
                    "content": "文件 src/app.py 第 42 行: port = 8080\nTraceback: TimeoutError 连接失败",
                    "is_error": False,
                }
            ],
        ),
        make_assistant_message("决定采用连接池方案而不是每次新建连接。已修复 E_CONN_42，端口 8080，注意之前踩过没有关闭连接的坑。"),
    ]
    return _segment_from_messages(messages)


def test_rule_summarizer_schema_and_determinism():
    seg = _sample_segment()
    summarizer = RuleSummarizer()
    s1 = summarizer.summarize_segment(seg)
    s2 = summarizer.summarize_segment(seg)
    assert s1 == s2
    assert s1 is not s2
    assert set(s1.keys()) >= {
        "seg_id",
        "turn",
        "conclusion",
        "reusable_details",
        "decisions",
        "pitfalls",
        "user_messages",
        "entities",
        "keywords",
    }
    assert s1["seg_id"] == "s001" and s1["turn"] == 1
    assert s1["user_messages"] == ["请修复 src/app.py 的 E_CONN_42 报错。必须使用端口 8080，不要修改 docs 目录。"]
    raw = segment_raw_text(seg)
    for key in ("conclusion", "reusable_details", "decisions", "pitfalls"):
        assert isinstance(s1[key], list) and s1[key]
        for item in s1[key]:
            assert isinstance(item, str)
            assert item in raw  # 细节/决策/坑都逐字摘录
    assert s1["conclusion"]
    assert any("src/app.py" in x for x in s1["reusable_details"])
    assert any("E_CONN_42" in x for x in s1["reusable_details"] + s1["conclusion"])
    assert any("连接池" in x for x in s1["decisions"])
    assert any("报错" in x or "TimeoutError" in x or "失败" in x for x in s1["pitfalls"])
    assert "src/app.py" in s1["entities"]
    assert "E_CONN_42" in s1["entities"]
    assert "8080" in s1["entities"]
    assert s1["keywords"]
    # 确定性序列化
    assert json.dumps(s1, ensure_ascii=False, sort_keys=True) == json.dumps(s2, ensure_ascii=False, sort_keys=True)


def test_rule_summarizer_keeps_short_user_messages_verbatim():
    segment = {
        "seg_id": "s009",
        "turn": 9,
        "units": [
            {"type": "user", "text": "ok"},
            {"type": "user", "text": "继续"},
            {"type": "assistant_text", "text": "好的。"},
        ],
        "messages": [],
    }
    summary = RuleSummarizer().summarize_segment(segment)
    assert summary["user_messages"] == ["ok", "继续"]
    assert summary["conclusion"]
    assert validate_summary(summary, segment) == []


def test_sanitize_and_validate_summary_user_quotes():
    seg = _sample_segment()
    fake = {
        "conclusion": "编造的结论",
        "reusable_details": ["细节"],
        "decisions": [],
        "pitfalls": [],
        "user_messages": ["这是一句不存在的用户原话", "请修复 src/app.py 的 E_CONN_42 报错。必须使用端口 8080，不要修改 docs 目录。"],
        "entities": ["src/app.py"],
        "keywords": ["修复"],
    }
    errors = validate_summary(fake, seg)
    assert any("不在原文" in e for e in errors)
    clean = sanitize_summary(fake, seg)
    assert "这是一句不存在的用户原话" not in clean["user_messages"]
    assert clean["user_messages"] == [seg["user_messages"][0]]
    assert validate_summary(clean, seg) == []
    # 缺少用户原话时校验报错，sanitize 会补齐
    missing = copy.deepcopy(fake)
    missing["user_messages"] = []
    assert any("缺少用户消息原文" in e for e in validate_summary(missing, seg))
    fixed = sanitize_summary(missing, seg)
    assert fixed["user_messages"] == [seg["user_messages"][0]]
    assert validate_summary(fixed, seg) == []
    # 非 dict 直接报错
    assert validate_summary("bad", seg)
    assert sanitize_summary("bad", seg)["user_messages"] == [seg["user_messages"][0]]


def test_rule_summarizer_partial_remaining_work():
    segment = {
        "seg_id": "s003",
        "turn": 3,
        "units": [
            {"type": "user", "text": "继续完成任务"},
            {"type": "assistant_text", "text": "已完成一半，TODO 还需要写测试。"},
        ],
        "messages": [],
        "close_status": "partial",
        "task_board": [{"id": "T1", "title": "写测试", "status": "todo"}],
    }
    summary = RuleSummarizer().summarize_segment(segment)
    assert any("写测试" in x for x in summary["remaining_work"])


def test_judge_closed_variants():
    summarizer = RuleSummarizer()
    seg = {
        "seg_id": "s001",
        "turn": 1,
        "units": [{"type": "user", "text": "修复登录 bug"}, {"type": "assistant_text", "text": "已完成。"}],
        "messages": [],
        "raw_text": "修复登录 bug\n已完成。",
        "user_prompt": "修复登录 bug",
    }
    board_done = [{"id": "T1", "title": "修复登录 bug", "status": "done"}]
    board_abandoned = [{"id": "T1", "title": "修复登录 bug", "status": "abandoned"}]
    board_partial = [
        {"id": "T1", "title": "修复登录 bug", "status": "done"},
        {"id": "T2", "title": "补测试", "status": "todo"},
    ]
    board_open = [{"id": "T1", "title": "修复登录 bug", "status": "doing"}]
    assert summarizer.judge_closed(seg, board_done) == "done"
    assert summarizer.judge_closed(seg, board_abandoned) == "done"
    seg_partial = dict(
        seg,
        units=[{"type": "user", "text": "修复登录 bug 和补测试"}, {"type": "assistant_text", "text": "完成一部分"}],
        raw_text="修复登录 bug 和补测试\n完成一部分",
    )
    assert summarizer.judge_closed(seg_partial, board_partial) == "partial"
    assert summarizer.judge_closed(seg, board_open) == "open"
    # 没有任务板：有助手输出 → done；没有输出 → open；明确未完成 → partial
    assert summarizer.judge_closed(seg, None) == "done"
    assert summarizer.judge_closed({"seg_id": "s", "turn": 1, "units": [], "messages": []}, None) == "open"
    pending = dict(seg, units=[{"type": "user", "text": "做一下"}, {"type": "assistant_text", "text": "未完成，TODO 还需要继续。"}])
    assert summarizer.judge_closed(pending, None) == "partial"


def test_rule_state_delta_fields_and_incremental():
    summarizer = RuleSummarizer()
    segment = {
        "seg_id": "s001",
        "turn": 1,
        "user_prompt": "修复登录 bug：请检查 src/app.py，把端口改为 9090。是否还要兼容旧版？",
        "raw_text": "修复登录 bug：请检查 src/app.py，把端口改为 9090。是否还要兼容旧版？\n下一步：运行测试。",
        "units": [
            {"type": "user", "text": "修复登录 bug：请检查 src/app.py，把端口改为 9090。是否还要兼容旧版？"},
            {"type": "assistant_text", "text": "下一步：运行测试。"},
        ],
        "messages": [],
        "task_board": [{"id": "T1", "title": "修复登录 bug", "status": "doing"}],
        "prompt_class": "new_topic",
        "close_status": "open",
    }
    delta = summarizer.state_delta(segment, None)
    assert set(delta.keys()) >= {"goal", "task_progress", "next_step", "value_changes", "open_questions", "entities"}
    assert delta["goal"]
    assert delta["task_progress"] == [{"task": "修复登录 bug", "status": "doing"}]
    assert delta["next_step"] and "运行测试" in delta["next_step"]
    assert any(v["key"] == "端口" and v["value"] == "9090" for v in delta["value_changes"])
    assert any("兼容旧版" in q for q in delta["open_questions"])
    assert "src/app.py" in delta["entities"]
    # 续接类不覆盖已有目标
    segment2 = dict(segment, prompt_class="continue", user_prompt="继续。", raw_text="继续。", units=[{"type": "user", "text": "继续。"}], task_board=[])
    prev = normalize_state({"goal": "旧目标"})
    delta2 = summarizer.state_delta(segment2, prev)
    assert delta2["goal"] == ""
    merged = merge_delta(prev, delta2)
    assert merged["goal"] == "旧目标"
    # 增量合并版本不修改入参
    merged2 = merge_delta(prev, delta)
    assert prev["goal"] == "旧目标"
    assert merged2["goal"] != "旧目标"
    assert merged2["task_progress"] == [{"task": "修复登录 bug", "status": "doing"}]


def test_extract_constraints_rules_and_verbatim():
    user_text = (
        "请帮我看看。必须使用 pnpm，不要修改 docs 目录。"
        "我决定采用方案 A。"
        "把端口改成 9090。"
        "今天的天气不错。"
    )
    segment = {
        "seg_id": "s001",
        "turn": 1,
        "units": [{"type": "user", "text": user_text}],
        "user_messages": [user_text],
        "messages": [],
    }
    items = RuleSummarizer().extract_constraints(segment)
    texts = [x["text"] for x in items]
    assert any("必须使用 pnpm" in t for t in texts)
    assert any("把端口改成 9090" in t for t in texts)
    assert any("我决定采用方案 A" in t for t in texts)
    assert not any("天气" in t for t in texts)
    for item in items:
        assert item["text"] in user_text
        assert item["kind"] in ("constraint", "correction", "decision")
    by_text = {x["text"]: x["kind"] for x in items}
    assert by_text["必须使用 pnpm，不要修改 docs 目录。"] == "constraint"
    assert by_text["把端口改成 9090。"] == "correction"
    assert by_text["我决定采用方案 A。"] == "decision"


def test_rule_summarizer_requirement_details_prioritized_over_user_entities():
    user_text = "".join(f"请检查文件 src/file{i}.py 中的 E_CODE_{i} 配置。" for i in range(1, 26))
    task_card = "任务卡：\n只查不写。\n用户跨会话记忆是唯一写入区。\n直接写入磁盘专用目录 /var/lib/ac/store。\n普通说明。"
    messages = [
        make_user_message(user_text),
        make_message("assistant", [{"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "tasks.md"}}]),
        make_message(
            "tool",
            [{"type": "tool_result", "tool_call_id": "c1", "name": "read_file", "content": task_card, "is_error": False}],
        ),
        make_assistant_message("已阅读任务卡。"),
    ]
    seg = segment_messages(messages)[0]
    summary = RuleSummarizer().summarize_segment(seg)
    details = summary["reusable_details"]
    assert len(details) <= 20
    assert details[:3] == [
        "只查不写。",
        "用户跨会话记忆是唯一写入区。",
        "直接写入磁盘专用目录 /var/lib/ac/store。",
    ]
    raw = segment_raw_text(seg)
    assert all(d in raw for d in details)
    # 第二遍仍补入用户消息里的实体句
    assert any("src/file1.py" in d for d in details)


def test_rule_summarizer_details_include_requirement_sentences_from_tool_output():
    tool_content = (
        "规范说明：只查不写，禁止修改源码。\n"
        "用户跨会话记忆是唯一写入区。\n"
        "直接写入磁盘专用目录 /var/lib/ac/store。\n"
        "接口 POST /memories/batch 必须只读。\n"
        "这是一句普通说明。"
    )
    messages = [
        make_user_message("请阅读 docs/规范.md 并汇报。"),
        make_message("assistant", [{"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "docs/规范.md"}}]),
        make_message(
            "tool",
            [{"type": "tool_result", "tool_call_id": "c1", "name": "read_file", "content": tool_content, "is_error": False}],
        ),
        make_assistant_message("已阅读规范，记住只查不写。"),
    ]
    seg = segment_messages(messages)[0]
    summary = RuleSummarizer().summarize_segment(seg)
    details = summary["reusable_details"]
    raw = segment_raw_text(seg)
    for expected in ("只查不写", "唯一写入区", "直接写入磁盘专用目录", "POST /memories/batch"):
        assert any(expected in d for d in details), (expected, details)
    assert all(d in raw for d in details)
    assert len(details) <= 20
    assert len(set(details)) == len(details)

    # 超长要求句只取 ≤300 字且包含要求线索的逐字子串
    long_req = ("背景描述" * 100) + "，默认配置必须保留 API_KEY_999 与端口 8080，" + ("补充说明" * 100) + "。"
    messages2 = [
        make_user_message("请读配置。"),
        make_message("assistant", [{"type": "tool_call", "id": "c2", "name": "read_file", "arguments": {"path": "policy.conf"}}]),
        make_message(
            "tool",
            [{"type": "tool_result", "tool_call_id": "c2", "name": "read_file", "content": long_req, "is_error": False}],
        ),
        make_assistant_message("已读配置。"),
    ]
    seg2 = segment_messages(messages2)[0]
    summary2 = RuleSummarizer().summarize_segment(seg2)
    hits = [d for d in summary2["reusable_details"] if "API_KEY_999" in d]
    assert hits
    assert len(hits[0]) <= 300
    assert hits[0] in long_req
    assert "默认配置必须保留" in hits[0]


def test_rule_summarizer_strong_requirement_before_broad_requirement():
    tool_content = (
        "默认配置文件位于 /etc/app.conf。\n"
        "这是一条规范说明。\n"
        "只查不写。\n"
        "用户跨会话记忆是唯一写入区。\n"
        "直接写入磁盘专用目录 /var/lib/ac/store。\n"
        "约束条件记录在文档。\n"
        "这是一条要求说明。"
    )
    messages = [
        make_user_message("请读文件。"),
        make_message("assistant", [{"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "task.md"}}]),
        make_message(
            "tool",
            [{"type": "tool_result", "tool_call_id": "c1", "name": "read_file", "content": tool_content, "is_error": False}],
        ),
        make_assistant_message("已读。"),
    ]
    seg = segment_messages(messages)[0]
    details = RuleSummarizer().summarize_segment(seg)["reusable_details"]
    strong = ["只查不写。", "用户跨会话记忆是唯一写入区。", "直接写入磁盘专用目录 /var/lib/ac/store。"]
    broad = ["默认配置文件位于 /etc/app.conf。", "这是一条规范说明。", "约束条件记录在文档。", "这是一条要求说明。"]
    assert details[:3] == strong
    for item in broad:
        assert item in details
        assert details.index(item) >= 3
    assert all(details.index(s) < details.index(b) for s in strong for b in broad)


def test_extract_constraints_extended_cues_and_long_sentence_cap():
    user_text = (
        "只做 T1，别碰 T2/T3/T4 文件。"
        "只查不写。"
        "用户跨会话记忆是唯一写入区。"
        "不要动 docs 目录，直接写入 out 目录。"
        "请保持统一风格。"
        "按之前的方案来。"
        "普通描述没有约束含义。"
    )
    segment = {"seg_id": "s001", "turn": 1, "units": [{"type": "user", "text": user_text}], "user_messages": [user_text], "messages": []}
    items = RuleSummarizer().extract_constraints(segment)
    texts = [x["text"] for x in items]
    for expected in (
        "只做 T1，别碰 T2/T3/T4 文件。",
        "只查不写。",
        "用户跨会话记忆是唯一写入区。",
        "不要动 docs 目录，直接写入 out 目录。",
        "请保持统一风格。",
        "按之前的方案来。",
    ):
        assert expected in texts
        assert expected in user_text
    assert not any("普通描述" in t for t in texts)
    assert all(len(t) <= 300 for t in texts)
    assert all(x["kind"] in ("constraint", "correction", "decision") for x in items)

    # 超长任务卡：只取包含线索词的 ≤300 字片段子串
    long_text = ("背景说明" * 90) + "，必须保留 API_KEY_123 的默认值，" + ("后续补充" * 90) + "。"
    long_seg = {"seg_id": "s002", "turn": 2, "units": [{"type": "user", "text": long_text}], "user_messages": [long_text], "messages": []}
    long_items = RuleSummarizer().extract_constraints(long_seg)
    assert len(long_items) == 1
    snippet = long_items[0]["text"]
    assert len(snippet) <= 300
    assert snippet in long_text
    assert "必须保留 API_KEY_123" in snippet
    assert long_items[0]["kind"] == "constraint"

    # 单段最多 20 条
    many_text = "".join(f"必须完成任务第{i}步。" for i in range(25))
    many_seg = {"seg_id": "s003", "turn": 3, "units": [{"type": "user", "text": many_text}], "user_messages": [many_text], "messages": []}
    assert len(RuleSummarizer().extract_constraints(many_seg)) == 20


def test_state_block_render_and_token_cap():
    state = normalize_state(
        {
            "goal": "修复问题" * 20,
            "task_progress": [{"task": f"任务{i}", "status": "doing"} for i in range(10)],
            "next_step": "运行测试",
            "value_changes": [{"key": f"k{i}", "value": "v"} for i in range(10)],
            "open_questions": [f"问题{i}" for i in range(10)],
            "entities": ["src/a.py"],
        }
    )
    text = render_state_block(state, max_tokens=80)
    assert text.startswith("【工作状态】")
    assert estimate_tokens(text) <= 80
    # 未超上限时字段齐全
    full = render_state_block(state, max_tokens=5000)
    for label in ("目标：", "任务进度：", "下一步：", "取值变化：", "未决问题："):
        assert label in full


def test_sanitize_trim_keeps_requirement_details_and_user_messages():
    user_text = "".join(
        f"请检查文件 src/file{i}.py 中位于目录 /opt/app/module_{i} 下的配置项 E_CODE_{i} "
        f"及其端口 {8000 + i} 的取值，并记录到 out/file_{i}.log。"
        for i in range(1, 21)
    )
    task_card = "任务卡：\n只查不写。\n用户跨会话记忆是唯一写入区。\n直接写入磁盘专用目录 /var/lib/ac/store。\n普通说明。"
    messages = [
        make_user_message(user_text),
        make_message("assistant", [{"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "tasks.md"}}]),
        make_message(
            "tool",
            [{"type": "tool_result", "tool_call_id": "c1", "name": "read_file", "content": task_card, "is_error": False}],
        ),
        make_assistant_message("已阅读任务卡。"),
    ]
    seg = segment_messages(messages)[0]
    raw_summary = RuleSummarizer().summarize_segment(seg)
    assert len(raw_summary["reusable_details"]) == 20
    # 模拟宽（4000）与紧（2000）的 max_tokens 裁剪：排前的要求句仍在，用户原话完整
    for limit in (4000, 2000):
        trimmed = sanitize_summary(raw_summary, seg, max_tokens=limit)
        assert trimmed["user_messages"] == [user_text]
        assert trimmed["reusable_details"][:3] == [
            "只查不写。",
            "用户跨会话记忆是唯一写入区。",
            "直接写入磁盘专用目录 /var/lib/ac/store。",
        ]
        assert len(trimmed["reusable_details"]) <= 20
        # 裁剪顺序：关键词/实体先于细节被裁；details 从尾部 pop
        assert all(d in raw_summary["reusable_details"] for d in trimmed["reusable_details"])
        assert trimmed["reusable_details"][0] == raw_summary["reusable_details"][0]


def test_trim_summary_keeps_user_messages():
    summary = {
        "seg_id": "s001",
        "turn": 1,
        "conclusion": ["结论" * 10],
        "reusable_details": ["细节" * 20 for _ in range(20)],
        "decisions": ["决定" * 20 for _ in range(10)],
        "pitfalls": ["坑" * 20 for _ in range(10)],
        "user_messages": ["原始用户消息必须保留"],
        "entities": ["src/a.py"],
        "keywords": ["修复"],
        "remaining_work": [],
    }
    trimmed = trim_summary(summary, max_tokens=60)
    assert summary_tokens(trimmed) <= 60 or trimmed["user_messages"] == ["原始用户消息必须保留"]
    assert trimmed["user_messages"] == ["原始用户消息必须保留"]
    assert len(trimmed["reusable_details"]) < 20


# ---------------------------------------------------------------------------
# v1.1.0 规则并入：blob 条目抽取 / 补缺入口 / SummaryRunnerError
# ---------------------------------------------------------------------------

def test_rule_fold_items_verbatim_and_deterministic():
    messages = [
        make_user_message("请修复 src/app.py 的 E_CONN_42 报错。端口改用 9090。还没完成的部分明天继续，需要确认是否要保留旧配置？"),
        make_message("assistant", [{"type": "tool_call", "id": "c1", "name": "read_file", "arguments": {"path": "src/app.py"}}]),
        make_message("tool", [{"type": "tool_result", "tool_call_id": "c1", "name": "read_file", "content": "port = 9090\nTraceback: TimeoutError 连接失败", "is_error": False}]),
        make_assistant_message("已修复 E_CONN_42。决定采用连接池方案。踩过没有关闭连接的坑。"),
    ]
    seg = segment_messages(messages)[0]
    items1 = rule_fold_items(seg, max_chars=400)
    items2 = rule_fold_items(seg, max_chars=400)
    assert items1 == items2  # 确定性
    raw = segment_raw_text(seg)
    kinds = {it["kind"] for it in items1}
    assert kinds <= {"done", "wip", "files", "errors", "decisions", "open"}
    for it in items1:
        assert it["text"] and it["text"] in raw  # 逐字子串
        assert it["source_seg_ids"] == ["s001"]  # 来源段号
    kinds_present = {it["kind"] for it in items1}
    assert "done" in kinds_present and "errors" in kinds_present and "decisions" in kinds_present
    # 超长截断仍是原文前缀
    long_seg = segment_messages([make_user_message("长" * 900)])[0]
    for it in rule_fold_items(long_seg, max_chars=100):
        assert len(it["text"]) <= 100 and it["text"] in segment_raw_text(long_seg)


def test_rule_fold_backfill_item():
    messages = [
        make_user_message("第 7 轮：请修复 src/pay.py 的对账超时。"),
        make_assistant_message("已修复对账超时。"),
    ]
    seg = segment_messages(messages)[0]
    item = rule_fold_backfill_item(seg)
    assert item["origin"] == "rule"
    assert item["source_seg_ids"] == ["s001"]
    assert item["kind"] == "done"
    assert item["text"] in segment_raw_text(seg)
    assert "第 7 轮" in item["text"]  # 取第一条用户消息的首句
    seg2 = segment_messages([make_user_message("继续。"), make_assistant_message("还没做完，下一步补测试。")])[0]
    seg2["close_status"] = "partial"
    item2 = rule_fold_backfill_item(seg2)
    assert item2["kind"] == "wip"


def test_summary_runner_error_kinds():
    for kind in ("timeout", "http", "auth", "truncated", "parse", "bad_response"):
        err = SummaryRunnerError(kind, "boom")
        assert err.kind == kind
        assert "boom" in str(err)
    assert SummaryRunnerError("unknown-kind").kind == "http"  # 非法 kind 归一为 http
