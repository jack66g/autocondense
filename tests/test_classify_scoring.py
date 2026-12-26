"""提示词分类与关联度打分测试。"""
from __future__ import annotations

from autocondense.classify import (
    PROMPT_BACKREF,
    PROMPT_CONTINUE,
    PROMPT_NEW_TOPIC,
    classify_prompt,
    expand_prompt,
    is_continue_phrase,
    matched_old_segments,
)
from autocondense.scoring import (
    judge_by_task_board,
    mentioned_tasks,
    score_segment,
)


# ---------------------------------------------------------------------------
# 提示词分类
# ---------------------------------------------------------------------------

def test_continue_phrases_and_short():
    for p in ["继续", "好", "好的", "可以", "下一步", "按刚才说的来", "ok", "continue", "嗯"]:
        assert is_continue_phrase(p), p
        assert classify_prompt(p) == PROMPT_CONTINUE, p
    assert classify_prompt("好") == PROMPT_CONTINUE
    assert classify_prompt("继续吧") == PROMPT_CONTINUE
    assert classify_prompt("") == PROMPT_CONTINUE


def test_new_topic_first_prompt_and_new_entity():
    assert classify_prompt("请帮我实现一个新的登录接口") == PROMPT_NEW_TOPIC
    assert classify_prompt("请修改 src/new_module.py 里的逻辑") == PROMPT_NEW_TOPIC


def test_backref_by_old_entity():
    segments = [
        {
            "seg_id": "s001",
            "turn": 1,
            "closed": True,
            "entities": ["src/app.py", "E_CONN_42"],
            "keywords": ["app", "port"],
            "files": ["src/app.py"],
        }
    ]
    cls = classify_prompt(
        "src/app.py 的端口部分还在吗",
        segments=segments,
        current_turn=15,
        tail_turns=5,
    )
    assert cls == PROMPT_BACKREF


def test_backref_by_old_strong_entity_with_cue():
    segments = [
        {
            "seg_id": "s001",
            "turn": 1,
            "closed": True,
            "entities": ["rate_limit"],
            "keywords": ["限流", "令牌"],
        }
    ]
    cls = classify_prompt(
        "之前那个 rate_limit 限流方案有问题",
        segments=segments,
        current_turn=15,
        tail_turns=5,
    )
    assert cls == PROMPT_BACKREF


def test_generic_words_are_not_strong_entities_or_backref():
    from autocondense.textutil import specific_entities

    # 项目名/泛词/纯缩写不算强实体
    assert specific_entities("autocondense 压缩 SME README TODO") == []
    strong = specific_entities("src/app.py E_CONN_42 8080")
    assert "src/app.py" in strong
    assert "E_CONN_42" in strong
    assert "8080" in strong
    segments = [
        {
            "seg_id": "s001",
            "turn": 1,
            "closed": True,
            "entities": ["autocondense", "SME", "压缩"],
            "keywords": ["autocondense", "压缩", "sme"],
        }
    ]
    cls = classify_prompt(
        "之前那个 autocondense 压缩 SME 方案",
        segments=segments,
        current_turn=15,
        tail_turns=5,
    )
    assert cls != PROMPT_BACKREF
    res = score_segment("autocondense 压缩 SME", segments[0])
    assert res["entity_hit"] is False
    assert res["score"] < 0.45
    # 强实体/文件命中才算
    strong_seg = _seg(entities=["src/shared.py", "E_CONN_42"], files=["src/shared.py"], keywords=[])
    assert score_segment("检查 src/shared.py", strong_seg)["entity_hit"] is True
    assert score_segment("E_CONN_42 还没修", strong_seg)["entity_hit"] is True


def test_prompt_expansion_with_state_entities():
    state = {"entities": ["E_CONN_42"], "goal": "修复连接错误", "value_changes": [{"key": "端口", "value": "8080"}]}
    expanded = expand_prompt("那个报错怎么修", state)
    assert "E_CONN_42" in expanded
    assert "扩展" in expanded
    # 无代词的提示词不做扩展
    assert expand_prompt("新的任务", state) == "新的任务"
    segments = [
        {
            "seg_id": "s001",
            "turn": 1,
            "closed": True,
            "entities": ["E_CONN_42"],
            "keywords": ["timeout", "fix"],
        }
    ]
    # 不带 state 时中文提示词无法命中英文关键词/实体
    assert classify_prompt("那个超时怎么修", segments=segments, current_turn=15, tail_turns=5) != PROMPT_BACKREF
    # 用工作状态实体表扩展后命中旧段实体 → 回指
    assert (
        classify_prompt(
            "那个超时怎么修",
            state=state,
            segments=segments,
            current_turn=15,
            tail_turns=5,
        )
        == PROMPT_BACKREF
    )


def test_new_entities_beat_shared_template_keywords():
    segments = [
        {
            "seg_id": "s001",
            "turn": 1,
            "closed": True,
            "entities": ["src/old.py"],
            "keywords": ["端口", "使用", "处理"],
        }
    ]
    cls = classify_prompt(
        "请处理 src/new.py 的端口使用",
        segments=segments,
        current_turn=15,
        tail_turns=5,
    )
    assert cls == PROMPT_NEW_TOPIC


def test_continue_phrase_wins_and_matched_old_segments():
    segments = [
        {"seg_id": "s001", "turn": 1, "closed": True, "entities": ["src/app.py"], "keywords": ["port"]},
        {"seg_id": "s002", "turn": 2, "closed": True, "entities": ["src/other.py"], "keywords": ["other"]},
    ]
    assert classify_prompt("继续", segments=segments, current_turn=10) == PROMPT_CONTINUE
    hits = matched_old_segments("回到 src/app.py 看看", segments=segments, current_turn=10, tail_turns=5)
    assert [h["seg_id"] for h in hits] == ["s001"]
    assert matched_old_segments("全新的话题", segments=segments, current_turn=10, tail_turns=5) == []


# ---------------------------------------------------------------------------
# 关联度打分
# ---------------------------------------------------------------------------

def _seg(**kw):
    base = {"seg_id": "s001", "turn": 1, "entities": [], "keywords": [], "files": [], "raw_text": ""}
    base.update(kw)
    return base


def test_score_entity_exact_match_weight():
    seg = _seg(entities=["src/app.py", "E_CONN_42"], keywords=[])
    res = score_segment("请修复 src/app.py 的 E_CONN_42", seg)
    assert res["entity_hit"] is True
    assert res["score"] == 0.45
    assert res["keyword_overlap"] == 0.0


def test_score_file_lineage_not_double_counted():
    # 只有文件血缘
    seg_file_only = _seg(entities=[], files=["src/app.py"], keywords=[])
    res = score_segment("检查 src/app.py", seg_file_only)
    assert res["entity_hit"] is False
    assert res["file_hit"] is True
    assert res["score"] == 0.15
    # 实体命中 + 文件血缘取大，不叠加
    seg_both = _seg(entities=["src/app.py"], files=["src/app.py"], keywords=[])
    res_both = score_segment("检查 src/app.py", seg_both)
    assert res_both["entity_hit"] is True
    assert res_both["file_hit"] is True
    assert res_both["score"] == 0.45
    # basename 也算文件血缘
    seg_dir = _seg(entities=[], files=["src/app.py"], keywords=[])
    res_base = score_segment("看看 app.py", seg_dir)
    assert res_base["file_hit"] is True
    assert res_base["score"] == 0.15


def test_score_keyword_overlap_weight():
    seg = _seg(keywords=["限流", "算法"])
    res = score_segment("限流 算法", seg)
    assert res["keyword_overlap"] == 1.0
    assert res["entity_hit"] is False
    assert res["file_hit"] is False
    assert abs(res["score"] - 0.15) < 1e-9
    assert set(res["keyword_hits"]) >= {"限流", "算法"}


def test_score_task_board_unfinished_vs_done():
    seg = _seg(entities=["src/app.py"])
    board_doing = [{"id": "T1", "title": "修复 src/app.py 的登录 bug", "status": "doing"}]
    res = score_segment("随便聊聊", seg, task_board=board_doing)
    assert res["task_board_hit"] is True
    assert res["score"] == 0.25
    board_done = [{"id": "T1", "title": "修复 src/app.py 的登录 bug", "status": "done"}]
    res_done = score_segment("随便聊聊", seg, task_board=board_done)
    assert res_done["task_board_hit"] is False
    assert res_done["score"] == 0.0


def test_score_continue_inherits_zero_and_unrelated_zero():
    seg = _seg(entities=["src/app.py"], keywords=["app"])
    res = score_segment("继续", seg, prompt_class=PROMPT_CONTINUE)
    assert res["score"] == 0.0
    res2 = score_segment("完全无关的天气话题", _seg(entities=["src/other.py"], keywords=["other"]))
    assert res2["score"] == 0.0


def test_mentioned_tasks_and_judge_by_board():
    seg = {"raw_text": "正在处理 修复登录 bug，顺便看了下日志"}
    board = [
        {"id": "T1", "title": "修复登录 bug", "status": "done"},
        {"id": "T2", "title": "写文档", "status": "todo"},
    ]
    mentioned = mentioned_tasks(seg, board)
    assert [t["id"] for t in mentioned] == ["T1"]
    assert judge_by_task_board(seg, board) == "done"
    seg2 = {"raw_text": "T1 和 T2 都在做"}
    assert judge_by_task_board(seg2, board) == "partial"
    board3 = [
        {"id": "T1", "title": "修复登录 bug", "status": "doing"},
        {"id": "T2", "title": "写文档", "status": "todo"},
    ]
    assert judge_by_task_board(seg2, board3) == "open"
    assert judge_by_task_board({"raw_text": "没有提到任何任务"}, board) is None
