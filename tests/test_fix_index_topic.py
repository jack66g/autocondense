"""索引行「主题」字段剔掉 0–99 纯整数（显示过滤，不影响打分输入）。

背景：``extract_keywords`` 对纯数字不做最短长度限制，工具输出 / 日志里的
``1``、``0`` 这类一两位数字按频次挤掉真正有信息量的主题词。修复只在
``indexing`` 层做显示过滤（``_topic_keywords``），``keywords`` 列表保持
原样——它还参与段关联度打分（``keyword_overlap``）。
"""
from __future__ import annotations

import autocondense.indexing as indexing
from autocondense.indexing import _topic_keywords, build_paraphrase, build_segment_index


def _fake_segment(monkeypatch, keywords: list[str]) -> dict:
    """构造最小段并固定 extract_keywords 的输出，直接驱动 build_segment_index。"""
    monkeypatch.setattr(indexing, "extract_keywords", lambda text, top_n=12: list(keywords))
    segment = {
        "seg_id": "s001",
        "turn": 1,
        "raw_text": "占位原文（关键词由 fake 提供，这里不重要）",
    }
    return build_segment_index(segment)


def test_topic_drops_short_integers(monkeypatch):
    """(a) 1、0、43 被剔，8001、端口、src/m1.py 按原顺序保留。"""
    entry = _fake_segment(monkeypatch, ["1", "8001", "0", "端口", "src/m1.py", "43"])
    # 过滤后只剩 3 个，topic 取前 4 个即全部
    assert entry["topic"] == "8001、端口、src/m1.py"


def test_topic_keeps_three_digit_integers(monkeypatch):
    """(b) 三位及以上整数与普通词全保留，顺序不变。"""
    assert _topic_keywords(["200", "404", "timeout", "retry"]) == ["200", "404", "timeout", "retry"]
    entry = _fake_segment(monkeypatch, ["200", "404", "timeout", "retry"])
    assert entry["topic"] == "200、404、timeout、retry"


def test_keywords_list_unchanged_for_scoring(monkeypatch):
    """(c) 索引里的 keywords 列表与过滤前完全一致（打分输入没变）。"""
    raw = ["1", "8001", "0", "端口", "src/m1.py", "43"]
    entry = _fake_segment(monkeypatch, raw)
    assert entry["keywords"] == raw


def test_paraphrase_topic_drops_short_integers(monkeypatch):
    """(d) build_paraphrase 的「主题：」同样不含一两位纯整数。"""
    para = build_paraphrase("修一下端口配置", ["1", "0", "8001", "端口", "43"])
    # 精确断言主题字段内容（不做子串判断：如 "1、" 会误匹配 "8001、"）
    assert para.split("；结果：")[1] == "主题：8001、端口"


def test_topic_keywords_edge_cases():
    """保序；空列表；全被剔时 build_paraphrase 退回「已处理」。"""
    assert _topic_keywords([]) == []
    assert _topic_keywords(["0", "7", "99"]) == []
    para = build_paraphrase("只输出数字", ["1", "0"])
    assert "已处理" in para
    # 带字母数字混合、三位数不受影响
    assert _topic_keywords(["m1", "404", "log2"]) == ["m1", "404", "log2"]


def test_index_line_topic_has_no_short_integers(monkeypatch):
    """渲染行（compact 与旧版两种形态）的「主题」均不含一两位纯整数。"""
    entry = _fake_segment(monkeypatch, ["1", "8001", "0", "端口", "43"])
    entry["core_sentence"] = "调端口"
    entry["paraphrase"] = build_paraphrase("调端口", entry["keywords"])
    line = indexing.index_line(entry, "U1", compact=True)
    assert "主题：8001、端口 |" in line
    legacy = indexing.index_line(entry, "U0", compact=False)
    assert "主题：8001、端口 |" in legacy
