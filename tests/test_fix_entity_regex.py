r"""修 1（路径正则线性化）与修 2（同名文件路径感知匹配）的回归测试。

- 修 1：旧正则 ``(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[\\/])+[\w.\-]+`` 在长串无分隔符
  字母数字上是平方级回溯，textutil._find_path_spans 线性复刻其 finditer 语义。
  本文件保留旧正则作为参考实现做差分。
- 修 2：带目录路径不再把裸文件名作为独立实体吐出；实体交集、文件血缘、
  任务板命中、回指判定统一路径感知——不同目录的同名文件不相关，
  路径后缀回指与裸文件名回指保持原行为、强度不变。
"""
from __future__ import annotations

import random
import re
import time

from autocondense.classify import (
    PROMPT_BACKREF,
    PROMPT_NEW_TOPIC,
    classify_prompt,
    matched_old_segments,
)
from autocondense.scoring import score_segment, task_board_hit
from autocondense.textutil import (
    _find_path_spans,
    entity_match,
    entities_hit,
    extract_entities_detail,
    specific_entities,
)

# 参考实现：修复前的旧路径正则（原样保留，仅用于差分）
OLD_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/])?(?:[\w.\-]+[\\/])+[\w.\-]+")


def _old_findall(text: str) -> list[str]:
    return OLD_PATH_RE.findall(text)


def _new_findall(text: str) -> list[str]:
    return [text[s:e] for s, e in _find_path_spans(text)]


# ---------------------------------------------------------------------------
# 修 1：与旧正则的差分
# ---------------------------------------------------------------------------

def test_path_spans_explicit_cases_match_old_regex():
    cases = [
        "a/b/c",
        "C:\\Users\\x",
        "C:/x/y",
        "a//b",  # 无匹配
        "a/b//c/d",  # a/b 与 c/d
        "/usr/bin",
        "pkg/__init__.py",
        "a/b/",  # 结尾分隔符不进匹配
        "xC:/a/b",  # 非锚定：盘符可从词中间起配
        "v1.2.3/beta-1/x_y.zip",
        "C:/a",  # 盘符后不足两段：无匹配
        "a/",
        "C:/a//b",
        "a/bC:/d/e",
        "C:a/b",
        "中文/路径",
        "C://a/b",
        "//a/b",
        "a\\b\\c",
        "",
    ]
    for c in cases:
        assert _new_findall(c) == _old_findall(c), c


def test_path_spans_random_differential_vs_old_regex():
    rng = random.Random(20261224)
    alphabet = "abcXYZ019_.-/\\: 中文\t,"
    for _ in range(3000):
        length = rng.randint(0, 60)
        s = "".join(rng.choice(alphabet) for _ in range(length))
        assert _new_findall(s) == _old_findall(s), repr(s)
    # 长串混排（长无分隔符片段 + 路径 + 分隔符 + 中文）
    for _ in range(300):
        parts = []
        for _ in range(rng.randint(1, 12)):
            kind = rng.randint(0, 3)
            if kind == 0:
                parts.append("".join(rng.choice("abcdef01") for _ in range(rng.randint(1, 80))))
            elif kind == 1:
                parts.append(rng.choice(["/", "\\", " ", ":", "."]))
            elif kind == 2:
                parts.append(rng.choice(["a/b/c", "C:/x/y", "pkg/__init__.py", "//", "a//b"]))
            else:
                parts.append("".join(rng.choice("中文名_") for _ in range(rng.randint(1, 10))))
        s = "".join(parts)
        assert _new_findall(s) == _old_findall(s), repr(s)


def test_path_scan_linear_time_on_long_alnum():
    # 旧正则 20 万连续字母数字需要百秒级（平方回溯），新实现必须线性（<1s）
    text = "abc123" * 34000  # 204000 个连续字母数字
    t0 = time.perf_counter()
    _find_path_spans(text)
    dt = time.perf_counter() - t0
    assert dt < 1.0, f"20 万字符路径扫描耗时 {dt:.3f}s，未达线性"


# ---------------------------------------------------------------------------
# 修 2：实体抽取不再从带目录路径里吐出裸文件名
# ---------------------------------------------------------------------------

def test_directory_path_does_not_emit_bare_filename_entity():
    detail = extract_entities_detail("修改 conf/app_a/config.yaml 的端口")
    assert detail["paths"] == ["conf/app_a/config.yaml"]
    assert "config.yaml" not in detail["identifiers"]
    strong = specific_entities("修改 conf/app_a/config.yaml 的端口")
    assert strong == ["conf/app_a/config.yaml", "app_a"]  # 目录名 app_a 保持现状

    detail2 = extract_entities_detail("改一下 pkg/__init__.py 和 src/app.py")
    assert detail2["paths"] == ["pkg/__init__.py", "src/app.py"]
    assert "__init__.py" not in detail2["identifiers"]
    assert "app.py" not in detail2["identifiers"]


def test_bare_filename_still_extracted_when_standalone():
    assert "config.yaml" in specific_entities("修改 config.yaml 的端口")
    assert "app.py" in specific_entities("看看 app.py")
    # 驱动器路径同样不吐裸文件名（目录名 app_a 保持现状）
    strong_drive = specific_entities("C:/conf/app_a/config.yaml")
    assert strong_drive == ["C:/conf/app_a/config.yaml", "app_a"]
    assert "config.yaml" not in extract_entities_detail("C:/conf/app_a/config.yaml")["identifiers"]


# ---------------------------------------------------------------------------
# 修 2：路径感知的实体/文件匹配
# ---------------------------------------------------------------------------

def test_entity_match_semantics():
    # 不同目录的同名文件不是同一实体
    assert not entity_match("conf/app_a/config.yaml", "conf/app_b/config.yaml")
    # 路径后缀回指保留
    assert entity_match("src/app.py", "backend/src/app.py")
    assert entity_match("backend/src/app.py", "src/app.py")
    # 裸文件名对带目录路径：按文件名回指（有意设计）
    assert entity_match("app.py", "src/app.py")
    assert entity_match("src/app.py", "app.py")
    # 其余不相等即不同实体
    assert not entity_match("a.py", "b.py")
    assert not entity_match("src/a.py", "src/b.py")
    assert not entity_match("app.py", "src/views/app_v2.py")
    assert entities_hit(["conf/app_a/config.yaml"], ["conf/app_b/config.yaml"]) is False
    assert entities_hit(["src/app.py"], ["backend/src/app.py"]) is True


def _seg(**kw):
    base = {"seg_id": "s001", "turn": 1, "closed": True, "entities": [], "keywords": [], "files": [], "raw_text": ""}
    base.update(kw)
    return base


def test_same_name_in_different_dirs_not_related():
    seg_a = _seg(entities=["conf/app_a/config.yaml"], files=["conf/app_a/config.yaml"], keywords=["端口"])
    res = score_segment("修改 conf/app_b/config.yaml 的端口", seg_a)
    assert res["entity_hit"] is False
    assert res["file_hit"] is False

    seg_b = _seg(entities=["conf/app_b/config.yaml"], files=["conf/app_b/config.yaml"], keywords=["端口"])
    cls = classify_prompt(
        "修改 conf/app_a/config.yaml 的端口",
        segments=[seg_b],
        current_turn=10,
        tail_turns=5,
    )
    assert cls != PROMPT_BACKREF

    hits = matched_old_segments(
        "修改 conf/app_a/config.yaml 的端口",
        segments=[seg_b],
        current_turn=10,
        tail_turns=5,
    )
    assert hits == []


def test_bare_name_vs_path_still_related_with_same_strength():
    # 只有文件血缘：分数与修改前一致（0.15）
    seg_file_only = _seg(files=["src/app.py"])
    res = score_segment("看看 app.py", seg_file_only)
    assert res["file_hit"] is True
    assert res["score"] == 0.15
    # 实体在场时，裸文件名回指仍算实体命中，强度与修改前一致（0.45）
    seg_ent = _seg(entities=["src/app.py"], files=["src/app.py"])
    res2 = score_segment("看看 app.py", seg_ent)
    assert res2["entity_hit"] is True
    assert res2["score"] == 0.45


def test_path_suffix_still_related():
    seg = _seg(entities=["backend/src/app.py"], files=["backend/src/app.py"])
    res = score_segment("src/app.py 之前改得怎么样", seg)
    assert res["entity_hit"] is True
    assert res["file_hit"] is True
    assert res["score"] == 0.45


def test_task_board_same_name_no_false_hit():
    seg_a = _seg(entities=["conf/app_a/config.yaml"], raw_text="")
    board_b = [{"id": "T1", "title": "修复 conf/app_b/config.yaml 的问题", "status": "doing"}]
    assert task_board_hit(seg_a, board_b) is False
    # 后缀与裸文件名回指保持
    seg_suffix = _seg(entities=["src/app.py"], raw_text="")
    board_suffix = [{"id": "T2", "title": "修复 backend/src/app.py 的登录 bug", "status": "doing"}]
    assert task_board_hit(seg_suffix, board_suffix) is True
    seg_bare = _seg(entities=["app.py"], raw_text="")
    board_bare = [{"id": "T3", "title": "调整 src/app.py 超时参数", "status": "doing"}]
    assert task_board_hit(seg_bare, board_bare) is True


def test_classify_suffix_backref_and_known_entities_path_aware():
    # 后缀回指：提示词 src/app.py，旧段是 backend/src/app.py
    seg = _seg(entities=["backend/src/app.py"], keywords=["端口"])
    cls = classify_prompt("src/app.py 的端口", segments=[seg], current_turn=10, tail_turns=5)
    assert cls == PROMPT_BACKREF

    # 已知实体集合路径感知：state 里是 src/app.py，提示词说 backend/src/app.py，
    # 不再判为新实体（修改前会判 new_topic）
    state = {"entities": ["src/app.py"], "goal": "调整 src/app.py 端口"}
    cls2 = classify_prompt("backend/src/app.py 端口", state=state)
    assert cls2 != PROMPT_NEW_TOPIC

    # 真正的新文件（目录、文件都不同）仍是新话题
    state2 = {"entities": ["conf/app_a/config.yaml"], "goal": "修改 conf/app_a/config.yaml 端口"}
    cls3 = classify_prompt("conf/app_z/config.yaml 端口", state=state2)
    assert cls3 == PROMPT_NEW_TOPIC


def test_bare_name_backref_protection_not_weakened():
    # 提示词只说 app.py，旧段改的是 src/app.py → 仍算回指（与修复前一致）
    seg = _seg(entities=["src/app.py"], keywords=["端口"])
    hits = matched_old_segments("app.py 的端口", segments=[seg], current_turn=10, tail_turns=5)
    assert [h["seg_id"] for h in hits] == ["s001"]
    cls = classify_prompt("app.py 的端口", segments=[seg], current_turn=10, tail_turns=5)
    assert cls == PROMPT_BACKREF
