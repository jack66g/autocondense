"""解析容错的离线测试（tests/test_fix_parse_tolerance.py）。

背景：真实模型探针抓到摘要响应的确定性 JSON 语法错误（值与键名融合等），
``parse_summary_response`` 在直接解析失败后先做一轮不改变语义的机械修复
（``_repair_json_text``）再解析；修复后的结果仍走原有 ``validate_summary_result``
验收。本文件把抓到的失败形态**脱敏**（会话内容换成中性占位文本、保留语法
错误结构）后做成用例：

- 每条抓到的形态：修复前抛 ``SummaryRunnerError(kind="parse")``、修复后能解析
  出结构正确的结果；
- 合法响应路径不变：修复器对合法 JSON 文本逐字节零改动，解析结果一致；
- 「围栏 + 前后废话 + 多个对象」既有行为不变；
- 无法机械修复的仍然抛 parse，且 ``detail`` 带 ``json.loads`` 报错与出错位置
  前后 60 个字符（压成一行、有长度上限）。
"""
from __future__ import annotations

import json

import pytest

from autocondense.summary_job import (
    _repair_json_text,
    parse_summary_response,
    validate_summary_result,
)
from autocondense.summarize import SummaryRunnerError


# ----------------------------------------------------------------------
# 抓到的失败形态（脱敏）：修复前抛 parse 错、修复后解析出结构正确的 dict
# ----------------------------------------------------------------------
# (名称, 坏响应原文, 断言函数：解析结果 -> None，断言失败即用例失败)
def _assert_fusion_ruling(obj):
    """值与键名融合："status":"superseded_by":"i0012" 应拆成两条键值。"""
    items = obj["items"]
    assert len(items) == 1
    assert items[0]["id"] == "i0005"
    assert items[0]["status"] == "superseded"
    assert items[0]["superseded_by"] == "i0012"
    assert items[0]["reason"] == "内容已更新"


def _assert_trailing_comma(obj):
    """对象与数组末尾的多余逗号应删掉，内容不变。"""
    assert obj["items"][0]["id"] == "n1"
    assert obj["items"][0]["text"] == "占位文本一"
    assert obj["items"][1]["id"] == "n2"
    assert obj["items"][1]["text"] == "占位文本二"


def _assert_bare_control_chars(obj):
    """字符串内部的裸换行 / 制表符应替换成空格，其余内容不变。"""
    text = obj["items"][0]["text"]
    assert text == "第一行内容 第二行内容 制表符后内容  收尾"
    assert "\n" not in text and "\t" not in text and "\r" not in text


def _assert_bare_identifier(obj):
    """裸标识符值："superseded_by":n1 应包成字符串。"""
    item = obj["items"][0]
    assert item["superseded_by"] == "n1"
    assert item["status"] == "keep"


def _assert_mixed_errors(obj):
    """一条响应里融合 + 尾逗号 + 裸标识符并存：逐处修复。"""
    items = obj["items"]
    by_id = {it["id"]: it for it in items}
    assert by_id["n1"]["text"] == "占位文本一"
    assert by_id["i0003"]["status"] == "superseded"
    assert by_id["i0003"]["superseded_by"] == "n1"
    assert by_id["n2"]["superseded_by"] == "i0003"
    assert by_id["n2"]["text"] == "占位文本二"


REPAIRED_CASES = [
    (
        "值与键名融合（探针抓到的形态，脱敏）",
        '{"items":[{"id":"i0005","status":"superseded_by":"i0012","reason":"内容已更新"}]}',
        _assert_fusion_ruling,
    ),
    (
        "对象与数组末尾的尾逗号",
        '{"items":[{"id":"n1","kind":"done","text":"占位文本一",},{"id":"n2","kind":"done","text":"占位文本二",}],}',
        _assert_trailing_comma,
    ),
    (
        "字符串内部裸换行 / 制表符 / 回车",
        '{"items":[{"id":"n1","text":"第一行内容\n第二行内容\t制表符后内容\r\n收尾"}]}',
        _assert_bare_control_chars,
    ),
    (
        "裸标识符值（背景探针抓到的形态，脱敏）",
        '{"items":[{"id":"n1","kind":"done","text":"占位文本","source_seg_ids":["s001"],'
        '"status":"keep","superseded_by":n1}]}',
        _assert_bare_identifier,
    ),
    (
        "融合 + 尾逗号 + 裸标识符并存",
        '{"items":[{"id":"n1","kind":"done","text":"占位文本一","source_seg_ids":["s001"],'
        '"status":"keep","superseded_by":null,},'
        '{"id":"i0003","status":"superseded_by":"n1","reason":"内容已更新"},'
        '{"id":"n2","kind":"wip","text":"占位文本二","source_seg_ids":["s001"],'
        '"status":"keep","superseded_by":i0003,}],}',
        _assert_mixed_errors,
    ),
]


@pytest.mark.parametrize("name,bad_raw,check", REPAIRED_CASES, ids=[c[0] for c in REPAIRED_CASES])
def test_repair_salvages_captured_shape(name, bad_raw, check, monkeypatch):
    """修复禁用时抛 parse 错（修复前行为）、修复后解析出结构正确的结果。"""
    # 先证明原文确实非法（裸 json.loads 过不去）
    with pytest.raises(ValueError):
        json.loads(bad_raw)
    # 模拟修复前的行为：把修复函数换成恒等映射，解析必须抛 parse 错
    import autocondense.summary_job as sj

    monkeypatch.setattr(sj, "_repair_json_text", lambda text: text)
    with pytest.raises(SummaryRunnerError) as exc_info:
        sj.parse_summary_response(bad_raw)
    assert exc_info.value.kind == "parse"
    monkeypatch.undo()

    # parse_summary_response 的内部修复路径：坏响应直接进，救回
    check(parse_summary_response(bad_raw))
    # 显式修复函数 + 重新解析：结果一致
    check(parse_summary_response(_repair_json_text(bad_raw)))


def test_repair_salvaged_result_passes_validate():
    """修复救回的 dict 仍走原有 validate_summary_result 验收（防编造校验一条不少）。"""
    raw = '{"items":[{"id":"i0005","status":"superseded_by":"i0012","reason":"内容已更新"}]}'
    obj = parse_summary_response(_repair_json_text(raw))
    job_user = {
        "plan": {"reason": "soft_watermark", "pressure": 0.5, "segments_to_fold": ["s004"]},
        "current_items": [
            {"id": "i0005", "kind": "done", "text": "旧内容", "source_seg_ids": ["s004"]},
            {"id": "i0012", "kind": "done", "text": "新内容", "source_seg_ids": ["s004"]},
        ],
        "segments": [{"seg_id": "s004", "turn": 4, "user_messages": ["旧内容"], "text": "原文"}],
    }
    job = {
        "job_id": "j-000001",
        "request": {"system": "系统提示词", "user": json.dumps(job_user, ensure_ascii=False)},
        "context": {"seg_ids": ["s004"], "nominee_ids": ["i0005"], "reason": "soft_watermark"},
        "batch": {"index": 0, "total": 1},
    }
    normalized, issues = validate_summary_result(
        job, obj, segments=[{"seg_id": "s004", "turn": 4, "user_messages": ["旧内容"], "text": "原文"}]
    )
    rulings = {r["id"]: r for r in normalized["items"] if str(r["id"]).startswith("i")}
    assert rulings["i0005"]["status"] == "superseded"
    assert rulings["i0005"]["superseded_by"] == "i0012"  # 指向 current_items 里的条目：合法
    assert not any("superseded_by" in i for i in issues)


# ----------------------------------------------------------------------
# 合法响应路径不变：修复器对合法 JSON 逐字节零改动，解析结果一致
# ----------------------------------------------------------------------
def test_repair_leaves_valid_json_byte_identical():
    valid = (
        '{"items":[{"id":"n1","kind":"done","text":"占位 \\"引号\\" 与}花括号{ 与\\\\反斜杠",'
        '"source_seg_ids":["s001"],"status":"keep","superseded_by":null,"reason":""}],'
        '"facts":[{"text":"逐字事实占位","source_seg_id":"s001","kind":"fact"}],'
        '"state_delta":{"goal":"占位目标","next_step":"占位下一步","task_progress":["进度"]},'
        '"coverage":{"seg_ids":["s001"],"complete":true}}'
    )
    assert _repair_json_text(valid) == valid  # 逐字节相同：合法路径零改动
    assert parse_summary_response(valid) == json.loads(valid)


def test_valid_path_after_change_still_byte_identical():
    """修复器跑过再解析，与直接解析逐字节同结果（含中文、嵌套数组、字面量 null/true/false）。"""
    valid = '{"a":{"b":[1,2,{"c":null,"d":true,"e":false}]},"文本":"中文内容","尾":0.5}'
    repaired = _repair_json_text(valid)
    assert repaired == valid
    assert parse_summary_response(valid) == parse_summary_response(repaired) == json.loads(valid)


def test_fence_chatter_multi_object_behavior_unchanged():
    """围栏 + 前后废话 + 多个对象的既有行为不变：仍取第一个能解析成 dict 的对象。"""
    body = json.dumps({"items": [{"id": "n1"}]}, ensure_ascii=False)
    raw = f"好的，以下是压缩结果：\n```json\n{body}\n```\n以上请查收。"
    assert parse_summary_response(raw) == {"items": [{"id": "n1"}]}
    # 无围栏、前后带废话也取到配平对象
    assert parse_summary_response('结果 {"a": "含}花括号\\" 的串", "b": 1} 完毕') == {
        "a": '含}花括号" 的串',
        "b": 1,
    }
    # 多个对象：第一个坏到无法机械修复时跳过，取第二个（既有行为）
    raw_multi = '垃圾 {"broken": ,} {"ok": 1}'
    assert parse_summary_response(raw_multi) == {"ok": 1}
    # 第一个对象坏在可机械修复处：修复后取第一个（新行为：可救则救）
    raw_multi_fixable = '垃圾 {"a": 1,} {"ok": 2}'
    assert parse_summary_response(raw_multi_fixable) == {"a": 1}


# ----------------------------------------------------------------------
# 无法机械修复的：仍抛 parse，detail 带 json.loads 报错与出错位置前后 60 字符
# ----------------------------------------------------------------------
UNREPAIRABLE_CASES = [
    # 样本选择说明：内层还有可配平子对象时会被既有的配平子串提取救回
    # （_json_object_spans 既有行为），这里只放「无任何可解析子对象」的形态
    ("对象未闭合（不自动补括号）", '{"items":[{"id":"n1","text":"占位"'),
    ("键值间漏逗号（不猜测）", '{"a":1"b":2}'),
    ("单引号（不修）", "{'a': 1}"),
    ("截断的数组（无子对象可救）", '{"items":[{"id" : "n1" , "text"'),
]


@pytest.mark.parametrize("name,bad_raw", UNREPAIRABLE_CASES, ids=[c[0] for c in UNREPAIRABLE_CASES])
def test_unrepairable_still_raises_parse_with_position(name, bad_raw):
    with pytest.raises(SummaryRunnerError) as exc_info:
        parse_summary_response(bad_raw)
    err = exc_info.value
    assert err.kind == "parse"
    detail = err.detail
    assert f"原始长度={len(bad_raw)}" in detail
    assert "解析报错=" in detail  # json.loads 的报错信息
    assert "出错位置前后 60 字符：" in detail  # 出错位置上下文
    assert "前 200 字符：" in detail
    # 压成一行、开头仍是 [parse]
    assert "\n" not in str(err)
    assert str(err).startswith("[parse]")
    # detail 有长度上限（报错 150 + 上下文 130 + 前 200 等，总长不失控）
    assert len(detail) <= 700


def test_detail_position_context_marks_error_location():
    """报错位置上下文确实取自出错位置（char N）附近，而不是只给开头。"""
    # 300 字符 filler 后放一个未闭合的数组：报错指到末尾，前 200 字符看不到出错点
    filler = "x" * 300
    bad = '{"a":"' + filler + '","b":[{"c":1'
    with pytest.raises(SummaryRunnerError) as exc_info:
        parse_summary_response(bad)
    detail = exc_info.value.detail
    assert "解析报错=" in detail
    # 上下文里应包含出错点（末尾）附近的结尾片段
    assert '{"c":1' in detail.split("出错位置前后 60 字符：", 1)[1].split("，前 200 字符")[0]
    # 出错位置在文本中间时上下文取 char N 前后各 60 字符
    mid = '{"a":"占位内容一","b":"占位内容二","c":1"d":2}'
    with pytest.raises(SummaryRunnerError) as exc_info2:
        parse_summary_response(mid)
    detail2 = exc_info2.value.detail
    ctx2 = detail2.split("出错位置前后 60 字符：", 1)[1].split("，前 200 字符")[0]
    assert '1"d":2' in ctx2 or '"c":1' in ctx2
