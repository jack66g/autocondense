"""解析健壮性缺陷修复的回归测试：深嵌套 JSON 与 ``{`` 连篇坏输入不再逃出接口约定。

覆盖两轮修复（docs/架构与逻辑.md §8「解析失败」与 §10 ``SummaryRunnerError`` 契约）：

1. **深嵌套响应按 parse 失败处理**：模型返回约 1000 层以上嵌套的 JSON 时，
   ``json.loads`` 的 C 解码器抛 ``RecursionError``（RuntimeError 子类），旧的
   ``except (ValueError, TypeError)`` 接不住——``submit_summary_result`` 的合同是
   「失败也返回状态 dict」，宿主却拿到裸异常。修法：对模型文本 / 外部输入做
   ``json.loads`` 的地方统一接 ``RecursionError``（``_JSON_DECODE_ERRORS``），按
   解析失败（``parse``）走既有失败路径。
2. **``_json_object_spans`` 从平方级改线性（语义与旧实现等价）**：输入是 n 个
   连续 ``{`` 时旧实现每个未配平的 ``{`` 都重新扫到文本末尾（实测 2000 个
   87ms、16000 个 5794ms，每翻倍约 4 倍）；响应体上限 16 MB，坏服务在同步调用
   里回一坨 ``{`` 就能把宿主卡死。修法：全局单遍扫描记「左括号 → 右括号」
   配对表与「是否在字符串外」标记，字符串外的候选直接查表（状态机无记忆，
   结果与旧实现相同）；落在落单引号之后的候选回退为旧式前向扫描（否则会漏
   救回后面的完整 JSON），扫描字符数受总预算 ``4 * n`` 封顶。下方用旧实现
   原样复制的参考实现做固定样本对照与固定种子随机差分（两者都应零差异）。

全部确定性、不联网（runner 级用 monkeypatch 的脚本化假 urlopen）。
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autocondense import CondenseEngine, Config  # noqa: E402
from autocondense.summary_job import (  # noqa: E402
    HTTPSummaryRunner,
    _json_object_spans,
    parse_summary_response,
)
from autocondense.summarize import SummaryRunnerError  # noqa: E402


def _deep_json(depth: int) -> str:
    """深嵌套 JSON 文本（items 的值是 depth 层列表）。"""
    return '{"items":' + "[" * depth + "]" * depth + "}"


# ---------------------------------------------------------------------------
# 1. 深嵌套 JSON：RecursionError 一律按 parse 失败处理
# ---------------------------------------------------------------------------
def test_parse_summary_response_deep_nesting_raises_runner_error_not_recursion():
    """parse_summary_response 对深嵌套文本按解析失败处理：抛 SummaryRunnerError
    （kind=parse），不抛裸 RecursionError（提交合同的调用方接得住）。"""
    with pytest.raises(SummaryRunnerError) as ei:
        parse_summary_response(_deep_json(5000))
    assert ei.value.kind == "parse", ei.value
    # 恰好压着 C 解码器递归上限附近的深度同样按 parse 处理
    with pytest.raises(SummaryRunnerError) as ei2:
        parse_summary_response(_deep_json(5001))
    assert ei2.value.kind == "parse", ei2.value


def test_http_runner_deep_nesting_body_is_parse_failure(monkeypatch):
    """HTTPSummaryRunner 对深嵌套响应体抛 SummaryRunnerError(kind=parse)，不是裸异常。"""

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def getcode(self):
            return 200

    body = json.dumps(
        {
            "id": "x",
            "choices": [{"message": {"content": _deep_json(5000)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    monkeypatch.setattr(
        "autocondense.summary_job.urllib.request.urlopen",
        lambda req, timeout=None: _Resp(body),
    )
    runner = HTTPSummaryRunner("http://x", "k", "m", retries=0, sleep=lambda s: None)
    with pytest.raises(SummaryRunnerError) as ei:
        runner({"request": {"system": "s", "user": "{}"}})
    assert ei.value.kind == "parse", ei.value


def test_engine_submit_deep_result_returns_status_dict(tmp_path):
    """submit_summary_result 收到深嵌套结果：失败也返回状态 dict，不抛异常。"""

    class _FakeRunner:
        def __call__(self, job):
            return None  # runner 不参与断言；构造期只需非 None 让引擎生成任务

    cfg = dict(usable_tokens=700, reserve_tokens=60, tail_turns=0, tail_min_turns=2, summary_min_job_tokens=20)
    engine = CondenseEngine(tmp_path / "deep", Config(**cfg), summary_runner=_FakeRunner())
    sid = "deep"
    msgs: list[dict] = []
    job = None
    for i in range(1, 17):
        user = f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。"
        assistant = f"第{i}轮完成：已检查 src/m{i}.py，端口 {8000 + i}。修复 BUG_{i}，结果在 out_{i}.log。"
        msgs.append({"role": "user", "content": user})
        engine.before_turn(sid, user, msgs)
        msgs.append({"role": "assistant", "content": assistant})
        result = engine.after_turn(sid, msgs)
        if result.get("summary_job"):
            job = engine.take_summary_job(sid)
            break
    assert job is not None, "前置：应产生摘要任务"

    # ① 深嵌套 dict（能被 json.loads 解析的深度）：验收不出可覆盖条目 → 失败状态 dict
    deep_dict = json.loads(_deep_json(900))
    sub1 = engine.submit_summary_result(sid, job["job_id"], deep_dict)
    assert isinstance(sub1, dict), sub1
    assert sub1["state"] == "failed", sub1
    assert sub1["reason"] in ("parse", "empty_coverage"), sub1

    # ② 深嵌套文本（超出解析上限）：parse 失败路径（拆批重试到单段后仍失败）
    job2 = engine.take_summary_job(sid)
    if job2 is None:
        # 深嵌套提交失败后任务已按失败收尾；构造同形状的下一轮任务即可
        for i in range(20, 30):
            user = f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。"
            assistant = f"第{i}轮完成：已检查 src/m{i}.py，端口 {8000 + i}。修复 BUG_{i}，结果在 out_{i}.log。"
            msgs.append({"role": "user", "content": user})
            engine.before_turn(sid, user, msgs)
            msgs.append({"role": "assistant", "content": assistant})
            result = engine.after_turn(sid, msgs)
            if result.get("summary_job"):
                job2 = engine.take_summary_job(sid)
                break
    if job2 is not None:
        # 深嵌套文本提交：失败也返回状态 dict（reason=parse）；拆批重试（既有契约）
        # 会先把批次对半拆开（state=pending），继续把拆出的批喂深嵌套文本，
        # 拆到单段仍失败后收尾为 failed——全程不抛异常
        sub2 = engine.submit_summary_result(sid, job2["job_id"], _deep_json(5000))
        assert isinstance(sub2, dict), sub2
        assert sub2["reason"] == "parse", sub2
        assert sub2["state"] in ("pending", "failed"), sub2
        for _ in range(20):
            if sub2["state"] != "pending":
                break
            job_next = engine.take_summary_job(sid)
            assert job_next is not None, "拆批后应有重建的任务"
            sub2 = engine.submit_summary_result(sid, job_next["job_id"], _deep_json(5000))
            assert isinstance(sub2, dict), sub2
        assert sub2["state"] == "failed", sub2
        assert sub2["reason"] == "parse", sub2


# ---------------------------------------------------------------------------
# 2. _json_object_spans：线性实现与旧实现逐字符对照 + 性能
# ---------------------------------------------------------------------------
def _json_object_spans_reference(text: str):
    """旧实现原样复制（逐个 { 从当前位置向右回扫找配对），做新旧输出对照的基准。"""
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        end = -1
        for j in range(i, n):
            ch = text[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            i += 1
            continue
        yield text[i : end + 1]
        i = end + 1


_CASES = {
    "正常一个对象": '{"items": [], "coverage": {"complete": true}}',
    "前后有杂散文字": '前置废话 {"a": 1} 中间说明 }{ 尾巴 "x"',
    "多个顶层对象": '{"a": 1}文字{"b": 2}更多{"c": {"d": 3}}',
    "嵌套对象": '{"items": [{"id": "x", "meta": {"k": [1, {"m": 2}]}}], "coverage": {}}',
    "字符串里有花括号": '{"text": "前 { 不是括号 后 }", "n": 1}',
    "字符串里有转义引号": '{"text": "他说：\\"看 { 这个 }\\"", "n": 1}',
    "没配对的 {": '前置 {"items": []} 后 {oops',
    "没配对的 }": '} {"a": 1} }',
    "空文本": "",
    "只有 {": "{",
    "连续 16000 个 {": "{" * 16000,
}


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_json_object_spans_matches_reference_implementation(case_name):
    """新实现（全局配对表 + 落单引号回退 + 预算封顶）的候选顺序与语义必须
    与旧实现完全一致。"""
    text = _CASES[case_name]
    assert list(_json_object_spans(text)) == list(_json_object_spans_reference(text)), case_name


# 复核发现的等价性缺口（已修）：JSON 对象前面有落单引号（奇数个 "）时，
# 旧实现从候选 { 自己以「不在字符串里」重新扫、能救回后面的对象——只做全局
# 配对表会把落单引号之后全当字符串内部而救不回。这三例钉住救回行为。
_STRAY_QUOTE_CASES = [
    'He said "ok: {"items": []}',
    '结果如下：" {"items": [{"id":"i1"}]}',
    '"{}c',
]


@pytest.mark.parametrize("text", _STRAY_QUOTE_CASES)
def test_json_object_spans_stray_quote_still_rescues(text):
    """落单引号之后的完整 JSON 仍被救回（与旧实现一致，且确实是配平对象）。"""
    spans = list(_json_object_spans(text))
    assert spans == list(_json_object_spans_reference(text)), text
    assert spans, f"落单引号之后的对象应被救回：{text!r}"
    assert all(s.startswith("{") and s.endswith("}") for s in spans), text


def test_json_object_spans_random_differential_with_reference():
    """固定种子的确定性随机差分：新实现与参考实现输出完全相同（字母表
    ``{}[]"':,abc x``、长度 0–16，覆盖引号失衡 / 嵌套 / 杂散文字的随机组合）。"""
    import random

    alphabet = "{}[]\"" + "':,abc x"
    rng = random.Random(20261226)
    for _ in range(3000):
        n = rng.randint(0, 16)
        text = "".join(rng.choice(alphabet) for _ in range(n))
        assert list(_json_object_spans(text)) == list(_json_object_spans_reference(text)), repr(text)


def test_json_object_spans_random_differential_long_inputs_with_backslash():
    """长度 0–60（字母表含反斜杠）的固定种子随机差分：引号与花括号更密的乱串
    上预算下限（``_SPAN_FRESH_SCAN_FLOOR = 100 万``，n ≤ 60 时旧实现总扫描量
    至多 3600 字符）必然不截断，新实现与参考实现输出完全相同——预算没有下限
    之前（4n 对小输入过小）复核者在这类输入上抓到过 1 次截断差异。"""
    import random

    alphabet = "{}[]\"" + "':,abc x\\"
    rng = random.Random(20261226)
    for _ in range(2000):
        n = rng.randint(0, 60)
        text = "".join(rng.choice(alphabet) for _ in range(n))
        assert list(_json_object_spans(text)) == list(_json_object_spans_reference(text)), repr(text)


def test_json_object_spans_quote_brace_flood_is_linear():
    """落单引号 + 连篇 { 的坏输入（'"{' * 4000）受预算封顶仍线性：上限 1 秒
    （旧实现在同类输入上随长度平方增长）。"""
    text = '"{' * 4000
    t0 = time.perf_counter()
    spans = list(_json_object_spans(text))
    elapsed = time.perf_counter() - t0
    assert spans == []
    assert elapsed < 1.0, f"'\"{{' * 4000 耗时 {elapsed:.3f}s，超过 1s"


def test_json_object_spans_brace_flood_is_linear():
    """性能：连续 { 的坏输入线性耗时——16000 个 < 1 秒、1MB < 5 秒
    （旧实现实测 16000 个 ≈ 5.8 秒，每翻倍约 4 倍）。"""
    for n, bound_s in ((16000, 1.0),):
        text = "{" * n
        t0 = time.perf_counter()
        spans = list(_json_object_spans(text))
        elapsed = time.perf_counter() - t0
        assert spans == []
        assert elapsed < bound_s, f"{n} 个 {{ 耗时 {elapsed:.3f}s，超过 {bound_s}s"
    one_mb = "{" * (1024 * 1024)
    t0 = time.perf_counter()
    assert list(_json_object_spans(one_mb)) == []
    elapsed_mb = time.perf_counter() - t0
    assert elapsed_mb < 5.0, f"1MB 连续 {{ 耗时 {elapsed_mb:.3f}s，超过 5s"


def test_json_object_spans_unbalanced_then_complete_json_still_saved():
    """既有语义钉住：未配平的 { 不放弃，其后完整的 JSON 仍被产出（救回路径，
    与 tests/test_fix_summary_lifecycle.py 的 b9 同口径）。"""
    text = '前置 {"a": [ {"x" {"items": []}'
    assert list(_json_object_spans(text)) == ['{"items": []}']
