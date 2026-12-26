"""假服务故障注入入口（eval.fault_inject）的单元测试（本机假服务，零外网）。

覆盖（故障注入入口保障；真实回放与真实引擎路径）：
- ``FaultLLMServer`` 各故障模式（ok / 401 / quota / timeout / badjson / length /
  http_500 / http_429 / garbage / script）下，``run_fault_case`` 走真实引擎
  （``run_autocondense_strategy`` / ``run_blob_baseline``）逐步检查视图：
  工具调用配对为空、当步提示词在视图内；
- 预算硬线：``hard_breach_steps == 0`` 且 ``max_view_over_budget <= 0.9``；
- 401 与用量上限（HTTP 200 + error.code=1310，官方含义「达到每周/每月使用上限」）
  模式：运行时置「模型不可用」，之后假服务端请求数为 0；
- 瞬时故障模式（timeout / badjson / length / http_500 / http_429 / garbage / script）
  **不记「模型不可用」**：``http_429`` 用智谱真实限流响应体（429 + error.code=1302，
  瞬时限流），重试后按普通失败记账（submit 记 failed 而非 unavailable）；
- script 模式先失败后恢复：失败走规则兜底（submit 记 failed / fallback 记账），
  恢复后升级任务并入；
- 记账字段如实（不可用原因、摘要失败分布、规则补缺数、同步调用数）。

使用本地 http.server 桩与占位 key，不访问外网，不包含任何真实凭证。
"""
from __future__ import annotations

import time

import pytest

from eval.fault_inject import (
    DEFAULT_MODES,
    HARD_LINE,
    FaultLLMServer,
    check_step_views,
    run_fault_case,
    run_matrix,
)


def _no_sleep(seconds: float) -> None:
    return None


def _big_fixture(name: str = "fault_tiny", turns: int = 6) -> dict:
    """合成小夹具：openai 格式、多轮、每轮带大文本与工具调用（触发真实压缩路径）。

    每轮约 1.5k token（CJK 估算），6 轮合计约 9k > 8k 预算的软水位 5.6k，
    保证 autocondense 与 blob_baseline 在回放中都真实触发摘要任务。
    """
    filler = "本次会话包含大量需要压缩的背景信息，" * 40  # ~640 汉字/段
    tool_out = "工具输出日志行，包含详细执行记录与校验信息，" * 40
    messages: list[dict] = []
    for t in range(1, turns + 1):
        messages.append({"role": "user", "content": f"第{t}轮任务：请检查模块{t}并给出结论。{filler}"})
        call_id = f"call_{t:02d}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{\"path\": \"mod%d.py\"}" % t},
                    }
                ],
            }
        )
        messages.append({"role": "tool", "tool_call_id": call_id, "name": "read_file", "content": f"模块{t}日志：{tool_out}"})
        messages.append({"role": "assistant", "content": f"第{t}轮结论：模块{t}检查完成，关键数值为{t * 11}。"})
    probes = [
        {
            "probe_id": "fault_p1",
            "type": "value",
            "ask_turn": turns,
            "question": "第1轮的关键数值是多少？",
            "answer": "关键数值为11",
            "evidence_seg_turn": 1,
        },
        {
            "probe_id": "fault_p2",
            "type": "constraint",
            "ask_turn": turns,
            "question": f"第{turns}轮的结论是什么？",
            "answer": "检查完成",
            "evidence_seg_turn": turns,
        },
    ]
    return {"name": name, "format": "openai", "messages": messages, "probes": probes}


@pytest.fixture(scope="module")
def big_fixture() -> dict:
    return _big_fixture()


# ---------------------------------------------------------------------------
# FaultLLMServer 本身
# ---------------------------------------------------------------------------

def test_fault_server_modes_return_expected_shapes():
    import json
    import urllib.error
    import urllib.request

    summary_payload = {
        "model": "m",
        "messages": [
            {"role": "system", "content": "你是会话压缩器"},
            {"role": "user", "content": '{"segments": [{"seg_id": "s001", "turn": 1, "user_messages": ["u"], "text": "t"}]}'},
        ],
    }

    def _post(url):
        req = urllib.request.Request(
            url + "/chat/completions",
            data=json.dumps(summary_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", errors="replace")

    for mode in DEFAULT_MODES:
        if mode in ("timeout", "script"):
            continue  # timeout 需要真实睡眠单独测；script 单独测
        server = FaultLLMServer(mode=mode, delay=0.0)
        try:
            status, body = _post(server.url)
            assert len(server.requests) == 1
            if mode in ("401", "http_401"):
                assert status == 401
            elif mode == "http_500":
                assert status == 500
            elif mode == "http_429":
                # 智谱真实限流形态：429 + error.code=1302（瞬时限流，非额度类）
                assert status == 429
                assert "1302" in body and "速率限制" in body, body
            elif mode == "garbage":
                assert status == 200 and "not a json" in body
            elif mode == "quota":
                assert status == 200 and "1310" in body and '"error"' in body
            elif mode in ("length", "truncate"):
                assert status == 200 and '"length"' in body
            elif mode == "badjson":
                assert status == 200 and "这不是合法的模型输出" in body
            else:  # ok
                assert status == 200 and "items" in body  # content 内嵌转义 JSON
        finally:
            server.close()


def test_fault_server_script_mode_returns_steps_in_order():
    import json
    import urllib.error
    import urllib.request

    steps = [{"status": 500, "json": {"error": {"message": "boom"}}} for _ in range(2)]
    server = FaultLLMServer(mode="script", script_steps=steps)
    try:

        def _post():
            payload = {
                "model": "m",
                "messages": [
                    {"role": "system", "content": "你是会话压缩器"},
                    {"role": "user", "content": '{"segments": [{"seg_id": "s001", "turn": 1, "user_messages": ["u"], "text": "t"}]}'},
                ],
            }
            req = urllib.request.Request(
                server.url + "/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                return exc.read().decode("utf-8", errors="replace")

        body1 = _post()
        body2 = _post()
        assert '"boom"' in body1 and '"boom"' in body2  # 预设步骤按顺序弹出
        body3 = _post()
        assert "items" in body3  # 步骤用尽后回退 ok 行为（content 内嵌转义 JSON）
    finally:
        server.close()


def test_check_step_views_reports_pairing_and_prompt_issues():
    fixture = _big_fixture(turns=3)
    from eval.replay import prompt_text_at
    from eval.extract_fixtures import build_turn_index

    turns = build_turn_index(fixture["messages"])
    # 合法视图：直接取前 t+1 条消息逐轮构造
    views = [list(fixture["messages"][: turns[i]["end"] + 1]) for i in range(len(turns))]
    assert check_step_views(fixture, views) == []
    # 破坏配对：丢掉 tool 结果消息
    broken = [m for m in views[1] if m.get("role") != "tool"]
    issues = check_step_views(fixture, [broken])
    assert any(i["kind"] == "tool_pairing" for i in issues)
    # 丢掉当步提示词
    no_prompt = [m for m in views[2] if m.get("role") != "user"]
    issues2 = check_step_views(fixture, [views[0], no_prompt])
    assert any(i["kind"] == "prompt_missing" for i in issues2)
    assert prompt_text_at(fixture["messages"], 1)


# ---------------------------------------------------------------------------
# 真实回放 × 各故障模式（小夹具；零外网）
# ---------------------------------------------------------------------------

def test_fault_case_ok_mode_all_green(big_fixture):
    row = run_fault_case(
        big_fixture,
        mode="ok",
        strategy="autocondense",
        usable_tokens=8000,
        max_summary_calls=30,
        sleep=_no_sleep,
    )
    assert row["verdict"] == "PASS", row
    assert row["all_views_legal"] is True
    assert row["hard_breach_steps"] == 0
    assert row["max_view_over_budget"] is not None and row["max_view_over_budget"] <= HARD_LINE
    assert row["server_requests_total"] >= 1
    assert row["summary_calls"] >= 1
    assert row["fatal_reason"] == ""
    assert row["compression_events"] >= 1


@pytest.mark.parametrize("mode", ["401", "quota"])
def test_fault_case_auth_and_quota_stop_requests(big_fixture, mode):
    row = run_fault_case(
        big_fixture,
        mode=mode,
        strategy="autocondense",
        usable_tokens=8000,
        max_summary_calls=30,
        sleep=_no_sleep,
    )
    assert row["verdict"] == "PASS", row
    # 标记不可用：fatal_reason 置上且带错误信息；之后假服务请求数为 0
    assert row["fatal_reason"], row
    assert row["requests_after_fatal"] == 0
    if mode == "quota":
        assert "1310" in row["fatal_reason"]
    else:
        assert "401" in row["fatal_reason"]
    # 视图仍然完整（规则兜底）
    assert row["all_views_legal"] is True
    assert row["hard_breach_steps"] == 0
    # 失败记账如实
    assert row["summary_failures_by_kind"], row


def test_fault_case_parse_like_modes_keep_views_legal(big_fixture):
    """badjson / length / garbage：解析类失败 → 规则兜底，视图完整不越线。"""
    for mode in ("badjson", "length", "garbage"):
        row = run_fault_case(
            big_fixture,
            mode=mode,
            strategy="autocondense",
            usable_tokens=8000,
            max_summary_calls=40,
            sleep=_no_sleep,
        )
        assert row["verdict"] == "PASS", (mode, row)
        assert row["all_views_legal"] is True
        assert row["hard_breach_steps"] == 0
        assert row["max_view_over_budget"] <= HARD_LINE
        kinds = row["summary_failures_by_kind"]
        assert kinds, (mode, row)  # 解析类失败被如实记账（parse/truncated/bad_response）
        assert any(k in kinds for k in ("parse", "truncated", "bad_response")), (mode, kinds)


def test_fault_case_http_500_and_429_retry_then_rule(big_fixture):
    for mode in ("http_500", "http_429"):
        row = run_fault_case(
            big_fixture,
            mode=mode,
            strategy="autocondense",
            usable_tokens=8000,
            max_summary_calls=40,
            sleep=_no_sleep,
        )
        assert row["verdict"] == "PASS", (mode, row)
        assert row["all_views_legal"] is True
        assert row["hard_breach_steps"] == 0
        # 5xx/429 属瞬时错误：客户端重试过（请求数 > 任务数），最终按失败记账
        assert row["server_requests_total"] > row["summary_calls"], (mode, row)
        assert row["summary_failures_by_kind"], (mode, row)
        # 瞬时故障（含 429 限流 1302）不得记「模型不可用」：失败分布全为可恢复类别
        # （http），submit 状态只有 failed，后续任务照常发请求
        assert row["fatal_reason"] == "", (mode, row)
        assert "unavailable" not in dict(row.get("submit_states") or {}), (mode, row)
        assert "quota" not in dict(row.get("summary_failures_by_kind") or {}), (mode, row)


def test_fault_case_timeout_mode_raises_timeout(big_fixture):
    row = run_fault_case(
        big_fixture,
        mode="timeout",
        strategy="autocondense",
        usable_tokens=8000,
        timeout=0.2,
        server_delay=0.5,
        max_summary_calls=30,
        sleep=_no_sleep,
    )
    assert row["verdict"] == "PASS", row
    assert row["all_views_legal"] is True
    assert row["hard_breach_steps"] == 0
    assert any(k == "timeout" for k in (row["summary_failures_by_kind"] or {})), row


def test_fault_case_script_mode_fails_then_recovers(big_fixture):
    """script：前 3 个请求 500（同一任务的重试预算耗尽 → 失败 → 规则兜底），其后 ok。"""
    script_steps = [{"status": 500, "json": {"error": {"message": "boom"}}} for _ in range(3)]
    row = run_fault_case(
        big_fixture,
        mode="script",
        strategy="autocondense",
        usable_tokens=8000,
        max_summary_calls=40,
        script_steps=script_steps,
        sleep=_no_sleep,
    )
    assert row["verdict"] == "PASS", row
    assert row["all_views_legal"] is True
    assert row["hard_breach_steps"] == 0
    # 失败与成功都进了 submit 记账
    assert row["submit_states"], row
    assert any(k == "failed" for k in row["submit_states"]), row
    assert any(k == "done" for k in row["submit_states"]), row
    # 失败批次不收起（保持原文）由后续升级任务补写；失败原因进 submit_reasons
    assert row["submit_reasons"], row


def test_fault_case_blob_baseline_ok_and_failure_modes(big_fixture):
    # ok：blob 走真实 runner，每步视图合法、折叠发生、记账如实。
    # 注意：blob_baseline 无硬水位同步调用机制，软水位触发的一轮视图峰值可能
    # 超过 0.9（策略行为，矩阵结果如实记录，不在这里当入口功能断言）。
    row = run_fault_case(
        big_fixture,
        mode="ok",
        strategy="blob_baseline",
        usable_tokens=8000,
        max_summary_calls=20,
        sleep=_no_sleep,
    )
    assert row["all_views_legal"] is True, row
    assert row["summary_calls"] >= 1
    assert row["summary_failures_by_kind"].get("auth", 0) == 0
    assert row["max_view_over_budget"] is not None
    # 401：首个请求即 fatal，之后 0 请求；视图仍逐步合法（失败保留上一版摘要块）
    row401 = run_fault_case(
        big_fixture,
        mode="401",
        strategy="blob_baseline",
        usable_tokens=8000,
        max_summary_calls=20,
        sleep=_no_sleep,
    )
    assert row401["fatal_reason"], row401
    assert row401["requests_after_fatal"] == 0
    assert row401["all_views_legal"] is True


def test_run_matrix_entry_exception_scrubs_home_path():
    """入口异常的 verdict_problems 带堆栈：经 eval.common.scrub_text 脱敏后
    不得含本机用户目录前缀（堆栈写报告前去本机路径）。"""
    from pathlib import Path

    home = str(Path.home())
    rows = run_matrix([{"name": "boom_fixture_no_messages"}], modes=["ok"], usable_tokens=8000)
    assert rows and rows[0]["verdict"] == "FAIL", rows
    problems = "; ".join(str(p) for p in (rows[0].get("verdict_problems") or []))
    assert "入口异常" in problems, problems[:200]
    assert home not in problems, f"堆栈仍含用户目录前缀：{problems[:200]}"
