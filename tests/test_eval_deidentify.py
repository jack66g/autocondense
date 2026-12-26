"""eval.deidentify 的离线单测：用户名/路径脱敏、ID 伪值化、宿主提示词等长占位与扫描一致性。

全部离线、快速；测试里只用合成的假用户名/假 ID，不含任何真实个人信息。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.common import estimate_tokens  # noqa: E402
from eval.deidentify import (  # noqa: E402
    DEIDENTIFIED_HOST_CONTENT_PREFIXES,
    DEIDENTIFIED_SYSTEM_CONTENT_PREFIXES,
    STAT_CATEGORIES,
    _hash_hex,
    _ID_TOKEN_RE,
    _username_variants,
    deidentify_fixture,
    deidentify_messages,
    deidentify_text,
    length_preserving_placeholder,
    runtime_username,
    scan_fixture,
    scan_text,
)
from eval.extract_fixtures import (  # noqa: E402
    check_tool_pairing,
    is_host_injected_user_message,
)

# 测试专用的合成用户名（绝非真实用户名）。
U = "合成用户甲"

SESS_ID = "sess_01234567-89ab-cdef-0123-456789abcd"
SESS_ID_2 = "sess_89abcdef-0123-4567-89ab-cdef01234567"
AGENT_ID = "agent_01234567-89ab-cdef-0123-456789abcd"


# ---------------------------------------------------------------------------
# 用户目录路径与用户名
# ---------------------------------------------------------------------------

def test_user_dir_path_variants_replaced():
    variants = [
        f"C:\\Users\\{U}\\Desktop\\proj",
        f"C:/Users/{U}/Desktop/proj",
        f"c:\\users\\{U}\\app",
        f"/c/Users/{U}/repo",
        f"file:///C:/Users/{U}/x/y.py",
    ]
    for text in variants:
        out, stats = deidentify_text(text, username=U)
        assert U not in out, text
        assert out.count("dev") >= 1, (text, out)
        assert stats["user_dir_path"] == 1, (text, stats)
        # 路径骨架保持原样（盘符/分隔符风格不变，只换用户名段）
        assert out.startswith(
            (
                "C:\\Users\\dev",
                "C:/Users/dev",
                "c:\\users\\dev",
                "/c/Users/dev",
                "file:///C:/Users/dev",
            )
        ), (text, out)


def test_standalone_username_replaced():
    text = f"drwxr-xr-x 1 {U} 197121 0 Oct 8\n{U} 提到过这个目录"
    out, stats = deidentify_text(text, username=U)
    assert U not in out
    assert stats["username_standalone"] == 2
    assert out.count("dev") == 2


def test_username_encoded_and_mojibake_replaced():
    pct = "".join("%{:02X}".format(b) for b in U.encode("utf-8"))
    text = f"路径是 C%3A%5CUsers%5C{pct}%5Capp"
    out, stats = deidentify_text(text, username=U)
    assert pct not in out
    assert stats["username_encoded"] >= 1
    # GBK 乱码变体（吞掉一个反斜杠的形态）
    try:
        moji = (U + "\\").encode("utf-8").decode("gbk")
    except UnicodeDecodeError:
        pytest.skip("该测试用户名没有 GBK 乱码变体")
    text2 = f"C:\\Users\\{moji}\\Desktop"
    out2, stats2 = deidentify_text(text2, username=U)
    assert moji not in out2
    assert stats2["username_mojibake"] == 1
    assert "\\Desktop" in out2 and out2.count("\\") == 3, out2  # 分隔符不翻倍


def test_username_variants_table_shape():
    variants = _username_variants(U)
    assert all(isinstance(v, tuple) and len(v) == 2 for v in variants)
    assert all(v[0] != U for v in variants)  # 原文不在变体表里
    assert any(v[0].startswith("%") for v in variants)


# ---------------------------------------------------------------------------
# 会话 / 子智能体 ID 伪值
# ---------------------------------------------------------------------------

def test_id_pseudonym_preserves_format_and_is_deterministic():
    out, stats = deidentify_text(f"见 {SESS_ID} 与 {AGENT_ID}", username=U)
    tokens = [t for t in out.split() if t.startswith(("sess_", "agent_"))]
    assert len(tokens) == 2
    psess = tokens[0]
    pagent = tokens[1]
    assert len(psess) == len(SESS_ID) and len(pagent) == len(AGENT_ID)
    assert psess.startswith("sess_") and pagent.startswith("agent_")
    # 分隔符位置保持一致
    assert [i for i, ch in enumerate(psess) if ch == "-"] == [
        i for i, ch in enumerate(SESS_ID) if ch == "-"
    ]
    # 确定性：同输入同输出；不同输入不同输出
    out2, _ = deidentify_text(f"见 {SESS_ID} 与 {AGENT_ID}", username=U)
    assert out == out2
    out3, _ = deidentify_text(f"见 {SESS_ID_2}", username=U)
    p2 = [t for t in out3.split() if t.startswith("sess_")][0]
    assert p2 != psess
    assert stats["session_id"] == 1 and stats["agent_id"] == 1


def test_truncated_id_prefix_uses_full_id_pseudonym():
    truncated = SESS_ID[:13]  # 模拟被截断标记切断的 ID 前缀
    text = f"{SESS_ID} 后来被截成 {truncated}…[已截断]"
    out, stats = deidentify_text(text, username=U)
    tokens = _ID_TOKEN_RE.findall(out)
    assert len(tokens) == 2
    # 前缀伪值必须等于完整伪值的同长度前缀
    assert tokens[0].startswith(tokens[1]), (tokens[0], tokens[1])
    assert stats["session_id"] == 2


def test_word_like_agent_tokens_not_replaced():
    text = "agent_type 与 subagent_type 是配置项，不是 ID"
    out, stats = deidentify_text(text, username=U)
    assert out == text
    assert stats["agent_id"] == 0


def test_sess_subagent_agent_token_replaced_once():
    token = "sess_subagent_agent_01234567-89ab-cdef-0123-456789abcd"
    out, stats = deidentify_text(f"rollout: model-io-{token}.jsonl", username=U)
    assert token[len("sess_"):] not in out  # 原尾段不再出现
    new_token = out.split("model-io-")[1].split(".jsonl")[0]
    assert new_token.startswith("sess_")
    assert len(new_token) == len(token)
    assert "_" in new_token[len("sess_"):]  # 结构下划线保留
    assert stats["session_id"] == 1 and stats["agent_id"] == 0  # 整体一个令牌，不嵌套重复替换


# ---------------------------------------------------------------------------
# 被截断标记切断的用户名前缀
# ---------------------------------------------------------------------------

def test_truncated_username_prefix_replaced():
    marker = "…[已截断：原 644 字符，保留前 300 字符]"
    # 正例1：MSYS Users 分隔符后的 k=2 前缀，紧跟截断标记
    text = f'ls -laR "/c/Users/{U[:2]}{marker}"'
    out, stats = deidentify_text(text, username=U)
    assert U[:2] not in out
    assert out == f'ls -laR "/c/Users/dev{marker}"'
    assert stats["username_truncated_prefix"] == 1
    # 正例2：Windows Users 槽位的 k=1 前缀（分隔符后边界）
    text2 = f"writing settings to: C:\\Users\\{U[0]}…[已截断：原 10 字符，保留前 5 字符]"
    out2, stats2 = deidentify_text(text2, username=U)
    assert out2 == "writing settings to: C:\\Users\\dev…[已截断：原 10 字符，保留前 5 字符]"
    assert stats2["username_truncated_prefix"] == 1
    # 正例3：任意位置的「≥2 字前缀 + 截断标记」
    text3 = f"{U[:2]}…[已截断：原 9 字符，保留前 4 字符]"
    out3, stats3 = deidentify_text(text3, username=U)
    assert out3 == "dev…[已截断：原 9 字符，保留前 4 字符]"
    assert stats3["username_truncated_prefix"] == 1


def test_truncated_username_prefix_no_false_positive():
    # 反例1：普通词里的单字/双字前缀（不在 Users 后、不紧跟截断标记）不替换
    text = f"这个方案很{U[0]}，合成纤维也是普通词，{U[:2]}色的说法不存在"
    out, stats = deidentify_text(text, username=U)
    assert out == text
    assert stats["username_truncated_prefix"] == 0
    # 反例2：单字前缀 + 截断标记（不在 Users 后）——k=1 在该位置不启用
    text2 = f"这个方案很{U[0]}…[已截断：原 10 字符，保留前 5 字符]"
    out2, stats2 = deidentify_text(text2, username=U)
    assert out2 == text2
    assert stats2["username_truncated_prefix"] == 0
    # 反例3：完整用户名出现在 Users 分隔符后——走用户目录路径规则，不落入截断规则
    text3 = f"cd /c/Users/{U}/repo"
    out3, stats3 = deidentify_text(text3, username=U)
    assert stats3["username_truncated_prefix"] == 0
    assert stats3["user_dir_path"] == 1
    assert out3 == "cd /c/Users/dev/repo"


def test_truncated_username_prefix_full_name_not_double_counted():
    # 完整用户名与被截断前缀并存：完整名先行替换，残余前缀单独计一条
    text = f"{U} 的路径 C:\\Users\\{U}\\x 与 {U[:2]}…[已截断：原 9 字符，保留前 4 字符]"
    out, stats = deidentify_text(text, username=U)
    assert U not in out and U[:2] not in out
    assert stats["username_standalone"] == 1
    assert stats["user_dir_path"] == 1
    assert stats["username_truncated_prefix"] == 1


# ---------------------------------------------------------------------------
# 其他本机路径 / 联系方式
# ---------------------------------------------------------------------------

def test_local_project_dirs_genericized_and_generic_paths_kept():
    text = (
        "D:\\个人项目甲\\src\\main.py 与 E:\\另一个项目\\readme 与 "
        "C:\\Windows\\explorer.exe 与 C:\\Users\\dev\\Desktop\\autocondense 与 "
        "C:\\...\\python.exe 与 D:\\Zcode\\resources\\glm 全部列出"
    )
    out, stats = deidentify_text(text, username=U)
    assert stats["local_project_dir"] == 2  # 只有 D:\个人项目甲 与 E:\另一个项目
    assert "D:\\workdir-" in out and "E:\\workdir-" in out
    assert "C:\\Windows" in out and "C:\\Users\\dev" in out
    assert "C:\\...\\python.exe" in out and "D:\\Zcode" in out
    assert "个人项目甲" not in out and "另一个项目" not in out
    # 同一目录名 → 同一伪值（确定性）
    out2, _ = deidentify_text("D:\\个人项目甲\\src", username=U)
    seg = [p for p in out.split("D:\\") if p.startswith("workdir-")][0][: len("workdir-") + 4]
    assert seg in out2


def test_contact_fields_replaced_with_false_positive_guards():
    text = (
        "邮箱 a.b@example.org；电话 13912345678；内网 192.168.1.10 与 10.1.2.3；"
        "loopback http://127.0.0.1:8000 保留；call_13912345678abc 是工具调用 ID 不是电话"
    )
    out, stats = deidentify_text(text, username=U)
    assert "a.b@example.org" not in out and "user@example.com" in out
    assert "13912345678" not in out.replace("call_13912345678abc", "")  # 电话被替换
    assert "call_13912345678abc" in out  # 工具调用 ID 原样保留
    assert "127.0.0.1:8000" in out  # loopback 不动
    assert "192.168.1.10" not in out and "10.1.2.3" not in out
    assert "10.0.0." in out
    assert stats["email"] == 1 and stats["phone"] == 1 and stats["private_ip"] == 2


# ---------------------------------------------------------------------------
# 等长占位（宿主系统提示词 / 注入上下文）
# ---------------------------------------------------------------------------

def test_length_preserving_placeholder_token_neutral():
    texts = [
        "You are ZCode, an interactive agent for software engineering tasks." * 40,
        "这是一段纯中文的宿主提示词样例，" * 60,
        ("混合混排 mixed line with 中文与 english words interleaved.\n" * 30)[:-1],
        "# Environment\n\n- os: Windows\n- cwd: /tmp/work\n\n\ntail section",
        "[Request interrupted by user]",  # 极短（7 token）
        "短文本",
    ]
    for text in texts:
        for kind in ("system", "host"):
            out = length_preserving_placeholder(text, kind)
            before = estimate_tokens(text)
            after = estimate_tokens(out)
            diff_pct = abs(after - before) / before * 100.0
            assert diff_pct <= 2.0, (kind, len(text), before, after, diff_pct)
            # 不含任何真实信息：占位文本里不应出现 ID/路径/邮箱样式的内容
            assert "sess_" not in out and "agent_" not in out and "@" not in out
            assert "C:\\Users" not in out and "/c/Users" not in out


def test_length_preserving_placeholder_deterministic():
    text = "混合混排 mixed content line.\n" * 25
    assert length_preserving_placeholder(text, "host") == length_preserving_placeholder(text, "host")
    other = "另一段不同长度 different length content.\n" * 18
    assert length_preserving_placeholder(other, "system") == length_preserving_placeholder(other, "system")


def test_length_preserving_placeholder_segment_count():
    text = "\n".join("line %d with some content 中文" % i for i in range(12))
    out = length_preserving_placeholder(text, "system")
    assert out.count("\n") + 1 == 12  # 段数与原文一致
    assert estimate_tokens(out) == estimate_tokens(text)


def test_length_preserving_placeholder_starts_with_header():
    big_en = "You are ZCode, an interactive agent." * 60
    big_zh = "宿主注入的上下文样例文本。" * 60
    tiny = "[Request interrupted by user]"
    out_sys = length_preserving_placeholder(big_en, "system")
    out_host = length_preserving_placeholder(big_zh, "host")
    out_tiny = length_preserving_placeholder(tiny, "host")
    assert any(out_sys.startswith(p) for p in DEIDENTIFIED_SYSTEM_CONTENT_PREFIXES)
    assert any(out_host.startswith(p) for p in DEIDENTIFIED_HOST_CONTENT_PREFIXES)
    assert any(out_tiny.startswith(p) for p in DEIDENTIFIED_HOST_CONTENT_PREFIXES)


# ---------------------------------------------------------------------------
# 结构级：宿主提示词占位 / 扫描一致性 / 工具参数
# ---------------------------------------------------------------------------

def _sample_fixture() -> dict:
    args = json.dumps(
        {"command": f"cd /c/Users/{U}/repo && cat notes.txt", "path": f"C:\\Users\\{U}\\notes.txt"},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return {
        "name": "synthetic",
        "format": "openai",
        "messages": [
            {"role": "system", "content": "You are ZCode, an interactive agent（合成占位系统提示）"},
            {"role": "user", "content": f"# Environment\n- cwd: C:\\Users\\{U}\\Desktop\\proj"},
            {"role": "user", "content": f"请把 {SESS_ID} 记到 C:\\Users\\{U}\\notes.txt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {"name": "Bash", "arguments": args},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "content": (
                    f"total 4\ncd /c/Users/{U[:2]}…[已截断：原 9 字符，保留前 4 字符]\n已记录 {SESS_ID}"
                ),
            },
            {"role": "assistant", "content": "完成。"},
        ],
        "probes": [
            {
                "probe_id": "p1",
                "ask_turn": 2,
                "question": "记录到的会话 ID 是什么？",
                "answer": SESS_ID,
                "type": "identifier",
                "evidence_seg_turn": 1,
                "evidence_turn": 1,
            }
        ],
    }


def test_fixture_host_and_system_replaced_and_still_recognized():
    fixture = _sample_fixture()
    before_scan = scan_fixture(
        fixture, host_injected_pred=is_host_injected_user_message, username=U
    )
    assert before_scan["user_dir_path"] >= 2 and before_scan["session_id"] >= 2
    assert before_scan["username_truncated_prefix"] == 1
    assert before_scan["system_prompt_message"] == 1
    assert before_scan["host_context_message"] == 1

    out, stats = deidentify_fixture(
        fixture, host_injected_pred=is_host_injected_user_message, username=U
    )
    msgs = out["messages"]
    # 等长占位：以说明头开头，token 量与原文一致
    assert any(msgs[0]["content"].startswith(p) for p in DEIDENTIFIED_SYSTEM_CONTENT_PREFIXES)
    assert any(msgs[1]["content"].startswith(p) for p in DEIDENTIFIED_HOST_CONTENT_PREFIXES)
    # 等长：占位后 token 与「文本脱敏前」的原文相差不超过 ±2%（填充目标含 +2% 补偿上限）
    for i in (0, 1):
        before = estimate_tokens(fixture["messages"][i]["content"])
        after = estimate_tokens(msgs[i]["content"])
        assert abs(after - before) <= before * 0.02, (i, before, after)
    assert msgs[5]["content"] == "完成。"  # 人类对话内容保留
    # 占位消息仍被识别为宿主注入，轮切分不变
    assert is_host_injected_user_message(msgs[1]) is True
    assert is_host_injected_user_message(msgs[2]) is False
    # 工具参数仍是合法 JSON，且用户痕迹被清除
    args_raw = msgs[3]["tool_calls"][0]["function"]["arguments"]
    args = json.loads(args_raw)
    blob = json.dumps(args, ensure_ascii=False)
    assert U not in blob and "/c/Users/dev/" in blob
    assert check_tool_pairing(msgs) == []
    # 工具输出里被截断的用户名前缀也被替换
    assert f"/c/Users/{U[:2]}" not in msgs[4]["content"]
    assert "/c/Users/dev…" in msgs[4]["content"]
    # 探针 answer 与消息内容同步伪值化，字面校验仍成立
    answer = out["probes"][0]["answer"]
    assert SESS_ID not in answer and answer in msgs[4]["content"]
    # 脱敏后扫描全零：伪值 ID 与真实 ID 同前缀同格式，须排除「脱敏新产生的令牌」，
    # 只统计与脱敏前相同的真实 ID 残留（结构计数除外）。
    pre_ids = set(_ID_TOKEN_RE.findall(json.dumps(fixture, ensure_ascii=False)))
    post_ids = set(_ID_TOKEN_RE.findall(json.dumps(out, ensure_ascii=False)))
    pseudonyms = post_ids - pre_ids
    after_scan = scan_fixture(
        out,
        host_injected_pred=is_host_injected_user_message,
        username=U,
        exclude_ids=pseudonyms,
    )
    residue = {
        k: v
        for k, v in after_scan.items()
        if v and k not in ("system_prompt_message", "host_context_message")
    }
    assert residue == {}, residue
    # 计数类别齐全 + 等长记录
    assert set(STAT_CATEGORIES) <= set(stats)
    assert stats["session_id"] >= 2 and stats["host_context_message"] == 1
    assert stats["length_preserving"] is True
    assert stats["token_diff_max_abs_pct"] <= 2.0


def test_deidentify_messages_works_for_build_fixture_path():
    fixture = _sample_fixture()
    msgs, stats = deidentify_messages(
        fixture["messages"], host_injected_pred=is_host_injected_user_message, username=U
    )
    assert isinstance(msgs, list) and len(msgs) == len(fixture["messages"])
    blob = json.dumps(msgs, ensure_ascii=False)
    assert U not in blob and SESS_ID not in blob
    assert stats["system_prompt_message"] == 1 and stats["host_context_message"] == 1


def test_scan_counts_match_deid_counts_on_same_input():
    fixture = _sample_fixture()
    before = scan_fixture(fixture, host_injected_pred=is_host_injected_user_message, username=U)
    _out, stats = deidentify_fixture(
        fixture, host_injected_pred=is_host_injected_user_message, username=U
    )
    for cat in STAT_CATEGORIES:
        if cat in ("system_prompt_message", "host_context_message"):
            continue
        assert before[cat] == stats[cat], (cat, before[cat], stats[cat])


# ---------------------------------------------------------------------------
# 运行环境用户名推导
# ---------------------------------------------------------------------------

def test_runtime_username_generic_names_return_empty(monkeypatch):
    monkeypatch.setenv("USERNAME", "dev")
    assert runtime_username() == ""
    monkeypatch.setenv("USERNAME", "合成用户甲")
    assert runtime_username() == "合成用户甲"


def test_hash_hex_is_stable_hex():
    h1 = _hash_hex("某会话ID", 16)
    h2 = _hash_hex("某会话ID", 16)
    h3 = _hash_hex("另一会话ID", 16)
    assert h1 == h2 and h1 != h3
    assert len(h1) == 16 and all(ch in "0123456789abcdef" for ch in h1)


# ---------------------------------------------------------------------------
# 已入库真实夹具的回归（脱敏效果的持久检查）
# ---------------------------------------------------------------------------

def test_checked_in_real_fixtures_are_deidentified():
    fixtures_dir = ROOT / "eval" / "fixtures"
    for name in ("dev_autocondense", "kernel_long_session", "regular_session_3"):
        fixture = json.loads((fixtures_dir / f"{name}.json").read_text(encoding="utf-8"))
        msgs = fixture["messages"]
        sys_contents = [m["content"] for m in msgs if m.get("role") == "system"]
        assert sys_contents, name
        for c in sys_contents:
            assert any(c.startswith(p) for p in DEIDENTIFIED_SYSTEM_CONTENT_PREFIXES), name
        host_user = [m for m in msgs if m.get("role") == "user" and is_host_injected_user_message(m)]
        assert host_user, name
        for m in host_user:
            assert any(m["content"].startswith(p) for p in DEIDENTIFIED_HOST_CONTENT_PREFIXES), name
        # 等长记录与体积保持
        deid_meta = fixture.get("meta", {}).get("deidentification", {})
        assert deid_meta.get("length_preserving") is True, name
        assert deid_meta.get("token_diff_max_abs_pct", 100.0) <= 2.0, name
        # session_id/agent_id 两类不在此判定：入库伪值与真实 ID 同前缀同格式、静态无法
        # 区分（真值残留由脱敏执行时的字节级交叉验证兜底），这里查其余类别的残留。
        after = scan_fixture(fixture, host_injected_pred=is_host_injected_user_message)
        residue = {
            k: v
            for k, v in after.items()
            if v
            and k
            not in (
                "system_prompt_message",
                "host_context_message",
                "session_id",
                "agent_id",
            )
        }
        assert residue == {}, (name, residue)
