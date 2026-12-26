"""脱敏补强与来源信息脱敏的回归测试（2026-12-26 第二轮隐私复核）。

覆盖四块：
- 中-1：deidentify 的三条规则缺口（``\\uXXXX`` 转义形态、拉丁字母用户名大小写
  变体、句尾乱码变体）；
- 高-1：抽取流程对 provenance / source 的脱敏（build_fixture 全链路，假 sqlite）；
- 高-1b：``validate_fixture`` 新增的两条与机器无关判据（规格表真实 ID 黑名单、
  非占位用户目录路径）；
- 中-2：``eval.common.scrub_text`` 与 replay 错误堆栈的脱敏（``_error_result``、
  engine_import_error 透传与 autonomous 分支）。

全部离线、快速；测试只用合成的假用户名 / 假 ID，不打印任何真实个人信息。
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.common import scrub_text  # noqa: E402
from eval.deidentify import (  # noqa: E402
    _pseudo_id,
    _username_variants,
    deidentify_text,
    runtime_username,
    scan_text,
)
from eval.extract_fixtures import (  # noqa: E402
    _spec_real_session_ids,
    build_fixture,
    validate_fixture,
)
from eval.fixture_specs import FIXTURE_SPECS  # noqa: E402
from eval import replay  # noqa: E402

# 测试专用的合成用户名（绝非真实用户名）。U_HEX 含十六进制字母的码点字符，
# 使 \uXXXX 转义的小写 / 大写形态不同，便于分别断言。
U = "合成用户甲"
U_HEX = "用户\u9abc"
U_LATIN = "John"  # 合成拉丁用户名（Windows 路径不区分大小写）

SESS_ID = "sess_01234567-89ab-cdef-0123-456789abcd"


# ---------------------------------------------------------------------------
# 中-1 之一：\uXXXX 转义形态
# ---------------------------------------------------------------------------

def test_unicode_escape_variants_in_table():
    variants = dict(_username_variants(U_HEX))
    assert "\\u7528\\u6237\\u9abc" in variants
    assert "\\u7528\\u6237\\u9ABC" in variants
    # 纯 ASCII 用户名没有 \uXXXX 变体（无非 ASCII 字符可转义）
    assert not any(v[0].startswith("\\u") for v in _username_variants(U_LATIN))


def test_unicode_escape_variant_replaced_and_counted():
    text = 'log: path=\\u7528\\u6237\\u9abc and PATH=\\u7528\\u6237\\u9ABC'
    out, stats = deidentify_text(text, username=U_HEX)
    assert "\\u7528\\u6237\\u9abc" not in out
    assert "\\u7528\\u6237\\u9ABC" not in out
    assert stats["username_encoded"] == 2
    # 幂等：占位结果再过一遍不变、计数归零
    out2, stats2 = deidentify_text(out, username=U_HEX)
    assert out2 == out
    assert stats2["username_encoded"] == 0
    # 扫描计数与替换一致
    scanned = scan_text(text, username=U_HEX)
    assert scanned["username_encoded"] == 2


# ---------------------------------------------------------------------------
# 中-1 之二：拉丁字母用户名的大小写变体
# ---------------------------------------------------------------------------

def test_latin_username_case_variants_replaced():
    text = (
        f"C:\\Users\\JOHN\\repo 与 C:/Users/john/x 与 /c/Users/John/y 与独立名 joHn"
    )
    out, stats = deidentify_text(text, username=U_LATIN)
    blob_l = out.lower()
    assert "john" not in blob_l
    assert stats["user_dir_path"] == 3
    assert stats["username_standalone"] == 1
    assert out.count("dev") == 4
    # 幂等：占位结果再过一遍不变
    out2, stats2 = deidentify_text(out, username=U_LATIN)
    assert out2 == out
    assert stats2["user_dir_path"] == 0 and stats2["username_standalone"] == 0


def test_latin_username_truncated_prefix_case_variants():
    marker = "…[已截断：原 9 字符，保留前 4 字符]"
    text = f"C:\\Users\\JO{marker}"
    out, stats = deidentify_text(text, username=U_LATIN)
    assert out == f"C:\\Users\\dev{marker}"
    assert stats["username_truncated_prefix"] == 1


def test_case_insensitive_rules_do_not_touch_common_words():
    # 白名单词（dev / Users / Windows / workdir- 等）在大小写不敏感规则下不受影响
    text = (
        "cd /c/Users/dev；C:\\Windows\\explorer.exe；D:\\workdir-abcd\\x；"
        "Users 目录说明；C:\\Users\\Public\\downloads"
    )
    out, stats = deidentify_text(text, username=U_LATIN)
    assert out == text
    assert stats["user_dir_path"] == 0 and stats["username_standalone"] == 0


# ---------------------------------------------------------------------------
# 中-1 之三：句尾（以及换行前）的乱码变体
# ---------------------------------------------------------------------------

def _gbk_moji_backslash(name: str) -> str:
    try:
        return (name + "\\").encode("utf-8").decode("gbk")
    except (UnicodeDecodeError, UnicodeEncodeError, LookupError):
        return ""


def test_mojibake_variant_at_end_of_string_replaced():
    moji = _gbk_moji_backslash(U)
    if not moji:
        pytest.skip("该测试用户名没有 GBK 乱码变体")
    # 句尾：旧前瞻 (?=(.)) 要求后面还有一个字符，位于字符串末尾时漏过
    text = f"cd C:\\Users\\{moji}"
    out, stats = deidentify_text(text, username=U)
    assert moji not in out
    assert out == "cd C:\\Users\\dev\\"  # 末尾补回被吞掉的分隔符
    assert stats["username_mojibake"] == 1
    # 幂等
    out2, stats2 = deidentify_text(out, username=U)
    assert out2 == out
    assert stats2["username_mojibake"] == 0


def test_mojibake_variant_before_newline_replaced():
    moji = _gbk_moji_backslash(U)
    if not moji:
        pytest.skip("该测试用户名没有 GBK 乱码变体")
    # `.` 不匹配换行：旧前瞻在「乱码变体 + 换行」处同样漏过
    text = f"C:\\Users\\{moji}\n下一行"
    out, stats = deidentify_text(text, username=U)
    assert moji not in out
    assert out == "C:\\Users\\dev\\\n下一行"
    assert stats["username_mojibake"] == 1


# ---------------------------------------------------------------------------
# 高-1：provenance / source 走同一套脱敏（build_fixture 全链路，假 sqlite）
# ---------------------------------------------------------------------------

def _make_personal_db(tmp_path: Path) -> tuple[Path, str]:
    """构造带真实痕迹的假 sqlite DB：真实会话 ID、用户目录路径、中间空轮。

    返回 (db_path, 本机真实用户名)——用户名只在断言里使用，不打印。
    """
    real_name = runtime_username()
    db = tmp_path / "db.sqlite"
    con = sqlite3.connect(db)
    cur = con.cursor()
    cur.execute("create table message (id text, session_id text, sequence integer, data text)")
    cur.execute("create table part (id text, message_id text, session_id text, sequence integer, data text)")
    cur.execute(
        "create table session_entry (id text, session_id text, type text, time_created text, data text)"
    )
    marker_path = f"C:\\Users\\{real_name}\\Desktop\\proj" if real_name else "C:\\Users\\demo\\Desktop\\proj"
    rows = [
        ("m1", SESS_ID, 1, {"role": "user", "semantics": {"kind": "user_prompt"}}),
        ("m2", SESS_ID, 2, {"role": "assistant", "semantics": {"kind": "assistant_response"}}),
        # 中间空轮（只有 user、无 assistant）：剔除记录里的原文预览含本机路径
        ("m3", SESS_ID, 3, {"role": "user", "semantics": {"kind": "user_prompt"}}),
        ("m4", SESS_ID, 4, {"role": "user", "semantics": {"kind": "user_prompt"}}),
        ("m5", SESS_ID, 5, {"role": "assistant", "semantics": {"kind": "assistant_response"}}),
    ]
    for mid, sid, seq, data in rows:
        cur.execute("insert into message values (?,?,?,?)", (mid, sid, seq, json.dumps(data, ensure_ascii=False)))
    parts = [
        ("p1", "m1", SESS_ID, 1, {"type": "text", "text": f"第一轮：请看 {marker_path} 下的说明"}),
        ("p2", "m2", SESS_ID, 2, {"type": "text", "text": "好的"}),
        # 空轮的消息（中间空轮会被剔除，预览进 provenance）
        ("p3", "m3", SESS_ID, 3, {"type": "text", "text": f"空轮引用 {marker_path}\\notes.txt"}),
        ("p4", "m4", SESS_ID, 4, {"type": "text", "text": "第二轮用户消息"}),
        ("p5", "m5", SESS_ID, 5, {"type": "text", "text": "第二轮回答"}),
    ]
    for pid, mid, sid, seq, data in parts:
        cur.execute("insert into part values (?,?,?,?,?)", (pid, mid, sid, seq, json.dumps(data, ensure_ascii=False)))
    # prompt_snapshot（system_mode=snapshot 用）：system_source 会带真实会话 ID
    snapshot = {
        "system": [{"role": "system", "content": "You are ZCode, an interactive agent（快照系统提示）"}]
    }
    cur.execute(
        "insert into session_entry values (?,?,?,?,?)",
        ("e1", SESS_ID, "runtime/prompt_snapshot", "2026-01-01T00:00:00", json.dumps(snapshot, ensure_ascii=False)),
    )
    con.commit()
    con.close()
    return db, real_name


def _personal_spec(source: str | None) -> dict:
    return {
        "name": "synthetic_priv",
        "description": "合成隐私夹具",
        "source": source,
        "kind": "sqlite",
        "session_id": SESS_ID,
        "start_seq": 1,
        "end_seq": 5,
        "system_mode": "snapshot",
        "caps": {"tool_output": 500, "tool_arguments": 300, "assistant_text": 600,
                 "reminder_text": 200, "user_prompt": 4000, "system_text": 0},
        "probes": [
            {"probe_id": "p1", "ask_turn": 2, "question": "第二轮说了什么？",
             "answer": "第二轮回答", "type": "value", "evidence_seg_turn": 1},
        ],
    }


def _privacy_issues(issues: list[str]) -> list[str]:
    """只挑隐私相关的校验问题（小夹具不可避免有体积/探针数量的结构问题）。"""
    return [i for i in issues if ("残留" in i or "黑名单" in i or "非占位" in i)]


def test_build_fixture_deidentifies_provenance_and_source(tmp_path):
    db, real_name = _make_personal_db(tmp_path)
    spec = _personal_spec(source=None)  # 无 source：兜底用 str(db_path)（本机绝对路径）
    fixture, issues = build_fixture(spec, db_path=db, rollout_dir=tmp_path)
    assert _privacy_issues(issues) == [], issues
    blob = json.dumps(fixture, ensure_ascii=False)
    # 真实会话 ID 不残留，伪值与入库夹具同一确定性映射
    assert SESS_ID not in blob
    pseudo = _pseudo_id(SESS_ID)
    prov = fixture["meta"]["provenance"]
    assert prov["session_id"] == pseudo
    assert prov["system_source"] == f"sqlite prompt_snapshot:{pseudo}"
    # source 兜底值（db 绝对路径）已脱敏：不含真实用户名
    if real_name:
        assert real_name not in blob
        assert real_name not in fixture["source"]
        assert str(db) not in blob  # 本机绝对路径整体不落盘（其中的用户名段已被替换）
    # 空轮剔除记录与 prov 同步脱敏（meta 里那份是脱敏副本，预览不含本机路径）
    excluded = fixture["meta"]["excluded_empty_turns"]
    assert excluded and excluded[0]["turn"] == 2
    if real_name:
        assert real_name not in json.dumps(excluded, ensure_ascii=False)
    # 替换计数如实并入 deid_stats（口径与消息侧一致；两个汇总键不被来源侧覆盖）
    deid = fixture["meta"]["deidentification"]
    assert deid["session_id"] >= 2  # prov.session_id + system_source（消息侧无 ID）
    assert deid["length_preserving"] is True
    assert isinstance(deid["token_diff_max_abs_pct"], float)


def test_build_fixture_deidentifies_source_with_tilde_session(tmp_path):
    db, real_name = _make_personal_db(tmp_path)
    # 带 ~ 前缀与真实会话 ID 的 source（regular_session_3 的形态）
    spec = _personal_spec(source=f"~/.zcode/cli/db/db.sqlite#{SESS_ID}")
    fixture, issues = build_fixture(spec, db_path=db, rollout_dir=tmp_path)
    assert _privacy_issues(issues) == [], issues
    source = fixture["source"]
    assert SESS_ID not in source
    assert _pseudo_id(SESS_ID) in source
    if real_name:
        assert real_name not in source


# ---------------------------------------------------------------------------
# 高-1b：validate_fixture 的两条与机器无关判据
# ---------------------------------------------------------------------------

def _minimal_fixture(content: str) -> dict:
    return {
        "name": "synthetic_check",
        "format": "openai",
        "messages": [{"role": "user", "content": content}],
        "probes": [],
    }


def test_validate_fixture_blacklists_spec_real_session_ids():
    real_ids = sorted(_spec_real_session_ids())
    # 黑名单来自规格表（session_id / system_session_id / source 里的 sess_ 令牌）
    assert len(real_ids) >= 3
    for spec in FIXTURE_SPECS:
        assert spec["session_id"] in real_ids
    fixture = _minimal_fixture(f"之前会话 {real_ids[0]} 里讨论过")
    issues = validate_fixture(fixture)
    assert any("真实会话 ID" in x for x in issues), issues


def test_validate_fixture_flags_non_placeholder_user_dirs():
    for content in (
        "日志来自 C:\\Users\\张三\\repo",
        "trace at C:/Users/Alice/work/x.py",
        "ls -la /c/Users/alice/sea",
    ):
        issues = validate_fixture(_minimal_fixture(content))
        assert any("非占位用户目录" in x for x in issues), (content, issues)


def test_validate_fixture_allows_placeholder_and_system_user_dirs():
    for content in (
        "路径 C:\\Users\\dev\\repo 正常",
        "公共目录 C:/Users/Public/downloads",
        "ls -la /c/Users/dev/sea",
        "系统目录 C:\\Windows\\explorer.exe",
    ):
        issues = validate_fixture(_minimal_fixture(content))
        assert not any("非占位用户目录" in x for x in issues), (content, issues)


def test_validate_fixture_allows_truncated_placeholder_but_flags_real_prefix():
    marker = "…[已截断：原 644 字符，保留前 300 字符]"
    # 占位名 dev 被写盘截断切开（d / de / dev + 截断标记）：不算泄漏
    for content in (f"C:\\Users\\d{marker}", f"ls -laR \"/c/Users/de{marker}\""):
        issues = validate_fixture(_minimal_fixture(content))
        assert not any("非占位用户目录" in x for x in issues), (content, issues)
    # 非白名单前缀的真实用户名残余（Deb 不是 dev 的前缀）仍然要报
    issues = validate_fixture(_minimal_fixture(f"C:\\Users\\Deb{marker}"))
    assert any("非占位用户目录" in x for x in issues), issues


# ---------------------------------------------------------------------------
# 中-2：scrub_text 与 replay 错误堆栈脱敏
# ---------------------------------------------------------------------------

def test_scrub_text_replaces_home_prefix_in_free_text():
    home = r"C:\Users\demo"
    stack = (
        "Traceback (most recent call last):\n"
        f'  File "{home}\\proj\\a.py", line 3, in run\n'
        f"OSError: cannot read {home}/proj/b.json"
    )
    out = scrub_text(stack, home=home)
    assert home not in out and "demo" not in out
    # home 前缀替换成 ~，紧随的分隔符归一成 /；余下部分保持原文（含原有的反斜杠）
    assert "~/proj\\a.py" in out and "~/proj/b.json" in out
    # 大小写不敏感（盘符 / 用户名大写形态）
    out2 = scrub_text(f"at {home.upper()}\\X\\y", home=home)
    assert "demo" not in out2.lower()
    assert out2 == "at ~/X\\y"
    # 幂等
    assert scrub_text(out, home=home) == out


def test_scrub_text_keeps_non_home_paths_and_longer_names():
    home = r"C:\Users\demo"
    # 非 home 路径原样保留
    assert scrub_text(r"D:\work\x", home=home) == r"D:\work\x"
    assert scrub_text("relative/path", home=home) == "relative/path"
    # 更长的同前缀名字不是 home（与 display_path 边界口径一致）
    assert scrub_text(r"C:\Users\demo2\cache", home=home) == r"C:\Users\demo2\cache"
    assert scrub_text(r"C:\Users\demo-web\x", home=home) == r"C:\Users\demo-web\x"
    # 用户目录本身 → ~
    assert scrub_text(home, home=home) == "~"
    # 空值兜底
    assert scrub_text("", home=home) == ""
    assert scrub_text(None, home=home) == ""


def test_error_result_scrubs_home_prefix():
    home = os.path.expanduser("~")
    res = replay._error_result(f"RuntimeError: boom at {home}\\store\\state.json", 3)
    assert home not in res["error"]
    assert "~/store\\state.json" in res["error"]
    assert res["turns"] == 3
    # 普通错误文本不受影响
    assert replay._error_result("普通失败", 2)["error"] == "普通失败"


def test_profile_error_aggregation_scrubs_stack(tmp_path, monkeypatch):
    """策略抛异常的路径：traceback 进结果对象与 report.errors 前统一脱敏。"""
    import test_eval_harness as harness

    home = os.path.expanduser("~")
    monkeypatch.setattr(
        replay, "run_autocondense_strategy",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError(f"boom at {home}\\store\\x")),
    )
    results, summary, errors = replay._run_profile(
        [harness.make_tiny_fixture(turns=3)],
        strategies=[("autocondense", None)],
        fixture_meta={"tiny": {"turns": 3}},
        tail_turns=2,
        top_k=2,
        usable=4000,
        reserve=500,
        engine_cls=object,
        config_cls=object,
        engine_available=True,
        engine_import_error=None,
        runtime=SimpleNamespace(enabled=False),
    )
    res = results["autocondense"]["tiny"]
    assert "error" in res
    assert home not in res["error"]
    assert "~/store\\x" in res["error"]
    assert errors and home not in errors[0]["error"]
    assert "~/store\\x" in errors[0]["error"]


def test_autonomous_error_branch_scrubs_stack(monkeypatch):
    """autonomous 分支直接构造 error dict（不经 _error_result），同样要脱敏。"""
    import test_eval_harness as harness

    home = os.path.expanduser("~")
    monkeypatch.setattr(
        replay, "run_autonomous_baseline",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError(f"boom at {home}\\long\\y")),
    )
    results, summary, errors = replay._run_autonomous_group(
        [{"name": "tiny", "steps": []}],
        strategies=[("full", None)],
        fixture_meta={"tiny": {"turns": 1}},
        tail_turns=2,
        top_k=2,
        usable=4000,
        reserve=500,
        engine_cls=object,
        config_cls=object,
        engine_available=True,
        engine_import_error=None,
        runtime=SimpleNamespace(enabled=False),
    )
    res = results["full"]["tiny"]
    assert home not in res["error"]
    assert "~/long\\y" in res["error"]
    assert errors and home not in errors[0]["error"]


def test_engine_import_error_scrubbed_end_to_end(monkeypatch):
    """engine 导入失败：traceback 含本机绝对路径（replay.py 自身路径），赋值处脱敏后透传。"""
    import test_eval_harness as harness

    home = os.path.expanduser("~")
    monkeypatch.setitem(sys.modules, "autocondense", None)
    report = replay.run_replay(
        [harness.make_tiny_fixture(turns=3)],
        strategies=[("autocondense", None)],
        usable_tokens=4000,
        generated_at="2026-01-01T00:00:00+0000",
    )
    assert report["config"]["engine_available"] is False
    assert report["errors"], "应有引擎导入错误记录"
    blob = json.dumps(report, ensure_ascii=False)
    assert home not in blob
    assert "~/" in blob  # 用户目录前缀已被替换成 ~
