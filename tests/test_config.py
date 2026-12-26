"""配置与 token 估算测试。"""
from __future__ import annotations

from autocondense import Config, estimate_tokens
from autocondense.presets import MODEL_PRESETS, match_preset
from autocondense.tokens import estimate_messages_tokens


def test_config_defaults():
    cfg = Config()
    assert cfg.usable_tokens == 160000
    assert cfg.context_window == 200000
    assert cfg.output_reserve == 16000
    assert cfg.safety_margin == 4000
    assert cfg.soft_threshold == 0.7
    assert cfg.hard_threshold == 0.9
    assert cfg.reserve_tokens == 20000
    # tail_turns 默认 0 表示不按轮数设限，只按预算；tail_min_turns 兜底
    assert cfg.tail_turns == 0
    assert cfg.tail_min_turns == 2
    assert cfg.user_summary_age == 20
    assert cfg.constraint_max_tokens == 2000
    assert cfg.facts_max_tokens == 600
    assert cfg.state_max_tokens == 1500
    assert cfg.cold_index_max_lines == 40
    assert cfg.squeeze_keep_tool_turns == 3
    assert cfg.squeeze_read_exempt_bytes == 65536
    assert cfg.squeeze_min_savings_ratio == 0.1
    assert cfg.has_recall_tool is True
    # 摘要块（docs/架构与逻辑.md §17）
    assert cfg.blob_max_tokens == 0
    assert cfg.blob_item_max_chars == 400
    assert cfg.blob_nominate_age == 6
    assert cfg.blob_protect_turns == 3
    # 单批上限 8000：实测 4 段约 5700 token 的任务 13 秒成功，约 1.5 万 token 的任务
    # 两次都失败——拆小批更快更稳（docs/架构与逻辑.md §17）
    assert cfg.summary_batch_max_tokens == 8000
    assert cfg.summary_max_retries == 2
    assert cfg.model == "" and cfg.api_format == ""
    assert cfg.cjk_tokens_per_char == 1.0 and cfg.ascii_tokens_per_char == 0.25
    assert cfg.reasoning_passback == "optional"
    assert cfg.prompt_aware is True
    assert cfg.prompt_priority is True
    assert cfg.milestone_max_steps == 12
    assert cfg.usable_budget() == 160000


def test_config_blob_budget_auto_and_explicit():
    cfg = Config(usable_tokens=10000)
    # blob_max_tokens=0：自动 = min(6000, 可用预算 × 20%)
    assert cfg.blob_budget() == 2000
    assert Config(usable_tokens=50000).blob_budget() == 6000
    assert Config(usable_tokens=10000, blob_max_tokens=1500).blob_budget() == 1500


def test_config_usable_budget_explicit_and_derived():
    assert Config(usable_tokens=1000).usable_budget() == 1000
    # 改窗口参数而没显式改 usable_tokens 时，按窗口 − 输出预留 − 安全余量推导
    cfg = Config(context_window=10000, output_reserve=1000, safety_margin=500)
    assert cfg.usable_budget() == 8500
    # 显式 usable_tokens 优先
    cfg2 = Config(usable_tokens=3000, context_window=10000, output_reserve=1000, safety_margin=500)
    assert cfg2.usable_budget() == 3000
    # 极端参数不返回 0 或负数
    assert Config(usable_tokens=0).usable_budget() == 1


def test_estimate_tokens_rules():
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0
    # CJK 每个 1 token
    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("你好，世界") == 5  # 4 CJK + 1 标点×0.25 → 向上取整 5
    # 其他字符每个 0.25 token，向上取整
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens("a") == 1
    assert estimate_tokens("hello 你好") == 4  # 5*0.25 + 2 = 3.25 → 4
    # 确定性
    assert estimate_tokens("混合 mixed 文本 123") == estimate_tokens("混合 mixed 文本 123")


def test_token_estimates_with_model_coefficients():
    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("你好世界", cjk=0.6, ascii=0.3) == 3  # 2.4 → 3
    assert estimate_tokens("你好世界", cjk=0.8, ascii=0.25) == 4  # 3.2 → 4
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcd", cjk=0.6, ascii=0.3) == 2  # 1.2 → 2
    msgs = [{"role": "user", "content": [{"type": "text", "text": "你好世界"}]}]
    assert estimate_messages_tokens(msgs) == 4
    assert estimate_messages_tokens(msgs, cjk=0.6, ascii=0.3) == 3
    assert estimate_messages_tokens(msgs, cjk=0.63, ascii=0.17) == 3


def test_presets_table_and_precedence():
    assert len(MODEL_PRESETS) >= 18
    assert [p["name"] for p in MODEL_PRESETS][-1] == "generic"
    required_fields = {
        "name", "match", "api_format", "context_window", "output_reserve",
        "safety_margin", "usable_tokens", "cjk_tokens_per_char",
        "ascii_tokens_per_char", "reasoning_passback", "notes",
    }
    for preset in MODEL_PRESETS:
        assert required_fields <= set(preset.keys()), preset["name"]
        assert preset["api_format"] in ("openai", "anthropic", "gemini", "openai_responses")
        assert preset["reasoning_passback"] in ("required", "optional", "ignored")

    def m(model):
        return match_preset(model)

    p = m("GPT-6.3-Astra")
    assert p["name"] == "gpt-6.x"
    assert p["api_format"] == "openai_responses"
    assert p["context_window"] == 1_050_000 and p["max_input_tokens"] == 922_000
    assert p["usable_tokens"] == 870_000
    assert p["cjk_tokens_per_char"] == 0.63 and p["ascii_tokens_per_char"] == 0.17
    assert p["reasoning_passback"] == "required"

    p = m("claude-sonnet-5.6")
    assert p["name"] == "claude-5.x"
    assert p["api_format"] == "anthropic" and p["usable_tokens"] == 822_000
    assert p["cjk_tokens_per_char"] == 0.8 and p["ascii_tokens_per_char"] == 0.25
    assert m("claude-opus-5.6")["name"] == "claude-5.x"
    assert m("claude-haiku-5.5")["name"] == "claude-5.x"
    p = m("claude-sonnet-4.6")
    assert p["name"] == "claude-4.x"
    assert p["context_window"] == 200_000 and p["usable_tokens"] == 130_000
    # 旧 claude-3.5 不应被误匹配到 5.x/4.x
    assert m("claude-3.5-sonnet")["name"] == "generic"

    assert m("gemini-4-carbon")["name"] == "gemini-4.x"
    assert m("gemini-4-carbon")["usable_tokens"] == 868_000
    assert m("gemini-3.1-pro")["name"] == "gemini-3.x"
    assert m("gemini-3.1-pro")["usable_tokens"] == 930_000
    assert m("grok-4.7")["usable_tokens"] == 347_000
    assert m("grok-4.3")["usable_tokens"] == 822_000
    p = m("deepseek-v4-pro")
    assert p["usable_tokens"] == 822_000 and p["cjk_tokens_per_char"] == 0.6 and p["ascii_tokens_per_char"] == 0.3
    p = m("qwen4-max")
    assert p["usable_tokens"] == 819_000
    assert m("qwen3.8-max")["name"] == "qwen4-max"
    p = m("kimi-k3.1-pro")
    assert p["name"] == "kimi-k3" and p["usable_tokens"] == 865_000
    assert p["cjk_tokens_per_char"] == 0.48 and p["ascii_tokens_per_char"] == 0.25
    p = m("glm-5.4")
    assert p["usable_tokens"] == 865_000 and p["cjk_tokens_per_char"] == 0.625 and p["ascii_tokens_per_char"] == 0.27
    assert m("doubao-seed-2-2-turbo-261215")["usable_tokens"] == 868_000
    assert m("minimax-m4")["usable_tokens"] == 822_000
    assert m("meta-muse-spark-1.3")["usable_tokens"] == 868_000
    assert "未核实" in m("meta-muse-spark-1.3")["notes"]
    p = m("llama-4-scout")
    assert p["name"] == "llama-4-scout" and p["context_window"] == 10_000_000 and p["usable_tokens"] < 10_000_000
    p = m("mistral-large-4")
    assert p["usable_tokens"] == 688_000
    p = m("some-unknown-model")
    assert p["name"] == "generic" and p["usable_tokens"] == 160_000


def test_config_from_model_and_dict_roundtrip():
    cfg = Config.from_model("claude-sonnet-5.6")
    assert cfg.model == "claude-sonnet-5.6"
    assert cfg.preset == "claude-5.x"
    assert cfg.api_format == "anthropic"
    assert cfg.context_window == 1_000_000
    assert cfg.output_reserve == 128_000
    assert cfg.safety_margin == 50_000
    assert cfg.usable_tokens == 822_000
    assert cfg.usable_budget() == 822_000
    assert cfg.cjk_tokens_per_char == 0.8 and cfg.ascii_tokens_per_char == 0.25
    assert cfg.reasoning_passback == "required"

    gpt = Config.from_model("gpt-6.3-astra", usable_tokens=1234, soft_threshold=0.5)
    assert gpt.preset == "gpt-6.x"
    assert gpt.usable_budget() == 1234
    assert gpt.soft_threshold == 0.5
    assert gpt.api_format == "openai_responses"

    ablated = Config.from_model("claude-sonnet-5.6", prompt_aware=False, prompt_priority=False, milestone_max_steps=5)
    assert ablated.prompt_aware is False
    assert ablated.prompt_priority is False
    assert ablated.milestone_max_steps == 5
    assert ablated.usable_budget() == 822_000

    unknown = Config.from_model("totally-unknown-model-xyz")
    assert unknown.model == "totally-unknown-model-xyz"
    assert unknown.preset == "generic"
    assert unknown.usable_budget() == 160000
    assert unknown.api_format == "openai"
    assert unknown.cjk_tokens_per_char == 1.0

    restored = Config.from_dict(cfg.to_dict())
    assert restored == cfg
    assert Config.from_dict({"model": "x", "not_a_field": 1}).model == "x"


# ---------------------------------------------------------------------------
# 数值校验口径（docs/架构与逻辑.md §17）：int 字段拒绝非整数浮点；None 语义不变
# ---------------------------------------------------------------------------
def test_config_int_field_rejects_fractional_float():
    """int 标注字段传 2.9 → ValueError（下游会静默按 2 处理，宁可当场报错）。"""
    import pytest

    with pytest.raises(ValueError):
        Config(summary_sync_max_fail_streak=2.9)
    with pytest.raises(ValueError):
        Config(usable_tokens=8000.5)
    with pytest.raises(ValueError):
        Config(summary_sync_max_fail_streak="2.9")  # 字符串路径同样拒绝


def test_config_int_field_accepts_integral_float_and_normalizes():
    """2.0 这类整数值浮点收下并按 2 存（与字符串 "2" 转 int 同口径）。"""
    cfg = Config(summary_sync_max_fail_streak=2.0)
    assert cfg.summary_sync_max_fail_streak == 2
    assert isinstance(cfg.summary_sync_max_fail_streak, int)
    cfg2 = Config(summary_sync_max_fail_streak="3.0")
    assert cfg2.summary_sync_max_fail_streak == 3
    assert isinstance(cfg2.summary_sync_max_fail_streak, int)


def test_config_none_numeric_field_still_allowed():
    """None 视为「未设置」放行：熔断字段传 None 通过校验，值保持 None
    （引擎按关闭熔断处理，见 tests/test_fix_sync_fail_streak.py）。"""
    cfg = Config(summary_sync_max_fail_streak=None)
    assert cfg.summary_sync_max_fail_streak is None
    assert Config(usable_tokens=None).usable_tokens is None


def test_config_float_field_still_accepts_fractions():
    """本来就允许小数的 float 字段传小数仍然通过（不受 int 口径影响）。"""
    assert Config(compress_hysteresis=0.83).compress_hysteresis == 0.83
    assert Config(squeeze_min_savings_ratio=0.33).squeeze_min_savings_ratio == 0.33
