"""主流模型预置档：上下文预算、token 系数与格式差异。

依据 docs/模型上下文规格调研.md（2026-12-24）整理。
匹配规则按模型名子串/正则，大小写不敏感；无法匹配时回退 generic。

字段说明：
- ``api_format``：引擎 fmt 规范名（openai / anthropic / gemini / openai_responses）
- ``max_input_tokens``：官方最大输入（若有）；无则 None
- ``usable_tokens``：推荐可用预算（通常 = context_window − output_reserve − safety_margin）
- ``cjk_tokens_per_char`` / ``ascii_tokens_per_char``：本地 token 估算系数；
  无官方数据时用保守估计 0.8 / 0.25 并在 notes 注明。
- ``reasoning_passback``：reasoning 块回传要求 required / optional / ignored。
"""
from __future__ import annotations

import copy
import re

# 通用/保守 token 系数：Anthropic、Gemini、未知厂商（官方未公布 CJK 比例，均为估算）
_CONSERVATIVE_CJK = 0.8
_CONSERVATIVE_ASCII = 0.25

MODEL_PRESETS: list[dict] = [
    {
        "name": "gpt-6.x",
        "match": r"gpt[\-_ ]?6(?:\.\d+)?",
        "api_format": "openai_responses",
        "context_window": 1_050_000,
        "max_input_tokens": 922_000,
        "output_reserve": 128_000,
        "safety_margin": 52_000,
        "usable_tokens": 870_000,
        "cjk_tokens_per_char": 0.63,
        "ascii_tokens_per_char": 0.17,
        "reasoning_passback": "required",
        "notes": "Responses 优先；reasoning item（含 encrypted_content）需随工具调用回传；"
        "token 系数取 o200k 实测样本，GPT-6 可能换 tokenizer。",
    },
    {
        "name": "gpt-5.5",
        "match": r"gpt[\-_ ]?5\.5",
        "api_format": "openai_responses",
        "context_window": 1_050_000,
        "max_input_tokens": 922_000,
        "output_reserve": 128_000,
        "safety_margin": 52_000,
        "usable_tokens": 870_000,
        "cjk_tokens_per_char": 0.63,
        "ascii_tokens_per_char": 0.17,
        "reasoning_passback": "required",
        "notes": "上一代 1.05M/128K；建议 Responses + reasoning 原样回传。",
    },
    {
        "name": "claude-5.x",
        "match": r"claude(?:[-_ ](?:opus|sonnet|haiku|instant|pro))*[-_ ]?5(?:\.\d+)?(?:$|[-_ ])",
        "api_format": "anthropic",
        "context_window": 1_000_000,
        "max_input_tokens": 1_000_000,
        "output_reserve": 128_000,
        "safety_margin": 50_000,
        "usable_tokens": 822_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "Opus/Sonnet 5.6、Haiku 5.5：1M/128K；thinking+signature 必须原样回传；"
        "官方未公布 CJK 系数，0.8/0.25 为保守估算。",
    },
    {
        "name": "claude-4.x",
        "match": r"claude(?:[-_ ](?:opus|sonnet|haiku|instant|pro))*[-_ ]?4(?:\.\d+)?(?:$|[-_ ])",
        "api_format": "anthropic",
        "context_window": 200_000,
        "max_input_tokens": 200_000,
        "output_reserve": 64_000,
        "safety_margin": 6_000,
        "usable_tokens": 130_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "旧 4.x 族保守按 200K 窗口 / 64K 输出预留；CJK 系数为估算。",
    },
    {
        "name": "gemini-4.x",
        "match": r"gemini.*4(?:\.\d+)?",
        "api_format": "gemini",
        "context_window": 1_048_576,
        "max_input_tokens": None,
        "output_reserve": 128_000,
        "safety_margin": 52_576,
        "usable_tokens": 868_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "输入+思考+输出共享 1.048M 窗口；thoughtSignature 必须原样随 part 回传；"
        "仅隐式缓存；CJK 系数为估算。",
    },
    {
        "name": "gemini-3.x",
        "match": r"gemini.*3(?:\.\d+)?",
        "api_format": "gemini",
        "context_window": 1_048_576,
        "max_input_tokens": 1_048_576,
        "output_reserve": 65_536,
        "safety_margin": 52_576,
        "usable_tokens": 930_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "上一代预览 1.048M 输入/65K 输出；thoughtSignature 需保留；CJK 系数为估算。",
    },
    {
        "name": "grok-4.7",
        "match": r"grok[\-_ ]?4\.7",
        "api_format": "openai_responses",
        "context_window": 500_000,
        "max_input_tokens": 500_000,
        "output_reserve": 128_000,
        "safety_margin": 25_000,
        "usable_tokens": 347_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "Responses 优先（Chat 已弃用）；总是返回 reasoning.encrypted_content；"
        "token 系数未公布，取保守估算。",
    },
    {
        "name": "grok-4.3",
        "match": r"grok[\-_ ]?4\.3",
        "api_format": "openai_responses",
        "context_window": 1_000_000,
        "max_input_tokens": 1_000_000,
        "output_reserve": 128_000,
        "safety_margin": 50_000,
        "usable_tokens": 822_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "1M 长上下文选项；输出预留按同族估计；token 系数取保守估算。",
    },
    {
        "name": "deepseek-v4",
        "match": r"deepseek.*(?:v4|4|flash)",
        "api_format": "openai",
        "context_window": 1_000_000,
        "max_input_tokens": 1_000_000,
        "output_reserve": 128_000,
        "safety_margin": 50_000,
        "usable_tokens": 822_000,
        "cjk_tokens_per_char": 0.6,
        "ascii_tokens_per_char": 0.3,
        "reasoning_passback": "required",
        "notes": "有 tools 时所有历史轮 reasoning_content 必须完整回传；"
        "token 系数取官方 0.6/0.3。",
    },
    {
        "name": "qwen4-max",
        "match": r"qwen[\-_ ]?(?:4|3\.8)[\-_ ]?max",
        "api_format": "openai",
        "context_window": 1_000_000,
        "max_input_tokens": 991_808,
        "output_reserve": 131_072,
        "safety_margin": 50_000,
        "usable_tokens": 819_000,
        "cjk_tokens_per_char": 0.6,
        "ascii_tokens_per_char": 0.3,
        "reasoning_passback": "optional",
        "notes": "qwen4-max / qwen3.8-max；preserve_thinking 默认 true，缺失思考通常不报错；"
        "token 系数取官方 0.6/0.3。",
    },
    {
        "name": "kimi-k3",
        "match": r"kimi[\-_ ]?k3(?:\.\d+)?",
        "api_format": "openai",
        "context_window": 1_048_576,
        "max_input_tokens": 1_048_576,
        "output_reserve": 131_072,
        "safety_margin": 52_504,
        "usable_tokens": 865_000,
        "cjk_tokens_per_char": 0.48,
        "ascii_tokens_per_char": 0.25,
        "reasoning_passback": "required",
        "notes": "thinking 常开；完整 assistant 消息（含 reasoning_content 与 tool_calls）必须原样回传；"
        "token 系数为第三方实测 0.48/0.25。",
    },
    {
        "name": "glm-5.4",
        "match": r"glm[\-_ ]?5\.4",
        "api_format": "openai",
        "context_window": 1_048_576,
        "max_input_tokens": 1_048_576,
        "output_reserve": 131_072,
        "safety_margin": 52_504,
        "usable_tokens": 865_000,
        "cjk_tokens_per_char": 0.625,
        "ascii_tokens_per_char": 0.27,
        "reasoning_passback": "required",
        "notes": "工具调用/交错思考需原样回传 reasoning_content；"
        "token 系数取官方 0.625/0.27。",
    },
    {
        "name": "doubao-seed-2.x",
        "match": r"doubao[\-_ ]?seed[\-_ ]?2",
        "api_format": "openai",
        "context_window": 1_048_576,
        "max_input_tokens": 1_048_576,
        "output_reserve": 128_000,
        "safety_margin": 52_576,
        "usable_tokens": 868_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "encrypted_content 必须原样回传（优先级高于 reasoning_content）；"
        "token 系数官方未公布，取保守估算。",
    },
    {
        "name": "minimax-m4",
        "match": r"minimax[\-_ ]?m4",
        "api_format": "anthropic",
        "context_window": 1_000_000,
        "max_input_tokens": 1_000_000,
        "output_reserve": 128_000,
        "safety_margin": 50_000,
        "usable_tokens": 822_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "required",
        "notes": "支持 Anthropic Messages 与 OpenAI 兼容；整条 assistant 消息（含思考）回传；"
        "token 系数未公布，取保守估算。",
    },
    {
        "name": "meta-muse",
        "match": r"(?:meta[\-_ ]?)?muse(?:[\-_ ]?spark)?",
        "api_format": "openai_responses",
        "context_window": 1_048_576,
        "max_input_tokens": None,
        "output_reserve": 128_000,
        "safety_margin": 52_576,
        "usable_tokens": 868_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "optional",
        "notes": "未核实：Muse Spark 输出上限/缓存机制/token 比例均未在官方页公布，预算按 128K 预留假设。",
    },
    {
        "name": "llama-4-scout",
        "match": r"llama[\-_ ]?4.*scout",
        "api_format": "openai",
        "context_window": 10_000_000,
        "max_input_tokens": None,
        "output_reserve": 512_000,
        "safety_margin": 500_000,
        "usable_tokens": 8_988_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "ignored",
        "notes": "legacy 10M 窗口；输出上限未公布，按 512K 保守 reserve；其余未核实。",
    },
    {
        "name": "mistral-large-4",
        "match": r"mistral[\-_ ]?large[\-_ ]?4",
        "api_format": "openai",
        "context_window": 1_000_000,
        "max_input_tokens": 1_000_000,
        "output_reserve": 262_000,
        "safety_margin": 50_000,
        "usable_tokens": 688_000,
        "cjk_tokens_per_char": _CONSERVATIVE_CJK,
        "ascii_tokens_per_char": _CONSERVATIVE_ASCII,
        "reasoning_passback": "ignored",
        "notes": "输入+输出共享 1M；最大输出 262K 仅第三方/API 实测（未核实），按保守预留 688K；"
        "无独立 reasoning 字段（未核实），CJK 系数为保守估算。",
    },
    {
        "name": "generic",
        "match": r".*",
        "api_format": "openai",
        "context_window": 200_000,
        "max_input_tokens": None,
        "output_reserve": 16_000,
        "safety_margin": 4_000,
        "usable_tokens": 160_000,
        "cjk_tokens_per_char": 1.0,
        "ascii_tokens_per_char": 0.25,
        "reasoning_passback": "optional",
        "notes": "未知模型的通用兜底，沿用 Config 默认值。",
    },
]

_COMPILED = [(p, re.compile(p["match"], re.I)) for p in MODEL_PRESETS]


def match_preset(model: str | None) -> dict:
    """按模型名匹配预置档；大小写不敏感，未知模型回退 generic。"""
    name = str(model or "").strip()
    if name:
        for preset, pattern in _COMPILED:
            if pattern.search(name):
                return copy.deepcopy(preset)
    return copy.deepcopy(MODEL_PRESETS[-1])


__all__ = ["MODEL_PRESETS", "match_preset"]
