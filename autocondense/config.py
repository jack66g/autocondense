"""引擎配置。

所有阈值与上限集中在这里，默认值以 docs/架构与逻辑.md §17（配置默认值）
的配置表为准。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from .presets import match_preset


@dataclass
class Config:
    """压缩引擎的配置项。

    说明：
    - ``usable_tokens`` 为可用上下文预算，默认初值 160000；
      如果宿主改动了 ``context_window`` / ``output_reserve`` / ``safety_margin``
      而没显式改动 ``usable_tokens``，则按三者之差推导。
    - 可用 ``Config.from_model(model, **overrides)`` 按模型预置档自动填充预算、
      token 系数与 API 格式；未知模型回退 generic。
    - 其余字段含义见 docs/架构与逻辑.md §17（配置默认值）。
    """

    # 模型与格式
    model: str = ""
    api_format: str = ""
    preset: str = "generic"
    cjk_tokens_per_char: float = 1.0
    ascii_tokens_per_char: float = 0.25
    reasoning_passback: str = "optional"

    # 上下文预算
    usable_tokens: int = 160000
    context_window: int = 200000
    output_reserve: int = 16000
    safety_margin: int = 4000

    # 水位触发
    soft_threshold: float = 0.7
    hard_threshold: float = 0.9
    reserve_tokens: int = 20000

    # 原文尾部窗口与老化
    # 预算尾部窗口（docs/架构与逻辑.md §4 第 4 步 / §17）：tail_turns 默认 0 表示不按轮数设上限，只按预算从新到旧装；
    # 显式设置时作为轮数上限。
    tail_turns: int = 0
    # 预算再紧也保留的最近轮数（软目标装不下时兜底）
    tail_min_turns: int = 2
    user_summary_age: int = 20

    # 块上限
    constraint_max_tokens: int = 2000
    facts_max_tokens: int = 600
    state_max_tokens: int = 1500
    cold_index_max_lines: int = 40

    # 摘要块（blob）
    # 渲染上限；0 = 自动 min(6000, 可用预算 × 20%)
    blob_max_tokens: int = 0
    # 单条目上限，逐字截断
    blob_item_max_chars: int = 400
    # 条目多少轮没被提到就提名为候选
    blob_nominate_age: int = 6
    # 最近多少轮内被提到过的条目受保护
    blob_protect_turns: int = 3

    # 摘要任务（一次大调用）
    # 一批送模型的段原文上限（token），超出拆批。8000 的依据：实测 4 段约 5700 token
    # 的任务 13 秒成功，4 段约 1.5 万 token 的任务两次都失败（一次约 10 秒连接被断开、
    # 一次 120 秒读超时）——上限小一点，单次更快更稳，硬水位同步调用也让用户等得更短
    # （docs/架构与逻辑.md §6.1 / §17）
    summary_batch_max_tokens: int = 8000
    # 瞬时错误重试次数
    summary_max_retries: int = 2
    # 生成摘要任务的最小陈旧段原文量（任务节流，docs/架构与逻辑.md §4 第 7 步；把小调用攒成大调用）。
    # 0 = 自动 max(500, 可用预算 × 8%)；陈旧段原文合计低于该值且压力没逼近硬水位时不发任务
    summary_min_job_tokens: int = 0
    # 硬水位同步调用连续失败熔断（docs/架构与逻辑.md §8）：同一会话连续失败达到该次数后，
    # 硬水位不再发起同步调用（不让用户反复陪等一次注定失败的调用），直接走规则兜底
    # （fallback_reason 记 sync_fail_streak）；任一模型结果成功（同步调用成功，或后台任务
    # 提交 done / 推进批次）即清零恢复。0 = 关闭熔断
    summary_sync_max_fail_streak: int = 3

    # 轮内 squeeze
    squeeze_keep_tool_turns: int = 3
    squeeze_read_exempt_bytes: int = 65536
    squeeze_min_savings_ratio: float = 0.1

    # 回取工具
    has_recall_tool: bool = True

    # 关联升级 L0 / 回指激活最多保留最相关的段数（初值 3）
    related_top_k: int = 3
    # 提示词感知（消融开关）：False 时关闭提示词相关性/回指/活跃任务升级，只按收尾+水位
    prompt_aware: bool = True
    # 提示词优先于水位：相关段可保留到软阈值之上，仅超过硬阈值才继续降级
    prompt_priority: bool = True
    # 无任务板时按工具调用轮自动切轮内子段的最大步数（0 表示关闭）
    milestone_max_steps: int = 12
    # 压缩滞后系数：一次压缩事件涉及轮内已收尾子段时，并入目标取
    # 软目标 × 此系数（一次多压一点，给后续几步留出空间）；1.0 表示关闭
    compress_hysteresis: float = 0.75
    # 硬水位兜底：预算切分活跃段时，活跃段保留最近多少个工具轮不切（0 表示可切到只剩提示词）
    budget_split_keep_rounds: int = 2

    # L4 逐出段的用户原话墓碑行：单行摘句最大字符数（逐字前缀截断，仍是原话子串）
    l4_user_excerpt_chars: int = 120
    # 墓碑行总 token 上限；0 表示自动 = min(800, 可用预算的 10%)。超上限时最旧被
    # 逐出段的墓碑行先不显示（硬水位兜底时还可作为最后被丢弃的内容，最旧先丢）
    l4_user_lines_max_tokens: int = 0

    # ---- 硬水位最后手段阶梯（hard relief ladder）----
    # 仅当常规降级 + 既有硬水位兜底（预算切分/工具掩蔽豁免放开/L4 墓碑丢弃）之后
    # 视图估算仍超硬水位时，按代价从低到高逐级施压（冷索引裁行 → 状态块按比例缩 →
    # 尾部原文掐中留头尾 → 约束块 FIFO 下调），每级之后重新估算，达标即停；
    # 每次施压记录在 meta["hard_relief"]。未触及硬水位时任何一级都不介入，
    # 输出与不配置完全一致。（v1.1.0 起“归档细节行去掉”一级随 L2 退役。）
    # (a) 冷索引只保留最近多少行（0 表示裁到只剩墓碑行仍放不下的程度；不触硬水位不生效）
    hard_relief_cold_index_keep_lines: int = 12
    # (d) 尾部原文 squeeze：大体积工具结果掐中间留头尾，只处理 UTF-8 字节数 ≥ 此值的结果
    hard_relief_tail_squeeze_min_bytes: int = 512
    # (d) 掐中留头尾时头部保留的字节数
    hard_relief_tail_squeeze_head_bytes: int = 600
    # (d) 掐中留头尾时尾部保留的字节数（0 表示只留头）
    hard_relief_tail_squeeze_tail_bytes: int = 200
    # (e) 约束块按 FIFO（最旧先出）下调时，最近 N 轮内产生的约束保留不动（0 表示全可丢）
    hard_relief_constraints_keep_recent_turns: int = 2

    _NUMERIC_ANNOTATIONS = ("int", "float")

    def __post_init__(self) -> None:
        """构造期校验数值字段：类型不对或无法转成数值时立刻抛 ValueError。

        - 布尔值不算合法数值（bool 是 int 的子类，需显式排除）；
        - ``None`` 视为“未设置”放行（如 ``usable_tokens=None`` 表示按窗口推导）；
        - 可转成数值的字符串被转换为 int/float 后再存；
        - int 标注的字段拒绝**非整数**浮点（如 ``2.9``——下游会静默按 2 处理）；
          整数值浮点（``2.0``）收下并按 2 存，与字符串 ``"2"`` 转 int 同口径。
        """
        for f in fields(self):
            if f.type not in self._NUMERIC_ANNOTATIONS:
                continue
            value = getattr(self, f.name)
            if value is None:
                continue
            if isinstance(value, bool):
                raise ValueError(f"配置字段 {f.name} 需要数值，实际为布尔值 {value!r}")
            if isinstance(value, (int, float)):
                if f.type == "int":
                    num = float(value)
                    if not num.is_integer():
                        raise ValueError(f"配置字段 {f.name} 需要整数，实际为 {value!r}")
                    if isinstance(value, float):
                        setattr(self, f.name, int(num))
                continue
            if isinstance(value, str):
                try:
                    converted: Any = int(value)
                except ValueError:
                    try:
                        converted = float(value)
                    except ValueError:
                        raise ValueError(f"配置字段 {f.name} 需要数值，实际为 {value!r}") from None
                if f.type == "int":
                    num = float(converted)
                    if not num.is_integer():
                        raise ValueError(f"配置字段 {f.name} 需要整数，实际为 {value!r}")
                    converted = int(num)
                setattr(self, f.name, converted)
                continue
            raise ValueError(f"配置字段 {f.name} 需要数值，实际为 {type(value).__name__} 类型 {value!r}")
        # 范围校验：熔断阈值必须是非负整数（0 = 关闭熔断；None 沿用上方「未设置」放行）
        streak_max = self.summary_sync_max_fail_streak
        if streak_max is not None and int(streak_max) < 0:
            raise ValueError(
                f"配置字段 summary_sync_max_fail_streak 需要非负整数，实际为 {streak_max!r}"
            )

    def usable_budget(self) -> int:
        """返回实际可用的上下文预算（token）。

        from_model 会把 ``usable_tokens`` 设为预设值；只要不是“保持默认 160000
        却改了窗口三段参数”的情况，就直接采用显式/预设的 usable_tokens。
        """
        derived = self.context_window - self.output_reserve - self.safety_margin
        default_triplet = (200000, 16000, 4000)
        if self.usable_tokens is None:
            return max(1, derived)
        if self.usable_tokens == 160000 and (
            self.context_window,
            self.output_reserve,
            self.safety_margin,
        ) != default_triplet:
            return max(1, derived)
        return max(1, int(self.usable_tokens))

    def blob_budget(self) -> int:
        """摘要块渲染上限：显式配置优先；0 表示自动 min(6000, 可用预算 × 20%)。"""
        configured = int(self.blob_max_tokens or 0)
        if configured > 0:
            return configured
        return max(1, min(6000, int(self.usable_budget() * 0.2)))

    @classmethod
    def from_model(cls, model: str | None, **overrides: Any) -> "Config":
        """按模型名匹配预置档构造配置；未知模型回退 generic，不抛错。"""
        model_name = str(model or "")
        preset = match_preset(model_name)
        values: dict[str, Any] = {
            "model": model_name,
            "preset": preset["name"],
            "api_format": preset.get("api_format", "openai"),
            "context_window": int(preset["context_window"]),
            "output_reserve": int(preset["output_reserve"]),
            "safety_margin": int(preset["safety_margin"]),
            "usable_tokens": int(preset["usable_tokens"]),
            "cjk_tokens_per_char": float(preset["cjk_tokens_per_char"]),
            "ascii_tokens_per_char": float(preset["ascii_tokens_per_char"]),
            "reasoning_passback": str(preset.get("reasoning_passback", "optional")),
        }
        values.update(overrides)
        return cls(**values)

    def to_dict(self) -> dict:
        """导出为普通 dict（便于持久化/调试）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "Config":
        """从 dict 构造配置，忽略未知键。"""
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in (data or {}).items() if k in known}
        return cls(**values)
