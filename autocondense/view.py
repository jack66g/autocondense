"""视图数据结构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class View:
    """发给模型的上下文视图。

    - ``messages``：与宿主请求格式一致（openai / anthropic / gemini /
      openai_responses），可直接发给模型 API；
    - ``meta``：统计与策略信息，至少包含 compression_event、prompt_class、
      token_estimate、history_tokens、levels、prefix_stable。
    """

    messages: list[dict] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
