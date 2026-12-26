"""autocondense：直接作用于上下文的独立会话压缩引擎。

公开入口::

    from autocondense import CondenseEngine, Config, View, estimate_tokens
    from autocondense import HTTPSummaryRunner, parse_summary_response, validate_summary_result
"""
from __future__ import annotations

from .config import Config
from .engine import CondenseEngine, build_effective_query
from .recall import recall_tool_specs
from .summary_job import HTTPSummaryRunner, parse_summary_response, validate_summary_result
from .summarize import RuleSummarizer, SummarizerError, SummaryRunnerError
from .tokens import estimate_tokens
from .view import View

__version__ = "1.1.0"

__all__ = [
    "CondenseEngine",
    "Config",
    "View",
    "estimate_tokens",
    "build_effective_query",
    "RuleSummarizer",
    "SummarizerError",
    "SummaryRunnerError",
    "HTTPSummaryRunner",
    "parse_summary_response",
    "validate_summary_result",
    "recall_tool_specs",
    "__version__",
]
