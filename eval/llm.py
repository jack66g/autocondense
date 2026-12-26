"""真实 LLM 摘要任务执行 / 语义判分接入（只依赖标准库；v1.1.0 大调用契约）。

CLI 以 ``--llm``（配合 ``--llm-base-url/--llm-model``，二者有默认值）显式启用 LLM 模式：

- **摘要任务**（引擎 ``take_summary_job`` 交出的 job，以及 ``blob_baseline`` /
  ``whole_summary`` 构造的同形状伪任务）统一用引擎的
  ``autocondense.summary_job.HTTPSummaryRunner`` 执行：标准库 urllib、OpenAI 兼容
  Chat Completions、瞬时错误指数退避重试、401/403 记「不可用」、用量累加；
  外层 ``CachedSummaryRunner`` 做真实模型评测的响应缓存：按
  ``llm_cache.canonical_key(model, system, user, sampling)`` 命中直接返回，
  未命中才发请求并写缓存；
- **语义判分**用小通用调用 ``judge_chat_json``（system + user → 解析后的 JSON），
  同样走 urllib、指数退避重试、401/403 不重试并记「不可用」、用量累加，且经缓存；
- 成本控制：``reasoning_effort: "low"``、摘要 ``max_tokens = 8192``、
  ``temperature = 0``（可配置）、调用上限：摘要 400 次 / 判分 600 次，超限即停止
  并如实记账；LLM 模式不跑 160k 档（由 replay/CLI 层拦截）；
- 密钥只从环境变量 ``AUTOCONDENSE_EVAL_API_KEY`` 读；未设置时 LLM 模式不联网、
  任务记 ``llm_status = "skipped: <原因>"``（沿用既有约定），字面指标照常输出；
- 运行时记账：调用尝试/成功/失败与失败原因分布、用量（prompt / completion /
  reasoning tokens）、缓存命中 / 未命中、任务级 ``llm_usage``（快照差值口径）。
  缓存键与缓存文件都不含密钥（``ResponseCache`` 有防护，这里只传采样参数）；
- 逐次诊断（``SummaryCallDiagnostics``）：每次**真实发起**的摘要调用（缓存命中不记）
  记一条结果类别 / 耗时 / 请求 token 估算 / 段数 / 提名数 / existing_items 数 /
  成功条数与裁定条数 / 失败 detail，按任务大小分桶汇总进报告的
  ``llm.summary_call_diagnostics``；同步（硬水位 before_turn 回调）与后台任务
  分开统计——这是「让用户等了多久」的直接证据。
"""
from __future__ import annotations

import contextvars
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any, Iterator

from eval.common import display_path, percentile

DEFAULT_API_KEY_ENV = "AUTOCONDENSE_EVAL_API_KEY"
DEFAULT_LLM_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"
DEFAULT_LLM_MODEL = "glm-5.3-flash"
# 智谱 glm 强制思考（不可关闭），摘要大调用耗时要高于普通对话，超时放宽。
DEFAULT_LLM_TIMEOUT = 120.0
# 硬水位同步摘要（before_turn 回调，用户在等结果）单独的 runner 参数：
# 超时更短、默认不重试；后台任务仍用 --llm-timeout / 2 次重试的旧设置。
DEFAULT_LLM_SYNC_TIMEOUT = 45.0
DEFAULT_LLM_SYNC_RETRIES = 0
# 真实模型评测的成本参数
SUMMARY_MAX_TOKENS = 8192
JUDGE_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.0
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_SUMMARY_CALLS = 400
DEFAULT_MAX_JUDGE_CALLS = 600
# 单步（after_turn 之后）摘要任务循环上限：同一时刻只有一个任务，正常不会超过几批；
# 防引擎缺陷导致 take_summary_job 永不返回 None 的死循环。
SUMMARY_JOB_LOOP_LIMIT = 50
# 预算耗尽的错误标记（进 submit 的 error / 判分 error，报告按此单列）
BUDGET_EXCEEDED_MARK = "eval_call_budget_exhausted"

# 全局簿记锁：只保护计数器/预算等共享状态，绝不在线程池的 HTTP 调用期间持有。
_BOOKKEEPING_LOCK = threading.Lock()

SEMANTIC_INSTRUCTION = (
    "判断给定上下文能否回答该问题。上下文可能很长，请逐段仔细查找（包括代码块、日志、工具输出、表格）。"
    "先在上下文中找到与问题最相关的原文片段填入 evidence（找不到则填空字符串）；"
    "只要上下文中存在足以确定答案的信息（原文、数值、枚举、代码、报错等都算），answered 即为 true，并把答案填入 answer；"
    "通读后确认上下文完全不含相关信息才输出 false。"
    "只输出 JSON "
    '{"evidence": "...", "answered": true|false, "answer": "..."}'
)


class LLMError(RuntimeError):
    """LLM 调用或响应解析失败（语义判分侧）。

    ``kind``：服务端 error.code 的分类（auth / quota / http；本地与解析错误为空）。
    """

    def __init__(self, message: str, kind: str = "") -> None:
        super().__init__(message)
        self.kind = str(kind or "")


# 服务端响应体 error.code 的分类（与引擎 autocondense/summary_job.py 的表**完全一致**，
# 两处必须保持同步修改；以智谱官方错误码表 https://docs.bigmodel.cn/cn/api/api-code 为准，
# 未识别的码按 http 处理）：1000–1005 鉴权类（auth，不重试）；1113 欠费、1308 / 1310 /
# 1316–1321 用量上限、1309 / 1311 / 1314 / 1315 套餐类、1313 公平使用限频（quota，
# 重试无意义 → 记「模型不可用」）；1302 / 1305 瞬时限流（按瞬时错误重试，**不**记
# 「模型不可用」）。HTTP 429 既可能是速率限制（1302）也可能是欠费（1113），必须按
# 响应体 error.code 区分，不能只看状态码。
_AUTH_ERROR_CODES = frozenset({1000, 1001, 1002, 1003, 1005})
_QUOTA_ERROR_CODES = frozenset({1113, 1308, 1309, 1310, 1311, 1313, 1314, 1315, 1316, 1317, 1318, 1319, 1320, 1321})
_RATE_LIMIT_ERROR_CODES = frozenset({1302, 1305})  # 瞬时限流；分类为 http，与引擎 summary_job 同表


def _error_kind_for_code(code: int | None) -> str:
    """按服务端 error.code 分类；未识别的码与速率限制码（1302/1305，瞬时）按 http
    处理（与引擎同口径；只有 auth / quota 记「模型不可用」）。"""
    if code is None:
        return "http"
    if code in _AUTH_ERROR_CODES:
        return "auth"
    if code in _QUOTA_ERROR_CODES:
        return "quota"
    return "http"


def _usage_add(sink: dict, usage: Any) -> None:
    """累计 Chat Completions 的 usage（含 reasoning_tokens）；线程安全。"""
    if not isinstance(usage, dict):
        return
    details = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        details = {}
    with _BOOKKEEPING_LOCK:
        for key, val in (
            ("prompt_tokens", usage.get("prompt_tokens")),
            ("completion_tokens", usage.get("completion_tokens")),
            ("reasoning_tokens", details.get("reasoning_tokens")),
            ("total_tokens", usage.get("total_tokens")),
        ):
            try:
                num = int(val or 0)
            except (TypeError, ValueError):
                num = 0
            sink[key] = int(sink.get(key, 0)) + num


def _extract_json_from_text(text: Any) -> Any:
    if not isinstance(text, str):
        raise LLMError("模型响应不是文本")
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except ValueError:
        start = s.find("{")
        end = s.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(s[start : end + 1])
            except ValueError:
                pass
        raise LLMError(f"模型输出不是合法 JSON: {s[:120]}")


# ---------------------------------------------------------------------------
# 通用判分调用（system + user → 解析后的 JSON）
# ---------------------------------------------------------------------------

# 永久性错误（不重试）：鉴权（401/403 记「不可用」）/参数/欠费（402）/不存在，
# 以及输出被 max_tokens 截断。响应体带 error.code 的服务端错误里，auth / quota
# 与其他非限流码走这里的「（code=」提示不重试；**限流码（1302/1305）除外**——
# 引擎侧按瞬时错误退避重试（docs/架构与逻辑.md §8），判分侧同口径：
# judge_chat_json 对限流码抛 kind=rate_limit 的 LLMError（消息不含永久提示词），
# judge_chat_json_retry 以与 HTTP 429 相同的 8 秒退避重试。
_PERMANENT_ERROR_HINTS = (
    "HTTP 400",
    "HTTP 401",
    "HTTP 402",
    "HTTP 403",
    "HTTP 404",
    "（code=",
    "被 max_tokens 截断",
)


def judge_chat_json(
    *,
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    max_tokens: int,
    temperature: float = DEFAULT_TEMPERATURE,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
    usage_sink: dict | None = None,
) -> Any:
    """OpenAI 兼容 Chat Completions 一次调用，返回解析后的 JSON（语义判分用）。

    标准库 urllib；响应带 usage 时累加进 ``usage_sink``（含 reasoning_tokens）；
    ``finish_reason == "length"`` 视为截断抛错；不发送 ``thinking`` 字段。
    """
    url = (base_url or "").rstrip("/")
    if not url:
        raise LLMError("base_url 为空")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": int(max_tokens),
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        raise LLMError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"连接失败: {exc.reason}") from exc
    except TimeoutError as exc:
        raise LLMError("调用超时") from exc
    except Exception as exc:
        raise LLMError(f"调用失败: {exc}") from exc
    try:
        obj = json.loads(body)
    except ValueError as exc:
        raise LLMError(f"响应不是 JSON: {body[:160]}") from exc
    if isinstance(usage_sink, dict):
        _usage_add(usage_sink, obj.get("usage"))
    # 响应体带 error 对象：按引擎 summary_job 的错误码分类抛出，kind 供运行时置
    # 「模型不可用」（欠费 1113 / 用量上限 1310 等 → quota）；限流码（1302/1305，
    # 瞬时）抛 kind=rate_limit 的 LLMError——消息刻意不含永久提示词「（code=」，
    # 由 judge_chat_json_retry 以与 HTTP 429 相同的 8 秒退避重试，不置不可用
    err = obj.get("error") if isinstance(obj, dict) else None
    if isinstance(err, dict):
        try:
            code = int(err.get("code"))
        except (TypeError, ValueError):
            code = None
        if code is not None:
            if code in _RATE_LIMIT_ERROR_CODES:
                raise LLMError(f"服务端限流（瞬时，code {code}）", kind="rate_limit")
            kind = _error_kind_for_code(code)
            raise LLMError(f"服务端返回错误（code={code}，类别 {kind}）", kind=kind)
    try:
        choice = obj["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"响应缺少 choices[0].message.content: {body[:160]}") from exc
    finish_reason = ""
    try:
        finish_reason = str(choice.get("finish_reason") or "")
    except (AttributeError, TypeError):
        finish_reason = ""
    if finish_reason == "length":
        raise LLMError("模型输出被 max_tokens 截断(finish_reason=length)")
    return _extract_json_from_text(content)


def judge_chat_json_retry(**kwargs: Any) -> Any:
    """带重试的判分调用：瞬时错误（限流/网络/超时/5xx）指数退避重试 2 次。

    401/403（鉴权，记「不可用」）、400/402/404 与输出截断不重试，直接抛出；
    限流用更长退避——HTTP 429 与响应体限流码（kind=rate_limit，1302/1305）同为
    瞬时错误，重试用尽照常抛出（不置「模型不可用」，kind 不属 auth / quota）。
    """
    attempts = 3
    for attempt in range(attempts):
        try:
            return judge_chat_json(**kwargs)
        except LLMError as exc:
            msg = str(exc)
            rate_limit = str(getattr(exc, "kind", "") or "") == "rate_limit"
            permanent = any(hint in msg for hint in _PERMANENT_ERROR_HINTS) and not rate_limit
            if permanent or attempt == attempts - 1:
                raise
            backoff = 8.0 if (rate_limit or "HTTP 429" in msg) else 2.0
            time.sleep(backoff * (attempt + 1))
    raise LLMError("unreachable")  # pragma: no cover - 防御性兜底


# ---------------------------------------------------------------------------
# 调用预算与计数器
# ---------------------------------------------------------------------------

class _Budget:
    """线程安全的「检查并占用」调用预算（超出上限即停止发请求）。"""

    def __init__(self, max_calls: int | None) -> None:
        self.max = max_calls
        self.used = 0
        self.exhausted_events = 0

    def try_reserve(self) -> bool:
        if self.max is None:
            return True
        with _BOOKKEEPING_LOCK:
            try:
                cap = int(self.max)
            except (TypeError, ValueError):
                return True
            if self.used >= cap:
                self.exhausted_events += 1
                return False
            self.used += 1
            return True

    def to_dict(self) -> dict:
        return {"max": self.max, "used": self.used, "exhausted_events": self.exhausted_events}


class LLMCounters:
    """LLM 运行时计数器（线程安全；任务级记账用快照差值）。

    ``propagate=True`` 的实例是**全局计数器**：每次记账同时 fan-out 到当前任务
    （``task_scope`` 绑定的任务私有计数器，见 ``_TASK_COUNTERS``）；任务私有实例
    ``propagate=False``（不再向下传播，避免递归）。这样并发回放下每个任务的
    ``usage_snapshot()/usage_diff()`` 只看得到自己的调用，各任务差值相加严格等于
    全局计数。
    """

    FIELDS = (
        "summary_attempts",
        "summary_successes",
        "summary_cache_hits",
        "judge_attempts",
        "judge_successes",
        "judge_cache_hits",
        "judge_failures",
        "judge_skipped_after_fatal",
    )

    def __init__(self, *, propagate: bool = False, label: str = "") -> None:
        self._lock = threading.Lock()
        self._propagate = bool(propagate)
        self.label = str(label or "")
        self.summary_failures_by_kind: dict[str, int] = {}
        self.usage: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
        }
        for field in self.FIELDS:
            setattr(self, field, 0)
        self.fatal_reason = ""

    # -- 任务传播 -------------------------------------------------------
    def _fan_out(self, method_name: str, *args: Any) -> None:
        """把一次记账同步到当前任务的私有计数器（无绑定或自身即任务实例时忽略）。"""
        if not self._propagate:
            return
        task = _TASK_COUNTERS.get()
        if task is None:
            return
        getattr(task, method_name)(*args)

    # -- 记账入口（在线程池内调用） -------------------------------------
    def note_summary_cache_hit(self) -> None:
        with self._lock:
            self.summary_cache_hits += 1
        self._fan_out("note_summary_cache_hit")

    def note_summary_attempt(self) -> None:
        with self._lock:
            self.summary_attempts += 1
        self._fan_out("note_summary_attempt")

    def note_summary_success(self, usage_delta: dict | None = None) -> None:
        with self._lock:
            self.summary_successes += 1
            self._absorb_usage(usage_delta)
        self._fan_out("note_summary_success", usage_delta)

    def note_summary_failure(self, kind: str, message: str = "", usage_delta: dict | None = None) -> None:
        kind = str(kind or "error")
        with self._lock:
            self.summary_failures_by_kind[kind] = int(self.summary_failures_by_kind.get(kind, 0)) + 1
            # docs/架构与逻辑.md §8：HTTP 401/403 与欠费/用量上限/套餐类（quota）→ 记为
            # 「模型不可用」，之后不再发任何请求（与引擎会话级 model_unavailable 语义一致）；
            # 限流码 1302/1305 分类是 http（瞬时），不进这里
            if kind in ("auth", "quota") and not self.fatal_reason:
                default = "鉴权失败（HTTP 401/403）" if kind == "auth" else "欠费/用量上限/套餐类（quota）"
                self.fatal_reason = str(message or default)
            self._absorb_usage(usage_delta)
        self._fan_out("note_summary_failure", kind, message, usage_delta)

    def note_usage(self, delta: dict | None) -> None:
        """只累加用量（判分调用成功与失败都要算钱）。"""
        with self._lock:
            self._absorb_usage(delta)
        self._fan_out("note_usage", delta)

    def note_judge_attempt(self) -> None:
        with self._lock:
            self.judge_attempts += 1
        self._fan_out("note_judge_attempt")

    def note_judge_cache_hit(self) -> None:
        with self._lock:
            self.judge_cache_hits += 1
        self._fan_out("note_judge_cache_hit")

    def note_judge_success(self) -> None:
        with self._lock:
            self.judge_successes += 1
        self._fan_out("note_judge_success")

    def note_judge_failure(self) -> None:
        with self._lock:
            self.judge_failures += 1
        self._fan_out("note_judge_failure")

    def note_judge_skip_after_fatal(self) -> None:
        with self._lock:
            self.judge_skipped_after_fatal += 1
        self._fan_out("note_judge_skip_after_fatal")

    def _absorb_usage(self, delta: dict | None) -> None:
        if not isinstance(delta, dict):
            return
        for key, val in delta.items():
            try:
                self.usage[key] = int(self.usage.get(key, 0)) + int(val or 0)
            except (TypeError, ValueError):
                continue

    # -- 快照差值（任务级 llm_usage） -----------------------------------
    def snapshot(self) -> dict:
        with self._lock:
            data = {field: int(getattr(self, field)) for field in self.FIELDS}
            data["summary_failures_by_kind"] = dict(self.summary_failures_by_kind)
            data["usage"] = dict(self.usage)
            data["fatal_reason"] = self.fatal_reason
            return data

    @staticmethod
    def diff(before: dict | None, after: dict) -> dict:
        """两个快照的差值 → 任务级 ``llm_usage``（before=None 时返回空 dict）。

        输出键用任务级口径：``summary_calls`` / ``judge_calls``（即快照里的
        ``*_attempts``），另有 ``summary_failures``（失败总数）与
        ``summary_failures_by_kind``（失败原因分布差值）。
        """
        if not isinstance(before, dict):
            return {}
        out: dict[str, Any] = {}
        for field in LLMCounters.FIELDS:
            name = field.replace("_attempts", "_calls")
            try:
                out[name] = max(0, int(after.get(field, 0)) - int(before.get(field, 0)))
            except (TypeError, ValueError):
                out[name] = 0
        failures_by_kind: dict[str, int] = {}
        b_kinds = before.get("summary_failures_by_kind") or {}
        for kind, val in (after.get("summary_failures_by_kind") or {}).items():
            delta = int(val or 0) - int(b_kinds.get(kind, 0) or 0)
            if delta > 0:
                failures_by_kind[kind] = delta
        if failures_by_kind:
            out["summary_failures_by_kind"] = failures_by_kind
        out["summary_failures"] = sum(failures_by_kind.values())
        usage = {}
        b_usage = before.get("usage") or {}
        for key, val in (after.get("usage") or {}).items():
            try:
                delta = int(val or 0) - int(b_usage.get(key, 0) or 0)
            except (TypeError, ValueError):
                delta = 0
            if delta > 0:
                usage[key] = delta
        if usage:
            out["usage"] = usage
        reason_before = str(before.get("fatal_reason") or "")
        reason_after = str(after.get("fatal_reason") or "")
        if reason_after and not reason_before:
            out["unavailable_reason"] = reason_after
        else:
            out["unavailable_reason"] = ""
        return out


# 任务作用域：并发回放下每个线程池任务绑定自己的私有计数器与标签（进诊断记录）。
# 线程池的每个 worker 线程有独立的 context，set/reset 只影响当前线程；任务结束
# reset，不会串到复用同一线程的下一个任务。
_TASK_COUNTERS: "contextvars.ContextVar[LLMCounters | None]" = contextvars.ContextVar(
    "ac_eval_task_counters", default=None
)


def current_task_label() -> str:
    """当前任务标签（``task_scope`` 绑定的 profile/strategy/fixture；无绑定为空串）。"""
    task = _TASK_COUNTERS.get()
    return str(task.label) if task is not None else ""


# ---------------------------------------------------------------------------
# 摘要调用逐次诊断（只记真实发起的调用；缓存命中不记）
# ---------------------------------------------------------------------------

# 诊断记录的结果类别（SummaryRunnerError.kind 的全集 + ok / error 兜底）
_DIAG_RESULT_KINDS = ("ok", "timeout", "parse", "truncated", "bad_response", "http", "auth", "quota")
# 任务大小分桶（请求体 token 估算）：≤2k / 2k–6k / 6k–12k / >12k
_DIAG_BUCKET_EDGES = (2000, 6000, 12000)
_DIAG_BUCKETS = ("≤2k", "2k–6k", "6k–12k", ">12k")
# 失败样本上限与 detail 截断长度
_DIAG_MAX_FAILURE_SAMPLES = 20
_DIAG_DETAIL_LIMIT = 600
# detail 文本里提取 finish_reason（引擎把原始响应前缀、长度与 finish_reason 拼进 detail）
_FINISH_REASON_RE = re.compile(r"finish_reason[=:：\s]*([A-Za-z_]+)")


def _diag_bucket_label(tokens: int) -> str:
    """请求 token 估算 → 任务大小分桶标签。"""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        n = 0
    for label, edge in zip(_DIAG_BUCKETS, _DIAG_BUCKET_EDGES):
        if n <= edge:
            return label
    return _DIAG_BUCKETS[-1]


def _estimate_request_tokens(*texts: str) -> int:
    """请求体 token 估算（对齐 autocondense.tokens 的规则；引擎不可用时退回 eval.common 同口径实现）。"""
    try:
        from autocondense.tokens import estimate_tokens as _est  # type: ignore
    except Exception:
        from eval.common import estimate_tokens as _est  # type: ignore

    return sum(int(_est(t or "")) for t in texts)


def _request_shape_stats(user_text: str) -> dict:
    """从 request.user（JSON 字符串）提取段数 / 提名数 / existing_items 数（解析失败按 0 兜底）。

    请求契约见 docs/架构与逻辑.md §6.2：``plan.segments_to_fold`` / ``plan.nominees``
    与顶层 ``existing_items``（旧契约只有 ``current_items``，同样计数以防字段迁移期缺数）。
    """
    out = {"segments_to_fold": 0, "nominees": 0, "existing_items": 0}
    try:
        payload = json.loads(user_text) if user_text else None
    except (TypeError, ValueError):
        return out
    if not isinstance(payload, dict):
        return out
    plan = payload.get("plan") if isinstance(payload.get("plan"), dict) else {}
    pairs = (
        ("segments_to_fold", plan.get("segments_to_fold", payload.get("segments_to_fold"))),
        ("nominees", plan.get("nominees", payload.get("nominees"))),
        ("existing_items", payload.get("existing_items")),
    )
    for key, val in pairs:
        if isinstance(val, list):
            out[key] = len(val)
    return out


def _count_answer_items(answer: Any) -> tuple[int, int]:
    """统计成功响应的 (items 条数, 其中裁定条数)。

    裁定条目按 docs/架构与逻辑.md §6.3 只带 id / status / superseded_by / reason
    四个字段（且必须有 id）来识别；其余按新条目计。
    """
    items = answer.get("items") if isinstance(answer, dict) else None
    if not isinstance(items, list):
        return 0, 0
    total = 0
    rulings = 0
    for it in items:
        if not isinstance(it, dict):
            continue
        total += 1
        keys = set(it.keys())
        if "id" in keys and keys <= {"id", "status", "superseded_by", "reason"}:
            rulings += 1
    return total, rulings


def _finish_reason_from_detail(detail: str) -> str:
    """从失败 detail 文本里提取 finish_reason（没有则返回空串）。"""
    match = _FINISH_REASON_RE.search(str(detail or ""))
    return match.group(1) if match else ""


class SummaryCallDiagnostics:
    """逐次摘要调用诊断记录与聚合（线程安全；进 report 的 ``llm.summary_call_diagnostics``）。

    聚合口径：
    - ``counts``：结果类别 × 任务大小分桶的次数；
    - ``buckets``：各分桶的调用数 / 成功 / 失败 / 成功率与耗时中位数 / P95 / 最大值；
    - ``sync`` / ``background``：同步（硬水位 before_turn 回调）与后台任务分开的
      次数、失败数与耗时 P95 / 最大值；
    - ``by_task_sync``：按任务标签（task_scope 绑定的 profile/strategy/fixture）
      分组的同步调用次数 / 失败数 / 耗时 P95 / 最大值——「用户等了多久」按会话看；
    - ``failure_samples``：失败样本（最多 20 条，带任务标签，detail 截到 600 字符）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[dict] = []

    def record(self, entry: dict) -> None:
        if not isinstance(entry, dict):
            return
        with self._lock:
            self._records.append(dict(entry))

    def records(self) -> list[dict]:
        with self._lock:
            return [dict(item) for item in self._records]

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)

    @staticmethod
    def _latency_stats(values: list[float]) -> dict:
        if not values:
            return {"median_s": None, "p95_s": None, "max_s": None}
        return {
            "median_s": percentile(values, 0.5),
            "p95_s": percentile(values, 0.95),
            "max_s": max(values),
        }

    def to_dict(self) -> dict:
        records = self.records()
        counts: dict[str, dict[str, int]] = {kind: {label: 0 for label in _DIAG_BUCKETS} for kind in _DIAG_RESULT_KINDS}
        counts["error"] = {label: 0 for label in _DIAG_BUCKETS}
        bucket_stats: dict[str, dict] = {
            label: {"calls": 0, "ok": 0, "failures": 0, "success_rate": None, "latency_s": {}}
            for label in _DIAG_BUCKETS
        }
        side_stats: dict[str, dict] = {
            side: {"calls": 0, "failures": 0, "latency_s": {}} for side in ("sync", "background")
        }
        task_sync: dict[str, dict] = {}
        failure_samples: list[dict] = []
        for rec in records:
            kind = str(rec.get("result") or "error")
            counts.setdefault(kind, {label: 0 for label in _DIAG_BUCKETS})
            label = _diag_bucket_label(rec.get("request_tokens", 0))
            try:
                elapsed = float(rec.get("elapsed_s", 0.0) or 0.0)
            except (TypeError, ValueError):
                elapsed = 0.0
            ok = kind == "ok"
            counts[kind][label] = counts[kind].get(label, 0) + 1
            bucket = bucket_stats[label]
            bucket["calls"] += 1
            if ok:
                bucket["ok"] += 1
            else:
                bucket["failures"] += 1
            bucket.setdefault("_latencies", []).append(elapsed)
            side = "sync" if bool(rec.get("sync")) else "background"
            side_stats[side]["calls"] += 1
            if not ok:
                side_stats[side]["failures"] += 1
            side_stats[side].setdefault("_latencies", []).append(elapsed)
            if side == "sync":
                task = str(rec.get("task") or "")
                if task:
                    entry = task_sync.setdefault(task, {"calls": 0, "failures": 0, "_latencies": []})
                    entry["calls"] += 1
                    if not ok:
                        entry["failures"] += 1
                    entry["_latencies"].append(elapsed)
            if not ok and len(failure_samples) < _DIAG_MAX_FAILURE_SAMPLES:
                failure_samples.append(
                    {
                        "result": kind,
                        "sync": bool(rec.get("sync")),
                        "task": str(rec.get("task") or ""),
                        "bucket": label,
                        "request_tokens": int(rec.get("request_tokens", 0) or 0),
                        "segments_to_fold": int(rec.get("segments_to_fold", 0) or 0),
                        "nominees": int(rec.get("nominees", 0) or 0),
                        "existing_items": int(rec.get("existing_items", 0) or 0),
                        "elapsed_s": elapsed,
                        "detail": str(rec.get("detail") or "")[:_DIAG_DETAIL_LIMIT],
                        # finish_reason 取自 detail 文本的正则提取，防御性截断
                        "finish_reason": str(rec.get("finish_reason") or "")[:40],
                    }
                )
        for label, bucket in bucket_stats.items():
            latencies = bucket.pop("_latencies", [])
            bucket["success_rate"] = (bucket["ok"] / bucket["calls"]) if bucket["calls"] else None
            bucket["latency_s"] = self._latency_stats(latencies)
        for side in side_stats.values():
            latencies = side.pop("_latencies", [])
            side["latency_s"] = self._latency_stats(latencies)
        for entry in task_sync.values():
            latencies = entry.pop("_latencies", [])
            entry["p95_s"] = percentile(latencies, 0.95) if latencies else None
            entry["max_s"] = max(latencies) if latencies else None
        return {
            "total": len(records),
            "counts": counts,
            "buckets": bucket_stats,
            "sync": side_stats["sync"],
            "background": side_stats["background"],
            "by_task_sync": task_sync,
            "failure_samples": failure_samples,
        }


# ---------------------------------------------------------------------------
# 摘要任务的缓存包装 runner
# ---------------------------------------------------------------------------

def _canonical_request_text(request: dict) -> tuple[str, str]:
    """取任务的 (system, user) 文本（与 HTTPSummaryRunner 的发送口径一致）。"""
    request = request if isinstance(request, dict) else {}
    system = str(request.get("system") or "")
    user = request.get("user")
    if isinstance(user, dict):
        user = json.dumps(user, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    else:
        user = str(user or "")
    return system, user


class CachedSummaryRunner:
    """``HTTPSummaryRunner`` 的薄缓存包装（真实模型评测的响应缓存）。

    - 缓存键用 ``llm_cache.canonical_key(model, system, user, sampling)``，只含
      模型名 / 请求文本 / 采样参数，**不含密钥**（``ResponseCache`` 有防护）；
    - 命中直接返回（不占调用预算、不计尝试数，只计缓存命中）；
    - 未命中先原子占用一个摘要调用预算名额，超出上限（默认 400）不再发请求，
      抛 ``SummaryRunnerError(kind="http")`` 并带 ``BUDGET_EXCEEDED_MARK`` 标记，
      由回放循环按失败提交、如实记账；
    - 真实调用走注入的 ``runner``（``HTTPSummaryRunner`` 实例），成功响应写缓存，
      失败响应不入缓存；用量（prompt/completion/reasoning tokens）差值回报计数器；
    - 每次真实调用（缓存命中不记）向 ``diagnostics`` 记一条逐次诊断：
      ``sync=True`` 标记同步调用（硬水位 before_turn 回调，用户在等结果），
      ``False`` 为后台任务调用。
    """

    def __init__(
        self,
        *,
        runner: Any,
        cache: Any,
        model: str,
        sampling: dict,
        budget: _Budget,
        counters: LLMCounters,
        sync: bool = False,
        diagnostics: SummaryCallDiagnostics | None = None,
    ) -> None:
        self.runner = runner
        self.cache = cache
        self.model = str(model)
        self.sampling = dict(sampling or {})
        self.budget = budget
        self.counters = counters
        self.sync = bool(sync)
        self.diagnostics = diagnostics
        runner_usage = getattr(runner, "usage", None)
        self._usage_seen: dict[str, int] = {
            key: int((runner_usage or {}).get(key, 0) or 0)
            for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens")
        }

    def _drain_usage(self) -> dict[str, int]:
        """读取底层 runner 自上次读取以来的用量增量（成功与失败调用都要算钱）。"""
        runner_usage = getattr(self.runner, "usage", None)
        if not isinstance(runner_usage, dict):
            return {}
        delta: dict[str, int] = {}
        for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
            now = int(runner_usage.get(key, 0) or 0)
            seen = int(self._usage_seen.get(key, 0) or 0)
            if now > seen:
                delta[key] = now - seen
            self._usage_seen[key] = now
        return delta

    def _diagnose(self, *, kind: str, elapsed_s: float, system: str, user: str, answer: Any = None, exc: Any = None) -> None:
        """真实调用结束后记一条诊断（``diagnostics`` 未接时忽略）。"""
        if self.diagnostics is None:
            return
        shape = _request_shape_stats(user)
        entry: dict[str, Any] = {
            "result": kind,
            "sync": self.sync,
            "task": current_task_label(),
            "elapsed_s": round(float(elapsed_s), 4),
            "request_tokens": _estimate_request_tokens(system, user),
            "segments_to_fold": int(shape["segments_to_fold"]),
            "nominees": int(shape["nominees"]),
            "existing_items": int(shape["existing_items"]),
        }
        if answer is not None:
            items, rulings = _count_answer_items(answer)
            entry["items"] = items
            entry["rulings"] = rulings
        elif exc is not None:
            # 引擎契约：SummaryRunnerError.detail 携带原始响应前缀 / 长度 / finish_reason；
            # 旧版引擎没有该属性时按空串兜底（getattr 兼容）
            detail = str(getattr(exc, "detail", "") or "")
            entry["detail"] = detail[:_DIAG_DETAIL_LIMIT]
            entry["finish_reason"] = _finish_reason_from_detail(detail) or str(getattr(exc, "finish_reason", "") or "")
        self.diagnostics.record(entry)

    def __call__(self, job: dict) -> dict:
        system, user = _canonical_request_text((job or {}).get("request") or {})
        if self.cache is not None:
            hit = self.cache.get(self.model, system, user, self.sampling)
            if hit is not None:
                self.counters.note_summary_cache_hit()
                return hit
        # 运行时级「模型不可用」（HTTP 401/403 之后）：缓存可以继续用，但不再发新请求
        fatal = self.counters.fatal_reason
        if fatal:
            self.counters.note_summary_failure("auth", fatal)
            from autocondense.summarize import SummaryRunnerError

            raise SummaryRunnerError("auth", f"模型已标记不可用，不再发请求：{fatal}")
        if not self.budget.try_reserve():
            raise _budget_exceeded_error("summary", self.budget)
        self.counters.note_summary_attempt()
        started = time.perf_counter()
        try:
            answer = self.runner(job)
        except Exception as exc:
            elapsed = time.perf_counter() - started
            kind = str(getattr(exc, "kind", "") or "error")
            self.counters.note_summary_failure(kind, str(exc), self._drain_usage())
            self._diagnose(kind=kind, elapsed_s=elapsed, system=system, user=user, exc=exc)
            raise
        elapsed = time.perf_counter() - started
        self.counters.note_summary_success(self._drain_usage())
        self._diagnose(kind="ok", elapsed_s=elapsed, system=system, user=user, answer=answer)
        if self.cache is not None and isinstance(answer, dict):
            self.cache.put(self.model, system, user, self.sampling, answer)
        return answer


def _budget_exceeded_error(side: str, budget: _Budget) -> Any:
    """构造预算耗尽错误：摘要侧用 SummaryRunnerError（引擎失败路径口径）。"""
    message = f"{BUDGET_EXCEEDED_MARK}: {side} 调用上限已达（{budget.max} 次），停止调用"
    if side == "summary":
        from autocondense.summarize import SummaryRunnerError

        return SummaryRunnerError("http", message)
    return LLMError(message)


# ---------------------------------------------------------------------------
# 运行时
# ---------------------------------------------------------------------------

class LLMRuntime:
    """LLM 模式运行时：摘要任务 runner、语义判分、预算与状态统计。"""

    def __init__(
        self,
        base_url: str | None = None,
        model: str = DEFAULT_LLM_MODEL,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        *,
        timeout: float = DEFAULT_LLM_TIMEOUT,
        max_tokens: int = SUMMARY_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        judge_max_tokens: int = JUDGE_MAX_TOKENS,
        cache: Any = None,
        max_summary_calls: int | None = DEFAULT_MAX_SUMMARY_CALLS,
        max_judge_calls: int | None = DEFAULT_MAX_JUDGE_CALLS,
        sync_timeout: float = DEFAULT_LLM_SYNC_TIMEOUT,
        sync_retries: int = DEFAULT_LLM_SYNC_RETRIES,
        sleep=time.sleep,
    ) -> None:
        self.base_url = (base_url or "").strip().rstrip("/")
        self.model = (model or DEFAULT_LLM_MODEL).strip() or DEFAULT_LLM_MODEL
        self.api_key_env = (api_key_env or DEFAULT_API_KEY_ENV).strip() or DEFAULT_API_KEY_ENV
        self.timeout = float(timeout)
        self.max_tokens = int(max_tokens)
        self.judge_max_tokens = int(judge_max_tokens)
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        # 同步摘要 runner（硬水位 before_turn 回调）：超时 / 重试与后台任务分开配置
        self.sync_timeout = float(sync_timeout)
        self.sync_retries = max(0, int(sync_retries))
        self.cache = cache
        self.max_summary_calls = max_summary_calls
        self.max_judge_calls = max_judge_calls
        self.sleep = sleep
        self.diagnostics = SummaryCallDiagnostics()
        self.requested = bool(self.base_url)
        self.api_key = os.environ.get(self.api_key_env, "")
        self.skip_reason = ""
        if not self.requested:
            self.skip_reason = "未配置 LLM 模式（--llm）"
        elif not self.api_key:
            self.skip_reason = f"环境变量 {self.api_key_env} 未设置"
        self.enabled = self.requested and not bool(self.skip_reason)
        # 全局计数器（propagate=True）：每次记账 fan-out 到当前任务的私有计数器
        # （task_scope 绑定），并发回放下任务级 llm_usage 与全局逐项相等
        self.counters = LLMCounters(propagate=True)
        # 摘要与判分的采样参数（缓存键的组成部分；不含任何密钥）
        self.sampling = {
            "temperature": temperature,
            "max_tokens": int(max_tokens),
            "reasoning_effort": reasoning_effort,
        }
        self.judge_sampling = {
            "temperature": temperature,
            "max_tokens": int(judge_max_tokens),
            "reasoning_effort": reasoning_effort,
        }
        self._summary_budget = _Budget(max_summary_calls)
        self._judge_budget = _Budget(max_judge_calls)
        self._judge_system = "你是上下文压缩评测的语义判分器，只输出 JSON。"

    # ------------------------------------------------------------------
    # 摘要任务 runner
    # ------------------------------------------------------------------
    def wrap_blob_runner(self, runner: Any, *, sync: bool = False) -> Any:
        """把一个 docs/架构与逻辑.md §10 协议的 runner（如 blob/whole_summary 构造的 HTTPSummaryRunner）
        包进共享的响应缓存、调用预算、运行时计数与逐次诊断（``sync=True`` 标记同步调用）。"""
        return CachedSummaryRunner(
            runner=runner,
            cache=self.cache,
            model=self.model,
            sampling=self.sampling,
            budget=self._summary_budget,
            counters=self.counters,
            sync=sync,
            diagnostics=self.diagnostics,
        )

    def make_summary_runner(self, *, sync: bool = False) -> Any:
        """新建一个「缓存包装的 HTTPSummaryRunner」（每个回放 pass 一个实例）。

        ``sync=True`` 返回硬水位同步回调用的 runner：超时 / 重试用 ``sync_timeout`` /
        ``sync_retries``（默认 45s / 0 次，用户在等结果）；后台任务 runner 沿用
        ``timeout`` 与 2 次重试的既有设置。LLM 模式未启用时返回 None（离线回放不
        产生任何任务，引擎走规则）。
        """
        if not self.enabled:
            return None
        from autocondense.summary_job import HTTPSummaryRunner

        timeout = self.sync_timeout if sync else self.timeout
        retries = self.sync_retries if sync else 2
        runner = HTTPSummaryRunner(
            self.base_url,
            self.api_key,
            self.model,
            timeout=timeout,
            max_tokens=self.max_tokens,
            extra_body={
                "temperature": self.temperature,
                "reasoning_effort": self.reasoning_effort,
            },
            retries=retries,
            sleep=self.sleep,
        )
        return self.wrap_blob_runner(runner, sync=sync)

    # ------------------------------------------------------------------
    # 语义判分
    # ------------------------------------------------------------------
    def _judge_user_prompt(self, question: str, context: str) -> str:
        # 上下文放前、问题与任务放后（长上下文下末位信息更受关注），判分更稳。
        return f"上下文：\n{context}\n{SEMANTIC_INSTRUCTION}\n问题：{question}"

    def judge(self, question: str, context: str) -> tuple[bool | None, str | None, str]:
        """语义判分：返回 (answered, answer, error)。失败返回 (None, None, error)。

        fatal（401/403 鉴权不可用）之后跳过的探针返回 ``(None, None, fatal_reason)``
        并计入 ``judge_skipped_after_fatal``；预算耗尽计入 ``judge_budget_exhausted``
        （预算事件数在 ``to_dict()["judge_budget"]`` 里）。
        """
        if not self.enabled:
            return None, None, self.skip_reason or "LLM 未启用"
        if self.counters.fatal_reason:
            self.counters.note_judge_skip_after_fatal()
            return None, None, self.counters.fatal_reason
        system = self._judge_system
        user = self._judge_user_prompt(str(question), str(context))
        if self.cache is not None:
            hit = self.cache.get(self.model, system, user, self.judge_sampling)
            if hit is not None:
                parsed = self._parse_judge_response(hit)
                if parsed is not None:
                    self.counters.note_judge_cache_hit()
                    return parsed
        if not self._judge_budget.try_reserve():
            message = f"{BUDGET_EXCEEDED_MARK}: judge 调用上限已达（{self._judge_budget.max} 次），停止判分"
            return None, None, message
        self.counters.note_judge_attempt()
        usage_sink: dict[str, int] = {}
        try:
            obj = judge_chat_json_retry(
                base_url=self.base_url,
                api_key=self.api_key,
                model=self.model,
                system_prompt=system,
                user_prompt=user,
                timeout=self.timeout,
                max_tokens=self.judge_max_tokens,
                temperature=self.temperature,
                reasoning_effort=self.reasoning_effort,
                usage_sink=usage_sink,
            )
            parsed = self._parse_judge_response(obj)
            if parsed is None:
                raise LLMError("语义判分响应缺少 answered 字段")
        except Exception as exc:
            msg = str(exc)
            kind = str(getattr(exc, "kind", "") or "")
            self.counters.note_usage(usage_sink)
            self.counters.note_judge_failure()
            with _BOOKKEEPING_LOCK:
                if not self.counters.fatal_reason and (
                    kind in ("auth", "quota") or "HTTP 401" in msg or "HTTP 403" in msg
                ):
                    self.counters.fatal_reason = msg
            return None, None, msg
        self.counters.note_usage(usage_sink)
        self.counters.note_judge_success()
        if self.cache is not None and isinstance(obj, dict):
            self.cache.put(self.model, system, user, self.judge_sampling, obj)
        return parsed

    def _parse_judge_response(self, obj: Any) -> tuple[bool | None, str | None, str] | None:
        """把判分响应解析成 (answered, answer, "")；形状不合法返回 None。"""
        if not isinstance(obj, dict) or "answered" not in obj:
            return None
        answered = bool(obj.get("answered"))
        answer = "" if obj.get("answer") is None else str(obj.get("answer"))
        return (answered, answer, "")

    # ------------------------------------------------------------------
    # 任务级记账
    # ------------------------------------------------------------------
    @contextmanager
    def task_scope(self, label: str) -> Iterator[LLMCounters | None]:
        """绑定当前线程池任务的私有计数器与标签（并发回放的任务隔离）。

        作用域内 ``usage_snapshot() / usage_diff()`` 只统计本任务的调用；全局
        计数器照常累加（各任务差值相加 == 全局）。作用域结束（含异常）即解绑，
        不会串到复用同一线程的下一个任务。LLM 未启用时快照口径不变（返回 None /
        空 dict），但绑定照常建立——诊断记录仍能带上任务标签。
        """
        task_counters = LLMCounters(propagate=False, label=str(label or ""))
        token = _TASK_COUNTERS.set(task_counters)
        try:
            yield task_counters
        finally:
            _TASK_COUNTERS.reset(token)

    def _active_counters(self) -> LLMCounters:
        """当前生效的计数器：任务作用域内为任务私有计数器，否则为全局计数器。"""
        return _TASK_COUNTERS.get() or self.counters

    def usage_snapshot(self) -> dict | None:
        """任务开始前的计数器快照（LLM 模式未启用时返回 None）。

        任务作用域内取任务私有计数器（并发回放下各任务互不串扰）；作用域外取
        全局计数器（旧口径，直接调用 runtime 的既有测试不受影响）。
        """
        if not self.enabled:
            return None
        return self._active_counters().snapshot()

    def usage_diff(self, before: dict | None) -> dict:
        """任务结束后的差值 → 任务级 ``llm_usage``（未启用返回空 dict）。"""
        if not self.enabled:
            return {}
        return LLMCounters.diff(before, self._active_counters().snapshot())

    # ------------------------------------------------------------------
    # 状态与汇总
    # ------------------------------------------------------------------
    def status(self) -> str:
        """llm_status：``ran`` 或 ``skipped: <原因>``（沿用既有约定）。"""
        if self.counters.fatal_reason:
            return f"skipped: {self.counters.fatal_reason}"
        if self.skip_reason:
            return f"skipped: {self.skip_reason}"
        if not self.enabled:
            return "skipped: 未启用"
        if (
            self.counters.judge_attempts > 0
            and self.counters.judge_successes == 0
            and self.counters.judge_cache_hits == 0
        ):
            return "skipped: 语义判分全部失败"
        return "ran"

    def to_dict(self) -> dict:
        """LLM 运行时状态汇总（写入 report 顶层 ``llm`` 字段）。

        记账口径：``summary_attempts`` 为真实发起（未命中缓存）的摘要任务调用尝试数，
        缓存命中单列（``summary_cache_hits``）不计入尝试数；失败按
        ``SummaryRunnerError.kind`` 分布在 ``summary_failures_by_kind``；判分同理
        （``judge_attempts`` / ``judge_cache_hits`` / ``judge_failures``）；预算
        耗尽事件单列；用量为 prompt / completion / reasoning tokens 三本账。
        ``summary_call_diagnostics`` 为逐次调用诊断的聚合；缓存条目只带启用状态与
        命中 / 未命中 / 条目数（``root`` 经 ``display_path`` 脱敏，仓库公开，报告与
        JSON 里不出现含本机用户名的绝对路径）。
        """
        counters = self.counters
        cache_stats = self.cache.stats() if self.cache is not None else {
            "enabled": False,
            "root": "",
            "hits": 0,
            "misses": 0,
            "entries": 0,
        }
        cache_stats = dict(cache_stats)
        if cache_stats.get("root"):
            cache_stats["root"] = display_path(cache_stats.get("root"))
        return {
            "status": self.status(),
            "requested": self.requested,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "runner_kind": "HTTPSummaryRunner+cache",
            "timeout_s": self.timeout,
            "sync_timeout_s": self.sync_timeout,
            "sync_retries": self.sync_retries,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "reasoning_effort": self.reasoning_effort,
            "summary_budget": self._summary_budget.to_dict(),
            "judge_budget": self._judge_budget.to_dict(),
            "fatal_reason": counters.fatal_reason,
            "summary_attempts": counters.summary_attempts,
            "summary_successes": counters.summary_successes,
            "summary_cache_hits": counters.summary_cache_hits,
            "summary_failures": sum(counters.summary_failures_by_kind.values()),
            "summary_failures_by_kind": dict(counters.summary_failures_by_kind),
            "judge_attempts": counters.judge_attempts,
            "judge_successes": counters.judge_successes,
            "judge_cache_hits": counters.judge_cache_hits,
            "judge_failures": counters.judge_failures,
            "judge_skipped_after_fatal": counters.judge_skipped_after_fatal,
            "summary_call_diagnostics": self.diagnostics.to_dict(),
            "cache": cache_stats,
            "usage": dict(counters.usage),
        }
