"""模型响应缓存：按「模型 + system + user + 采样参数」的规范 JSON 哈希做键，文件存储。

用途（真实模型评测的成本控制）：真实模型评测重跑时只花缓存未命中的部分；报告里的命中数由
评测回放层调用 ``stats()`` 汇总（本模块只提供计数）。

约束：
- 缓存目录由环境变量 ``AUTOCONDENSE_EVAL_LLM_CACHE`` 指定；未设置或为空时不启用
  （``from_env()`` 返回 ``None``），行为退化为直连模型。
- 键只含模型名、system、user 与采样参数（temperature / max_tokens / reasoning_effort
  等 JSON 可序列化对象），**绝不包含任何密钥**；``sampling`` 里出现 api_key / token /
  authorization 类字段直接抛 ``ValueError``（防调用方误传）。
- 落盘文件也不含密钥与请求原文（只存键、模型名、采样参数与响应），路径不进仓库。
- 线程安全：计数器与写盘都在锁内；写盘走「临时文件 + ``os.replace``」原子替换，
  同键并发写互不破坏；坏文件按未命中处理，不影响主流程。
- 只缓存成功解析后的 JSON 响应（dict/list），失败响应不入缓存。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

DEFAULT_CACHE_ENV = "AUTOCONDENSE_EVAL_LLM_CACHE"

# sampling 里禁止出现的密钥类字段名（键名匹配，大小写不敏感；不含 max_tokens 等采样参数）。
_SECRET_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|secret|password|credential|authorization|auth[_-]?token|access[_-]?token|bearer)"
)


def canonical_key(model: str, system: str, user: str, sampling: Any = None) -> str:
    """计算缓存键：规范 JSON（键序固定、无空白）的 sha256 十六进制串。"""
    payload = {
        "model": str(model or ""),
        "system": str(system or ""),
        "user": str(user or ""),
        "sampling": sampling if sampling is not None else {},
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _assert_no_secret_in_sampling(sampling: Any) -> None:
    """拒绝把密钥类字段塞进 sampling：防误传，保证缓存键与缓存文件都不含密钥。"""
    if not isinstance(sampling, dict):
        return
    for key in sampling.keys():
        if _SECRET_KEY_RE.search(str(key)):
            raise ValueError(f"sampling 中不允许出现疑似密钥字段: {key!r}（密钥只经环境变量传递）")


class ResponseCache:
    """文件版模型响应缓存（线程安全，可选启用）。

    - ``root=None`` 表示不启用：``get`` 恒返回 None 并计 miss，``put`` 直接忽略；
    - ``root`` 指向目录时，每条缓存是一个 ``<sha256>.json`` 文件，内容为
      ``{"key", "model", "sampling", "created_at", "response"}``；
    - ``get`` / ``put`` 的键由 ``canonical_key`` 生成；命中/未命中计数见 ``stats()``。
    """

    def __init__(self, root: Path | str | None) -> None:
        self.root = Path(root) if root else None
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    @classmethod
    def from_env(cls, env_var: str = DEFAULT_CACHE_ENV) -> "ResponseCache | None":
        """按环境变量构造缓存实例；未设置或为空返回 None（不启用）。"""
        raw = str(os.environ.get(env_var, "") or "").strip()
        if not raw:
            return None
        return cls(raw)

    # ------------------------------------------------------------------
    # 读写
    # ------------------------------------------------------------------
    def get(self, model: str, system: str, user: str, sampling: Any = None) -> Any | None:
        """按键读取缓存；命中返回响应对象，未命中返回 None 并计 miss。"""
        _assert_no_secret_in_sampling(sampling)
        if self.root is None:
            with self._lock:
                self._misses += 1
            return None
        path = self.root / f"{canonical_key(model, system, user, sampling)}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            response = data.get("response")
        except (OSError, ValueError):
            response = None
        with self._lock:
            if response is None:
                self._misses += 1
                return None
            self._hits += 1
            return response

    def put(self, model: str, system: str, user: str, sampling: Any, response: Any) -> bool:
        """写缓存（原子替换）；不启用或响应为空时忽略，成功返回 True。"""
        _assert_no_secret_in_sampling(sampling)
        if self.root is None or response is None:
            return False
        record = {
            "key": canonical_key(model, system, user, sampling),
            "model": str(model or ""),
            "sampling": sampling if isinstance(sampling, dict) else {},
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "response": response,
        }
        blob = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2)
        with self._lock:
            try:
                self.root.mkdir(parents=True, exist_ok=True)
                path = self.root / f"{record['key']}.json"
                tmp = path.with_suffix(f".{threading.get_ident()}.{time.time_ns()}.tmp")
                tmp.write_text(blob, encoding="utf-8")
                os.replace(tmp, path)
                return True
            except OSError:
                # 缓存写失败不影响评测主流程（下次重跑只是多一次未命中）。
                return False

    # ------------------------------------------------------------------
    # 统计
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """缓存统计：启用状态、命中/未命中次数与现有条目数。"""
        with self._lock:
            hits, misses = self._hits, self._misses
        entries = 0
        if self.root is not None:
            try:
                entries = sum(1 for p in self.root.glob("*.json") if not p.name.endswith(".tmp"))
            except OSError:
                entries = 0
        return {
            "enabled": self.root is not None,
            "root": str(self.root) if self.root is not None else "",
            "hits": hits,
            "misses": misses,
            "entries": entries,
        }
