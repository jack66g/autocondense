"""本地存储（全部落在 store_dir 下，不写别处）。

目录结构::

    store_dir/
      sessions/
        <safe_session_id>/
          facts.jsonl         # 事实层：全量规范化消息，只追加、永不缩短、幂等
          session.json        # 会话元信息
          segments.json       # 段运行态：收尾状态、last_touched_turn、处理标记
          blob.json           # 会话级摘要块（条目 + covered_seg_ids，“已并入”唯一真相）
          summary_job.json    # 待执行摘要任务（同一时刻最多一条活动任务）
          constraints.json    # 常驻约束块（append-only 条目，作废只打标记）
          state.json          # 工作状态 + 版本历史 + 已展示版本
          index.json          # seg_id → 段索引（实体/关键词/文件/函数/轮次）
          last_view.json      # 上一次视图计划（规范化消息、meta、覆盖到的事实序号）
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .formats import (
    fold_delta_message,
    identity_blocks,
    merge_compatible,
    messages_identical,
)
from .state import default_state


def default_blob() -> dict:
    """返回空的摘要块结构（blob.json 的默认文档）。

    ``written_seg_ids``（已写集合，docs/架构与逻辑.md §2.4）：模型或规则回填已经为该段写出了条目
    或事实的段号，只增不减，与 ``covered_seg_ids``（已收起）分开存。
    """
    return {
        "version": 0,
        "items": [],
        "covered_seg_ids": [],
        "written_seg_ids": [],
        "updated_turn": 0,
    }



def _merged_run_extent(existing: list[dict], start: int, current: dict) -> tuple[int, int]:
    """合并感知对齐的游标推进：从 ``existing[start]`` 起连续多条“同身份头”消息，
    其内容块依次拼接成 ``current`` 的内容块前缀时，返回（消耗条数, 覆盖块数）。

    拼接结果正好等于 ``current`` 的全部块 → 这组旧事实合起来就是宿主的同一条
    消息（Responses 折叠增补的历史版本）；拼接在半途接不上 → 返回已覆盖部分
    （调用方据此追加差量消息）；第一条就接不上 → (0, 0)。
    """
    target = identity_blocks(current)
    covered = 0
    count = 0
    while start + count < len(existing):
        msg = existing[start + count]
        if not merge_compatible(msg, current):
            break
        blocks = identity_blocks(msg)
        if covered + len(blocks) > len(target):
            break
        if target[covered : covered + len(blocks)] != blocks:
            break
        covered += len(blocks)
        count += 1
        if covered == len(target):
            break
    return count, covered


def _plan_facts_append(existing: list[dict], incoming: list[dict]) -> tuple[list[dict], int, bool]:
    """合并感知对齐：计算应追加进事实层的新事实。

    返回（新事实列表, 对齐停止位置 j, 是否普通前缀失配）。

    - 逐条身份比对；失配处若 existing 里连续多条同身份头消息的块拼接等于
      ``incoming[j]`` 的块（Responses 折叠增补的历史版本），视为同一条宿主消息
      并继续对齐；
    - 拼接是其严格前缀（宿主把那条消息加长了）→ 只追加一条差量消息（同角色、
      content 为未覆盖的新块），随后照常追加 ``incoming[j+1:]``。差量与正常
      折叠都不算前缀失配；
    - existing 全部对齐完毕而 incoming 还有剩余 → 尾部都是新消息，照常追加；
    - 中途无法对齐（宿主改写历史）→ 维持原策略：incoming 比事实层长才追加
      ``incoming[j:]``，否则不动事实层（永不缩短），并记为普通前缀失配。
    """
    i = j = 0
    delta_from: int | None = None
    while j < len(incoming):
        inc = incoming[j]
        if i < len(existing) and messages_identical(existing[i], inc):
            i += 1
            j += 1
            continue
        if i < len(existing):
            count, covered = _merged_run_extent(existing, i, inc)
            if count > 0:
                if covered >= len(identity_blocks(inc)):
                    i += count
                    j += 1
                    continue
                # 严格前缀：宿主把这条折叠消息继续加长了 → 差量点
                delta_from = covered
                break
        break
    if j == len(incoming):
        return [], j, False
    if delta_from is not None:
        return [fold_delta_message(incoming[j], delta_from)] + list(incoming[j + 1 :]), j, False
    if i == len(existing):
        # 事实层已全部对齐，剩余的都是宿主新追加的消息
        return list(incoming[j:]), j, False
    if len(incoming) > len(existing):
        return list(incoming[j:]), j, True
    return [], j, True


def _safe_session_dir_name(session_id: str) -> str:
    raw = str(session_id)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", raw) or "_"
    if safe != raw:
        digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]
        safe = f"{safe}-{digest}"
    return safe


class SessionStore:
    """单个会话的本地存储封装。"""

    def __init__(self, store_dir: str | os.PathLike, session_id: str) -> None:
        self.store_dir = Path(store_dir)
        self.session_id = str(session_id)
        self.root = self.store_dir / "sessions" / _safe_session_dir_name(self.session_id)
        self.root.mkdir(parents=True, exist_ok=True)
        # 最近一次读取的诊断信息（含文件名、行号、原因）；没有问题时为空字符串。
        # 半截 JSON 行、坏掉的派生 JSON 等一律跳过/回退默认值并记录在这里，
        # 保证任何一步失败（含进程中断）后下一次读取仍可用（docs/架构与逻辑.md §1 底线）。
        self.last_read_error: str = ""

    # -- 基础文件读写 ------------------------------------------------------
    def path(self, name: str) -> Path:
        return self.root / name

    def _record_read_error(self, message: str) -> None:
        self.last_read_error = message

    def _read_json(self, name: str, default: Any) -> Any:
        p = self.path(name)
        self.last_read_error = ""
        if not p.exists():
            return copy.deepcopy(default)
        try:
            # errors="replace"：进程中断可能留下撕裂的多字节字符，坏字节不影响解析
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            self._record_read_error(f"{p.name} 读取失败，已回退默认值：{exc}")
            return copy.deepcopy(default)
        if not text.strip():
            return copy.deepcopy(default)
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            self._record_read_error(
                f"{p.name} 解析失败（第{exc.lineno}行 第{exc.colno}列：{exc.msg}），已回退默认值"
            )
            return copy.deepcopy(default)

    def _write_json(self, name: str, obj: Any) -> None:
        p = self.path(name)
        tmp = self.path(name + ".tmp")
        payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        # 临时文件先 flush + fsync 再原子替换：断电/中断时不丢最后一次写，
        # os.replace 在 Windows 上覆盖已存在目标同样可靠
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)

    # -- 事实层 ------------------------------------------------------------
    def read_facts(self) -> list[dict]:
        """读取全部事实消息；解析失败的行跳过并计数，诊断记在 ``last_read_error``。

        半截行（进程写到一半被杀）本来就不是合法消息，跳过不影响
        「事实永不缩短」——文件内容不会被本方法改动。
        """
        p = self.path("facts.jsonl")
        self.last_read_error = ""
        if not p.exists():
            return []
        out: list[dict] = []
        errors: list[str] = []
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    errors.append(f"{p.name} 第{lineno}行解析失败已跳过（第{exc.colno}列：{exc.msg}）")
        if errors:
            shown = errors[:10]
            more = f"；另有{len(errors) - len(shown)}行同类问题未一一列出" if len(errors) > len(shown) else ""
            self._record_read_error("; ".join(shown) + more)
        return out

    def append_facts(self, new_items: list[dict]) -> int:
        """只追加新的事实消息到 JSONL，不重读旧文件。返回追加条数。"""
        if not new_items:
            return 0
        p = self.path("facts.jsonl")
        with p.open("a", encoding="utf-8", newline="\n") as fh:
            for msg in new_items:
                fh.write(json.dumps(msg, ensure_ascii=False, separators=(",", ":")) + "\n")
        return len(new_items)

    def ingest_facts(self, canonical_messages: list[dict], info: dict | None = None) -> tuple[list[dict], int]:
        """把宿主的全量规范化消息并入事实层，返回（全量事实, 本次新增条数）。

        幂等：同一批消息重复传入不重复写；永不缩短；只追加。
        消息比较统一走身份比较（忽略 ``responses_item`` 等纯透传键，
        见 ``formats.canonical_prefix_length``）。Responses 格式的折叠增补
        （宿主新追加的 assistant item 被规范化折叠进同位置消息）按合并感知
        对齐处理：只追加差量消息，不算前缀失配（见 ``_plan_facts_append``）。

        ``info``：可选的诊断输出参数。检测到普通前缀失配（宿主改写历史且无法
        合并对齐）时，写入 ``{"status": "prefix_mismatch", "first_diff_seq": j,
        "incoming": n, "existing": m}``；正常时不改动该 dict。

        事实层文件里的半截/坏行（进程中断残留）在读取时跳过并记入
        ``self.last_read_error``，不会让并入流程崩溃。
        """
        existing = self.read_facts()
        incoming = list(canonical_messages or [])
        new_items, stop_at, mismatch = _plan_facts_append(existing, incoming)
        if mismatch and info is not None:
            info.setdefault(
                "prefix_mismatch",
                {"status": "prefix_mismatch", "first_diff_seq": stop_at, "incoming": len(incoming), "existing": len(existing)},
            )
        appended = self.append_facts(new_items)
        if new_items:
            existing = existing + [copy.deepcopy(m) for m in new_items]
        return existing, appended

    # -- 会话元信息 --------------------------------------------------------
    def load_session(self) -> dict:
        return self._read_json("session.json", {"session_id": self.session_id})

    def save_session(self, data: dict) -> None:
        data = dict(data)
        data["session_id"] = self.session_id
        self._write_json("session.json", data)

    # -- 段状态 ------------------------------------------------------------
    def load_segments(self) -> dict:
        return self._read_json("segments.json", {})

    def save_segments(self, data: dict) -> None:
        self._write_json("segments.json", data)

    # -- 会话级摘要块 ------------------------------------------------------
    def load_blob(self) -> dict:
        """读取会话级摘要块；不存在时返回空结构。旧格式文件容错补齐 ``written_seg_ids``。"""
        blob = self._read_json("blob.json", None)
        if not isinstance(blob, dict):
            return default_blob()
        blob.setdefault("version", 0)
        blob.setdefault("items", [])
        blob.setdefault("covered_seg_ids", [])
        if not isinstance(blob.get("written_seg_ids"), list):
            # v1.0 旧格式没有已写集合：已收起的段必然已写过，按 covered 初始化
            blob["written_seg_ids"] = [str(x) for x in (blob.get("covered_seg_ids") or [])]
        blob.setdefault("updated_turn", 0)
        return blob

    def save_blob(self, data: dict) -> None:
        self._write_json("blob.json", data)

    # -- 摘要任务 ----------------------------------------------------------
    def load_summary_job(self) -> dict | None:
        """读取当前摘要任务；不存在时返回 None。"""
        job = self._read_json("summary_job.json", None)
        return job if isinstance(job, dict) and job else None

    def save_summary_job(self, data: dict | None) -> None:
        """写入摘要任务；传 None 表示无任务（写空文档）。"""
        self._write_json("summary_job.json", data or {})

    # -- 常驻约束 ----------------------------------------------------------
    def load_constraints(self) -> dict:
        return self._read_json("constraints.json", {"next_id": 1, "items": []})

    def save_constraints(self, data: dict) -> None:
        self._write_json("constraints.json", data)

    # -- 工作状态 ----------------------------------------------------------
    def load_state(self) -> dict:
        default = {
            "current": default_state(),
            "version": 0,
            "history": [],
            "shown_version": 0,
        }
        return self._read_json("state.json", default)

    def save_state(self, data: dict) -> None:
        self._write_json("state.json", data)

    # -- 索引 --------------------------------------------------------------
    def load_index(self) -> dict:
        return self._read_json("index.json", {"segments": {}})

    def save_index(self, data: dict) -> None:
        self._write_json("index.json", data)

    # -- 上一次视图 --------------------------------------------------------
    def load_last_view(self) -> dict | None:
        """读取上一次视图；文件缺失或损坏时返回 None（诊断记在 ``last_read_error``）。"""
        prev = self._read_json("last_view.json", None)
        return prev if isinstance(prev, dict) else None

    def save_last_view(self, data: dict) -> None:
        self._write_json("last_view.json", data)

