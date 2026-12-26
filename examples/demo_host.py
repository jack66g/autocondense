"""最小宿主示例：v1.1.0 摘要契约（离线规则模式 / 接模型模式）。

离线部分故意把会话体量推到预算的 2~3 倍，让读者亲眼看到压缩发生：
每轮打印视图 token 与预算的关系；到软水位后 ``before_turn`` 按规则并入
（docs/架构与逻辑.md §9，零模型调用、完全确定），并演示用
``context_recall`` 把已并入段里的具体取值取回来。

宿主的 3 个调用点（docs/架构与逻辑.md §10）：

1. ``before_turn``：构造模型上下文视图。硬水位且任务未写完时，引擎会用传入的
   ``summary_runner`` 同步调一次模型当场写、当场收（其余情况零模型调用）。
2. ``after_turn``：收尾判定、约束、状态增量、索引；到软水位且配了
   ``summary_runner`` 时返回 ``summary_job``（或用 ``take_summary_job`` 取）。
3. ``submit_summary_result``：宿主后台执行任务后交回结果；失败时传
   ``error=``，引擎按 §8 兜底（规则并入 + 待模型重写），上下文不会废。

密钥只从环境变量读（本示例读 ``AUTOCONDENSE_EVAL_API_KEY``），不写进任何文件。
全程不联网、确定性、不依赖 eval/ 夹具。
"""
import json
import os
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from autocondense import CondenseEngine, Config  # noqa: E402
from autocondense.summary_job import HTTPSummaryRunner  # noqa: E402


def make_tool_result(i: int) -> str:
    """一段确定性的「检查日志」工具输出（每轮约 500 token 的陈旧原文素材）。"""
    port = 8000 + i
    lines = [
        f"[check] host=10.0.0.{i} port={port} -> 连接成功，耗时 {10 + i}ms",
        f"[config] src/m{i}.py 第 42 行: BIND_PORT = {port}  # 与期望端口 {port} 一致",
        f"[log] out_{i}.log 共 {120 + i * 7} 行，其中 WARN {i} 条、ERROR 0 条",
        f"[deps] 依赖扫描: flask==2.3.{i % 9} requests==2.31.0 redis==5.0.{i % 3}",
        f"[trace] BUG_{i} 复现路径: build_{i} -> stage_{i} -> verify_{i}，全部通过",
        f"[disk] /data 分区使用率 {60 + i}%，inode 剩余 {900000 - i * 100}",
        f"[fix] BUG_{i} 已修复：超时阈值从 30s 调整为 {30 + i}s，并补回端口 {port} 健康检查",
        f"[done] 检查完成：src/m{i}.py 端口 {port} 无异常，out_{i}.log 已写盘",
    ]
    return "\n".join(lines * 4)  # 重复 4 遍模拟真实的长日志输出


def fmt_ids(ids: list) -> str:
    """把本轮收起的段号打印得更紧凑（连续段折叠成区间）。"""
    if not ids:
        return "-"
    if len(ids) > 3:
        return f"{ids[0]}..{ids[-1]}({len(ids)}段)"
    return ",".join(ids)


def run_offline_mode():
    """离线模式（不配模型）：会话体量推到预算的 3~4 倍，到软水位由规则在 before_turn 并入。"""
    cfg = Config(usable_tokens=3500, reserve_tokens=500)
    budget = cfg.usable_budget()
    print(f"[离线规则模式] 预算 {budget} token，未配置模型，压缩全部由规则完成（docs §9），行为确定")
    store_dir = tempfile.mkdtemp(prefix="autocondense-demo-offline-")
    try:
        engine = CondenseEngine(store_dir, cfg)
        sid = "demo-offline"
        messages = []
        folded_all: set = set()
        fold_events = 0
        view = None
        for i in range(1, 19):
            prompt = f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。"
            messages.append({"role": "user", "content": prompt})
            # ① 构造模型请求：view.messages 代替原始历史；到软水位引擎按规则并入（§9）
            view = engine.before_turn(sid, prompt, messages, fmt=cfg.api_format)
            meta = view.meta
            summary = meta.get("summary", {})
            folded = [str(s) for s in summary.get("folded_seg_ids") or []]
            folded_all.update(folded)
            fold_events += 1 if folded else 0
            # 一轮的真实工作：工具调用 + 工具结果 + 完成汇报
            messages.append({
                "role": "assistant", "content": "",
                "tool_calls": [{
                    "id": f"call_{i:02d}", "type": "function",
                    "function": {"name": "check_service",
                                 "arguments": json.dumps({"host": f"10.0.0.{i}", "port": 8000 + i})},
                }],
            })
            messages.append({"role": "tool", "tool_call_id": f"call_{i:02d}",
                             "content": make_tool_result(i)})
            messages.append({"role": "assistant", "content":
                             f"第{i}轮完成：src/m{i}.py 端口 {8000 + i} 检查无误，BUG_{i} 已修复，报告见 out_{i}.log。"})
            # ② 一轮结束后：收尾判定 / 约束 / 状态增量 / 索引；离线模式不产生摘要任务
            engine.after_turn(sid, messages, fmt=cfg.api_format)
            tokens = int(meta.get("token_estimate", 0))
            print(f"轮 {i:2d} | 视图 {tokens:5d} / 预算 {budget} ({tokens * 100 // budget:3d}%)"
                  f" | 并入 {fmt_ids(folded)}"
                  f" | 摘要条目 {summary.get('rule_item_count', 0)}")
        # 压缩后的视图长什么样：摘要块与索引行各取一行样例
        blob_line = index_line = ""
        for m in (view.messages if view else []):
            text = str(m.get("content", ""))
            if text.startswith("【会话摘要】") and not blob_line:
                blob_line = next((ln for ln in text.splitlines() if ln.startswith("- ")), "")
            if text.startswith("【索引】") and not index_line:
                index_line = next((ln for ln in text.splitlines() if ln.startswith("- s")), "")
        print(f"结果 | 并入事件 {fold_events} 次，收起段 {len(folded_all)} 个")
        print(f"摘要块样例 | {blob_line[:70]}")
        print(f"索引行样例 | {index_line[:70]}")
        # ③ 回取工具：从已并入段里把具体取值（第 1 轮的端口）取回来
        hits = engine.context_recall(sid, "端口 8001", top_k=3)
        hit = next((h for h in hits if str(h.get("seg_id")) in folded_all), hits[0] if hits else None)
        if hit:
            snippet = str(hit.get("text", ""))
            pos = snippet.find("8001")
            snippet = snippet[max(0, pos - 30): pos + 40] if pos >= 0 else snippet[:70]
            print(f"回取 | seg={hit.get('seg_id')}（已并入={str(hit.get('seg_id')) in folded_all}）"
                  f" turn={hit.get('turn')} score={float(hit.get('score', 0)):.2f}")
            print(f"回取片段 | …{snippet}…")
        else:
            print("回取 | 无命中（不应发生）")
    finally:
        shutil.rmtree(store_dir, ignore_errors=True)


def run_model_mode():
    """接模型模式：取任务 → 执行 → 交结果；硬水位由 before_turn 同步回调。"""
    api_key = os.environ.get("AUTOCONDENSE_EVAL_API_KEY", "")
    if not api_key:
        print("[模型] 未设置 AUTOCONDENSE_EVAL_API_KEY，跳过接模型示例（离线部分不受影响）")
        return
    cfg = Config(usable_tokens=8000, reserve_tokens=1000)
    runner = HTTPSummaryRunner(
        "https://open.bigmodel.cn/api/coding/paas/v4",
        api_key,
        "glm-5.3-flash",
        timeout=120,
        max_tokens=8192,
        extra_body={"reasoning_effort": "low"},  # 不发送 thinking（该模型强制思考）
    )
    store_dir = tempfile.mkdtemp(prefix="autocondense-demo-llm-")
    try:
        engine = CondenseEngine(store_dir, cfg, summary_runner=runner)
        sid = "demo-llm"
        messages = []
        for i in range(1, 26):
            prompt = f"第{i}轮：请检查 src/m{i}.py 的端口 {8000 + i}，输出 out_{i}.log，修复 BUG_{i}。"
            messages.append({"role": "user", "content": prompt})
            # ① before_turn：硬水位且任务未写完时引擎用它同步调一次模型（可传，也可不传走规则）
            view = engine.before_turn(sid, prompt, messages, fmt=cfg.api_format, summary_runner=runner)
            summary = view.meta.get("summary", {})
            if summary.get("sync_call"):
                print(f"[模型] 轮 {i}: 硬水位同步调用已发生，fallback_reason={summary.get('fallback_reason')!r}")
            messages.append({"role": "assistant", "content": f"第{i}轮完成：src/m{i}.py 端口 {8000 + i} 检查无误，BUG_{i} 已修复。"})
            # ② after_turn：到软水位返回 summary_job
            result = engine.after_turn(sid, messages, fmt=cfg.api_format)
            job = result.get("summary_job") or engine.take_summary_job(sid)
            # ③ 宿主后台执行：job["request"]["system"] / job["request"]["user"] 可直接发送；
            #    HTTPSummaryRunner 接收任务 dict、返回解析后的 dict；失败抛 SummaryRunnerError
            while job is not None:
                print(f"[模型] 轮 {i}: 执行摘要任务 {job['job_id']} 批 {job['batch']['index'] + 1}/{job['batch']['total']}，段 {job['context']['seg_ids']}")
                try:
                    answer = runner(job)
                    submit = engine.submit_summary_result(sid, job["job_id"], answer)
                except Exception as exc:  # noqa: BLE001 - 失败交回引擎按 docs/架构与逻辑.md §8 兜底
                    submit = engine.submit_summary_result(sid, job["job_id"], None, error=str(exc))
                print(f"[模型]   提交结果: {json.dumps(submit, ensure_ascii=False)[:160]}")
                # state == "pending" 表示还有后续批（或失败批次已对半拆开等待重试）
                job = engine.take_summary_job(sid) if submit["state"] == "pending" else None
            if summary.get("fallback_reason"):
                print(f"[模型] 轮 {i}: 模型不可用（{summary['fallback_reason']}），后续全走规则")
        print("[模型] runner 用量:", runner.usage)
    finally:
        shutil.rmtree(store_dir, ignore_errors=True)


def main():
    run_offline_mode()
    run_model_mode()


if __name__ == "__main__":
    main()
