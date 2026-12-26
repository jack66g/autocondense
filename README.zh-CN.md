# autocondense

**直接改写发给模型的上下文——一个直接作用于上下文的压缩引擎。**

`v1.1.0` · Python 3.10+ · 零运行时依赖（纯标准库） · Apache-2.0

[English](README.md) | 中文

## 是什么

autocondense 位于宿主与模型之间。每轮它都会产出**视图**：一份要发给模型的消息列表。宿主发送 `View.messages`，而不是原始历史。

v1.1 的摘要流程一句话：**算法决定压什么，模型按算法来压，规则做不用写的部分和兜底。**

- **直接产视图。** `before_turn()` 返回的 `View.messages` 已经按宿主消息格式（`openai`、`anthropic`、`gemini` 或 `openai_responses`）组装好，直接替代原始历史发给模型。
- **独立。** 纯 Python 标准库，无 MCP 服务、无 hooks、无宿主专用插件；只要宿主能调用几个函数即可接入。
- **一块会话级摘要，一次大调用。** 被压缩的内容存在一个会话级摘要块里，内部按条目存（为了逐条判去留）、渲染成一块。一次压缩对应一次大的模型调用——不是每个收尾段 4 次小调用。没到软水位（0.7）时模型调用为**零**；任务节流把小调用攒成大调用。
- **三种场景，同一个压缩计划。** 新一轮提示词、用户打断未完成任务、自主长跑撞到阈值，三种场景走同一个 `plan_compression` 函数，区别只在有效查询（当前提示词 / 提示词与活跃任务融合 / 任务板与工作状态构造的虚拟提示词）。
- **懒触发 + 联合重写。** 到软水位时算法提名陈旧条目、标出受保护项；模型逐条裁定（`keep` / `superseded` / `dropped`）；算法验收（覆盖检查、去重、事实逐字校验、体积上限）。模型没碰的条目由引擎原样保留。
- **提示词优先于水位。** 水位（软 0.7 / 硬 0.9）决定「压不压」；当前提示词决定「留什么」。当前用户提示词永不压缩、恒在视图末尾。原文尾部窗口按剩余预算计算（最少保 `tail_min_turns=2` 轮），不是固定轮数。提示词相关的段在预算放得下时可以回原文——任务恢复（「继续刚才的任务」）零模型调用就能把细节找回来。
- **模型只压一半也弄不废上下文。** 瞬时错误指数退避重试；鉴权失败记「模型不可用」、本会话转规则；截断或非法输出对半拆批重试到单段；只覆盖一部分的结果用规则条目补上并标记待重写，不整批作废；写一半崩溃后从摘要块文件恢复。任何失败之后，下一次 `before_turn` 仍返回合法视图且不超硬水位。
- **默认离线。** 不配 `summary_runner` 时引擎绝不调模型：同样输入永远得到同样输出，确定性。到软水位后由 `before_turn` 按规则并入。
- **打断与恢复卡。** 传入 `task_board` 时，新提示词会被识别为 `continue` / `new_task` / `redirect` / `pause` / `cancel` / `resume`；暂停/取消的任务保留在 `【暂停任务】` 恢复卡中，含目标、进度、下一步、关键文件、已记录取值与可回取段指针。不传 `task_board` 时这些机制完全不启用。
- **模型预置与兼容。** `Config.from_model()` 按 18 个预置档匹配（GPT、Claude、Gemini、Grok、DeepSeek、Qwen、Kimi、GLM、豆包、MiniMax 等），自动填充窗口预算、CJK/ASCII token 系数、`api_format` 与推理块回传要求；未知模型回退 `generic`。
- **路径感知匹配。** 实体按路径匹配：不同目录下的同名文件不算同一实体；裸文件名仍可回指带目录的路径（`app.py` ↔ `src/app.py`）。
- **原文存档 + 回取。** 完整对话只追加地保存在 `facts.jsonl`。`context_recall()`（BM25 字面检索）和 `context_open_segment()` 可取回准确原文；`recall_tool_specs()` 返回两个工具 schema，供宿主注册给模型。逐出不等于删除。

## 工作方式

```
宿主消息（只追加的事实）
        │
        │ ① before_turn(...) —— 至多一次同步模型调用，只在硬水位时
        ▼
  摄入事实 → 切段 → 有效查询 → 压缩计划 → 装配
        │
        ├─ 约束与事实块（只渲染已收起段的条目）
        ├─ 摘要块（会话级整块）
        ├─ 索引行 + 用户原话墓碑行
        ├─ 原文尾部（预算窗口）+ 提示词相关段
        └─ 当前用户提示词
        │
        ▼
  View.messages  ──► 发给模型
        │
        │ ② after_turn(...) —— 软水位时准备摘要任务；不并入
        ▼
  收尾判定 → 节流的摘要任务 → 约束/事实 → 状态增量 → 索引
        │
        │ ③ 宿主在后台执行任务
        ▼
  take_summary_job → 你的模型调用 → submit_summary_result（或 error）
        │
        │ 回取工具
        ▼
  context_recall / context_open_segment ──► facts.jsonl 存档
```

保留级别：**L0** 原文、**L3** 已并入摘要块（显示索引行）、**L4** 已并入且因行数上限不显示索引行。没有中间的「归档」档：一个段要么在视图里是原文，要么已在摘要块里。

## 文档导航

- [`docs/架构与逻辑.md`](docs/架构与逻辑.md) —— 架构、压缩计划、摘要块模型、一次大调用契约、联合重写、鲁棒性表与完整接入契约。
- [`docs/改动记录.md`](docs/改动记录.md) —— 改动清单，含 v1.1 破坏性变更。
- [`docs/压缩效果评测报告.md`](docs/压缩效果评测报告.md) —— 压缩效果评测报告。
- [`docs/实验报告-算法模型联合压缩.md`](docs/实验报告-算法模型联合压缩.md) —— 算法 + 模型联合压缩实验报告。
- [`eval/README.md`](eval/README.md) —— 回放评测架：策略、夹具、指标、缓存。

## 快速开始

要求：Python 3.10+，无运行时依赖。

```bash
pip install -e .
# 或者不安装，直接：
PYTHONPATH=. python examples/demo_host.py
```

### 离线规则模式（完全不配模型）

不配 `summary_runner` 时引擎绝不调模型，完全确定：

```python
from autocondense import CondenseEngine, Config

cfg = Config.from_model("claude-sonnet-5.6")   # 或 Config() 用默认预算
engine = CondenseEngine("./autocondense-data", cfg)          # summary_runner 默认 None
fmt = cfg.api_format or "openai"

tools = engine.recall_tool_specs()  # 注册 context_recall / context_open_segment 到宿主工具系统

messages = [{"role": "user", "content": "检查 src/app.py；必须使用 pnpm。"}]
prompt = messages[-1]["content"]

# 1) 用户提交提示词后、构造模型请求前
view = engine.before_turn("session-1", prompt, messages, fmt=fmt)
# 把 view.messages 发给模型——不是原始 messages

# ……宿主把模型回复和工具结果追加到 messages……
# 2) 一轮结束后：收尾与记账；过了软水位会准备摘要任务
result = engine.after_turn("session-1", messages, fmt=fmt)
# 离线模式：result["summary_job"] 恒为 None；规则并入发生在 before_turn 内

# 3) 可选：轮内上下文即将溢出时
view = engine.squeeze("session-1", view, context_tokens=..., budget_tokens=cfg.usable_budget())
```

### 接模型的宿主契约（一次大调用）

要让模型写摘要，实现 runner 协议——一个可调用对象，入参是任务 dict（含 `request`），返回解析后的响应 dict：

```python
import os
from autocondense import HTTPSummaryRunner, SummaryRunnerError

# 内置 runner：标准库 urllib 直连 OpenAI 兼容 Chat Completions。
# API 密钥只从环境变量来，不进代码或文件。
runner = HTTPSummaryRunner(
    base_url="https://api.example.com/v1",
    api_key=os.environ["AUTOCONDENSE_EVAL_API_KEY"],
    model="glm-5.3-flash",
    timeout=120.0,
    max_tokens=8192,
    extra_body={"reasoning_effort": "low"},  # 对强制思考的模型控成本
    retries=2,
)

engine = CondenseEngine("./autocondense-data", cfg, summary_runner=runner)

# 每轮：
result = engine.after_turn(sid, messages, task_board=board, fmt=fmt)
job = result.get("summary_job")            # 或 engine.take_summary_job(sid)
if job:                                     # 后台执行，可串行可并发
    try:
        answer = runner(job)                # 或自己对 job["request"]["system"/"user"] 发调用
        engine.submit_summary_result(sid, job["job_id"], answer)
    except SummaryRunnerError as exc:
        engine.submit_summary_result(sid, job["job_id"], None, error=str(exc))

# before_turn 至多同步调一次 runner——只在硬水位且任务未完成时；
# 需要显式传入（不传则走规则）：
view = engine.before_turn(sid, prompt, messages, task_board=board, usage=usage, fmt=fmt,
                          summary_runner=runner)
```

Runner 协议：可调用，入参是任务 `dict`（含 `request`），返回解析后的 `dict`；失败时抛异常或返回 `None`。`SummaryRunnerError(kind=...)` 区分 `timeout` / `http` / `auth` / `quota` / `truncated` / `parse` / `bad_response`；`auth` 与 `quota` 会让本会话记为「模型不可用」（之后全走规则、不再发请求——后台任务与硬水位同步调用任何路径都一致）。内置 `HTTPSummaryRunner` 把 HTTP 429 限流（智谱错误码 1302 / 1305）、5xx 与网络错误当作瞬时错误、按指数退避重试；只有 401/403 与欠费 / 用量上限 / 套餐类错误码（1113、1308–1311、1313–1321）才把模型记为不可用。大任务会分批（`summary_batch_max_tokens`）；任务保持 `pending` 期间继续调 `take_summary_job` 取下一批。

引擎自己不发请求、也不配置模型：摘要用什么模型完全由宿主决定。默认用宿主自己的主模型执行摘要任务；想省钱时给 `summary_runner` 换一个便宜模型——例如 `HTTPSummaryRunner(..., model="...")`，任务契约与模型无关。

宿主约定：

1. 原始消息只追加，不删改。
2. 发给模型的是 `view.messages`，不是原始历史。
3. 宿主支持工具时注册回取工具；做不到时设 `Config(has_recall_tool=False)`。

## 公开 API

| 符号 | 说明 |
|---|---|
| `CondenseEngine(store_dir, config=None, summary_runner=None)` | 主引擎。`summary_runner` 是执行摘要任务的可调用对象；`None` 表示完全离线的规则模式。 |
| `Config` | 包含全部阈值的数据类。`Config.from_model(model, **overrides)` 填充 `preset`、`api_format`、预算、token 系数与 `reasoning_passback`；未知模型回退 `generic`。 |
| `View` | 数据类，含 `messages`（发给模型的载荷）与 `meta`（统计/策略信息）。 |
| `estimate_tokens(text, cjk=None, ascii=None)` | token 估算；默认 CJK×1.0 + 其他×0.25，向上取整。 |
| `HTTPSummaryRunner` | 内置 runner（`autocondense.summary_job`，也随包根导出）：标准库 `urllib` 直连 OpenAI 兼容 Chat Completions，检测 `finish_reason == "length"`，把用量累计到 `runner.usage`。 |
| `SummaryRunnerError` | runner 失败异常，`kind`：`timeout` / `http` / `auth` / `quota` / `truncated` / `parse` / `bad_response`。定义在 `autocondense.summarize`，随包根导出。 |
| `recall_tool_specs()` | 模块级辅助函数，返回两个回取工具 schema（与 `engine.recall_tool_specs()` 相同）。 |

### 引擎方法

| 方法 | 签名 | 返回/行为 |
|---|---|---|
| `before_turn` | `before_turn(session_id, prompt, messages, task_board=None, usage=None, fmt="openai", summary_runner=None)` | `View`。摄入追加事实并执行压缩计划的并入部分。至多调一次模型——硬水位且任务未完成时经 `summary_runner` 同步调；不传则走规则。若提供 `usage["context_tokens"]`，水位优先用它。 |
| `after_turn` | `after_turn(session_id, messages, task_board=None, fmt="openai")` | `dict`，含 `summary_job`（准备了任务时）、`folded`、`closed`、`constraints_added`、`state_version`、`turn`、`seg_id`。软水位时只准备、不并入。 |
| `take_summary_job` | `take_summary_job(session_id)` | 当前任务描述（本批的 `request`），没有则 `None`。任务保持 `pending` 期间再调用取下一批。取之前先做崩溃恢复检查（`blob.json` 已写而任务状态没写时，按已写集合重建剩余批次）。 |
| `submit_summary_result` | `submit_summary_result(session_id, job_id, result=None, error="")` | 交回当前批的解析响应 `dict`，失败传 `None` + `error`。按 `job_id` 幂等；过时结果丢弃并按当前摘要块版本重建任务。返回记账 `dict`：`state`（`done` / `pending` / `failed` / `ignored` / `unavailable`）、`reason`（失败类别）、`batch_index`、`batch_total`、`partial`、`written_seg_ids`、`uncovered_seg_ids`、`issues`。 |
| `squeeze` | `squeeze(session_id, view, context_tokens, budget_tokens)` | `View`。需要时用可见指针掩蔽旧工具结果；不满足条件时返回原视图。 |
| `context_recall` | `context_recall(session_id, query, top_k=5)` | `list[dict]`，每项 `{"seg_id", "turn", "text", "score"}`；在只追加存档上做 BM25 检索。 |
| `context_open_segment` | `context_open_segment(session_id, seg_id)` | `str`：返回指定段全文（所有消息单元）。 |
| `recall_tool_specs` | `recall_tool_specs()` | `list[dict]`：`context_recall` 与 `context_open_segment` 的 OpenAI function-calling 风格 schema。 |

### 三种场景

| 场景 | 有效查询 | 发生什么 |
|---|---|---|
| A. 新提示词，上一轮任务已完成 | 当前提示词 | 按提示词算关联度；相关的段留原文，其余到水位后并入摘要 |
| B. 用户打断未完成的任务 | 提示词 + 任务板活跃任务，**融合成一条查询** | 识别任务事件（改向、暂停、新任务、取消、恢复）；被打断的任务进恢复卡；融合后的查询驱动同一套算法 |
| C. 任务没跑完就到阈值（自主长跑） | 任务板 + 工作状态构造的**虚拟提示词** | 没有新提示词；按里程碑切子段；算法按虚拟提示词定压什么 |

### `View.meta` 字段

| 字段 | 类型 | 含义 |
|---|---|---|
| `compression_event` | `bool` | 本轮是否触发压缩事件。 |
| `prompt_class` | `str` | 保留策略使用的提示词分类（`continue`、`backref`、`new_topic`）。 |
| `token_estimate` | `int` | 当前视图的估算 token。 |
| `history_tokens` | `int` | 全量事实层的估算 token。 |
| `levels` | `dict[str, str]` | `seg_id → L0/L3/L4`，按 key 排序。 |
| `summary` | `dict` | `blob_version`、`blob_source`（`llm` / `rule` / `mixed`）、`folded_seg_ids`（本轮实际收起的段）、`reactivated_seg_ids`（本轮回原文的段）、`pending_job`、`sync_call`、`fallback_reason`、`scene`（A / B / C）、`rule_item_count`、`partial`。`sync_call` 表示本轮**发起过**硬水位同步调用——发起即为真，成功、失败都算（失败时用户同样等了这一次）。`fallback_reason` 为 `""` 表示模型成功；否则为失败类别（`auth` / `quota` / `timeout` / `http` / `truncated` / `parse` / `bad_response` / `empty_coverage`），或 `no_runner` / `no_candidates` / `insufficient_after_sync`（同步调用发生但剩余未写段由规则并入）。会话里还有「待模型重写」的段时 `partial` 为 `true`。 |
| `prefix_stable` | `bool` | 本轮是否为增量追加。 |
| `fmt` | `str` | 本轮视图使用的规范化消息格式。 |
| `turn` | `int` | 当前用户轮号。 |
| `budget_tokens` | `int` | 可用预算（`Config.usable_budget()`）。 |
| `watermark_tokens` | `int` | 上下文水位：优先宿主 usage，否则估算。 |
| `active_constraints` | `int` | 生效（未作废）约束条数。 |
| `segments` | `int` | 目前已见段数。 |
| `task_event` | `str` | `""` / `continue` / `new_task` / `redirect` / `pause` / `cancel` / `resume`。 |
| `active_task` | `dict` 或 `None` | 首个活跃任务的摘要。 |
| `fact_ingest` | `dict` | 仅事实层摄入异常时出现。 |
| `budget_breach` | `dict` | 全部兜底用尽后视图仍超硬水位时出现：`reason`、`token_estimate`、`budget`、`hard_target`；回到水位内即清除。 |
| `hard_relief` | `dict` | 最后手段阶梯实际施压的各级（`cold_index_trim`、`state_block_shrink`、`tail_squeeze`、`tail_squeeze_recent_rounds`、`constraints_fifo`）与各级节省。 |
| `dropped_user_excerpts` | `list[str]` | 硬水位兜底最后阶段被丢弃的用户摘句墓碑行的 `seg_id`。 |

`squeeze()` 实际掩蔽工具结果时，会在 `View.meta` 中增加 `squeeze` 子字典。

### 摘要块存储

被压缩的内容存在 `blob.json`（每会话一份，原子写）：

```json
{
  "version": 3,
  "items": [
    {"id": "i0007", "kind": "done", "text": "……", "source_seg_ids": ["s003"],
     "status": "keep", "superseded_by": null, "reason": "",
     "born_turn": 3, "last_touched_turn": 9, "touched_count": 2,
     "protected": false, "origin": "llm", "archived": false}
  ],
  "covered_seg_ids": ["s001", "s002", "s003"],
  "written_seg_ids": ["s001", "s002", "s003"],
  "updated_turn": 9
}
```

条目 `kind`：`done` / `wip` / `files` / `errors` / `decisions` / `open`。`status`：`keep` / `superseded` / `dropped`。`origin`：`llm` 或 `rule`。`archived` 条目仍保存但因摘要块超上限（`blob_max_tokens`）暂不渲染——先藏价值低的种类（`wip → done → open → errors → files → decisions`），订单号这类具体取值最后才藏。`written_seg_ids`（已为该段写出条目/事实，只增不减）与 `covered_seg_ids`（该段不在视图原文里）是两个集合；条目、事实与索引行只在段处于已收起状态时渲染。模型返回的用户事实进 `constraints.json`（`kind: fact`，逐字校验），由 `facts_max_tokens` 单独计上限。

### 存储目录

```text
<store_dir>/
  sessions/
    <safe_session_id>/
      facts.jsonl        # 只追加的规范化事实（永不缩短）
      session.json       # 会话元信息
      segments.json      # 段运行态
      blob.json          # 会话级摘要块
      summary_job.json   # 唯一的活动摘要任务
      constraints.json   # 只追加的约束 + 逐字校验的用户事实
      state.json         # 工作状态 + 版本历史
      index.json         # seg_id → 索引条目
      last_view.json     # 上一次视图（messages、meta、covered_seq）
```

## 消息格式（`fmt`）

`fmt` 大小写不敏感，支持的规范格式与别名：

| 规范 `fmt` | 别名 | 结构 |
|---|---|---|
| `openai` | `openai_chat`、`openai-chat`、`chat`、`chat_completions` | Chat Completions `messages`；保留 `system`；assistant `tool_calls` + `role: "tool"` 与 `tool_call_id`；`reasoning_content` 映射为 reasoning 块。 |
| `anthropic` | `anthropic_messages`、`anthropic-messages`、`messages` | Messages 风格 `messages` + content blocks；`tool_use` / `tool_result` 配对；`thinking` 保留 `signature`；`redacted_thinking` 作为不透明块原样保留。顶层 `system` 不包含在 `View.messages` 中，宿主需单独传。 |
| `gemini` | `gemini_generate_content`、`gemini-generate-content`、`generate_content` | `contents[]`，`role` 为 `user` / `model`，`parts[]`；`functionCall` / `functionResponse`；保留 `thought` part 与 `thoughtSignature`。导出时 `system` 角色按 user part 处理。 |
| `openai_responses` | `openai-responses`、`responses` | Responses `input` item 数组：`message`、`reasoning`（含 `encrypted_content`）、`function_call`、`function_call_output`；保留原始 item 数据以便往返。 |

转换保证：推理块与签名原样保留；工具调用与工具结果保持配对；`squeeze` 只把工具结果内容改写为可见指针，保留信封与 `tool_call_id`。未知格式抛 `ValueError`。可用 `autocondense.formats.check_tool_pairing(messages, fmt)` 校验配对。

## 模型预置档

`Config.from_model(model)` 按模型名做大小写不敏感的子串/正则匹配并填充预设；未知模型回退 `generic`。预置档依据 [`docs/模型上下文规格调研.md`](docs/模型上下文规格调研.md)，代码中的唯一事实来源是 [`autocondense/presets.py`](autocondense/presets.py)。

| 预设 / 匹配示例 | `context_window` | 推荐 usable | `api_format` | 推理块策略 |
|---|---:|---:|---|---|
| `gpt-6.x`（`gpt-6.3-astra`、`gpt-6`） | 1,050,000 | 870,000 | `openai_responses` | `required` |
| `gpt-5.5`（`gpt-5.5`） | 1,050,000 | 870,000 | `openai_responses` | `required` |
| `claude-5.x`（`claude-sonnet-5.6`、`claude-opus-5.6`、`claude-haiku-5.5`） | 1,000,000 | 822,000 | `anthropic` | `required` |
| `claude-4.x`（`claude-opus-4.6`） | 200,000 | 130,000 | `anthropic` | `required` |
| `gemini-4.x`（`gemini-4-carbon`、`gemini-helium`） | 1,048,576 | 868,000 | `gemini` | `required` |
| `gemini-3.x`（`gemini-3.1-pro-preview`） | 1,048,576 | 930,000 | `gemini` | `required` |
| `grok-4.7`（`grok-4.7`） | 500,000 | 347,000 | `openai_responses` | `required` |
| `grok-4.3`（`grok-4.3`） | 1,000,000 | 822,000 | `openai_responses` | `required` |
| `deepseek-v4`（`deepseek-v4-pro`、`deepseek-flash`） | 1,000,000 | 822,000 | `openai` | `required` |
| `qwen4-max`（`qwen4-max`、`qwen3.8-max`） | 1,000,000 | 819,000 | `openai` | `optional` |
| `kimi-k3`（`kimi-k3`、`kimi-k3.1-pro`） | 1,048,576 | 865,000 | `openai` | `required` |
| `glm-5.4`（`glm-5.4`） | 1,048,576 | 865,000 | `openai` | `required` |
| `doubao-seed-2.x`（`doubao-seed-2.2-turbo`） | 1,048,576 | 868,000 | `openai` | `required` |
| `minimax-m4`（`MiniMax-M4`） | 1,000,000 | 822,000 | `anthropic` | `required` |
| `meta-muse`（`muse-spark-1.3`） | 1,048,576 | 868,000 | `openai_responses` | `optional` |
| `llama-4-scout`（`llama-4-scout`） | 10,000,000 | 8,988,000 | `openai` | `ignored` |
| `mistral-large-4`（`mistral-large-4`） | 1,000,000 | 688,000 | `openai` | `ignored` |
| `generic`（未知模型） | 200,000 | 160,000 | `openai` | `optional` |

`Config.from_model` 也接受覆盖参数，例如 `Config.from_model("claude-sonnet-5.6", usable_tokens=700_000)`。调用引擎时把 `cfg.api_format` 作为 `fmt` 传入。推理块回传注意：标 `required` 的厂商要求推理块原样回传；段并入摘要块后其原始推理块就离开视图了，这类厂商需要宿主在适配层自行补偿——引擎没有内置补偿。

## 配置默认值

`Config` 字段与默认值（与 `autocondense/config.py` 对齐）。v1.1 新增：

| 字段 | 默认值 | 含义 |
|---|---:|---|
| `blob_max_tokens` | `0` | 摘要块渲染上限；0 = 自动 `min(6000, 可用预算 × 20%)`。 |
| `blob_item_max_chars` | `400` | 单条目上限，逐字截断。 |
| `blob_nominate_age` | `6` | 条目多少轮没被提到就提名为重写候选。 |
| `blob_protect_turns` | `3` | 最近多少轮内被提到过的条目受保护、不可删。 |
| `summary_batch_max_tokens` | `8000` | 一批送模型的段原文上限，超出拆批。 |
| `summary_max_retries` | `2` | 瞬时错误重试次数（指数退避）。 |
| `summary_sync_max_fail_streak` | `3` | 硬水位同步调用连续失败熔断：同一会话连续失败达到该次数后不再发起同步调用、直接走规则兜底（`fallback_reason` 记 `sync_fail_streak`），直到任一模型结果成功才恢复；`0` 或 `None` 表示关闭熔断。 |
| `summary_min_job_tokens` | `0` | 生成摘要任务的最小陈旧段原文量；0 = 自动 `max(500, 可用预算 × 8%)`（任务节流）。 |
| `tail_min_turns` | `2` | 预算再紧也保留的最近轮数。 |
| `facts_max_tokens` | `600` | 事实块上限（与约束块同机制，分开计）。 |

改义：`tail_turns` 默认改为 `0`——不按轮数设上限、只按预算；非零时是原文尾部窗口的轮数上限。

未变字段：`model`、`api_format`、`preset`、`cjk_tokens_per_char`（1.0）、`ascii_tokens_per_char`（0.25）、`reasoning_passback`、`usable_tokens`（160000）、`context_window`（200000）、`output_reserve`（16000）、`safety_margin`（4000）、`soft_threshold`（0.7）、`hard_threshold`（0.9）、`reserve_tokens`（20000）、`tail_turns`（0）、`user_summary_age`（20——索引行在段老化年龄低于该值时保留用户请求核心句逐字，之后换成一行转述）、`compress_hysteresis`（0.75——轮内压缩事件的并入目标取软目标 × 该系数）、`constraint_max_tokens`（2000）、`state_max_tokens`（1500）、`cold_index_max_lines`（40）、`squeeze_keep_tool_turns`（3）、`squeeze_read_exempt_bytes`（65536）、`squeeze_min_savings_ratio`（0.1）、`has_recall_tool`（True）、`related_top_k`（3）、`prompt_aware`（True）、`prompt_priority`（True）、`milestone_max_steps`（12）、`budget_split_keep_rounds`（2）、`l4_user_excerpt_chars`（120）、`l4_user_lines_max_tokens`（0）、`hard_relief_cold_index_keep_lines`（12）、`hard_relief_tail_squeeze_min_bytes`（512）、`hard_relief_tail_squeeze_head_bytes`（600）、`hard_relief_tail_squeeze_tail_bytes`（200）、`hard_relief_constraints_keep_recent_turns`（2）。

## 评测

**离线核心数字**（规则并入、零模型调用；7 夹具 × 8k/16k + 160k 真实预算档全量、单线程，`generated_at` 2026-12-26T20:00:27+0800，脱敏夹具；唯一事实来源：`eval/results/report.json`）：

压力档 8k（5 个常规夹具，60 探针 / 21 约束）：

| 策略 | 视图占比 | 终值 | 视图内召回 | 加回取召回 | 约束保留 | 硬破步 |
|---|---:|---:|---:|---:|---:|---:|
| `autocondense` | 0.720 | 0.463 | 70.0% | 98.3% | 90.5% | 0 |
| `whole_summary` | 0.631 | 0.356 | 58.3% | — | 100.0% | 8 |
| `blob_baseline` | 0.612 | 0.270 | 51.7% | — | 71.4% | 8 |

常规档 16k：

| 策略 | 视图占比 | 终值 | 视图内召回 | 加回取召回 | 约束保留 | 硬破步 |
|---|---:|---:|---:|---:|---:|---:|
| `autocondense` | 0.906 | 0.757 | 88.3% | 98.3% | 100.0% | 0 |
| `whole_summary` | 0.819 | 0.356 | 58.3% | — | 100.0% | 2 |
| `blob_baseline` | 0.849 | 0.301 | 60.0% | — | 85.7% | 5 |

引擎在所有档位的硬破步都是 0（峰值 8k 档 0.899625、16k 档 0.876625）；160k 真实预算长夹具上视图内 11/12、加回取 12/12、全程只触发 1 次压缩。以上为离线规则并入口径；真实模型数字见 [`docs/实验报告-算法模型联合压缩.md`](docs/实验报告-算法模型联合压缩.md)，完整表格见 [`docs/压缩效果评测报告.md`](docs/压缩效果评测报告.md)。最终真实模型轮（定版代码、响应缓存未启用、脱敏夹具）摘要调用 164 次全部成功、零规则回退，引擎的硬破步在真实模型下同样为 0——代价是延迟：硬水位同步调用让用户等一次（8k 档 P95 约 9.1 秒），见实验报告 §7.3。场景覆盖说明：回放夹具覆盖场景 A（常规夹具）与场景 B（自主夹具每一步都带提示词和活跃任务板）；场景 C（无新提示词的自主续步）目前只有单元测试覆盖，没有夹具级评测数据。

- **入口。** `AUTOCONDENSE_EVAL_THREADS=1 python -m eval.replay --fixtures eval/fixtures --usable-tokens 8000,16000 --long-usable-tokens 160000 --long-reserve-tokens 20000 --strategies full,tail_5,whole_summary,autocondense_noprompt,autocondense,blob_baseline --out eval/results/report.json --scope-note "v1.1.0 final offline run on de-identified fixtures (final code; no model; rule fallback only)"`（全部参数见 [`eval/README.md`](eval/README.md)）。
- **策略。** `full`（全量历史）、`tail_5`（只留最近轮）、`whole_summary`（主流式整篇摘要基线）、`autocondense_noprompt`（`prompt_aware=False` 的引擎消融）、`autocondense`（引擎；有/无回取工具各跑一遍），另有 `blob_baseline`（走同一份大调用请求契约的整块摘要基线）。
- **指标。** 视图占比、探针召回（视图内 / 加回取工具）、约束保留率、预算压力（视图/预算峰值、硬破步数、软超步数）、前缀稳定率，以及 token 总账 `view_tokens_total` / `full_tokens_total`（每策略全程求和；引擎的 `view_tokens_total` 必须小于 `full_tokens_total`，否则就是「越压越费」）。语义判分（真实模型运行）按策略报告 `unjudged` 与 `complete`，未判分探针不可能抬高百分比。
- **真实模型运行。** API 密钥只经环境变量 `AUTOCONDENSE_EVAL_API_KEY` 传入；模型响应可经 `AUTOCONDENSE_EVAL_LLM_CACHE` 缓存以便廉价重跑；线程数经 `AUTOCONDENSE_EVAL_THREADS` 控制。

## 隐私说明

- `eval/fixtures/` 里有 3 个夹具（`dev_autocondense`、`kernel_long_session`、`regular_session_3`）取自真实会话，**已脱敏**：凭证与本机个人信息（用户名、用户目录路径、会话与子智能体 ID、邮箱 / 手机号 / 内网 IP 等）替换为占位值；宿主系统提示词与注入上下文用等长的中性占位文本替换（保持 token 量）。脱敏接在抽取流程里（`eval/deidentify.py`），以后重新抽取同样脱敏；`python -m eval.extract_fixtures --check` 会扫描个人信息残留。
- `chat_support.json` 是全合成的（客服跑鞋会话，全部占位式虚构值）；`multi_turn_ablation.json` 与两个 `autonomous_*` 夹具同样是合成的。

## 限制与诚实说明

- **条目文本无法机械校验。** 模型可以浓缩改写条目文本（这正是它相对规则的价值）；「不加入段原文没有的信息」只靠系统提示词约束，算法无法机械校验。事实与约束逐字校验，不逐字即丢弃。
- **软硬水位之间的空窗。** 模型摘要落盘之前，视图里是规则条目或原文；小预算下那一轮质量偏低。任务没完成的段在软硬水位之间继续留原文，这是设计行为。
- **硬水位的同步调用。** 到硬水位任务还没完成时，`before_turn` 会同步调一次模型，用户等这一次；强制思考的模型每次调用至少数秒。后台任务占宿主一个并发名额。**自主续步类长会话（场景 C）到硬水位时同步调用偏多**是设计使然——后台任务只写不收，收起仍要等硬水位。同步调用持续失败时，引擎在连续 `summary_sync_max_fail_streak`（3）次失败后不再发起同步调用、改走规则兜底，直到任一模型结果成功才恢复。
- **「不新不旧」段的视图内召回可能下降。** 中间归档档位退役后，这类段视图里只剩索引行 + 回取；代价多大由评测量化，本文不做断言。
- **纯文字会话的状态块偏大。** 零工具调用的客服类长对话里，工作状态块是固定块里的大头，小预算档会挤占原文窗口。
- **线程安全。** 引擎不保证线程安全；多线程共用同一引擎实例时宿主需自行串行化。
- **token 估算。** 本地 token 计数使用按模型配置的 CJK/ASCII 系数，是估算而非 tokenizer 精确值。预算紧时请传真实 `usage["context_tokens"]`。
- **推理块回传。** 段并入摘要块后，其原始推理块离开视图（仍在 `facts.jsonl`）。要求完整回传推理块的厂商需要适配层补偿。
- **回取是 BM25 字面检索**；没有向量检索，没有端到端任务成功率指标。

## 目录结构

```text
autocondense/           # 引擎包（纯标准库）
  __init__.py           # 公开导出
  engine.py             # CondenseEngine：压缩计划、取任务/交结果、before/after/squeeze/recall
  summary_job.py        # HTTPSummaryRunner、响应解析与校验、重试与错误分类
  config.py             # Config 与预置档加载
  presets.py            # 模型预置档与正则匹配
  formats.py            # openai / anthropic / gemini / openai_responses 转换
  summarize.py          # 规则并入抽取、SummaryRunnerError、摘要块条目校验
  recall.py             # BM25 存档检索、context_open_segment、工具 schema
  store.py              # 按会话的只追加存储、blob.json / summary_job.json
  assembler.py, classify.py, constraints.py, indexing.py, scoring.py, segmenter.py,
  squeeze.py, state.py, tasks.py, tokens.py, textutil.py, view.py
eval/                   # 回放评测架、夹具、结果
examples/demo_host.py   # 最小宿主接入示例
docs/                   # 架构、改动记录、评测报告、实验报告、调研文档
tests/                  # pytest 测试
```

## 许可证

Apache-2.0，见 [`LICENSE`](LICENSE)。
