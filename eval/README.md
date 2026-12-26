# autocondense 回放评测架

本目录是独立于 `autocondense/` 引擎包的回放评测代码与夹具，只依赖标准库 + pytest。本文件说明评测架本身（策略、夹具、指标、缓存与复现命令），并给出最近一次离线全量的核心数字；完整表格与逐格数字见 [`../docs/压缩效果评测报告.md`](../docs/压缩效果评测报告.md) 与 [`../docs/实验报告-算法模型联合压缩.md`](../docs/实验报告-算法模型联合压缩.md)。

## 最近一次结果（离线全量，2026-12-26T20:00:27+0800 生成，单线程）

结果文件（`eval/results/`）：

- `report.json` / `report.md`：离线全量（7 夹具 × 8k/16k + 160k 真实预算档 × 6 策略），`generated_at` 2026-12-26T20:00:27+0800（定版代码、脱敏夹具）。
- `fault_injection.json` / `fault_injection.md`：假服务故障注入（真实回放 + 真实引擎，40 用例），2026-12-26T19:33:39+0800。
- `report_llm.json` / `report_llm.md`：真实模型最终轮（`glm-5.3-flash`，`generated_at` 2026-12-26T19:12:32+0800，运行完整、无致命错误；响应缓存未启用、脱敏夹具）。摘要调用 164 次**全部成功**（零失败、零规则回退——所有摘要条目都是模型写的）；语义判分调用 408 次、成功 407、失败 1（8k 档引擎加回取路径 1 条探针未判分）——语义召回是分母基本完整的口径。

核心数（离线，规则并入口径，零模型调用；唯一事实来源是上面两份 JSON）：

- 压力档 8k（5 个常规夹具，60 探针 / 21 约束）：`autocondense` 视图占比 0.720（终值 0.463）、视图内召回 70.0%、加回取 98.3%、约束保留 90.5%、硬破步 0；对照 `whole_summary` 召回 58.3%、硬破 8 步，`blob_baseline` 召回 51.7%、约束 71.4%、硬破 8 步。
- 常规档 16k：`autocondense` 0.906（终值 0.757）、88.3%、98.3%、100.0%、硬破步 0；`whole_summary` 58.3%、硬破 2 步；`blob_baseline` 60.0%、85.7%、硬破 5 步。
- 160k 真实预算档（`autonomous_long_fullstack`）：`autocondense` 视图内 91.7%（11/12）、加回取 100.0%（12/12）、约束 5/5、峰值 0.6978875、全程 1 次压缩事件、硬破步 0。
- 「越压越费」硬检查：引擎每个夹具 `view_tokens_total < full_tokens_total`，零违反（离线轮与真实模型轮都成立——真实模型下引擎 12 个任务硬破全 0、22 个带摘要侧开销的条目总账全部小于全量）。
- 故障注入：40 用例 22 过 18 败——引擎 20 个全过（401/quota 后服务端请求 0、`http_429` 用智谱真实限流响应体（429 + `error.code=1302`）按瞬时错误退避重试、不记「模型不可用」，坏结果模式的同步失败熔断生效，全程视图合法且零硬破）；整块基线 18 个失败（摘要失败无规则兜底，持续故障下视图超预算，属被测策略行为）。
- 真实模型轮要点：引擎两档硬破 0、峰值最高 0.899375；摘要调用零失败、无规则回退；硬水位同步调用 23 次（耗时 P95 12.53 秒 / 最大 18.64 秒——「让用户等了多久」的直接账，8k 档 `before_turn` 延迟 P95 9121 ms 由它决定）；语义判分分母基本完整（引擎 8k 档视图内 66.7%、16k 档 86.7%，整块基线两档均 78.3%——后者建立在越预算之上：8k 峰值 2.6655、硬破 9 步，预算内不可比）。

## 目录

- `extract_fixtures.py`：真实会话抽取器（优先读 rollout JSONL；文件被 CLI 轮转清理时回退读 `~/.zcode/cli/db/db.sqlite` 的 `message`/`part` 表还原 OpenAI chat 消息）；含**凭证**脱敏（只覆盖 API key / Bearer 令牌类，`redaction_count` 口径）与**个人信息脱敏**（凭证脱敏之后接 `eval/deidentify.py`，见下一条；截断在两步脱敏之后做，避免截断标记切断 ID 或路径）、截断、轮次校验与夹具写盘；`--check` 校验普通与 autonomous 夹具（普通夹具的校验含凭证与个人信息残留扫描）。
- `deidentify.py`：评测夹具个人信息脱敏（纯库模块，无命令行入口，由 `extract_fixtures.py` 在凭证脱敏之后调用；`validate_fixture` 的残留扫描复用其 `scan_fixture`）。扫描与替换：用户目录路径（Windows / MSYS / file URI 形式）与独立用户名（含 URL 编码、`\uXXXX` 字面转义——十六进制小写 / 大写各认一种、编码错乱变体、拉丁字母用户名的大小写变体——Windows 路径不区分大小写）→ 同构的 `…/dev` 占位；其他本机绝对路径里用户专属的一级目录名 → `workdir-<4 位十六进制>`；会话 ID（`sess_…`）与子智能体 ID（`agent_…`）→ 同前缀同长度的确定性伪值（固定盐 + sha256，重跑稳定、跨夹具一致；被截断标记切断的半截用户名与 ID 前缀单独处理）；邮箱 / 手机号 / 内网 IP → 固定占位值（loopback 地址与工具调用 ID 不动）。宿主系统提示词（`role=system`）与宿主注入的 `role=user` 上下文消息整体替换为**等长中性占位文本**（保持 token 量，逐条差值在 ±2% 内，轮切分不受影响）。来源信息（`meta.provenance` 与 `source` 定位串）与消息走同一套脱敏；`validate_fixture` 另有两条与机器无关的判据（规格表真实会话 ID 黑名单、非占位的用户目录槽位），见「夹具与隐私」。全部伪值是原值的纯函数，映射表不落盘；扫描与替换函数只返回类别计数。
- `fixture_specs.py`：普通真实夹具的抽取规格与探针定义（`probe_id`、`ask_turn`、`question`、`answer`、`type`、`evidence_seg_turn`）。
- `gen_autonomous_fixtures.py`：确定性生成两个 autonomous 夹具（`--check` 只校验）：`autonomous_fullstack.json`（单条用户提示词 + 多步 assistant/tool + 任务板时间线 + 12 条探针）与 `autonomous_long_fullstack.json`（更长、大工具输出，用于 160k/20k 真实预算档）。
- `gen_ablation_fixture.py`：确定性生成多轮消融夹具 `multi_turn_ablation.json`（`--check` 只校验）：早期轮埋细节答案、后续轮只用文件名/强实体回指，用于验证 `prompt_aware` 关联能否保住早期原文；12 条探针覆盖 enum / value / identifier / constraint / correction。
- `gen_chat_fixture.py`：确定性生成**纯文字**多轮客服对话夹具 `chat_support.json`（`--check` 只校验）：只有 user/assistant 两种角色、没有任何工具调用；全部内容合成，订单号 / 型号 / 金额 / 券码 / 会员编号 / 刻字均为占位式虚构值，无真实姓名、电话、地址；12 条探针（identifier / value / constraint / correction），答案逐字只出现在证据轮。
- `common.py`：token 估算（CJK×1 + 其他×0.25，向上取整）、消息文本提取、确定性序列化、前缀判断与百分位工具。
- `strategies_extra.py`：`whole_summary` 整篇摘要基线（离线走规则摘要；LLM 模式把历史打包成 docs/架构与逻辑.md §6.2 伪任务、经缓存包装的 `HTTPSummaryRunner` 执行，失败回退规则）、autonomous 夹具的 step/task_board 回放与汇总、`prompt_aware` 兼容探测、LLM 记账（`llm_usage` 合并与 `engine_meta` 引擎事件聚合）辅助。
- `strategies_blob.py`：`blob_baseline` 整块摘要基线（走与引擎相同的大调用请求契约，见「策略」一节）；失败异常用引擎的 `SummaryRunnerError`，真实模型版直接用引擎的 `HTTPSummaryRunner`。
- `llm_cache.py`：模型响应缓存（见「模型响应缓存」一节）。
- `fault_inject.py`：假服务故障注入（`python -m eval.fault_inject`，见「运行方式与复现命令」；真实回放 + 真实引擎 + 本机假服务，40 用例断言视图合法 / 零硬破 / 峰值 ≤ 0.9 / 不可用后零请求；结果写 `results/fault_injection.json` / `.md`）。
- `llm.py`：真实 LLM 摘要任务执行 / 语义判分接入（`LLMRuntime`、`CachedSummaryRunner`）：摘要任务统一走引擎的 `HTTPSummaryRunner`（docs/架构与逻辑.md §6.1 / §10 契约）+ 响应缓存包装，判分用小通用调用 `judge_chat_json`；无 key / 网络 / 401 自动跳过；调用数、用量（prompt/completion/reasoning tokens）、失败原因分布、缓存命中、未判分探针全部如实记账，另有逐次调用诊断（见「真实 LLM 模式」一节）。
- `replay.py`：按轮/按步回放各策略，计算指标，输出 `report.json` 与中文 `report.md`；引擎策略按 docs/架构与逻辑.md §6.1 / §10 的契约回放（`summary_runner` 注入、`take_summary_job`/`submit_summary_result` 任务循环、`engine_meta` 记账），「越压越费」硬检查单列违反的夹具；CLI 以 `--llm` 显式进入 LLM 模式（默认输出 `report_llm.json` / `report_llm.md`）。报告与 JSON 里的路径经 `eval.common.display_path` 脱敏（用户目录前缀替换成 `~`），响应缓存只展示启用状态与命中 / 未命中 / 条目数，不打印缓存目录路径。
- `fixtures/*.json`：夹具（清单见下节）。
- `results/report.json` / `results/report.md`：最近一次离线回放的结果（数字随夹具与引擎版本变化，以 `generated_at` 为准；核心数见「最近一次结果」一节，逐格表格见评测报告）。
- `results/fault_injection.json` / `results/fault_injection.md`：最近一次假服务故障注入结果（`python -m eval.fault_inject` 生成）。

## 夹具与隐私

| 夹具 | 类型 | 来源 | 说明 |
|---|---|---|---|
| `dev_autocondense` | 普通多轮 | 真实会话抽取 | autocondense 设计/实现会话 |
| `kernel_long_session` | 普通多轮 | 真实会话抽取 | AIKernel_rescue 长会话 |
| `regular_session_3` | 普通多轮 | 真实会话抽取 | autocondense 插件早期真实会话 |
| `multi_turn_ablation` | 普通多轮 | 确定性合成 | `prompt_aware` 消融专用 |
| `chat_support` | 普通多轮 | 确定性合成 | 纯文字客服对话，零工具调用，触发任务节流与大调用路径 |
| `autonomous_fullstack` | 自主长跑 | 确定性合成 | 单条提示词按 step 回放，每步带任务板快照 |
| `autonomous_long_fullstack` | 自主长跑 | 确定性合成 | 长会话，160k/20k 真实预算档专用 |

- 真实夹具经 `validate_fixture()` 校验：每条探针的 `answer` 在其 `evidence_seg_turn` 原文中字面出现、不泄漏到后续轮或 system、`ask_turn > evidence_seg_turn`、无中间空轮、无凭证残留（`redaction_count = 0`）与个人信息残留（见下一条）。
- **隐私现状（如实）**：三个真实会话夹具（`dev_autocondense`、`kernel_long_session`、`regular_session_3`）已脱敏——凭证与本机个人信息（用户名、用户目录路径、会话 ID、子智能体 ID、邮箱 / 手机号 / 内网 IP 等）替换为占位值；宿主系统提示词与注入上下文用等长的中性占位文本替换（保持 token 量，逐条差值在 ±2% 内）。**来源信息（`meta.provenance` 与 `source` 定位串）与消息走同一套脱敏**——本机数据库 / rollout 绝对路径、真实会话 ID（含 `system_source`）与空轮剔除记录里的原文预览同样替换成占位（`C:\Users\dev\...` 同构形态与同一套确定性 ID 伪值），替换计数如实并入 `meta.deidentification`。脱敏已接进抽取流程（`eval/deidentify.py`，抽取即脱敏），以后重新抽取同样脱敏；用户名的覆盖形态包括独立出现、URL 编码、`\uXXXX` 字面转义（十六进制大小写各认一种）、编码错乱（乱码）变体（含句尾）与拉丁字母用户名的大小写变体（Windows 路径不区分大小写）。`python -m eval.extract_fixtures --check` 会扫描个人信息残留，并新增两条**与机器无关**的判据（命中即失败）：① 规格表（`eval/fixture_specs.py`）里有意保留供本机重抽的真实会话 ID 不得出现在夹具任何文本里（黑名单）；② 用户目录槽位（`C:\Users\<名字>` / `C:/Users/<名字>` / MSYS `/c/Users/<名字>`）的名字不在占位与系统公共账户白名单内即报（可抓其他机器的用户名残留）。做法与验证见 `docs/改动记录.md` 第 51、59 条。`eval/fixture_specs.py` 的 `source` 用 `~` 前缀写法指向本机 rollout / db，仅用于本机重新抽取。合成夹具不受影响，全部为占位式虚构值，无真实个人信息。
- `subagent_kernel` 在「真实人类轮」口径下只剩 1 个真实人类轮，不满足探针要求，已从夹具目录移除。

## 轮次口径（宿主注入识别）

**只有真实人类 user 消息才开启新轮**；宿主注入的 `role=user` 上下文/提醒保留在消息流中（不删除、不截掉），但不再单独开启轮次。

- `is_host_injected_user_message(msg)`：按稳定前缀/特征保守匹配（覆盖 task-notification / subagent-message、hook additional context、系统提醒、环境注入、续接摘要等常见宿主注入形态；支持 `<system-reminder>` 包裹）。
- `build_turn_index(messages)` 返回每轮的 `{turn, start, prompt_index, end}`：`prompt_index` 指向该轮真实人类 user 消息（回放的 prompt 取此条）；`start` 含紧邻的真实提示词之前的连续宿主注入；system 前导不属于任何轮。
- 截断分类：`user_prompt` 仅用于真实人类消息（规格 cap 4000 字符）；宿主注入/提醒用较小的 `reminder_text` cap。
- 校验：最低真实人类轮数 2；中间空轮报错；尾轮只有 user 允许保留；`--check` 校验夹具目录下全部夹具。

回放口径：普通夹具按真实人类轮切分，第 t 轮的 `before_turn` 接收「前 t-1 轮完整消息 + 本轮真实人类 prompt」（宿主注入留在历史消息流中），探针在当轮 view 上评估；`after_turn` 接收截至本轮末尾的完整真实消息。autonomous 夹具只有开头一条 user 提示词，按 step 回放：每步传 `messages_so_far` 与当步 `task_board` 快照给 `before_turn`/`after_turn`（每步都调）。

## 策略

默认策略（`--strategies` 可自定义，默认值 `full,tail_5,whole_summary,autocondense_noprompt,autocondense`）：

| 策略 | 说明 |
|---|---|
| `full` | 全量历史，字面上界；`probe_recall_with_tool` 按约定等于 in-view |
| `tail_5` | 只留最近 5 轮/步；`tail_<N>` 可调任意轮数（`parse_strategies` 支持） |
| `whole_summary` | 主流式整篇摘要基线；水位条件与引擎同口径（soft 0.7 / hard 0.9 / 剩余 < reserve），触发时把除最近 2 轮/步外的历史摘要成一个块，两次触发之间只追加。离线走规则摘要（零调用）；LLM 模式把历史打包成 docs/架构与逻辑.md §6.2 伪任务、经缓存包装的 `HTTPSummaryRunner` 执行，失败或响应不合法时回退规则（`llm_fallbacks` 计数） |
| `autocondense_noprompt` | 同一引擎、`Config(prompt_aware=False)` 的消融 |
| `autocondense` | 引擎本体；按 `has_recall_tool=False/True` 各跑一遍（token 总账取默认配置那遍的口径） |

可选策略：

- `blob_baseline`（`eval/strategies_blob.py`，**不在默认列表**，需 `--strategies full,tail_5,whole_summary,blob_baseline` 显式启用）：与引擎同一份大调用请求契约的整块摘要基线——视图超过软水位时把未折叠轮连同上一版摘要块条目交给 runner（docs/架构与逻辑.md §10 协议的可调用：任务描述 dict → 解析后的 dict，失败返回 None 或抛异常），按响应的 `items` / `facts` / `state_delta` / `coverage` 合并，事实做逐字子串校验；无回取工具。请求由本模块按 §6.2 形状自行构造（不复用引擎的请求构造函数），`current_items` 恒为上一版摘要块的全部条目（带 id 与全文）——基线语义是每次重写整块，不采用引擎 §6.2 的「被提名条目发全文、其余旧条目只发 `existing_items` 摘要」成本控制拆分。runner 有确定性规则版 `make_rule_blob_runner()`（离线零调用）与真实模型版 `make_llm_blob_runner(...)`（直接用引擎的 `HTTPSummaryRunner`；评测侧再包一层响应缓存）。失败异常用引擎的 `SummaryRunnerError`（`kind` 口径与引擎任务一致）；失败保留上一版摘要块并记录（`fold_failures` / 失败 `kind` 分布 / `last_error` / `llm_usage.summary_failures`，`compression_events` 不计）。autonomous 夹具不支持该策略（记录错误并跳过）。

预算档刻意小于夹具规模（如 `--usable-tokens 8000,16000`）以便让压缩真正触发；长夹具另跑 `--long-usable-tokens 160000 --long-reserve-tokens 20000` 的真实预算档，结果在 `report["real_budget"]`，同时也进入常规自主矩阵（`report["autonomous"][usable]`），两条线并存。多预算档时 `report.json` 顶层为 `profiles` + `profile_order`，单档时向后兼容旧顶层结构；每次运行自动生成中文 `report.md`（夹具清单表、每档汇总、按夹具明细、自主长跑表、真实预算表、LLM / 语义判分状态、配置与局限说明）。

## 指标

字面与预算压力指标（所有策略同口径，写进 `report.json` 各结果与 `summary` 聚合，`report.md` 自动渲染）：

- 视图占比 mean/final/max、探针召回（in-view 与 +回取工具）、约束保留率、前缀稳定率、压缩事件数与首次压缩步、`before_turn` 延迟 P95。
- 预算压力三指标：`max_view_over_budget`（全程 max(视图 token ÷ 可用预算)）、`hard_breach_steps`（比值 > 0.9 的步数）、`soft_overflow_steps`（首次压缩事件后仍 > 0.7 的步数；无压缩事件的策略不适用）。

token 总账（v1.1 新增）：

- `view_tokens_total` / `full_tokens_total`：每个策略全程每轮（或每步）视图 token 之和与全量历史 token 之和，档位汇总直接求和。`full` 策略两本总账相等；`autocondense` 的 `view_tokens_total` 取默认配置（有回取工具）那遍的口径。
- **硬性检查**：每个夹具上引擎的 `view_tokens_total` 必须小于 `full_tokens_total`，否则就是「越压越费」——`collect_budget_violations()` 找出违反的夹具，在 report.md 头部以警示块单列（含策略 / 夹具名与两本总账的数值），CLI 结束时也打印违反数量。

LLM 记账（v1.1 新增，`report.json` 每个引擎 / whole_summary / blob 任务带 `llm_usage` 与 `engine_meta`，档位 `summary` 汇总同名键）：

- `llm_usage`：`summary_calls`（真实发起、未命中缓存的摘要任务调用）、`summary_cache_hits`、`summary_failures` 与失败原因分布、`judge_calls` / `judge_cache_hits` / `judge_failures`（语义判分）、`ignored_rulings`（引擎 `submit_summary_result` 返回值累加的本批被忽略非提名裁定条数；旧版引擎没有该字段时按 0 兜底）、`usage`（prompt / completion / reasoning tokens）、`unavailable_reason`（运行时级不可用原因）。
- `engine_meta`：任务数与批次数（`jobs` / `batches`）、`submit_summary_result` 返回值的 `state` / `reason` 分布、`partial_results`（规则补缺的结果数）、`sync_calls`（硬水位同步调用次数，取 `view.meta["summary"]["sync_call"]`）、`ignored_rulings`（同上口径）、`fallback_reason` 分布、压缩事件的三场景直方图（`view.meta["summary"]["scene"]`，键缺失按 `unknown` 计）、回原文步数（`reactivated_seg_ids` 非空的轮/步数）。
- report.md 的 LLM 章节渲染「LLM 记账（策略级汇总）」表（仅 LLM 模式），顶层 `report["llm"]` 汇总全局调用数、用量、缓存命中 / 未命中 / 条目数与调用预算占用。

语义判分（真实 LLM 运行；**CLI 默认只对用模型的策略判分**——白名单为 `autocondense` 与 `blob_baseline`，其余策略的探针不进入判分流程）：

- `probe_semantic_recall`（按类型、in-view / +回取工具）：判分提示词要求先给 evidence、存在足以确定答案的信息即 `answered=true`；带工具路径的判分把回取文本拼进上下文。
- 每份统计带 `unjudged`（已尝试判分但未判成的探针条数：fatal 后跳过 / 判分失败，字段存在但值为 None）与 `complete`（`unjudged == 0`）；`report.md` 表格单元格显式标注未判条数，分母只含已判分条目，未判分不可能抬高百分比。全部未判分时也返回统计（展示「0 已判 / N 未判」）。

blob 基线另有 `fold_calls` / `fold_failures` / `blob_items_final` / `blob_facts_final`。

## 真实 LLM 模式

- **显式启用**：CLI 加 `--llm` 才进入 LLM 模式（`--llm-base-url` / `--llm-model` 有默认值：智谱 `https://open.bigmodel.cn/api/coding/paas/v4` 与 `glm-5.3-flash`；`--llm-timeout` 调整摘要调用超时秒数，默认 120）。LLM 模式输出默认写到 `report_llm.json` / `report_llm.md`，绝不覆盖离线的 `report.json` / `report.md`；离线模式（不加 `--llm`）的行为、默认策略与输出保持不变。
- **密钥只经环境变量 `AUTOCONDENSE_EVAL_API_KEY` 传入**，不写进任何仓库文件、夹具、报告、缓存或日志；`--llm-api-key-env` 可改环境变量名。未设置时 LLM 模式不联网，任务记 `llm_status = "skipped: <原因>"`，字面指标照常产出。
- **同步与后台两个摘要 runner**（对齐给宿主的接入建议）：后台任务（`after_turn` 后的任务循环）用 `--llm-timeout`（默认 120s）与 2 次重试的 runner；硬水位同步回调（每步 `before_turn` 的 `summary_runner=`）用单独的 runner，超时 / 重试由 `--llm-sync-timeout`（默认 45s）/ `--llm-sync-retries`（默认 0，用户在等结果、不重试）单独控制，两个参数记进 report 的 `llm` 配置（`sync_timeout_s` / `sync_retries`）。两个 runner 用同样的 base_url / key / model / max_tokens / 响应缓存（诊断里分别标 `sync=True/False`）。
- **摘要任务执行（docs/架构与逻辑.md §6.1 / §10 契约）**：引擎策略（`autocondense` / `autocondense_noprompt`）构造引擎传后台 `summary_runner`；每步 `before_turn` 传同步 runner；`after_turn` 后循环「`take_summary_job` →（缓存包装的）`HTTPSummaryRunner` 执行 → `submit_summary_result` 交回」，直到没有待执行任务（单步上限 50 次防死循环）；失败按 `submit_summary_result(sid, job_id, None, error=...)` 提交。`whole_summary` 与 `blob_baseline` 的伪任务走同一缓存与预算。v1.0 的注入式摘要器构造参数已随一次大调用契约移除，引擎与 eval 里均无注入式摘要器。
- **摘要调用逐次诊断**：`CachedSummaryRunner` 对每次**真实发起**的调用（缓存命中不记）记录结果类别（ok / timeout / parse / truncated / bad_response / http / auth / quota）、耗时秒、请求体 token 估算（对齐 `autocondense.tokens` 的规则）、段数（`plan.segments_to_fold` 长度）、提名数、`existing_items` 数、成功时的 items 条数与其中裁定条数、失败时的 `detail`（引擎 `SummaryRunnerError.detail`，旧版没有该属性时按空串兜底；截 600 字符）与 `finish_reason`，并带上任务标签（task_scope 绑定的 usable/策略/夹具）。聚合进 `report["llm"]["summary_call_diagnostics"]`：按任务大小分桶（≤2k / 2k–6k / 6k–12k / >12k token）的类别 × 次数、各分桶成功率与耗时中位数 / P95 / 最大值、同步与后台分开的次数 / 失败数 / 耗时 P95 / 最大值（「让用户等了多久」的直接证据）、按任务的同步等待（每个任务的同步次数 / 失败数 / 最大耗时，按会话看）、失败样本（最多 20 条）。report.md 的 LLM 章节渲染「摘要调用诊断」小节（任务大小 × 成功率 / 耗时表 + 同步等待一行 + 按任务的同步等待 + 失败样本截断显示）。
- **任务级记账隔离**：每个回放任务（夹具 × 策略）在 `task_scope` 里绑定任务私有计数器，任务级 `llm_usage` 是「本任务作用域内的快照差值」——并发回放（默认 3 线程）下窗口重叠不再把别的任务的调用算进自己；**各任务 `llm_usage` 相加 == 全局计数**（真实调用、缓存命中、失败数与按原因分布、判分调用 / 判分缓存命中、tokens 逐项相等）。**限定**：策略中途抛异常失败的任务，其失败前的调用只计入全局计数（失败结果不带 `llm_usage`）；任务作用域之外的调用（如引擎导入前的调用）同样只计入全局、不计入各任务之和——这两种情况下「各任务相加」会小于全局计数。
- **成本控制**：`reasoning_effort: "low"`（不传 `thinking`）、摘要 `max_tokens = 8192`、`temperature = 0`（接口拒绝 0 时由联调侧调成允许的最小值，参数可配置）；并发线程默认 3（`AUTOCONDENSE_EVAL_THREADS`）；调用上限摘要 400 次 / 判分 600 次（CLI 默认值，`--llm-max-summary-calls` / `--llm-max-judge-calls` 可调；v1.1.0 最终出数那一轮显式传的是摘要 240 次 / 判分 420 次，实际占用见该轮报告的 `llm.summary_budget` / `llm.judge_budget`），超限即停止并如实记账（错误带 `eval_call_budget_exhausted` 标记）；**LLM 模式默认不跑 160k 档**：长会话夹具自动排除（报告注明），显式要求 ≥100k 预算档直接报错退出；`--autonomous-long-only-real-budget` 可把长自主夹具只保留在 160k 真实预算档（最终轮即用此参数）。
- **重试与错误分类**：摘要调用由引擎 `HTTPSummaryRunner` 分类——瞬时错误（超时 / 连接失败 / 5xx / 429 限流）按 `retries` 指数退避重试，401/403 记 `auth` 不重试，其余 4xx 记 `http`，截断（`finish_reason == "length"`）记 `truncated`，响应不合法记 `parse`；429 按响应体 `error.code` 区分（智谱口径）：限流码 1302 / 1305、未识别码与无码按瞬时错误重试，欠费 1113 与用量上限 / 套餐类（1308 / 1310 / 1316–1321 / 1309 / 1311 / 1314 / 1315 / 1313）记 `quota` 不重试；HTTP 200 + 响应体 `error.code` 同口径分类。判分调用（`judge_chat_json`）同口径重试。摘要或判分遇 401/403 或额度类错误码置**运行时级不可用**（`report["llm"]["fatal_reason"]`），之后的摘要任务不再发请求（按 auth 失败提交）、判分跳过并计入 `judge_skipped_after_fatal`——避免欠费/鉴权失败后继续烧请求或把回退误读成真实摘要；瞬时限流（1302/1305）不置不可用，重试耗尽按普通失败记账、后续任务照常调用模型。
- **如实记账口径**（防止把规则回退读成「100% 真实摘要」）：每个任务带 `llm_usage`（真实调用数、缓存命中、失败数与原因分布、用量 tokens、不可用原因）与 `engine_meta`（任务数 / 批次数 / submit 的 state·reason 分布 / partial / 同步调用 / 场景直方图 / 回原文步数，见「指标」一节）；`report.md` 渲染记账表与显眼警示块（失败回退占比高的任务、零真实调用的任务、有未判分探针的任务）与「越压越费」硬检查单列。**引用任何「真实摘要」数字前，先看警示块与失败原因分布**。
- 采样与范围控制：`--only-fixtures name1,name2` 只加载指定夹具；`--llm-max-summary-calls` / `--llm-max-judge-calls` 限制调用次数；`--scope-note` 写入 report 供标明采样范围。

## 模型响应缓存

`eval/llm_cache.py`：按「模型 + system + user + 采样参数」的规范 JSON（键序固定、无空白）的 sha256 做键，文件存储（每条一个文件，临时文件 + 原子替换），线程安全，`stats()` 统计命中 / 未命中 / 条目数。

- 缓存目录由环境变量 **`AUTOCONDENSE_EVAL_LLM_CACHE`** 指定；**未设置或为空时不启用**（行为退化为直连）。
- 键与落盘内容都不含任何密钥：采样参数里出现 api_key / token / authorization 类字段直接抛 `ValueError`。
- 只缓存成功解析的 JSON 响应，坏文件按未命中处理。
- **摘要任务与语义判分都经缓存**（`eval.llm.CachedSummaryRunner` 与 `LLMRuntime.judge`）：键为 `canonical_key(model, system, user, sampling)`，sampling 只含 temperature / max_tokens / reasoning_effort；命中不占调用预算、不计入尝试数，只计缓存命中。
- 重跑只花缓存未命中的部分；最终出数那一次应关缓存或如实标注缓存命中情况（命中 / 未命中 / 条目数进 `report["llm"]["cache"]` 与 report.md 的 LLM 章节）。

## 线程数与延迟

- 线程数由环境变量 **`AUTOCONDENSE_EVAL_THREADS`** 覆盖，默认 3（`eval.replay.eval_threads()`；真实模型评测的线程数口径）；普通夹具与自主夹具两个回放阶段都用线程池并发，结果按原任务顺序写回，引擎本身逐字节确定，并发只影响墙钟时间。
- 离线回放是 CPU 密集，GIL 下多线程不提速、只会放大单步延迟：**`before_turn` 延迟（P95）类指标必须在 `AUTOCONDENSE_EVAL_THREADS=1` 下测**，多线程跑出的延迟数值只可作相对参考。

## 运行方式与复现命令

```bash
# 重新抽取普通夹具 + 校验 + 写 eval/fixtures/*.json（幂等）
python -m eval.extract_fixtures
# 只校验已有全部夹具（含 autonomous）
python -m eval.extract_fixtures --check
# 生成/校验 autonomous 夹具（确定性）
python -m eval.gen_autonomous_fixtures
python -m eval.gen_autonomous_fixtures --check
# 生成/校验多轮消融夹具 multi_turn_ablation.json（确定性）
python -m eval.gen_ablation_fixture
python -m eval.gen_ablation_fixture --check
# 生成/校验纯文字客服夹具 chat_support.json（确定性）
python -m eval.gen_chat_fixture
python -m eval.gen_chat_fixture --check

# 回放评测（默认策略：full,tail_5,whole_summary,autocondense_noprompt,autocondense）
python -m eval.replay --fixtures eval/fixtures --usable-tokens 8000,16000 \
    --out eval/results/report.json
# 离线全量（「最近一次结果」的数据来源：8k/16k 两档 + 160k/20k 真实预算长会话档，
# 6 策略含整块基线；延迟类指标须单线程；--scope-note 为最终出数这一轮的实际取值）
AUTOCONDENSE_EVAL_THREADS=1 python -m eval.replay --fixtures eval/fixtures \
    --usable-tokens 8000,16000 --long-usable-tokens 160000 --long-reserve-tokens 20000 \
    --strategies full,tail_5,whole_summary,autocondense_noprompt,autocondense,blob_baseline \
    --out eval/results/report.json \
    --scope-note "v1.1.0 final offline run on de-identified fixtures (final code; no model; rule fallback only)"

# 假服务故障注入（真实回放 + 真实引擎；零真实模型调用，密钥不参与）
# timeout 模式必须 --timeout（客户端 HTTP 超时）小于 --server-delay（服务端延迟）才真的超时，
# 否则该模式退化成 ok（默认参数 120/1 就是这种情况）；以下参数可复现已提交的 fault_injection.json
python -m eval.fault_inject --fixtures eval/fixtures \
    --fixtures-only chat_support,dev_autocondense --usable-tokens 8000 \
    --timeout 0.5 --server-delay 1 \
    --out eval/results/fault_injection.json

# 真实 LLM 模式（--llm 显式启用；默认输出 report_llm.json / report_llm.md，
# 不覆盖离线的 report.json / report.md；key 只通过环境变量传入，不写入任何文件）
export AUTOCONDENSE_EVAL_API_KEY=<your-key>
# 默认端点与模型：--llm-base-url https://open.bigmodel.cn/api/coding/paas/v4 --llm-model glm-5.3-flash
# 成本控制（docs/架构与逻辑.md §8）：reasoning_effort=low、摘要 max_tokens=8192、temperature=0、
# 调用上限默认摘要 400 次 / 判分 600 次（--llm-max-summary-calls / --llm-max-judge-calls 可调；
# v1.1.0 最终出数那一轮显式传 240 / 420）、线程 3、默认不跑 160k 长会话档
# （--autonomous-long-only-real-budget 把长自主夹具只保留在 160k 真实预算档）
# 同步摘要 runner（硬水位 before_turn 回调）：--llm-sync-timeout 45 --llm-sync-retries 0（默认值）
# 可选：AUTOCONDENSE_EVAL_LLM_CACHE=<缓存目录> 启用响应缓存（重跑只花未命中部分；
# 报告只展示缓存命中 / 未命中 / 条目数，不打印缓存目录路径）
python -m eval.replay --fixtures eval/fixtures --usable-tokens 8000,16000 --llm \
    --out eval/results/report_llm.json

# 评测单测（本地 http.server 桩；不依赖真实 API、不跑大夹具）
python -m pytest tests/test_eval_harness.py tests/test_eval_llm.py -q
```

## 假服务故障模式（测试用）

`tests/test_eval_llm.py` 的 `MockLLMServer` 按请求内容区分「摘要任务」（docs/架构与逻辑.md §6.2 请求 → 合法 `items` / `facts` / `state_delta` / `coverage` 响应）与「语义判分」（→ `{"answered": ..., "answer": ...}`）两种请求，提供 ok / 401 / 402 / badjson（摘要返回非法 JSON，判分正常）/ length / truncate（`finish_reason=length` 且 JSON 不完整）/ timeout / http_500 / http_429 / garbage（HTTP 200 但响应体不是 JSON）以及按请求顺序返回预设结果的 `script` 模式——覆盖摘要任务执行、判分、缓存去重、调用上限、401 后停止请求、逐次诊断与同步 / 后台 runner 接线等失败路径用例；引擎侧（`take_summary_job` / `submit_summary_result` / 同步回调）由承接 docs/架构与逻辑.md §6.1 / §10 契约的假引擎（`FakeEngineV11`）承接。

`eval/fault_inject.py` 的 `FaultLLMServer`（真实回放 + 真实引擎路径的故障注入，见「运行方式与复现命令」）按同样口径提供各模式，其中两处用智谱真实响应体形态：`http_429` 为 **429 + `error.code=1302`**（账户达到速率限制，瞬时限流——客户端按退避重试，**不**记「模型不可用」），`quota` 为 HTTP 200 + `error.code=1310`（达到每周/每月使用上限，官方含义；记 quota → 置「模型不可用」）。`timeout` 模式必须 `--timeout`（客户端 HTTP 超时）小于 `--server-delay`（服务端延迟）才真的超时；硬水位同步调用与后台任务共用该超时（`LLMRuntime` 的 `sync_timeout` 一并传入）。判定口径：每步视图合法（工具调用配对为空 + 当步提示词在视图内）、`hard_breach_steps == 0`、峰值 ≤ 0.9、401/quota 模式标记不可用后假服务请求数为 0、**瞬时故障模式（timeout / badjson / length / http_500 / http_429 / garbage / script）不记「模型不可用」**（运行时 `fatal_reason` 与引擎 submit 状态都没有 unavailable；blob_baseline 与引擎策略共用同一套运行时计数，断言对两者都适用）——一次瞬时限流就把整个会话切到规则，正是 2026-12-26 修复的那次真实事故（详见 `docs/改动记录.md`）。
