# 假服务故障注入报告

- 生成时间：`2026-12-26T19:33:39+0800`；范围备注：—
- 路径：真实回放与真实引擎（`run_autocondense_strategy` / `run_blob_baseline`），摘要端点指向本机假服务 `eval.fault_inject.FaultLLMServer`；语义判分不参与。
- 预算：usable_tokens=8000，reserve_tokens=1500；断言：每步视图合法（工具调用配对为空 + 当步提示词在视图内）、`hard_breach_steps == 0`、`max_view_over_budget ≤ 0.9`、401/quota 模式标记不可用后假服务请求数为 0、瞬时故障模式（timeout/badjson/length/http_500/http_429/garbage/script）不记「模型不可用」。
- 用例数：40；通过：22；失败：18。

## 结果表

| 模式 | 夹具 | 策略 | 步数 | 全步视图合法 | 硬破步 | 峰值 | 不可用原因 | 摘要失败分布 | submit 状态 | fallback 分布 | 规则补缺 | 同步调用 | 服务端请求 | 不可用后请求 | 结论 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ok | chat_support | autocondense | 60 | 是 | 0 | 0.871 | — | — | done×32 | — | 0 | 0 | 32 | — | PASS |
| ok | chat_support | blob_baseline | 60 | 是 | 0 | 0.778 | — | — | — | — | 0 | 0 | 21 | — | PASS |
| ok | dev_autocondense | autocondense | 4 | 是 | 0 | 0.802 | — | — | done×8 pending×2 | — | 0 | 4 | 14 | — | PASS |
| ok | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.062 | — | — | — | — | 0 | 0 | 1 | — | FAIL |
| 401 | chat_support | autocondense | 60 | 是 | 0 | 0.898 | [auth] 鉴权失败（HTTP 401）{"error": "unauthorized"} | auth×2 | unavailable×2 | — | 0 | 0 | 1 | 0 | PASS |
| 401 | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | [auth] 鉴权失败（HTTP 401）{"error": "unauthorized"} | auth×38 | — | — | 0 | 0 | 1 | 0 | FAIL |
| 401 | dev_autocondense | autocondense | 4 | 是 | 0 | 0.896 | [auth] 鉴权失败（HTTP 401）{"error": "unauthorized"} | auth×2 | unavailable×2 | auth×2 | 0 | 0 | 1 | 0 | PASS |
| 401 | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | [auth] 鉴权失败（HTTP 401）{"error": "unauthorized"} | auth×1 | — | — | 0 | 0 | 1 | 0 | FAIL |
| quota | chat_support | autocondense | 60 | 是 | 0 | 0.898 | [quota] 服务端返回错误（code=1310） | quota×1 auth×1 | unavailable×2 | — | 0 | 0 | 1 | 0 | PASS |
| quota | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | [quota] 服务端返回错误（code=1310） | auth×37 quota×1 | — | — | 0 | 0 | 1 | 0 | FAIL |
| quota | dev_autocondense | autocondense | 4 | 是 | 0 | 0.896 | [quota] 服务端返回错误（code=1310） | quota×1 auth×1 | unavailable×2 | quota×1 auth×1 | 0 | 0 | 1 | 0 | PASS |
| quota | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | [quota] 服务端返回错误（code=1310） | quota×1 | — | — | 0 | 0 | 1 | 0 | FAIL |
| timeout | chat_support | autocondense | 60 | 是 | 0 | 0.856 | — | timeout×38 | failed×38 | — | 0 | 0 | 114 | — | PASS |
| timeout | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | — | timeout×38 | — | — | 0 | 0 | 114 | — | FAIL |
| timeout | dev_autocondense | autocondense | 4 | 是 | 0 | 0.796 | — | timeout×12 | failed×8 | timeout×4 | 0 | 4 | 36 | — | PASS |
| timeout | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | — | timeout×1 | — | — | 0 | 0 | 3 | — | FAIL |
| badjson | chat_support | autocondense | 60 | 是 | 0 | 0.899 | — | parse×268 | pending×184 failed×78 | sync_fail_streak×16 parse×6 | 0 | 6 | 268 | — | PASS |
| badjson | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | — | parse×38 | — | — | 0 | 0 | 38 | — | FAIL |
| badjson | dev_autocondense | autocondense | 4 | 是 | 0 | 0.852 | — | parse×22 | pending×10 failed×8 | parse×4 | 0 | 4 | 22 | — | PASS |
| badjson | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | — | parse×1 | — | — | 0 | 0 | 1 | — | FAIL |
| length | chat_support | autocondense | 60 | 是 | 0 | 0.899 | — | truncated×268 | pending×184 failed×78 | sync_fail_streak×16 truncated×6 | 0 | 6 | 268 | — | PASS |
| length | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | — | truncated×38 | — | — | 0 | 0 | 38 | — | FAIL |
| length | dev_autocondense | autocondense | 4 | 是 | 0 | 0.852 | — | truncated×22 | pending×10 failed×8 | truncated×4 | 0 | 4 | 22 | — | PASS |
| length | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | — | truncated×1 | — | — | 0 | 0 | 1 | — | FAIL |
| http_500 | chat_support | autocondense | 60 | 是 | 0 | 0.856 | — | http×38 | failed×38 | — | 0 | 0 | 114 | — | PASS |
| http_500 | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | — | http×38 | — | — | 0 | 0 | 114 | — | FAIL |
| http_500 | dev_autocondense | autocondense | 4 | 是 | 0 | 0.796 | — | http×12 | failed×8 | http×4 | 0 | 4 | 36 | — | PASS |
| http_500 | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | — | http×1 | — | — | 0 | 0 | 3 | — | FAIL |
| http_429 | chat_support | autocondense | 60 | 是 | 0 | 0.856 | — | http×38 | failed×38 | — | 0 | 0 | 114 | — | PASS |
| http_429 | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | — | http×38 | — | — | 0 | 0 | 114 | — | FAIL |
| http_429 | dev_autocondense | autocondense | 4 | 是 | 0 | 0.796 | — | http×12 | failed×8 | http×4 | 0 | 4 | 36 | — | PASS |
| http_429 | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | — | http×1 | — | — | 0 | 0 | 3 | — | FAIL |
| garbage | chat_support | autocondense | 60 | 是 | 0 | 0.899 | — | parse×268 | pending×184 failed×78 | sync_fail_streak×16 parse×6 | 0 | 6 | 268 | — | PASS |
| garbage | chat_support | blob_baseline | 60 | 是 | 30 | 1.493 | — | parse×38 | — | — | 0 | 0 | 38 | — | FAIL |
| garbage | dev_autocondense | autocondense | 4 | 是 | 0 | 0.852 | — | parse×22 | pending×10 failed×8 | parse×4 | 0 | 4 | 22 | — | PASS |
| garbage | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.419 | — | parse×1 | — | — | 0 | 0 | 1 | — | FAIL |
| script | chat_support | autocondense | 60 | 是 | 0 | 0.871 | — | — | done×32 | — | 0 | 0 | 32 | — | PASS |
| script | chat_support | blob_baseline | 60 | 是 | 0 | 0.778 | — | — | — | — | 0 | 0 | 21 | — | PASS |
| script | dev_autocondense | autocondense | 4 | 是 | 0 | 0.802 | — | — | done×8 pending×2 | — | 0 | 4 | 14 | — | PASS |
| script | dev_autocondense | blob_baseline | 4 | 是 | 2 | 2.062 | — | — | — | — | 0 | 0 | 1 | — | FAIL |

## 失败用例明细（断言不迁就结果，如实记录）

- `ok` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.062>0.9
- `401` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `401` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `quota` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `quota` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `timeout` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `timeout` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `badjson` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `badjson` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `length` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `length` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `http_500` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `http_500` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `http_429` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `http_429` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `garbage` × `chat_support` × `blob_baseline`：hard_breach_steps=30；max_view_over_budget=1.493>0.9
- `garbage` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.419>0.9
- `script` × `dev_autocondense` × `blob_baseline`：hard_breach_steps=2；max_view_over_budget=2.062>0.9

## 局限说明

- 假服务不校验鉴权；`http_429` 用智谱真实限流响应体（429 + `error.code=1302`，瞬时限流，客户端按退避重试、不记不可用），`http_500`/`http_429` 均由客户端退避重试覆盖；timeout 模式靠客户端更小的超时触发。
- `blob_baseline` 摘要失败时按设计保留上一版摘要块（无规则兜底），持续故障下视图可能超预算——属被测策略行为，如实记录不视为入口错误。
- `requests_after_fatal` 的口径：模式统一故障时首个请求即致命源，其后假服务不应再收到请求（`服务端请求 - 1`）。
