# autocondense

**A context-compression engine that edits what the model sees — directly.**

`v1.1.0` · Python 3.10+ · zero runtime dependencies (standard library only) · Apache-2.0

English | [中文](README.zh-CN.md)

## What it is

autocondense sits between a host and the model. Each turn it builds a **view**: the exact message list to send to the model. The host sends `View.messages` instead of the raw history.

The v1.1 summary pipeline in one sentence: **the algorithm decides what to compress, the model writes it following the algorithm, and rules handle everything that must not be written and the fallback path.**

- **Direct view.** `before_turn()` returns `View.messages`, already in the host's message format (`openai`, `anthropic`, `gemini`, or `openai_responses`).
- **Independent.** A plain Python library with no MCP server, no hooks, no host-specific plugin. It works with any host that can call a few functions.
- **One session-level summary blob, one big model call.** Compressed content lives in a single conversation-level summary block stored as items (so each item can be judged individually) and rendered as one block. One compression is one large model call — not four small calls per closed segment. Below the soft watermark (0.7) the engine makes **zero** model calls; jobs are throttled so small calls accumulate into big ones.
- **Three scenarios, one compression plan.** A new prompt after a finished task, a user interrupting an unfinished task, and an autonomous long-run hitting the threshold all go through the same `plan_compression` function; only the effective query differs (current prompt / prompt fused with the active task / a virtual prompt built from the task board and working state).
- **Lazy trigger with joint rewrite.** At the soft watermark the algorithm nominates stale items and protects what must not be deleted; the model rules on each nominee (`keep` / `superseded` / `dropped`); the algorithm validates the result (coverage check, dedup, verbatim fact check, size caps). Items the model did not touch are carried over verbatim by the engine.
- **Prompt priority over the watermark.** The watermark (soft 0.7 / hard 0.9) decides *when* to compress; the current prompt decides *what to keep*. The current user prompt is never compressed and always sits at the end of the view. The raw tail window is computed from the remaining budget (minimum `tail_min_turns=2` turns), not a fixed round count. Segments related to the prompt may fold back into raw text while the budget allows — task recovery ("continue what you were doing") gets its details back with zero model calls.
- **A half-written summary cannot break the context.** Retries with exponential backoff; auth failures mark the model unavailable and switch the session to rules; truncated or invalid output is retried in halves down to a single segment; a partial result is completed with rule items and marked for rewrite instead of being discarded; a crash between writes recovers from the blob file. After any failure the next `before_turn` still returns a valid view under the hard watermark.
- **Offline by default.** Without a `summary_runner` the engine never calls a model: same input, same output, deterministically. Folding happens in `before_turn` by rules when the soft watermark is crossed.
- **Interruptions with resume cards.** Pass a `task_board` and new prompts are classified into `continue` / `new_task` / `redirect` / `pause` / `cancel` / `resume`; paused or cancelled tasks stay visible in a `【暂停任务】` resume card holding goal, progress, next step, key files, captured values, and retrievable segment pointers. Without a `task_board`, none of this machinery activates.
- **Model presets.** `Config.from_model()` matches 18 preset profiles (GPT, Claude, Gemini, Grok, DeepSeek, Qwen, Kimi, GLM, Doubao, MiniMax, …) filling window budgets, CJK/ASCII token-ratio coefficients, `api_format`, and reasoning-passback requirements; unknown models fall back to `generic`.
- **Path-aware matching.** Entities match by path: same-named files in different directories are not the same entity; a bare filename still refers back to a directory path (`app.py` ↔ `src/app.py`).
- **Archive + recall.** The full conversation is kept append-only in `facts.jsonl`. `context_recall()` (BM25 literal search) and `context_open_segment()` return exact old text; `recall_tool_specs()` returns the two tool schemas for the host to register with the model. Eviction is not deletion.

## How it works

```
host messages (append-only truth)
        │
        │ ① before_turn(...) — at most one sync model call, only at the hard watermark
        ▼
  ingest facts → split segments → effective query → compression plan → assemble
        │
        ├─ constraints & facts block (only for already-folded segments)
        ├─ summary blob (one session-level block)
        ├─ index rows + user-quote tombstones
        ├─ raw tail (budget window) + prompt-related segments
        └─ current user prompt
        │
        ▼
  View.messages  ──► send to the model
        │
        │ ② after_turn(...) — prepares a summary job at the soft watermark; never folds
        ▼
  close segments → throttled summary job → constraints/facts → state delta → index
        │
        │ ③ host runs the job in the background
        ▼
  take_summary_job → your model call → submit_summary_result (or error)
        │
        │ recall tools
        ▼
  context_recall / context_open_segment ──► facts.jsonl archive
```

Retention levels: **L0** raw messages, **L3** folded into the blob (index row shown), **L4** folded with the index row hidden because the line cap is exhausted. There is no intermediate "archive" level: a segment is either raw in the view or inside the summary blob.

## Documentation

- [`docs/架构与逻辑.md`](docs/架构与逻辑.md) — architecture, compression plan, blob model, the one-big-call contract, joint rewrite, robustness table, and the full integration contract (Chinese).
- [`docs/改动记录.md`](docs/改动记录.md) — change log, including the v1.1 breaking changes (Chinese).
- [`docs/压缩效果评测报告.md`](docs/压缩效果评测报告.md) — compression evaluation report (Chinese).
- [`docs/实验报告-算法模型联合压缩.md`](docs/实验报告-算法模型联合压缩.md) — experiment report for the joint algorithm + model compression (Chinese).
- [`eval/README.md`](eval/README.md) — replay evaluation harness: strategies, fixtures, metrics, caching (Chinese).

## Quick start

Requirements: Python 3.10+, no runtime dependencies.

```bash
pip install -e .
# or, with no install:
PYTHONPATH=. python examples/demo_host.py
```

### Offline rules mode (no model at all)

Without a `summary_runner` the engine never calls a model and is fully deterministic:

```python
from autocondense import CondenseEngine, Config

cfg = Config.from_model("claude-sonnet-5.6")   # or Config() for the default budget
engine = CondenseEngine("./autocondense-data", cfg)          # summary_runner defaults to None
fmt = cfg.api_format or "openai"

tools = engine.recall_tool_specs()  # register context_recall / context_open_segment with the host

messages = [{"role": "user", "content": "Inspect src/app.py; use pnpm."}]
prompt = messages[-1]["content"]

# 1) before building the model request
view = engine.before_turn("session-1", prompt, messages, fmt=fmt)
# send view.messages to the model — not the raw messages list

# ... the host appends the model reply and tool results to messages ...
# 2) after the turn: closure, bookkeeping; a summary job is prepared past the soft watermark
result = engine.after_turn("session-1", messages, fmt=fmt)
# offline: result["summary_job"] is always None; rules fold inside before_turn

# 3) optional: inside a turn when the context is about to overflow
view = engine.squeeze("session-1", view, context_tokens=..., budget_tokens=cfg.usable_budget())
```

### Host-with-model contract (one big call)

To let a model write the summaries, implement the runner protocol — a callable that takes the job dict (containing `request`) and returns the parsed response dict:

```python
import os
from autocondense import HTTPSummaryRunner, SummaryRunnerError

# Built-in runner: OpenAI-compatible Chat Completions over urllib.
# API keys come from the environment, never from code or files.
runner = HTTPSummaryRunner(
    base_url="https://api.example.com/v1",
    api_key=os.environ["AUTOCONDENSE_EVAL_API_KEY"],
    model="glm-5.3-flash",
    timeout=120.0,
    max_tokens=8192,
    extra_body={"reasoning_effort": "low"},  # for models with mandatory thinking
    retries=2,
)

engine = CondenseEngine("./autocondense-data", cfg, summary_runner=runner)

# Per turn:
result = engine.after_turn(sid, messages, task_board=board, fmt=fmt)
job = result.get("summary_job")            # or engine.take_summary_job(sid)
if job:                                     # run in the background, serial or concurrent
    try:
        answer = runner(job)                # or your own call on job["request"]["system"/"user"]
        engine.submit_summary_result(sid, job["job_id"], answer)
    except SummaryRunnerError as exc:
        engine.submit_summary_result(sid, job["job_id"], None, error=str(exc))

# before_turn may sync-call the runner once, only at the hard watermark with the job unfinished;
# pass it explicitly (otherwise rules are used):
view = engine.before_turn(sid, prompt, messages, task_board=board, usage=usage, fmt=fmt,
                          summary_runner=runner)
```

Runner protocol: callable, input is the job `dict` (with `request`), output is the parsed `dict`; on failure raise an exception or return `None`. `SummaryRunnerError(kind=...)` distinguishes `timeout` / `http` / `auth` / `quota` / `truncated` / `parse` / `bad_response`; `auth` and `quota` mark the model unavailable for the rest of the session (rules take over, no more requests — on any path, background jobs and the hard-watermark sync call alike). The built-in `HTTPSummaryRunner` treats HTTP 429 rate limits (Zhipu error codes 1302 / 1305), 5xx and network errors as transient and retries them with exponential backoff; only 401/403 and quota-class codes (out of credit / usage cap / plan: 1113, 1308–1311, 1313–1321) mark the model unavailable. Large jobs are split into batches (`summary_batch_max_tokens`); keep calling `take_summary_job` while the job stays `pending`.

The engine itself never sends requests and has no model configuration: which model writes summaries is entirely the host's choice. By default the host runs the job with its own main model; to save money, point `summary_runner` at a cheaper one — e.g. `HTTPSummaryRunner(..., model="...")` — the job contract is model-agnostic.

Host contract:

1. Keep raw messages append-only; do not delete or rewrite them.
2. Send `view.messages` to the model, not the raw history.
3. Register the recall tools if the host supports tools; if it cannot, set `Config(has_recall_tool=False)`.

## Public API

| Symbol | Description |
|---|---|
| `CondenseEngine(store_dir, config=None, summary_runner=None)` | Main engine. `summary_runner` is the callable that executes summary jobs; `None` means fully offline rules. |
| `Config` | Dataclass with all thresholds. `Config.from_model(model, **overrides)` fills `preset`, `api_format`, budgets, token ratios, and `reasoning_passback`; unknown models fall back to `generic`. |
| `View` | Dataclass with `messages` (request payload) and `meta` (statistics/strategy). |
| `estimate_tokens(text, cjk=None, ascii=None)` | Token estimate; defaults are CJK×1.0 + other×0.25, rounded up. |
| `HTTPSummaryRunner` | Built-in runner (`autocondense.summary_job`, also exported from the package root): OpenAI-compatible Chat Completions over stdlib `urllib`, detects `finish_reason == "length"`, accumulates token usage on `runner.usage`. |
| `SummaryRunnerError` | Runner failure with `kind`: `timeout` / `http` / `auth` / `quota` / `truncated` / `parse` / `bad_response`. Defined in `autocondense.summarize`, exported from the package root. |
| `recall_tool_specs()` | Module-level helper returning the two recall tool schemas (same as `engine.recall_tool_specs()`). |

### Engine methods

| Method | Signature | Returns / behavior |
|---|---|---|
| `before_turn` | `before_turn(session_id, prompt, messages, task_board=None, usage=None, fmt="openai", summary_runner=None)` | `View`. Ingests appended facts and performs the folding part of the compression plan. Calls a model at most once — synchronously via `summary_runner`, only at the hard watermark with the pending job unfinished; without it, rules fold instead. `usage["context_tokens"]`, if supplied, is preferred for the watermark. |
| `after_turn` | `after_turn(session_id, messages, task_board=None, fmt="openai")` | `dict` with `summary_job` (when a job was prepared), `folded`, `closed`, `constraints_added`, `state_version`, `turn`, `seg_id`. Prepares at the soft watermark; never folds. |
| `take_summary_job` | `take_summary_job(session_id)` | Current job description (this batch's `request`), or `None`. Call again while the job stays `pending` to fetch the next batch. Runs a crash-recovery check first (blob written but job state not → remaining batches rebuilt from the written set). |
| `submit_summary_result` | `submit_summary_result(session_id, job_id, result=None, error="")` | Submit the parsed response `dict` for the current batch, or `None` + `error` on failure. Idempotent per `job_id`; stale results are dropped and the job is rebuilt against the current blob version. Returns a bookkeeping `dict`: `state` (`done` / `pending` / `failed` / `ignored` / `unavailable`), `reason` (failure kind), `batch_index`, `batch_total`, `partial`, `written_seg_ids`, `uncovered_seg_ids`, `issues`. |
| `squeeze` | `squeeze(session_id, view, context_tokens, budget_tokens)` | `View`. Masks old tool results with visible pointers when needed; returns the original view when conditions are not met. |
| `context_recall` | `context_recall(session_id, query, top_k=5)` | `list[dict]`, each `{"seg_id", "turn", "text", "score"}`; BM25 search over the append-only archive. |
| `context_open_segment` | `context_open_segment(session_id, seg_id)` | `str`: the full text of a segment (all message units). |
| `recall_tool_specs` | `recall_tool_specs()` | `list[dict]`: OpenAI function-calling-style schemas for `context_recall` and `context_open_segment`. |

### Three scenarios

| Scenario | Effective query | What happens |
|---|---|---|
| A. New prompt, previous task finished | The current prompt | Relevance is computed against the prompt; related segments stay raw, the rest folds once the watermark demands it |
| B. User interrupts an unfinished task | Prompt + active tasks from the task board, **fused into one query** | Task events are detected (redirect, pause, new task, cancel, resume); interrupted tasks go to the resume card; the fused query drives the same algorithm |
| C. Threshold hit mid-task (autonomous long-run) | A **virtual prompt** built from the task board + working state | No new prompt; the turn is split at milestones; the algorithm folds by the virtual prompt |

### `View.meta` fields

| Field | Type | Meaning |
|---|---|---|
| `compression_event` | `bool` | Whether this turn triggered a compression event. |
| `prompt_class` | `str` | Prompt classification used by retention (`continue`, `backref`, `new_topic`). |
| `token_estimate` | `int` | Estimated tokens of this view. |
| `history_tokens` | `int` | Estimated tokens of the full facts layer. |
| `levels` | `dict[str, str]` | `seg_id → L0/L3/L4`, sorted by key. |
| `summary` | `dict` | `blob_version`, `blob_source` (`llm` / `rule` / `mixed`), `folded_seg_ids` (segments actually collapsed this turn), `reactivated_seg_ids` (segments folded back to raw this turn), `pending_job`, `sync_call`, `fallback_reason`, `scene` (A / B / C), `rule_item_count`, `partial`. `sync_call` is true when a hard-watermark sync call was *initiated* this turn — success or failure both count (the user waited either way). `fallback_reason` is `""` on model success; otherwise the failure kind (`auth` / `quota` / `timeout` / `http` / `truncated` / `parse` / `bad_response` / `empty_coverage`) or `no_runner` / `no_candidates` / `insufficient_after_sync` (sync call happened but the remaining unwritten segments folded by rules). `partial: true` when segments still await a model rewrite. |
| `prefix_stable` | `bool` | True when this turn was an incremental append. |
| `fmt` | `str` | Normalized message format used for this view. |
| `turn` | `int` | Current user-turn number. |
| `budget_tokens` | `int` | Usable budget (`Config.usable_budget()`). |
| `watermark_tokens` | `int` | Context watermark: host usage if supplied, otherwise estimate. |
| `active_constraints` | `int` | Number of active (non-voided) constraint entries. |
| `segments` | `int` | Number of segments seen so far. |
| `task_event` | `str` | `""` / `continue` / `new_task` / `redirect` / `pause` / `cancel` / `resume`. |
| `active_task` | `dict` or `None` | Summary of the first active task. |
| `fact_ingest` | `dict` | Present only on fact-ingest anomalies. |
| `budget_breach` | `dict` | Present when the view still exceeds the hard watermark after every fallback: `reason`, `token_estimate`, `budget`, `hard_target`. Cleared once back under the watermark. |
| `hard_relief` | `dict` | Applied last-resort steps (`cold_index_trim`, `state_block_shrink`, `tail_squeeze`, `tail_squeeze_recent_rounds`, `constraints_fifo`) with per-step savings. |
| `dropped_user_excerpts` | `list[str]` | `seg_id`s of user-quote tombstone lines dropped last by the hard-watermark fallback. |

`squeeze()` adds a `squeeze` sub-dict to `View.meta` when it actually masks tool results.

### Summary blob storage

Compressed content lives in `blob.json` (one per session, atomic writes):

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

Item `kind`: `done` / `wip` / `files` / `errors` / `decisions` / `open`. `status`: `keep` / `superseded` / `dropped`. `origin`: `llm` or `rule`. `archived` items are saved but not rendered because the blob cap (`blob_max_tokens`) is exhausted — low-value kinds are hidden first (`wip → done → open → errors → files → decisions`), and concrete values like order numbers are hidden last. `written_seg_ids` (a segment has items/facts written for it — grows only) and `covered_seg_ids` (a segment is out of the raw view) are separate sets; an item, its facts, and its index row render only while the segment stays folded. User facts from the model go to `constraints.json` with `kind: fact` (verbatim-validated), capped separately by `facts_max_tokens`.

### Store layout

```text
<store_dir>/
  sessions/
    <safe_session_id>/
      facts.jsonl        # append-only normalized facts (never shortened)
      session.json       # session metadata
      segments.json      # per-segment runtime state
      blob.json          # session-level summary blob
      summary_job.json   # the single active summary job
      constraints.json   # append-only constraints + verbatim user facts
      state.json         # working state + version history
      index.json         # seg_id → index rows
      last_view.json     # previous view (messages, meta, covered_seq)
```

## Message formats (`fmt`)

`fmt` is normalized case-insensitively. Supported canonical formats and aliases:

| Canonical `fmt` | Aliases | Shape |
|---|---|---|
| `openai` | `openai_chat`, `openai-chat`, `chat`, `chat_completions` | Chat Completions `messages`; `system` is kept; assistant `tool_calls` + `role: "tool"` with `tool_call_id`; `reasoning_content` maps to a reasoning block. |
| `anthropic` | `anthropic_messages`, `anthropic-messages`, `messages` | Messages-style `messages` with content blocks; `tool_use` / `tool_result` pairs; `thinking` keeps its `signature`; `redacted_thinking` is preserved as an opaque block. Top-level `system` is not included in `View.messages`; pass it separately. |
| `gemini` | `gemini_generate_content`, `gemini-generate-content`, `generate_content` | `contents[]` with `role: "user" / "model"` and `parts[]`; `functionCall` / `functionResponse`; `thought` parts and `thoughtSignature` are preserved. A `system` role is exported as a user part. |
| `openai_responses` | `openai-responses`, `responses` | Responses `input` item array: `message`, `reasoning` (including `encrypted_content`), `function_call`, `function_call_output`; raw item data is retained for round-tripping. |

Conversion guarantees: reasoning blocks and signatures are kept; tool calls and tool results stay paired; `squeeze` only rewrites tool-result content to a visible pointer and keeps the envelope + `tool_call_id`. Unknown formats raise `ValueError`. `autocondense.formats.check_tool_pairing(messages, fmt)` is available for validation.

## Model presets

`Config.from_model(model)` matches model names case-insensitively by substring/regex and fills the preset; unknown names fall back to `generic`. Presets are derived from [`docs/模型上下文规格调研.md`](docs/模型上下文规格调研.md); the source of truth is [`autocondense/presets.py`](autocondense/presets.py).

| Preset / example match | `context_window` | Recommended usable | `api_format` | Reasoning passback |
|---|---:|---:|---|---|
| `gpt-6.x` (`gpt-6.3-astra`, `gpt-6`) | 1,050,000 | 870,000 | `openai_responses` | `required` |
| `gpt-5.5` (`gpt-5.5`) | 1,050,000 | 870,000 | `openai_responses` | `required` |
| `claude-5.x` (`claude-sonnet-5.6`, `claude-opus-5.6`, `claude-haiku-5.5`) | 1,000,000 | 822,000 | `anthropic` | `required` |
| `claude-4.x` (`claude-opus-4.6`) | 200,000 | 130,000 | `anthropic` | `required` |
| `gemini-4.x` (`gemini-4-carbon`, `gemini-helium`) | 1,048,576 | 868,000 | `gemini` | `required` |
| `gemini-3.x` (`gemini-3.1-pro-preview`) | 1,048,576 | 930,000 | `gemini` | `required` |
| `grok-4.7` (`grok-4.7`) | 500,000 | 347,000 | `openai_responses` | `required` |
| `grok-4.3` (`grok-4.3`) | 1,000,000 | 822,000 | `openai_responses` | `required` |
| `deepseek-v4` (`deepseek-v4-pro`, `deepseek-flash`) | 1,000,000 | 822,000 | `openai` | `required` |
| `qwen4-max` (`qwen4-max`, `qwen3.8-max`) | 1,000,000 | 819,000 | `openai` | `optional` |
| `kimi-k3` (`kimi-k3`, `kimi-k3.1-pro`) | 1,048,576 | 865,000 | `openai` | `required` |
| `glm-5.4` (`glm-5.4`) | 1,048,576 | 865,000 | `openai` | `required` |
| `doubao-seed-2.x` (`doubao-seed-2.2-turbo`) | 1,048,576 | 868,000 | `openai` | `required` |
| `minimax-m4` (`MiniMax-M4`) | 1,000,000 | 822,000 | `anthropic` | `required` |
| `meta-muse` (`muse-spark-1.3`) | 1,048,576 | 868,000 | `openai_responses` | `optional` |
| `llama-4-scout` (`llama-4-scout`) | 10,000,000 | 8,988,000 | `openai` | `ignored` |
| `mistral-large-4` (`mistral-large-4`) | 1,000,000 | 688,000 | `openai` | `ignored` |
| `generic` (unknown model) | 200,000 | 160,000 | `openai` | `optional` |

`Config.from_model` also accepts overrides, e.g. `Config.from_model("claude-sonnet-5.6", usable_tokens=700_000)`. Use `cfg.api_format` as the `fmt` argument when calling the engine. Note on reasoning passback: presets marked `required` come from vendors that require reasoning blocks to be returned verbatim; once a segment folds into the blob its raw reasoning blocks leave the view, so hosts on those vendors must handle compensation in their adapter — the engine has none built in.

## Configuration defaults

`Config` fields and defaults (aligned with `autocondense/config.py`). New in v1.1:

| Field | Default | Meaning |
|---|---:|---|
| `blob_max_tokens` | `0` | Render cap for the summary blob; 0 = auto `min(6000, usable × 20%)`. |
| `blob_item_max_chars` | `400` | Per-item cap, verbatim truncation. |
| `blob_nominate_age` | `6` | Turns since an item was last mentioned before it is nominated for rewrite. |
| `blob_protect_turns` | `3` | Items mentioned within this many recent turns are protected from dropping. |
| `summary_batch_max_tokens` | `8000` | Max raw segment text per batch sent to the model; larger jobs split. |
| `summary_max_retries` | `2` | Retries for transient errors (exponential backoff). |
| `summary_sync_max_fail_streak` | `3` | Hard-watermark sync-call circuit breaker: after this many consecutive sync-call failures the session stops initiating sync calls and folds by rules (`fallback_reason` records `sync_fail_streak`) until any model result succeeds again; `0` or `None` disables the breaker. |
| `summary_min_job_tokens` | `0` | Minimum stale-segment raw text before a job is prepared; 0 = auto `max(500, usable × 8%)` (job throttling). |
| `tail_min_turns` | `2` | Recent turns kept even when the budget is tight. |
| `facts_max_tokens` | `600` | Cap for the facts block (same mechanism as constraints, counted separately). |

Changed meaning: `tail_turns` now defaults to `0` — no round-count cap, budget only; a non-zero value is an upper bound on the raw tail window, not a fixed count.

Unchanged fields: `model`, `api_format`, `preset`, `cjk_tokens_per_char` (1.0), `ascii_tokens_per_char` (0.25), `reasoning_passback`, `usable_tokens` (160000), `context_window` (200000), `output_reserve` (16000), `safety_margin` (4000), `soft_threshold` (0.7), `hard_threshold` (0.9), `reserve_tokens` (20000), `tail_turns` (0), `user_summary_age` (20 — index rows keep the verbatim user-request core sentence below this age, then switch to a one-line paraphrase), `compress_hysteresis` (0.75 — intra-turn compression folds to soft target × this factor), `constraint_max_tokens` (2000), `state_max_tokens` (1500), `cold_index_max_lines` (40), `squeeze_keep_tool_turns` (3), `squeeze_read_exempt_bytes` (65536), `squeeze_min_savings_ratio` (0.1), `has_recall_tool` (True), `related_top_k` (3), `prompt_aware` (True), `prompt_priority` (True), `milestone_max_steps` (12), `budget_split_keep_rounds` (2), `l4_user_excerpt_chars` (120), `l4_user_lines_max_tokens` (0), `hard_relief_cold_index_keep_lines` (12), `hard_relief_tail_squeeze_min_bytes` (512), `hard_relief_tail_squeeze_head_bytes` (600), `hard_relief_tail_squeeze_tail_bytes` (200), `hard_relief_constraints_keep_recent_turns` (2).

## Evaluation

**Offline headline numbers** (rules-based folding, zero model calls; full run of 7 fixtures × 8k/16k + a 160k real-budget profile, single-threaded, `generated_at` 2026-12-26T20:00:27+0800 on de-identified fixtures; source of truth: `eval/results/report.json`):

Pressure profile 8k (5 regular fixtures, 60 probes / 21 constraints):

| Strategy | View ratio | Final ratio | In-view recall | Recall + tools | Constraint retention | Hard-breach steps |
|---|---:|---:|---:|---:|---:|---:|
| `autocondense` | 0.720 | 0.463 | 70.0% | 98.3% | 90.5% | 0 |
| `whole_summary` | 0.631 | 0.356 | 58.3% | — | 100.0% | 8 |
| `blob_baseline` | 0.612 | 0.270 | 51.7% | — | 71.4% | 8 |

Regular profile 16k:

| Strategy | View ratio | Final ratio | In-view recall | Recall + tools | Constraint retention | Hard-breach steps |
|---|---:|---:|---:|---:|---:|---:|
| `autocondense` | 0.906 | 0.757 | 88.3% | 98.3% | 100.0% | 0 |
| `whole_summary` | 0.819 | 0.356 | 58.3% | — | 100.0% | 2 |
| `blob_baseline` | 0.849 | 0.301 | 60.0% | — | 85.7% | 5 |

The engine stays under the hard watermark in every profile (peak 0.899625 at 8k, 0.876625 at 16k); on the 160k real-budget long fixture it recalls 11/12 in-view, 12/12 with the recall tool, and trips the compression path once. These are offline numbers with rule-based folding; real-model numbers live in [`docs/实验报告-算法模型联合压缩.md`](docs/实验报告-算法模型联合压缩.md), full tables in [`docs/压缩效果评测报告.md`](docs/压缩效果评测报告.md). In the final real-model run (final code, no response cache, de-identified fixtures) all 164 summary calls succeeded with zero rule fallbacks, and the engine's hard-breach steps stay 0 under the real model too — the cost is latency: the hard-watermark sync call makes the user wait (P95 9.1 s at 8k), see the experiment report §7.3. Scene coverage note: the replay fixtures exercise scenes A (regular fixtures) and B (autonomous fixtures replay with a prompt and an active task board at every step); scene C (no new prompt) is covered by unit tests only, not by fixture-level evaluation.

- **Entry point.** `AUTOCONDENSE_EVAL_THREADS=1 python -m eval.replay --fixtures eval/fixtures --usable-tokens 8000,16000 --long-usable-tokens 160000 --long-reserve-tokens 20000 --strategies full,tail_5,whole_summary,autocondense_noprompt,autocondense,blob_baseline --out eval/results/report.json --scope-note "v1.1.0 final offline run on de-identified fixtures (final code; no model; rule fallback only)"` (see [`eval/README.md`](eval/README.md) for all flags).
- **Strategies.** `full` (whole history), `tail_5` (recent turns only), `whole_summary` (mainstream whole-history summary baseline), `autocondense_noprompt` (engine with `prompt_aware=False`), `autocondense` (the engine, with and without the recall tool), plus `blob_baseline` (whole-blob summary baseline following the same one-big-call request contract).
- **Metrics.** View ratio, probe recall in-view and with the recall tool, constraint retention, budget pressure (peak view/budget, hard-breach steps, soft-overflow steps), prefix stability, and the token ledgers `view_tokens_total` / `full_tokens_total` (per-strategy sums over the whole run; the engine's `view_tokens_total` must stay below `full_tokens_total`, otherwise compression costs more than it saves). Semantic scoring (real-model runs) reports `unjudged` and `complete` per strategy so unjudged probes can never inflate a percentage.
- **Real-model runs.** API keys pass only through the environment variable `AUTOCONDENSE_EVAL_API_KEY`; model responses can be cached via `AUTOCONDENSE_EVAL_LLM_CACHE` to make reruns cheap; thread count via `AUTOCONDENSE_EVAL_THREADS`.

## Privacy notes

- Three fixtures in `eval/fixtures/` (`dev_autocondense`, `kernel_long_session`, `regular_session_3`) were extracted from real sessions and are **de-identified**: credentials and local personal information (username, user-directory paths, session and subagent IDs, emails / phone numbers / private IPs) are replaced with placeholders; host system prompts and host-injected context messages are replaced with length-preserving neutral placeholder text (token counts preserved). De-identification is wired into the extraction pipeline (`eval/deidentify.py`), so re-extraction de-identifies too, and `python -m eval.extract_fixtures --check` scans for residual personal information.
- `chat_support.json` is fully synthetic (a customer-support shoe-shop conversation with placeholder values); so are `multi_turn_ablation.json` and the two `autonomous_*` fixtures.

## Limitations and honest notes

- **Item text is not mechanically verifiable.** The model may condense item text (that is its value over rules); "no information beyond the segment text" is enforced only by the system prompt, not by the algorithm. Facts and constraints are verbatim-checked and dropped otherwise.
- **Empty window between soft and hard.** Before the model's summary lands, the view shows rule items or raw text; on small budgets that turn is lower quality. Segments whose task is unfinished stay raw between the soft and hard watermark by design.
- **Sync call at the hard watermark.** When the deadline hits with the job unfinished, `before_turn` calls the model synchronously and the user waits once; models with mandatory thinking take at least a few seconds per call. Background jobs occupy one of the host's concurrency slots. Long autonomous sessions (scenario C) hit this path more often by design: background jobs only *write*, the actual collapse still waits for the hard watermark. When sync calls keep failing, the engine stops initiating them after `summary_sync_max_fail_streak` (3) consecutive failures and folds by rules instead, until any model result succeeds again.
- **Intra-view recall for middle-aged segments may drop.** The retired middle archive tier leaves "not new, not old" segments with just an index row plus recall; how much in-view recall this costs is measured by the evaluation, not asserted here.
- **State block dominates for pure-text sessions.** Zero-tool-call conversations (customer support style) carry a comparatively large working-state block, which eats into the raw window on small budgets.
- **Threading.** The engine does not guarantee thread safety; hosts that share one engine instance across threads must serialize calls themselves.
- **Token estimates.** Local token counts use per-model CJK/ASCII coefficients and are estimates, not tokenizer-exact. Pass real `usage["context_tokens"]` for tight budgets.
- **Reasoning passback.** Folding a segment removes its raw reasoning blocks from the view (they remain in `facts.jsonl`). Vendors that require full reasoning passback need adapter-level compensation.
- **Recall is BM25 literal search**; no vector retrieval, no end-to-end task-success metric.

## Repository layout

```text
autocondense/           # engine package (standard library only)
  __init__.py           # public exports
  engine.py             # CondenseEngine: compression plan, take/submit job, before/after/squeeze/recall
  summary_job.py        # HTTPSummaryRunner, response parsing/validation, retries and error kinds
  config.py             # Config and model preset loading
  presets.py            # model presets and regex matching
  formats.py            # openai / anthropic / gemini / openai_responses conversion
  summarize.py          # rule folding/extraction, SummaryRunnerError, blob item validation
  recall.py             # BM25 archive search, context_open_segment, tool schemas
  store.py              # per-session append-only store, blob.json / summary_job.json
  assembler.py, classify.py, constraints.py, indexing.py, scoring.py, segmenter.py,
  squeeze.py, state.py, tasks.py, tokens.py, textutil.py, view.py
eval/                   # replay harness, fixtures, results
examples/demo_host.py   # minimal host integration
docs/                   # architecture, change log, evaluation report, experiment report, research notes
tests/                  # pytest suite
```

## License

Apache-2.0 — see [`LICENSE`](LICENSE).
