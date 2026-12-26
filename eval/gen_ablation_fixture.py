"""确定性生成多轮消融夹具 ``multi_turn_ablation.json``。

用法::

    python -m eval.gen_ablation_fixture          # 写出夹具
    python -m eval.gen_ablation_fixture --check  # 只校验已有夹具

设计目标：
- 15 个真实人类轮（普通 regular 夹具，无 task_board），每轮含用户 prompt、
  assistant 工具调用与 tool result（部分长输出），token 约 20k-30k；
- 场景是一个带认证/配置/API 的小工具持续维护会话，混合新话题、续接、回指与约束/纠正；
- 早期轮（1-3）埋入可被 L3 冷索引丢掉的细节答案，后续轮 prompt 只提旧段的文件名/
  强实体（不重复答案），用于验证 16k 下 prompt-aware 关联能否保住早期原文；
- 12 条探针覆盖 enum / value / identifier / constraint / correction，且
  answer 在 evidence 轮原文中字面存在、不泄漏到后续轮或 question/system。

生成过程完全确定性，不依赖随机数或外部文件。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.common import estimate_messages_tokens, estimate_tokens  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURES_DIR = ROOT / "eval" / "fixtures"
DEFAULT_NAME = "multi_turn_ablation"
TOKEN_TARGET_RANGE = (20_000, 30_000)
EXPECTED_TURNS = 15

SYSTEM_PROMPT = (
    "You are ZCode, a careful coding assistant working on a small local tool. "
    "Use tools to inspect and edit files, follow the user's latest constraints, "
    "and keep changes minimal."
)


def _tool_call(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        },
    }


def _pad(seed: int, target_tokens: int) -> str:
    """生成确定性的英文日志填充，用于把单轮输出撑到目标 token（不含探针答案）。"""
    if target_tokens <= 0:
        return ""
    lines: list[str] = []
    i = 0
    # 每行约 30 token 左右，循环到估算达到目标。
    while estimate_tokens("\n".join(lines)) < target_tokens:
        i += 1
        checksum = ((seed * 131 + i * 2654435761) & 0xFFFFFFFF)
        lines.append(
            f"2026-10-05T10:{i // 60:02d}:{i % 60:02d}Z "
            f"service=workspace seq={seed:02d}{i:04d} stage=checks layer={i % 9 + 1} "
            f"route=/v1/items/{i:04d} latency_ms={(i * 17 + seed) % 413} "
            f"status=ok checksum={checksum:08x} note=deterministic-log"
        )
    return "\n".join(lines)


def _turn(
    turn_no: int,
    user_prompt: str,
    assistant_text: str,
    tool_name: str,
    tool_args: dict[str, Any],
    tool_output: str,
) -> dict[str, Any]:
    """组装一轮：user prompt + assistant(tool_call) + tool result。"""
    call_id = f"call_abl_{turn_no:02d}"
    return {
        "user": {"role": "user", "content": user_prompt},
        "assistant": {
            "role": "assistant",
            "content": assistant_text,
            "tool_calls": [_tool_call(call_id, tool_name, tool_args)],
        },
        "tool": {
            "role": "tool",
            "tool_call_id": call_id,
            "name": tool_name,
            "content": tool_output,
        },
    }


def _turn_plans() -> list[dict[str, Any]]:
    """15 轮确定性内容（每轮固定 tool 调用，部分带长输出）。"""
    return [
        {
            "prompt": (
                "先搭一个本地 auth 小工具的核心认证模块，只写 auth.py，其他文件先别动。"
                "访问令牌用 HMAC 校验，密钥从本地配置读取，默认有效期要写进常量并注明单位。"
            ),
            "assistant": (
                "先创建 auth.py 骨架：令牌签发/校验、默认有效期常量与刷新头都按约定落盘。"
                "默认访问令牌有效期：900 秒；刷新令牌请求头：X-Auth-Refresh。"
            ),
            "tool": "Write",
            "args": {
                "file_path": "auth.py",
                "content": (
                    "import hashlib\nimport hmac\nimport time\n\n"
                    "DEFAULT_ACCESS_TTL = 900  # 默认访问令牌有效期：900 秒\n"
                    'REFRESH_HEADER = "X-Auth-Refresh"\n\n\n'
                    "def decode_access_token(raw: str, secret: bytes) -> dict:\n"
                    "    payload, signature = raw.rsplit(\".\", 1)\n"
                    "    expected = hmac.new(secret, payload.encode(), hashlib.sha256).hexdigest()\n"
                    "    if not hmac.compare_digest(signature, expected):\n"
                    "        raise ValueError(\"invalid signature\")\n"
                    "    return {\"payload\": payload, \"ttl\": DEFAULT_ACCESS_TTL, \"now\": int(time.time())}\n"
                ),
            },
            "output": (
                "File created successfully at: auth.py\n"
                "默认访问令牌有效期：900 秒。\n"
                "刷新令牌请求头：X-Auth-Refresh。"
            ),
            "pad_tokens": 0,
        },
        {
            "prompt": (
                "接着加一个身份提供方适配层，只写 providers/oidc.py，覆盖两种认证模式，"
                "并把签名错误码定义清楚。"
            ),
            "assistant": (
                "创建 providers/oidc.py，适配两种认证模式。"
                "支持的认证模式：cookie-only | bearer-dual；签名错误码：AUTH-4017。"
            ),
            "tool": "Write",
            "args": {
                "file_path": "providers/oidc.py",
                "content": (
                    'SUPPORTED_MODES = "cookie-only | bearer-dual"\n'
                    'BAD_SIGNATURE_CODE = "AUTH-4017"\n\n\n'
                    "def exchange_code(code: str, verifier: str) -> dict:\n"
                    "    if not code or not verifier:\n"
                    "        raise ValueError(BAD_SIGNATURE_CODE)\n"
                    "    return {\"subject\": \"local-user\", \"mode\": SUPPORTED_MODES}\n"
                ),
            },
            "output": (
                "File created successfully at: providers/oidc.py\n"
                "支持的认证模式：cookie-only | bearer-dual\n"
                "签名错误码：AUTH-4017"
            ),
            "pad_tokens": 0,
        },
        {
            "prompt": (
                "先停一下，不要继续扩展新接口。刚才的刷新窗口太短，纠正一下："
                "refresh 窗口改为 120 秒，别再用 300 秒。另外，所有错误响应必须带 request_id，"
                "不能只返回 error。请把这两条落到 session_store.py 的会话刷新逻辑里。"
            ),
            "assistant": "按纠正调整 session_store.py 的刷新窗口，并在错误封装里保留追踪字段。",
            "tool": "Write",
            "args": {
                "file_path": "session_store.py",
                "content": (
                    "REFRESH_WINDOW_SECONDS = 120\n\n\n"
                    "def refresh_session(record: dict, now: int) -> dict:\n"
                    "    updated = dict(record)\n"
                    "    updated[\"expires_at\"] = now + REFRESH_WINDOW_SECONDS\n"
                    "    return updated\n\n\n"
                    "def error_payload(message: str, request_id: str) -> dict:\n"
                    "    return {\"error\": message, \"request_id\": request_id}\n"
                ),
            },
            "output": (
                "File created successfully at: session_store.py\n"
                "会话刷新窗口已更新，错误响应字段已补齐。"
            ),
            "pad_tokens": 0,
        },
        {
            "prompt": (
                "好，核心先这样。现在补 API 网关，只写 api_gateway.py："
                "暴露健康检查、令牌校验和刷新三个路由，返回统一 JSON。"
            ),
            "assistant": "创建 api_gateway.py，先落三个路由与统一响应结构。",
            "tool": "Write",
            "args": {
                "file_path": "api_gateway.py",
                "content": (
                    "from http.server import BaseHTTPRequestHandler\n\n"
                    "ROUTES = (\"/health\", \"/v1/verify\", \"/v1/refresh\")\n\n\n"
                    "class GatewayHandler(BaseHTTPRequestHandler):\n"
                    "    def do_GET(self):\n"
                    "        if self.path == \"/health\":\n"
                    "            return self._json(200, {\"status\": \"ok\"})\n"
                    "        return self._json(404, {\"error\": \"not_found\"})\n\n"
                    "    def _json(self, code: int, payload: dict) -> None:\n"
                    "        body = json.dumps(payload).encode()\n"
                    "        self.send_response(code)\n"
                    "        self.end_headers()\n"
                    "        self.wfile.write(body)\n"
                ),
            },
            "output": "File created successfully at: api_gateway.py",
            "pad_tokens": 2300,
        },
        {
            "prompt": (
                "给网关加配置加载，写 settings_loader.py；默认从 TOML 读配置，"
                "环境变量只覆盖端口。"
            ),
            "assistant": "创建 settings_loader.py，实现 TOML 默认值与端口覆盖。",
            "tool": "Write",
            "args": {
                "file_path": "settings_loader.py",
                "content": (
                    "import os\nimport tomllib\n\n\n"
                    "def load_settings(path: str = \"settings.toml\") -> dict:\n"
                    "    with open(path, \"rb\") as fh:\n"
                    "        data = tomllib.load(fh)\n"
                    "    port = int(os.environ.get(\"GATEWAY_PORT\", data.get(\"port\", 8765)))\n"
                    "    data[\"port\"] = port\n"
                    "    return data\n"
                ),
            },
            "output": "File created successfully at: settings_loader.py",
            "pad_tokens": 3000,
        },
        {
            "prompt": (
                "写一个内存凭据仓库 credential_store.py，支持 put/get/delete，"
                "并补一个单元测试文件 tests/test_gateway.py。"
            ),
            "assistant": "创建 credential_store.py 的基础仓库实现，随后补测试。",
            "tool": "Write",
            "args": {
                "file_path": "credential_store.py",
                "content": (
                    "class CredentialStore:\n"
                    "    def __init__(self):\n"
                    "        self._items = {}\n\n"
                    "    def put(self, key: str, value: str) -> None:\n"
                    "        self._items[key] = value\n\n"
                    "    def get(self, key: str) -> str | None:\n"
                    "        return self._items.get(key)\n\n"
                    "    def delete(self, key: str) -> bool:\n"
                    "        return self._items.pop(key, None) is not None\n"
                ),
            },
            "output": "File created successfully at: credential_store.py",
            "pad_tokens": 2800,
        },
        {
            "prompt": (
                "补请求日志中间件，修改 api_gateway.py，把请求追踪头写回响应；"
                "同时列出错误码映射和默认限流阈值。"
            ),
            "assistant": (
                "在 api_gateway.py 加日志中间件并整理错误码映射。"
                "错误码映射：E_BAD_SIGNATURE | E_EXPIRED_TOKEN | E_RATE_LIMITED。"
                "默认限流阈值：每分钟 60 次。"
            ),
            "tool": "Edit",
            "args": {
                "file_path": "api_gateway.py",
                "old_string": "    def do_GET(self):",
                "new_string": "    def do_GET(self):\n        self._trace = \"X-Request-Trace\"",
            },
            "output": "The file api_gateway.py has been updated successfully.",
            "pad_tokens": 2400,
        },
        {
            "prompt": (
                "给 credential_store.py 和 api_gateway.py 补批量导入与过期清理，"
                "并更新 tests/test_gateway.py。"
            ),
            "assistant": (
                "补批量导入与过期清理：每批最多 64 条；新增函数 purge_expired_credentials。"
            ),
            "tool": "Edit",
            "args": {
                "file_path": "credential_store.py",
                "old_string": "    def delete(self, key: str) -> bool:",
                "new_string": (
                    "    def purge_expired_credentials(self, now: int) -> int:\n"
                    "        return 0\n\n"
                    "    def delete(self, key: str) -> bool:"
                ),
            },
            "output": "The file credential_store.py has been updated successfully.",
            "pad_tokens": 2600,
        },
        {
            "prompt": (
                "写 CLI 报表入口 cli_report.py，导出凭据统计和使用趋势，输出 JSON 报表。"
            ),
            "assistant": (
                "创建 cli_report.py，报表分段枚举：active / expiring_soon / expired，输出 JSON 报表。"
            ),
            "tool": "Write",
            "args": {
                "file_path": "cli_report.py",
                "content": (
                    "import json\n\n"
                    "BUCKETS = (\"active\", \"expiring_soon\", \"expired\")\n\n\n"
                    "def build_report(rows: list[dict]) -> dict:\n"
                    "    counts = {bucket: 0 for bucket in BUCKETS}\n"
                    "    for row in rows:\n"
                    "        counts[row.get(\"bucket\", \"active\")] = counts.get(row.get(\"bucket\", \"active\"), 0) + 1\n"
                    "    return {\"schema\": 2, \"counts\": counts}\n\n\n"
                    "if __name__ == \"__main__\":\n"
                    "    print(json.dumps(build_report([]), ensure_ascii=False))\n"
                ),
            },
            "output": "File created successfully at: cli_report.py",
            "pad_tokens": 2300,
        },
        {
            "prompt": (
                "给 cli_report.py 加 --since 过滤和 --limit 校验；"
                "参数非法时退出码不要用 1，改成 2，并把用法写到 docs/RUNBOOK.md。"
            ),
            "assistant": "为 cli_report.py 加参数校验，并写 docs/RUNBOOK.md 用法说明。",
            "tool": "Write",
            "args": {
                "file_path": "docs/RUNBOOK.md",
                "content": (
                    "# Runbook\n\n"
                    "## Report\n\n"
                    "python cli_report.py --limit 20\n"
                ),
            },
            "output": "File created successfully at: docs/RUNBOOK.md",
            "pad_tokens": 1400,
        },
        {
            "prompt": (
                "继续。把网关失败重试整理成退避策略，更新 api_gateway.py 里的 retry helper，"
                "并补一条测试用例。"
            ),
            "assistant": "把网关重试整理成确定性退避 helper，并补对应测试。",
            "tool": "Edit",
            "args": {
                "file_path": "api_gateway.py",
                "old_string": "ROUTES = (\"/health\", \"/v1/verify\", \"/v1/refresh\")",
                "new_string": "ROUTES = (\"/health\", \"/v1/verify\", \"/v1/refresh\")\nRETRY_LIMIT = 4",
            },
            "output": "The file api_gateway.py has been updated successfully.",
            "pad_tokens": 1400,
        },
        {
            "prompt": (
                "补全 docs/RUNBOOK.md 的故障排查章节，再写冒烟脚本 smoke_check.py。"
                "冒烟脚本不要用真实网络，只允许访问 127.0.0.1，并支持 --strict 模式。"
            ),
            "assistant": "补 Runbook 故障排查，并创建只访问本地回环的 smoke_check.py。",
            "tool": "Write",
            "args": {
                "file_path": "smoke_check.py",
                "content": (
                    "import argparse\n\n"
                    "HOST = \"127.0.0.1\"\n\n\n"
                    "def main() -> int:\n"
                    "    parser = argparse.ArgumentParser()\n"
                    "    parser.add_argument(\"--strict\", action=\"store_true\")\n"
                    "    args = parser.parse_args()\n"
                    "    print({\"host\": HOST, \"strict\": args.strict})\n"
                    "    return 0\n\n\n"
                    "if __name__ == \"__main__\":\n"
                    "    raise SystemExit(main())\n"
                ),
            },
            "output": "File created successfully at: smoke_check.py",
            "pad_tokens": 1200,
        },
        {
            "prompt": (
                "统一 api_gateway.py 的错误响应格式：所有错误都返回 JSON；"
                "另外把重试和限流配置接到 settings_loader.py。"
            ),
            "assistant": "统一 api_gateway.py 错误 JSON 格式，并接入 settings_loader.py 配置。",
            "tool": "Edit",
            "args": {
                "file_path": "settings_loader.py",
                "old_string": "    return data",
                "new_string": "    data.setdefault(\"retry_limit\", 4)\n    data.setdefault(\"rate_limit\", 60)\n    return data",
            },
            "output": "The file settings_loader.py has been updated successfully.",
            "pad_tokens": 900,
        },
        {
            "prompt": (
                "回到最早的三个核心文件 auth.py、providers/oidc.py 和 session_store.py，"
                "核对一下：默认 TTL 和刷新请求头是什么？支持哪些认证模式？"
                "refresh 窗口纠正成了多少、错误响应约束是什么？不要改代码，只列核对结果。"
            ),
            "assistant": "按索引核对三个旧模块，不改代码；先跑现有测试确认基线。",
            "tool": "Bash",
            "args": {"command": "python -m unittest discover -s tests -v"},
            "output": "Ran 12 tests in 0.041s\n\nOK",
            "pad_tokens": 600,
        },
        {
            "prompt": (
                "最后跑一遍冒烟检查与报表校验，整理交付说明 docs/RUNBOOK.md 的验证章节。"
            ),
            "assistant": "跑冒烟与报表校验，并补交付说明的验证章节。",
            "tool": "Bash",
            "args": {"command": "python smoke_check.py --strict && python cli_report.py --limit 5"},
            "output": '{"host": "127.0.0.1", "strict": true}\n{"schema": 2, "counts": {"active": 0, "expiring_soon": 0, "expired": 0}}',
            "pad_tokens": 700,
        },
    ]


def _probes() -> list[dict[str, Any]]:
    """12 条探针：5 条早期轮（1-3）在 turn 14 提问，其余分布在 11-15 轮。"""
    rows = [
        # probe_id, type, evidence_turn, ask_turn, question, answer
        ("abl_v1", "value", 1, 14, "第 1 轮 auth.py 的默认访问令牌有效期（含单位）原文是什么？", "900 秒"),
        ("abl_i1", "identifier", 1, 14, "第 1 轮约定刷新令牌使用的 HTTP 请求头名是什么？", "X-Auth-Refresh"),
        ("abl_e1", "enum", 2, 14, "第 2 轮 providers/oidc.py 支持的两种认证模式原文是什么？", "cookie-only | bearer-dual"),
        ("abl_c1", "constraint", 3, 14, "第 3 轮用户对错误响应提出的约束原话是什么？", "所有错误响应必须带 request_id"),
        ("abl_c2", "correction", 3, 14, "第 3 轮用户把 refresh 窗口纠正成多少秒？", "refresh 窗口改为 120 秒"),
        ("abl_i3", "identifier", 2, 14, "第 2 轮 providers/oidc.py 定义的签名错误码是什么？", "AUTH-4017"),
        ("abl_e2", "enum", 7, 11, "第 7 轮整理的错误码映射包含哪三个错误码？", "E_BAD_SIGNATURE | E_EXPIRED_TOKEN | E_RATE_LIMITED"),
        ("abl_v2", "value", 7, 11, "第 7 轮记录的默认限流阈值是多少？", "每分钟 60 次"),
        ("abl_i2", "identifier", 8, 12, "第 8 轮新增的过期清理函数名是什么？", "purge_expired_credentials"),
        ("abl_e3", "enum", 9, 13, "第 9 轮 cli_report.py 使用的报表分段枚举是什么？", "active / expiring_soon / expired"),
        ("abl_c3", "correction", 10, 14, "第 10 轮用户对 cli_report.py 非法参数退出码的纠正原话是什么？", "退出码不要用 1，改成 2"),
        ("abl_c4", "constraint", 12, 15, "第 12 轮用户对冒烟脚本网络访问范围的约束原话是什么？", "冒烟脚本不要用真实网络，只允许访问 127.0.0.1"),
    ]
    return [
        {
            "probe_id": pid,
            "ask_turn": ask,
            "question": question,
            "answer": answer,
            "type": ptype,
            "evidence_seg_turn": ev,
            "evidence_turn": ev,
        }
        for pid, ptype, ev, ask, question, answer in rows
    ]


def generate_ablation_fixture() -> dict[str, Any]:
    """确定性构造 multi_turn_ablation 夹具字典。"""
    plans = _turn_plans()
    assert len(plans) == EXPECTED_TURNS
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for idx, plan in enumerate(plans, start=1):
        output = plan["output"]
        pad = _pad(idx, int(plan.get("pad_tokens", 0)))
        if pad:
            output = output + "\n" + pad
        turn = _turn(idx, plan["prompt"], plan["assistant"], plan["tool"], plan["args"], output)
        messages.extend([turn["user"], turn["assistant"], turn["tool"]])

    # 延迟导入避免把 eval.extract_fixtures 的模块级常量在包外脚本执行时重复加载。
    from eval.extract_fixtures import build_turn_index, find_empty_turns, validate_fixture  # type: ignore

    turns = build_turn_index(messages)
    turn_tokens = [
        estimate_messages_tokens(messages[t["start"] : t["end"]]) for t in turns
    ]
    fixture: dict[str, Any] = {
        "name": DEFAULT_NAME,
        "source": "synthetic:eval/gen_ablation_fixture.py",
        "format": "openai",
        "messages": messages,
        "probes": _probes(),
        "meta": {
            "description": (
                "确定性合成的多轮小工具维护会话（15 个真实人类轮，含早期细节探针与"
                "后续强实体回指，用于 16k prompt_aware 消融）"
            ),
            "turns": len(turns),
            "message_count": len(messages),
            "estimated_tokens": estimate_messages_tokens(messages),
            "token_target": list(TOKEN_TARGET_RANGE),
            "turn_tokens": turn_tokens,
            "provenance": {
                "kind": "synthetic",
                "generator": "eval/gen_ablation_fixture.py",
                "note": "完全确定性生成，不读取外部会话或网络；无凭证、无截断。",
            },
            "excluded_empty_turns": [],
            "redaction_count": 0,
            "truncation_count": 0,
            "truncations": [],
        },
    }
    # 生成器自带基本断言，避免调参时产出非法夹具。
    if find_empty_turns(messages, turns):
        raise AssertionError(f"存在空轮: {find_empty_turns(messages, turns)}")
    issues = validate_fixture(fixture)
    if issues:
        raise AssertionError("生成夹具未通过校验: " + "; ".join(issues))
    return fixture


def write_ablation_fixture(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> Path:
    fixture = generate_ablation_fixture()
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    path = fixtures_dir / f"{DEFAULT_NAME}.json"
    path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def check_ablation_fixture(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> list[str]:
    path = fixtures_dir / f"{DEFAULT_NAME}.json"
    if not path.exists():
        return [f"夹具不存在: {path}"]
    existing = json.loads(path.read_text(encoding="utf-8"))
    expected = generate_ablation_fixture()
    issues: list[str] = []
    if existing != expected:
        issues.append("已有夹具与生成器输出不一致（不幂等）")
    from eval.extract_fixtures import validate_fixture  # type: ignore

    issues.extend(validate_fixture(existing))
    meta = existing.get("meta") or {}
    tokens = estimate_messages_tokens(existing.get("messages") or [])
    if not (TOKEN_TARGET_RANGE[0] <= tokens <= TOKEN_TARGET_RANGE[1]):
        issues.append(f"token 估算 {tokens} 不在 {TOKEN_TARGET_RANGE[0]}-{TOKEN_TARGET_RANGE[1]} 范围内")
    if len(build_turns(existing.get("messages") or [])) != EXPECTED_TURNS:
        issues.append(f"真实人类轮数不是 {EXPECTED_TURNS}")
    if meta.get("turns") != EXPECTED_TURNS:
        issues.append("meta.turns 与实际轮数不一致")
    return issues


def build_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from eval.extract_fixtures import build_turn_index  # type: ignore

    return build_turn_index(messages)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成/校验多轮消融夹具 multi_turn_ablation.json")
    parser.add_argument("--check", action="store_true", help="只校验已有夹具，不写盘")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR, help="夹具目录")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    if args.check:
        issues = check_ablation_fixture(args.fixtures_dir)
        path = args.fixtures_dir / f"{DEFAULT_NAME}.json"
        fixture_tokens = 0
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            fixture_tokens = estimate_messages_tokens(existing.get("messages") or [])
        print(
            f"[check-ablation] {DEFAULT_NAME}: turns={EXPECTED_TURNS} tokens={fixture_tokens} "
            f"issues={len(issues)}"
        )
        for issue in issues:
            print(f"  - {issue}")
        return 1 if issues else 0

    path = write_ablation_fixture(args.fixtures_dir)
    fixture = generate_ablation_fixture()
    print(
        f"[ablation] {DEFAULT_NAME}: turns={fixture['meta']['turns']} "
        f"msgs={fixture['meta']['message_count']} tokens={fixture['meta']['estimated_tokens']} "
        f"probes={len(fixture['probes'])} -> {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
