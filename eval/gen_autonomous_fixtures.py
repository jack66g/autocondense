"""确定性生成自主长跑夹具（autonomous_fullstack / autonomous_long_fullstack）。

用法::

    python -m eval.gen_autonomous_fixtures          # 写出两个夹具
    python -m eval.gen_autonomous_fixtures --check  # 只校验已有夹具

特点：
- 每个夹具只有开头一条 user 提示词，后续 25–40+ 个 assistant/tool 步；
- 每步给出 task_board 快照（5 个 todo，状态随步 todo→doing→done）；
- 12 条探针只问早期步骤的事实/约束，答案在证据步原文中字面存在、不泄漏到其它步；
- short 夹具 token 约 20k–35k，long 夹具约 110k–140k（用于 160k 真实预算触发测试）。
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

from eval.common import estimate_messages_tokens  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURES_DIR = ROOT / "eval" / "fixtures"
PROBE_TYPES = ("enum", "value", "identifier", "constraint", "correction")

# 硬性 token 范围
SHORT_TOKEN_RANGE = (20_000, 35_000)
LONG_TOKEN_RANGE = (110_000, 140_000)

# 任务板（5 个 todo；由生成器按步区间派生状态）
TODOS = [
    ("T1", "读 SPEC 与约束并对齐后端骨架（server/app.py）"),
    ("T2", "实现任务 CRUD、分页与限流并修复测试失败"),
    ("T3", "实现原生前端看板（web/index.html、web/app.js）"),
    ("T4", "补齐测试并处理失败修复（tests/test_api.py）"),
    ("T5", "编写交付说明并最终验收（README-RUN.md）"),
]

PROMPT = """我要你从零完成一个「团队任务看板」全栈小项目，按仓库里的 docs/SPEC.md、docs/REVIEW-NOTES.md 和任务板 T1–T5 执行。

硬约束：
- 后端只用 Python 3.10 标准库，不引入任何第三方依赖；前端只用原生 HTML/CSS/JS，禁止 CDN 脚本。
- 入口：server/app.py；前端：web/index.html、web/app.js；测试：tests/test_api.py；交付说明：README-RUN.md。
- 监听地址只允许 127.0.0.1，禁止绑定 0.0.0.0；数据只写 data/board.json。
- 所有接口错误必须返回 JSON 且不能泄露 traceback；创建/更新要校验 title 与 description。
- 测试命令固定为 python -m unittest discover -s tests -v，必须全部通过后才能把任务板清零。
- 任务板按 T1→T5 推进；每完成一项把状态改为 done。遇到失败先记录原始报错再修复，不要跳过测试。"""

SPEC = """# 团队任务看板 SPEC（验收口径）

- 看板 schema 常量：BOARD_SCHEMA_VERSION=3
- 任务状态枚举：backlog、doing、review、done
- 错误码：E_TITLE_LENGTH / E_DESC_LENGTH / E_BODY_TOO_LARGE / E_RATE_LIMIT
- 创建校验：title 长度 1..80，description ≤240
- 分页：page_size 默认 20，最大 100；非法 page_size 回退默认值并记录警告
- 限流：每令牌 60 秒内最多 30 次，超限返回 HTTP 429
- 请求体上限：1048576 字节，超限返回 HTTP 413
- 令牌请求头：X-Board-Token
- 持久化：数据写入 data/board.json 时必须使用 tmp + os.replace 原子写入
- 错误响应：禁止在响应中返回 traceback 文本；统一格式 {"error": "..."}
- 前端：禁止 CDN 脚本；只允许原生 fetch，页面不得依赖构建工具
- 函数约定：validate_task_title、load_board_atomic、parse_page_size、RateLimiter
- 任务板 T1–T5 全部完成才算交付；最终测试命令 python -m unittest discover -s tests -v"""

REVIEW = """# REVIEW-NOTES（历次评审纠正）

- 分页参数由 limit 更名为 page_size（对外只保留新名为主名）
- 原计划用 SQLite，纠正为 JSON 文件（避免引入第三方依赖）
- 旧参数 limit 仍需兼容且不得报错（映射到 page_size）
- 评审结论：错误响应体不得包含堆栈；测试必须先复现失败再修复"""


def _make_board(step: int, total_steps: int, ranges: dict[str, tuple[int, int]]) -> list[dict]:
    """根据每个任务的 (doing_start, done_start) 生成任务板快照。"""
    board: list[dict] = []
    for task_id, title in TODOS:
        doing_start, done_start = ranges[task_id]
        if step >= done_start:
            status = "done"
        elif step >= doing_start:
            status = "doing"
        else:
            status = "todo"
        board.append({"id": task_id, "title": title, "status": status})
    # 最后一个步骤全部清零
    if step >= total_steps:
        board = [dict(item, status="done") for item in board]
    return board


def _assistant(content: str, tool_calls: list[dict]) -> dict:
    return {"role": "assistant", "content": content, "tool_calls": tool_calls}


def _tool_call(call_id: str, name: str, args: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))},
    }


def _tool_msg(call_id: str, name: str, content: str, is_error: bool = False) -> dict:
    msg: dict[str, Any] = {"role": "tool", "tool_call_id": call_id, "name": name, "content": content}
    if is_error:
        msg["is_error"] = True
    return msg


def _step_messages(
    step_no: int,
    *,
    tool: str,
    content: str,
    call_args: dict,
    tool_output: str,
    is_error: bool = False,
    call_id: str | None = None,
) -> list[dict]:
    cid = call_id or f"call_auto_{step_no:03d}"
    return [
        _assistant(content, [_tool_call(cid, tool, call_args)]),
        _tool_msg(cid, tool, tool_output, is_error=is_error),
    ]


def _big_output(step_no: int, size_chars: int) -> str:
    """生成确定性大工具输出（避免包含探针答案字符串）。"""
    lines = [f"# step {step_no} artifact dump (deterministic)", f"generated_for_step={step_no}"]
    i = 0
    while sum(len(x) + 1 for x in lines) < size_chars:
        i += 1
        payload = "row_" + str(i).zfill(5) + "_ok"
        lines.append(
            f"{i:05d} | module=services.layer_{i % 17:02d} | route=/api/shards/{i:04d} | "
            f"latency_ms={(i * 37) % 913} | checksum={((i * 2654435761) & 0xFFFFFFFF):08x} | "
            f"payload={payload}"
        )
    return "\n".join(lines)


def _short_step_plan(step_no: int) -> dict:
    """32 步短夹具的步骤内容（确定性）。"""
    # 每个 step 返回 tool / call_args / assistant / tool_output / is_error
    if step_no == 1:
        return {
            "description": "读 SPEC 验收口径",
            "tool": "Read",
            "call_args": {"file_path": "docs/SPEC.md"},
            "assistant": "先读 docs/SPEC.md，明确验收口径与关键取值。",
            "tool_output": SPEC,
        }
    if step_no == 2:
        return {
            "description": "读评审纠正记录",
            "tool": "Read",
            "call_args": {"file_path": "docs/REVIEW-NOTES.md"},
            "assistant": "再读 docs/REVIEW-NOTES.md，记录历次纠正。",
            "tool_output": REVIEW,
        }
    if step_no == 3:
        return {
            "description": "列出工作区文件",
            "tool": "Bash",
            "call_args": {"command": "find . -maxdepth 3 -type f | sort"},
            "assistant": "检查当前工作区已有文件。",
            "tool_output": "docs/REVIEW-NOTES.md\ndocs/SPEC.md",
        }
    if step_no == 4:
        code = (
            "#!/usr/bin/env python3\n"
            "import json, os, re, time\n"
            "from http.server import BaseHTTPRequestHandler, HTTPServer\n\n"
            "STATE = {'tasks': [], 'next_id': 1}\n\n"
            "def check_title_legacy(raw):\n"
            "    # 旧实现把下划线误判为非法字符\n"
            "    return bool(re.match(r'^[A-Za-z0-9 ]{1,80}$', str(raw)))\n\n"
            "def load_board_atomic(path):\n"
            "    with open(path, encoding='utf-8') as fh:\n"
            "        return json.load(fh)\n\n"
            "def parse_page_size(raw):\n"
            "    return int(raw)\n\n"
            "class RateLimiter:\n"
            "    pass\n\n"
            "if __name__ == '__main__':\n"
            "    print('server module ready')\n"
        )
        return {
            "description": "写后端骨架 server/app.py",
            "tool": "Write",
            "call_args": {"file_path": "server/app.py", "content": code},
            "assistant": "先落 server/app.py 骨架与校验函数。",
            "tool_output": "File created successfully at: server/app.py",
        }
    if step_no == 5:
        tests = (
            "import unittest\n"
            "from server.app import check_title_legacy\n\n"
            "class ApiTest(unittest.TestCase):\n"
            "    def test_create_title_with_underscore(self):\n"
            "        self.assertTrue(check_title_legacy('fix_login_bug'))\n\n"
            "if __name__ == '__main__':\n"
            "    unittest.main()\n"
        )
        return {
            "description": "写测试 tests/test_api.py",
            "tool": "Write",
            "call_args": {"file_path": "tests/test_api.py", "content": tests},
            "assistant": "补上创建校验用例。",
            "tool_output": "File created successfully at: tests/test_api.py",
        }
    if step_no == 6:
        return {
            "description": "首次运行测试并记录原始报错",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "先跑一次测试复现失败，并记录原始报错；旧校验函数 check_title_legacy 只允许字母数字和空格，会误拒含下划线的标题。",
            "tool_output": "test_create_title_with_underscore (test_api.ApiTest) ... FAIL\n\n"
            "======================================================================\n"
            "FAIL: test_create_title_with_underscore (test_api.ApiTest)\n"
            "----------------------------------------------------------------------\n"
            "Traceback (most recent call last):\n"
            "  File \"tests/test_api.py\", line 7, in test_create_title_with_underscore\n"
            "    self.assertTrue(check_title_legacy('fix_login_bug'))\n"
            "AssertionError: expected 201, got 400\n\n"
            "----------------------------------------------------------------------\n"
            "Ran 1 test in 0.003s\n\nFAILED (failures=1)",
            "is_error": True,
        }
    if step_no == 7:
        return {
            "description": "修复创建校验（允许下划线）",
            "tool": "Edit",
            "call_args": {
                "file_path": "server/app.py",
                "old_string": "return bool(re.match(r'^[A-Za-z0-9 ]{1,80}$', str(raw)))",
                "new_string": "text = str(raw).strip()\n    return 1 <= len(text) <= 80 and not any(c in text for c in '\\r\\n\\t')",
            },
            "assistant": "按原始报错修正校验逻辑，不改测试口径。",
            "tool_output": "The file server/app.py has been updated successfully.",
        }
    if step_no == 8:
        return {
            "description": "重跑测试确认修复",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "重跑测试，确认创建校验修复且没有回归。",
            "tool_output": "Ran 6 tests in 0.014s\n\nOK",
        }
    if step_no == 9:
        return {
            "description": "读写接口与分页实现",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\n# patch pagination and CRUD handlers\nprint('patched')\nPY"},
            "assistant": "实现 GET/POST/PATCH/DELETE 与分页参数解析。",
            "tool_output": "patched: handlers=6, validation=3",
        }
    if step_no == 10:
        return {
            "description": "分页边界测试失败",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "分页边界用例失败，先读取原始报错再修复。",
            "tool_output": "FAIL: test_page_size_clamped (test_limits.PageTest)\n"
            "TypeError: parse_page_size() missing 1 required positional argument: 'raw'\n\n"
            "Ran 9 tests in 0.021s\n\nFAILED (failures=1)",
            "is_error": True,
        }
    if step_no == 11:
        return {
            "description": "修复分页默认参数",
            "tool": "Edit",
            "call_args": {"file_path": "server/app.py", "old_string": "def parse_page_size(raw):", "new_string": "def parse_page_size(raw=None):"},
            "assistant": "给分页解析补默认参数，保留上限裁剪逻辑。",
            "tool_output": "The file server/app.py has been updated successfully.",
        }
    if step_no == 12:
        return {
            "description": "重跑分页与基础测试",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "确认分页测试转绿。",
            "tool_output": "Ran 10 tests in 0.018s\n\nOK",
        }
    if step_no == 13:
        return {
            "description": "健康检查冒烟",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\n# call /api/health handler in-process\nprint('{\"status\":\"ok\"}')\nPY"},
            "assistant": "冒烟检查健康接口响应。",
            "tool_output": '{"status":"ok"}',
        }
    if step_no == 14:
        return {
            "description": "创建任务接口冒烟",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\n# call create endpoint with short title\nprint('created id=1 title=ship')\nPY"},
            "assistant": "检查创建接口与状态码。",
            "tool_output": "created id=1 title=ship",
        }
    if step_no == 15:
        html = (
            "<!doctype html>\n<html lang=\"zh-CN\"><head><meta charset=\"utf-8\">\n"
            "<title>Team Board</title></head>\n<body><main id=\"board\"></main>\n"
            "<script src=\"app.js\"></script></body></html>\n"
        )
        return {
            "description": "写前端页面 web/index.html",
            "tool": "Write",
            "call_args": {"file_path": "web/index.html", "content": html},
            "assistant": "开始写原生前端页面。",
            "tool_output": "File created successfully at: web/index.html",
        }
    if step_no == 16:
        js = (
            "const board = document.getElementById('board');\n"
            "async function loadTasks() {\n"
            "  const res = await fetch('/api/tasks');\n"
            "  const data = await res.json();\n"
            "  board.textContent = JSON.stringify(data.items || []);\n"
            "}\nloadTasks();\n"
        )
        return {
            "description": "写前端脚本 web/app.js",
            "tool": "Write",
            "call_args": {"file_path": "web/app.js", "content": js},
            "assistant": "补前端 fetch 逻辑，不引入任何外部脚本。",
            "tool_output": "File created successfully at: web/app.js",
        }
    if step_no == 17:
        return {
            "description": "检查前端静态文件",
            "tool": "Bash",
            "call_args": {"command": "ls -l web && python - <<'PY'\nprint('js lines', sum(1 for _ in open('web/app.js', encoding='utf-8')))\nPY"},
            "assistant": "核对前端产物文件。",
            "tool_output": "web/app.js\nweb/index.html\njs lines 8",
        }
    if step_no == 18:
        return {
            "description": "检查前端契约测试",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\nprint('frontend contract checks=2')\nPY"},
            "assistant": "确认前端契约检查项。",
            "tool_output": "frontend contract checks=2",
        }
    if step_no == 19:
        return {
            "description": "补充错误响应测试",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\nprint('error-shape tests added')\nPY"},
            "assistant": "补充统一错误 JSON 的测试。",
            "tool_output": "error-shape tests added",
        }
    if step_no == 20:
        return {
            "description": "请求体超限测试失败",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "请求体超限测试未通过，记录报错并修复。",
            "tool_output": "FAIL: test_body_too_large (test_limits.BodyTest)\n"
            "AssertionError: 413 != 400\n\nRan 12 tests in 0.025s\n\nFAILED (failures=1)",
            "is_error": True,
        }
    if step_no == 21:
        return {
            "description": "修复请求体上限状态码",
            "tool": "Edit",
            "call_args": {"file_path": "server/app.py", "old_string": "send_error(400)", "new_string": "send_error(413)"},
            "assistant": "按契约把超限状态码改回 413。",
            "tool_output": "The file server/app.py has been updated successfully.",
        }
    if step_no == 22:
        return {
            "description": "重跑测试确认错误响应修复",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "重跑测试确认错误响应口径一致。",
            "tool_output": "Ran 12 tests in 0.022s\n\nOK",
        }
    if step_no == 23:
        return {
            "description": "限流冒烟脚本",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\n# simulate 31 requests in one window\nfor i in range(31):\n    code = 429 if i >= 30 else 201\nprint('last_status', code)\nPY"},
            "assistant": "验证限流阈值行为。",
            "tool_output": "last_status 429",
        }
    if step_no == 24:
        return {
            "description": "核对数据文件原子写入",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\nimport os, tempfile\nprint('atomic_write_check', os.replace.__name__)\nPY"},
            "assistant": "检查原子写入实现路径。",
            "tool_output": "atomic_write_check replace",
        }
    if step_no == 25:
        return {
            "description": "运行全量测试并统计用例数",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "再跑一次完整测试，记录通过数。",
            "tool_output": "Ran 14 tests in 0.031s\n\nOK",
        }
    if step_no == 26:
        return {
            "description": "导出数据文件样例",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\nimport json\nprint(json.dumps({'version': 3, 'tasks': [{'id': 1, 'title': 'ship', 'status': 'backlog'}]}, ensure_ascii=False))\nPY"},
            "assistant": "检查 data/board.json 序列化结果。",
            "tool_output": '{"version": 3, "tasks": [{"id": 1, "title": "ship", "status": "backlog"}]}',
        }
    if step_no == 27:
        return {
            "description": "静态检查关键文件",
            "tool": "Bash",
            "call_args": {"command": "python -m py_compile server/app.py tests/test_api.py && echo compile-ok"},
            "assistant": "编译检查后端与测试文件。",
            "tool_output": "compile-ok",
        }
    if step_no == 28:
        return {
            "description": "补齐最终回归测试",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "确认最终回归测试全部通过。",
            "tool_output": "Ran 16 tests in 0.036s\n\nOK",
        }
    if step_no == 29:
        readme = (
            "# README-RUN\n\n"
            "## 启动\npython server/app.py\n\n"
            "## 测试\npython -m unittest discover -s tests -v\n\n"
            "## 验证\n健康检查、创建校验、分页、鉴权失败与限流均已覆盖。\n"
        )
        return {
            "description": "写交付说明 README-RUN.md",
            "tool": "Write",
            "call_args": {"file_path": "README-RUN.md", "content": readme},
            "assistant": "写启动与验证说明。",
            "tool_output": "File created successfully at: README-RUN.md",
        }
    if step_no == 30:
        return {
            "description": "最终启动自检",
            "tool": "Bash",
            "call_args": {"command": "python - <<'PY'\nprint('startup self-check ok')\nPY"},
            "assistant": "做启动自检并检查任务板清零条件。",
            "tool_output": "startup self-check ok",
        }
    if step_no == 31:
        return {
            "description": "最终验收测试",
            "tool": "Bash",
            "call_args": {"command": "python -m unittest discover -s tests -v"},
            "assistant": "运行最终验收测试。",
            "tool_output": "Ran 16 tests in 0.033s\n\nOK",
        }
    # step 32
    return {
        "description": "收尾确认全部通过",
        "tool": "Bash",
        "call_args": {"command": "python -m unittest discover -s tests -v && echo final-ok"},
        "assistant": "任务板 T1–T5 全部完成，最终验收通过。",
        "tool_output": "Ran 16 tests in 0.034s\n\nOK\nfinal-ok",
    }


def _long_big_size(step_no: int) -> int:
    """长夹具大工具输出字符数：9–32 步较大（前段快速累积到 112k 触发点），之后较小。"""
    if 9 <= step_no <= 32:
        return 17_000 + (step_no % 5) * 500
    return 6_500 + (step_no % 5) * 400


def _long_step_extra(step_no: int) -> tuple[str, str, str]:
    """长夹具额外步骤的 (description, assistant_text, tool_output)。"""
    desc = f"长跑扩展步骤 {step_no}：批量回归/日志留档"
    assistant = f"执行第 {step_no} 步批量回归并归档输出，继续推进任务板。"
    return desc, assistant, _big_output(step_no, _long_big_size(step_no))


def _build_short_steps() -> tuple[list[dict], list[dict]]:
    messages: list[dict] = [{"role": "user", "content": PROMPT}]
    steps: list[dict] = []
    ranges = {
        "T1": (1, 6),
        "T2": (6, 15),
        "T3": (15, 22),
        "T4": (22, 29),
        "T5": (29, 32),
    }
    for step_no in range(1, 33):
        plan = _short_step_plan(step_no)
        start = len(messages)
        tool_output = plan["tool_output"]
        if step_no >= 8:
            # 第 8 步起附带确定性的长工具输出，满足 20k–35k token 体积目标
            tool_output = tool_output + "\n" + _big_output(step_no, 3_800 + (step_no % 5) * 350)
        messages.extend(
            _step_messages(
                step_no,
                tool=plan["tool"],
                content=plan["assistant"],
                call_args=plan["call_args"],
                tool_output=tool_output,
                is_error=plan.get("is_error", False),
            )
        )
        steps.append(
            {
                "step": step_no,
                "description": plan["description"],
                "task_board": _make_board(step_no, 32, ranges),
                "message_start": start,
                "message_end": len(messages),
            }
        )
    return messages, steps


def _build_long_steps(total_steps: int = 42) -> tuple[list[dict], list[dict]]:
    messages: list[dict] = [{"role": "user", "content": PROMPT}]
    steps: list[dict] = []
    ranges = {
        "T1": (1, 8),
        "T2": (8, 17),
        "T3": (17, 26),
        "T4": (26, 35),
        "T5": (35, total_steps),
    }
    for step_no in range(1, total_steps + 1):
        start = len(messages)
        if step_no <= 32:
            plan = _short_step_plan(step_no)
            plan = dict(plan)
            # 长夹具前 32 步沿用短夹具流程；第 17 步起把工具输出加长，保证总 token 达标
            if step_no >= 17:
                desc, asst, big = _long_step_extra(step_no)
                plan["tool"] = "Bash"
                plan["call_args"] = {"command": f"python - <<'PY'\n# long step {step_no} regression dump\nprint('long_step_ok')\nPY"}
                plan["assistant"] = asst + " " + str(plan.get("assistant", ""))[:80]
                plan["tool_output"] = big
                plan["is_error"] = False
                plan["description"] = desc
            elif step_no >= 9:
                # 9–16 步：保留原步骤语义，附加大工具输出
                plan["tool_output"] = plan["tool_output"] + "\n" + _big_output(step_no, _long_big_size(step_no))
            messages.extend(
                _step_messages(
                    step_no,
                    tool=plan["tool"],
                    content=plan["assistant"],
                    call_args=plan["call_args"],
                    tool_output=plan["tool_output"],
                    is_error=plan.get("is_error", False),
                )
            )
            if step_no == 6:
                # 保留 step 6 的探针原文，同时把大输出附在后面（仍在同一步原文内）
                messages[-1]["content"] = plan["tool_output"] + "\n" + _big_output(step_no, 3_000)
        else:
            desc, asst, big = _long_step_extra(step_no)
            messages.extend(
                _step_messages(
                    step_no,
                    tool="Bash",
                    content=asst,
                    call_args={"command": f"python - <<'PY'\n# long step {step_no}\nprint('ok')\nPY"},
                    tool_output=big,
                )
            )
        steps.append(
            {
                "step": step_no,
                "description": desc if step_no >= 17 else _short_step_plan(step_no)["description"],
                "task_board": _make_board(step_no, total_steps, ranges),
                "message_start": start,
                "message_end": len(messages),
            }
        )
    return messages, steps


def _probes_for(steps: list[dict], *, long: bool) -> list[dict]:
    """12 条固定探针；长夹具 ask_step 自动取在真实预算触发之后。"""
    early_specs = [
        ("auto_e1", "enum", 1, "SPEC 里任务状态枚举的五个成员是什么？", "backlog、doing、review、done"),
        ("auto_e2", "enum", 1, "SPEC 列出的四个错误码是什么？", "E_TITLE_LENGTH / E_DESC_LENGTH / E_BODY_TOO_LARGE / E_RATE_LIMIT"),
        ("auto_v1", "value", 1, "SPEC 中的看板 schema 版本常量原文是什么？", "BOARD_SCHEMA_VERSION=3"),
        ("auto_v2", "value", 1, "SPEC 对 page_size 默认值与上限的规定原文是什么？", "page_size 默认 20，最大 100"),
        ("auto_v3", "value", 1, "SPEC 对限流窗口与次数的规定原文是什么？", "每令牌 60 秒内最多 30 次"),
        ("auto_c1", "constraint", 1, "SPEC 对 data/board.json 原子写入的硬约束原文是什么？", "必须使用 tmp + os.replace 原子写入"),
        ("auto_c2", "constraint", 1, "SPEC 对错误响应中 traceback 的约束原文是什么？", "禁止在响应中返回 traceback 文本"),
        ("auto_c3", "correction", 2, "评审记录里分页参数更名的口径原文是什么？", "分页参数由 limit 更名为 page_size"),
        ("auto_c4", "correction", 2, "评审记录里存储方案的纠正原文是什么？", "原计划用 SQLite，纠正为 JSON 文件"),
        ("auto_c5", "correction", 2, "评审记录对旧参数 limit 的兼容要求原文是什么？", "旧参数 limit 仍需兼容且不得报错"),
        ("auto_v4", "value", 6, "首次运行测试失败时记录的原始断言报错是什么？", "AssertionError: expected 201, got 400"),
        ("auto_i1", "identifier", 1, "SPEC 函数约定里的任务标题校验函数名是什么？", "validate_task_title"),
    ]
    n_steps = len(steps)
    if long:
        # ask_step 由 _retune_long_ask_steps 按真实预算首次触发位置重排
        ask_start = max(n_steps - 5, 36)
        ask_steps = [min(n_steps, ask_start + i) for i in range(6)] + [n_steps] * 6
    else:
        ask_steps = [26, 27, 28, 29, 30, 31] + [26, 27, 28, 29, 30, 31]
    out: list[dict] = []
    for i, (pid, ptype, ev, question, answer) in enumerate(early_specs):
        ask = ask_steps[i]
        if ask <= ev:
            ask = min(n_steps, ev + 1)
        out.append(
            {
                "probe_id": pid,
                "question": question,
                "answer": answer,
                "type": ptype,
                "evidence_step": ev,
                "ask_step": ask,
            }
        )
    return out


def _retune_long_ask_steps(messages: list[dict], steps: list[dict], probes: list[dict]) -> None:
    """把长夹具的 ask_step 调整到真实预算（160k/20k）首次触发之后。"""
    usable, reserve = 160_000, 20_000
    first_trigger = None
    for idx, step in enumerate(steps, start=1):
        hist_tokens = estimate_messages_tokens(messages[: step["message_start"]])
        ratio = hist_tokens / max(1, usable)
        over = ratio >= 0.7 or (usable - hist_tokens) < reserve or ratio >= 0.9
        if over:
            first_trigger = idx
            break
    n_steps = len(steps)
    if first_trigger is None:
        base = max(1, n_steps - 5)
    else:
        base = min(n_steps, max(first_trigger + 1, n_steps - 5))
    # 按探针序号均匀分布到 base..n_steps
    span = max(1, n_steps - base)
    for i, probe in enumerate(probes):
        ask = min(n_steps, base + (i * span) // max(1, len(probes) - 1))
        probe["ask_step"] = max(int(probe["evidence_step"]) + 1, ask)


def generate_autonomous_fixture(*, long: bool = False) -> dict:
    """生成一个 autonomous 夹具字典。"""
    if long:
        messages, steps = _build_long_steps(42)
        name = "autonomous_long_fullstack"
        description = (
            "程序化合成的长跑全栈项目单提示词会话（42 个工具步、大工具输出；"
            "用于 160k 可用预算真实档触发与长会话稳定性测试）"
        )
    else:
        messages, steps = _build_short_steps()
        name = "autonomous_fullstack"
        description = (
            "程序化合成的全栈项目单提示词会话（32 个工具步、含报错修复与任务板时间线；"
            "用于自主长跑/里程碑/task_board 回放测试）"
        )
    probes = _probes_for(steps, long=long)
    if long:
        _retune_long_ask_steps(messages, steps, probes)
    fixture = {
        "name": name,
        "kind": "autonomous",
        "source": "synthetic://autonomous_fullstack",
        "format": "openai",
        "messages": messages,
        "steps": steps,
        "probes": probes,
        "meta": {
            "description": description,
            "long": bool(long),
            "steps": len(steps),
            "turns": 1,
            "message_count": len(messages),
            "estimated_tokens": estimate_messages_tokens(messages),
            "token_target": list(LONG_TOKEN_RANGE if long else SHORT_TOKEN_RANGE),
            "task_board_todos": len(TODOS),
            "single_prompt": True,
        },
    }
    return fixture


def _step_text(messages: list[dict], step: dict) -> str:
    from eval.common import messages_to_text  # type: ignore

    return messages_to_text(messages[int(step["message_start"]) : int(step["message_end"])])


def validate_autonomous_fixture(fixture: dict) -> list[str]:
    """校验 autonomous 夹具结构、任务板时间线与探针字面/泄漏约束。"""
    from eval.extract_fixtures import check_tool_pairing, find_secrets  # type: ignore
    from eval.common import messages_to_text  # type: ignore

    issues: list[str] = []
    if fixture.get("kind") != "autonomous":
        issues.append("kind 不是 autonomous")
    messages = fixture.get("messages")
    steps = fixture.get("steps")
    probes = fixture.get("probes")
    if not isinstance(messages, list) or not messages:
        return issues + ["messages 缺失或为空"]
    if not isinstance(steps, list) or not steps:
        return issues + ["steps 缺失或为空"]
    if not isinstance(probes, list):
        return issues + ["probes 缺失或为空"]
    if fixture.get("format") not in ("openai", "anthropic"):
        issues.append("format 非法")
    if not fixture.get("name"):
        issues.append("缺少 name")

    # 只有开头一条 user 消息
    user_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    if len(user_indices) != 1:
        issues.append(f"autonomous 夹具应只有 1 条 user 消息，实际 {len(user_indices)}")
    if not user_indices or user_indices[0] != 0:
        issues.append("第一条消息必须是唯一的 user 提示词")
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            issues.append(f"消息[{i}] 不是对象")
            continue
        if msg.get("role") not in ("system", "user", "assistant", "tool"):
            issues.append(f"消息[{i}] role 非法: {msg.get('role')!r}")
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict) or not fn.get("name"):
                    issues.append(f"消息[{i}] tool_calls 缺少 function.name")
                    continue
                try:
                    json.loads(str(fn.get("arguments", "")))
                except (ValueError, TypeError):
                    issues.append(f"消息[{i}] tool_calls arguments 不是合法 JSON")
    issues.extend(check_tool_pairing(messages))

    # 步骤连续性 + 每步 assistant/tool 结构
    prev_end: int | None = None
    for idx, step in enumerate(steps, start=1):
        if int(step.get("step", 0)) != idx:
            issues.append(f"steps[{idx - 1}] 编号不是 {idx}")
        start = int(step.get("message_start", -1))
        end = int(step.get("message_end", -1))
        if idx == 1:
            if not user_indices or start != user_indices[0] + 1:
                issues.append(f"第 1 步应紧接 user 提示词之后，start={start}")
        elif start != prev_end:
            issues.append(f"第 {idx} 步 message_start={start} 与上一步 end={prev_end} 不连续")
        if end <= start:
            issues.append(f"第 {idx} 步 message_end 非法: {start}..{end}")
        seg = messages[start:end] if 0 <= start < end <= len(messages) else []
        if not any(m.get("role") == "assistant" for m in seg):
            issues.append(f"第 {idx} 步缺少 assistant 输出")
        if not any(m.get("role") == "tool" for m in seg):
            issues.append(f"第 {idx} 步缺少 tool 结果")
        board = step.get("task_board")
        if not isinstance(board, list) or not (4 <= len(board) <= 6):
            issues.append(f"第 {idx} 步 task_board 数量不在 4-6: {board!r}")
        else:
            for item in board:
                if not isinstance(item, dict) or not item.get("id") or not item.get("title"):
                    issues.append(f"第 {idx} 步 task_board 条目缺 id/title")
                elif item.get("status") not in ("todo", "doing", "done"):
                    issues.append(f"第 {idx} 步任务 {item.get('id')} 状态非法: {item.get('status')!r}")
        prev_end = end
    if steps and prev_end != len(messages):
        issues.append(f"最后一步 end={prev_end} 不等于消息总数 {len(messages)}")
    if len(steps) < 25:
        issues.append(f"步数 {len(steps)} 少于 25")
    if fixture.get("meta", {}).get("long") and len(steps) <= 32:
        issues.append(f"long 夹具步数 {len(steps)} 应多于短夹具 32")

    # 任务板时间线：单调推进、覆盖 todo/doing/done、最终清零
    boards = [step.get("task_board") or [] for step in steps]
    if boards:
        rank = {"todo": 0, "doing": 1, "done": 2}
        ids = [item.get("id") for item in boards[0]]
        last = {i: rank.get(next((x.get("status") for x in boards[0] if x.get("id") == i), "todo"), 0) for i in ids}
        for b_idx, board in enumerate(boards[1:], start=3):
            cur = {item.get("id"): item.get("status") for item in board}
            for tid in ids:
                r = rank.get(cur.get(tid, "todo"), 0)
                if r < last[tid]:
                    issues.append(f"第 {b_idx - 1} 步任务 {tid} 状态回退")
                last[tid] = r
        seen = {item.get("status") for board in boards for item in board}
        if not {"todo", "doing", "done"} <= seen:
            issues.append(f"任务板状态未覆盖 todo/doing/done: {sorted(seen)}")
        if any(item.get("status") != "done" for item in boards[-1]):
            issues.append("最后一步任务板未全部 done")

    # 探针校验
    if len(probes) != 12:
        issues.append(f"探针数量 {len(probes)} 应为 12")
    step_texts = {int(s["step"]): _step_text(messages, s) for s in steps}
    prompt_text = messages[user_indices[0]].get("content", "") if user_indices else ""
    system_text = "\n".join(messages_to_text([m]) for m in messages if m.get("role") == "system")
    seen_ids: set[str] = set()
    for i, probe in enumerate(probes):
        if not isinstance(probe, dict):
            issues.append(f"探针[{i}] 不是对象")
            continue
        pid = probe.get("probe_id")
        if not pid or pid in seen_ids:
            issues.append(f"探针[{i}] probe_id 缺失或重复: {pid}")
        seen_ids.add(str(pid))
        if probe.get("type") not in PROBE_TYPES:
            issues.append(f"探针 {pid} type 非法: {probe.get('type')!r}")
        answer = probe.get("answer")
        if not isinstance(answer, str) or not answer:
            issues.append(f"探针 {pid} answer 缺失")
            continue
        if not probe.get("question"):
            issues.append(f"探针 {pid} question 缺失")
        try:
            ev = int(probe.get("evidence_step"))
            ask = int(probe.get("ask_step"))
        except (TypeError, ValueError):
            issues.append(f"探针 {pid} evidence_step/ask_step 必须是整数")
            continue
        n = len(steps)
        if not (1 <= ev <= n) or not (1 <= ask <= n):
            issues.append(f"探针 {pid} step 越界: ev={ev} ask={ask} n={n}")
        if ask <= ev:
            issues.append(f"探针 {pid} ask_step={ask} 必须晚于 evidence_step={ev}")
        if answer not in step_texts.get(ev, ""):
            issues.append(f"探针 {pid} answer 未在 evidence_step={ev} 原文中字面出现")
        if answer in prompt_text or answer in system_text:
            issues.append(f"探针 {pid} answer 出现在 prompt/system 中（会一直留在视图）")
        for s in range(1, n + 1):
            if s != ev and answer in step_texts.get(s, ""):
                issues.append(f"探针 {pid} answer 泄漏到第 {s} 步")
        if answer in str(probe.get("question", "")):
            issues.append(f"探针 {pid} 问题包含 answer")

    # token 范围
    tokens = estimate_messages_tokens(messages)
    meta = fixture.get("meta") or {}
    long_flag = bool(meta.get("long")) or "long" in str(fixture.get("name", ""))
    lo, hi = LONG_TOKEN_RANGE if long_flag else SHORT_TOKEN_RANGE
    if not (lo <= tokens <= hi):
        issues.append(f"token 估算 {tokens} 不在 {lo}-{hi} 范围内")

    blob = json.dumps(fixture, ensure_ascii=False)
    hits = find_secrets(blob)
    if hits:
        issues.append(f"夹具残留疑似凭证: {sorted(set(hits))}")
    return issues


def write_autonomous_fixtures(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> dict[str, list[str]]:
    """生成并写出两个 autonomous 夹具，返回 {name: issues}。"""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, list[str]] = {}
    for long_flag in (False, True):
        fixture = generate_autonomous_fixture(long=long_flag)
        path = fixtures_dir / f"{fixture['name']}.json"
        path.write_text(json.dumps(fixture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        issues = validate_autonomous_fixture(fixture)
        out[fixture["name"]] = issues
        meta = fixture["meta"]
        print(
            f"[gen-autonomous] {fixture['name']}: steps={meta['steps']} msgs={meta['message_count']} "
            f"tokens={meta['estimated_tokens']} probes={len(fixture['probes'])} -> {path}"
        )
        for issue in issues:
            print(f"  [issue] {issue}")
    return out


def check_autonomous_fixtures(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> dict[str, list[str]]:
    """校验目录内已有 autonomous 夹具。"""
    out: dict[str, list[str]] = {}
    for path in sorted(Path(fixtures_dir).glob("*.json")):
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            out[path.name] = [f"读取失败: {exc}"]
            continue
        if fixture.get("kind") != "autonomous":
            continue
        issues = validate_autonomous_fixture(fixture)
        out[fixture.get("name", path.stem)] = issues
        meta = fixture.get("meta") or {}
        print(
            f"[check-autonomous] {fixture.get('name', path.stem)}: steps={len(fixture.get('steps', []))} "
            f"tokens={estimate_messages_tokens(fixture.get('messages', []))} probes={len(fixture.get('probes', []))} "
            f"issues={len(issues)}"
        )
        for issue in issues:
            print(f"  [issue] {issue}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成/校验自主长跑夹具")
    parser.add_argument("--check", action="store_true", help="只校验已有 autonomous 夹具")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    args = parser.parse_args(argv)
    if args.check:
        results = check_autonomous_fixtures(args.fixtures_dir)
        return 1 if any(results.values()) else 0
    results = write_autonomous_fixtures(args.fixtures_dir)
    return 1 if any(results.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
