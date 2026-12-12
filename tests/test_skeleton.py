"""守住阶段 1 的边界。

这些测试确认三件事：公开入口拒绝运行且不会顺带调用协作者；
数据类的形状约束还在；样例题目和语料互相一致。

两件只读工具已经会在语料根内执行，细节在 `test_tools.py`。
上下文装配已经能离线收成消息，细节在 `test_context.py`。
停止策略已经能离线给出继续或停止，细节在 `test_stop.py`。
这里只确认循环仍然不会去调用它们，空的模型槽也仍然拒绝。
离线脚本模型槽在 `test_model.py`。

它们不给题目打分，也不假装自己是评测门。
运行：在仓库根目录执行 `python -m unittest discover -s tests -v`
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness import STAGE, STAGE1_TOOL_NAMES  # noqa: E402
from harness.context import DEFAULT_MAX_TRACE_STEPS, ContextAssembler  # noqa: E402
from harness.loop import AgentLoop  # noqa: E402
from harness.model import Decision, DecisionKind, EmptyModelSlot  # noqa: E402
from harness.stop import (  # noqa: E402
    DEFAULT_MAX_STEPS,
    StopDecision,
    StopReason,
    ThresholdStopPolicy,
)
from harness.tools import ListDirTool, ReadFileTool  # noqa: E402
from harness.trace import StepKind, Trace, TraceStep  # noqa: E402
from harness.types import TaskItem  # noqa: E402

SAMPLES = ROOT / "tasks" / "samples"
CORPUS = SAMPLES / "corpus"
PLACEHOLDERS = ("app", "eval", "memory", "knowledge", "iterate")


def sample_task() -> TaskItem:
    return TaskItem(
        id="q-rate-limit",
        question="限额是多少？",
        gold_answer="创建订单每分钟 120 次。",
        required_points=("创建订单每分钟 120 次",),
        expected_files=("api-limits.md",),
        corpus_dir=str(CORPUS),
        allowed_tools=STAGE1_TOOL_NAMES,
    )


class Spy:
    """记录被调用的次数。循环若偷偷开始工作，次数会变成 1。"""

    def __init__(self) -> None:
        self.calls = 0

    def propose(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("循环不应询问模型槽")

    def assemble(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("循环不应装配上下文")

    def decide(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("循环不应询问停止策略")

    def run(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("循环不应执行工具")

    def spec(self):
        self.calls += 1
        raise AssertionError("循环不应在 run 里读取工具说明")


class LoopBoundaryTest(unittest.TestCase):
    def test_stage_is_one(self) -> None:
        self.assertEqual(STAGE, 1)

    def test_run_refuses_without_calling_collaborators(self) -> None:
        model = Spy()
        assembler = Spy()
        tool = Spy()
        policy = Spy()
        loop = AgentLoop(model, assembler, (tool,), policy)
        with self.assertRaises(NotImplementedError):
            loop.run(sample_task())
        self.assertEqual(model.calls, 0)
        self.assertEqual(assembler.calls, 0)
        self.assertEqual(tool.calls, 0)
        self.assertEqual(policy.calls, 0)

    def test_empty_model_still_refuses_while_stop_can_continue(self) -> None:
        task = sample_task()
        trace = Trace(task_id=task.id)
        messages = ContextAssembler().assemble(task, trace, [])
        self.assertGreaterEqual(len(messages), 2)
        with self.assertRaises(NotImplementedError):
            EmptyModelSlot().propose(messages, [])
        opinion = ThresholdStopPolicy().decide(task, trace, None)
        self.assertFalse(opinion.should_stop)
        self.assertIsNone(opinion.reason)

    def test_readonly_tools_execute_while_the_loop_does_not_call_them(self) -> None:
        listed = ListDirTool().run({"path": ""}, corpus_root=str(CORPUS))
        self.assertTrue(listed.ok)
        self.assertIn("api-limits.md", listed.content.splitlines())
        read = ReadFileTool().run({"path": "api-limits.md"}, corpus_root=str(CORPUS))
        self.assertTrue(read.ok)
        self.assertIn("120", read.content)

    def test_tool_specs_are_readable_without_io(self) -> None:
        names = [ListDirTool().spec().name, ReadFileTool().spec().name]
        self.assertEqual(tuple(names), STAGE1_TOOL_NAMES)
        params = [param.name for param in ListDirTool().spec().parameters]
        self.assertEqual(params, ["path"])

    def test_context_budget_and_stop_budget_stay_distinct(self) -> None:
        self.assertNotEqual(DEFAULT_MAX_TRACE_STEPS, DEFAULT_MAX_STEPS)
        self.assertEqual(ContextAssembler().max_trace_steps, DEFAULT_MAX_TRACE_STEPS)
        self.assertEqual(ThresholdStopPolicy().max_steps, DEFAULT_MAX_STEPS)


class ShapeTest(unittest.TestCase):
    def test_final_and_tool_decisions_are_separate(self) -> None:
        final = Decision(kind=DecisionKind.FINAL, text="参考答案")
        self.assertEqual(final.text, "参考答案")
        tool = Decision(
            kind=DecisionKind.TOOL,
            tool_name="read_file",
            arguments={"path": "api-limits.md"},
        )
        self.assertEqual(tool.tool_name, "read_file")
        with self.assertRaises(ValueError):
            Decision(kind=DecisionKind.FINAL, text="")
        with self.assertRaises(ValueError):
            Decision(kind=DecisionKind.FINAL, text="答案", tool_name="list_dir")
        with self.assertRaises(ValueError):
            Decision(kind=DecisionKind.TOOL, tool_name="", text="")
        with self.assertRaises(ValueError):
            Decision(kind=DecisionKind.TOOL, tool_name="list_dir", text="顺便说一句")

    def test_stop_decision_requires_a_reason_only_when_stopping(self) -> None:
        stopped = StopDecision(should_stop=True, reason=StopReason.MAX_STEPS, note="到上限")
        self.assertTrue(stopped.should_stop)
        continued = StopDecision(should_stop=False)
        self.assertIsNone(continued.reason)
        with self.assertRaises(ValueError):
            StopDecision(should_stop=True, reason=None)
        with self.assertRaises(ValueError):
            StopDecision(should_stop=False, reason=StopReason.FINAL_ANSWER)

    def test_trace_only_appends(self) -> None:
        trace = Trace(task_id="demo")
        first = TraceStep(kind=StepKind.DECISION, detail="第一步")
        second = TraceStep(kind=StepKind.TOOL_RESULT, detail="第二步", tool_name="list_dir")
        trace.append(first)
        trace.append(second)
        self.assertEqual([step.detail for step in trace.steps], ["第一步", "第二步"])
        with self.assertRaises(ValueError):
            trace.append(TraceStep(kind=StepKind.STOP, detail="  "))
        self.assertEqual(len(trace.steps), 2)


class SampleDataTest(unittest.TestCase):
    def test_items_match_corpus(self) -> None:
        payload = json.loads((SAMPLES / "items.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["stage"], 1)
        self.assertEqual(tuple(payload["allowed_tools"]), STAGE1_TOOL_NAMES)
        self.assertEqual(
            payload["grader_only_fields"],
            ["gold_answer", "required_points", "expected_files"],
        )
        items = payload["items"]
        self.assertEqual(len(items), 3)
        leaked = {
            "q-rate-limit": ("120", "600"),
            "q-incident": ("林夏", "租户"),
            "q-onboarding": ("陈可", "白班"),
        }
        anchors = {
            "api-limits.md": ("120", "600", "30 秒"),
            "incident-2024-11.md": ("林夏", "租户 ID"),
            "onboarding.md": ("陈可", "白班"),
        }
        for item in items:
            self.assertTrue(item["question"].strip())
            self.assertTrue(item["gold_answer"].strip())
            self.assertGreaterEqual(len(item["required_points"]), 2)
            for secret in leaked[item["id"]]:
                self.assertNotIn(secret, item["question"])
            for name in item["expected_files"]:
                text = (CORPUS / name).read_text(encoding="utf-8")
                for anchor in anchors[name]:
                    self.assertIn(anchor, text)
                for point in item["required_points"]:
                    self.assertTrue(point.strip())
        index = (CORPUS / "00-目录说明.md").read_text(encoding="utf-8")
        self.assertIn("onboarding.md", index)
        self.assertIn("api-limits.md", index)


class BoundaryFilesTest(unittest.TestCase):
    def test_core_sources_do_not_import_frameworks_or_http_clients(self) -> None:
        banned = ("langchain", "langgraph", "crewai", "openai", "fastapi", "httpx", "requests")
        pattern_prefix = ("import ", "from ")
        for path in (ROOT / "src" / "harness").glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module.split(".")[0]]
                else:
                    continue
                for name in modules:
                    self.assertNotIn(name, banned, msg=f"{path.name} 导入了 {name}")
            text = path.read_text(encoding="utf-8")
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith(pattern_prefix):
                    self.assertFalse(
                        any(word in stripped for word in banned),
                        msg=f"{path.name}: {stripped}",
                    )

    def test_placeholder_dirs_have_readme_and_no_python(self) -> None:
        for name in PLACEHOLDERS:
            folder = ROOT / name
            self.assertTrue((folder / "README.md").is_file(), name)
            python_files = list(folder.rglob("*.py"))
            self.assertEqual(python_files, [], name)

    def test_example_and_module_entry_do_not_need_a_model(self) -> None:
        example = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "build_trace.py")],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(example.returncode, 0, example.stderr)
        self.assertIn("task_id=demo", example.stdout)

        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "src")
        entry = subprocess.run(
            [sys.executable, "-m", "harness"],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
            env=env,
        )
        self.assertEqual(entry.returncode, 0, entry.stderr)
        self.assertIn("阶段 1", entry.stdout)


if __name__ == "__main__":
    unittest.main()
