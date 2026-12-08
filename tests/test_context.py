"""上下文装配：这一步模型看见什么。

这些测试驱动 `ContextAssembler.assemble`。
消息里要有规则、题面、允许的工具说明，以及轨迹里最近的若干步。
评测侧的金标准三项不能出现。装配不调用模型，也不读语料。

运行：在仓库根目录执行 `python -m unittest tests.test_context -v`
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness.context import ContextAssembler, Role  # noqa: E402
from harness.tools import ListDirTool, ReadFileTool, ToolSpec  # noqa: E402
from harness.trace import StepKind, Trace, TraceStep  # noqa: E402
from harness.types import TaskItem  # noqa: E402

GOLD_ANSWER = "GOLD_ANSWER_不应出现"
REQUIRED_POINT = "REQUIRED_POINT_不应出现"
EXPECTED_FILE = "EXPECTED_FILE_不应出现.md"
CORPUS_PATH = "CORPUS_PATH_不应出现"
FINAL_ANSWER = "FINAL_ANSWER_字段不应出现"
DISALLOWED_SPEC = "DISALLOWED_SPEC_不应出现"
DUPLICATE_SPEC = "DUPLICATE_SPEC_不应出现"
QUESTION = "题面哨兵：请只根据文档回答限额。"


def task_with_gold() -> TaskItem:
    return TaskItem(
        id="q-rate-limit",
        question=QUESTION,
        gold_answer=GOLD_ANSWER,
        required_points=(REQUIRED_POINT, "REQUIRED_POINT_乙不应出现"),
        expected_files=(EXPECTED_FILE,),
        corpus_dir=CORPUS_PATH,
        allowed_tools=("list_dir", "read_file"),
    )


def joined(messages) -> str:
    return "\n".join(message.content for message in messages)


class AssembleContentsTest(unittest.TestCase):
    def test_opening_messages_hold_rules_question_and_allowed_tools(self) -> None:
        specs = [ListDirTool().spec(), ReadFileTool().spec()]
        messages = ContextAssembler().assemble(task_with_gold(), Trace(task_id="q-rate-limit"), specs)

        self.assertGreaterEqual(len(messages), 2)
        self.assertIs(messages[0].role, Role.SYSTEM)
        self.assertIn(
            "这是模型在这一步看见的上下文。它只属于这一步，不是长期记忆，也不是知识库。",
            messages[0].content,
        )
        self.assertIn("list_dir", messages[0].content)
        self.assertIn(specs[0].description, messages[0].content)
        self.assertIn("path", messages[0].content)
        self.assertIn("read_file", messages[0].content)
        self.assertIn(specs[1].description, messages[0].content)

        user_messages = [message for message in messages if message.role is Role.USER]
        self.assertEqual(len(user_messages), 1)
        self.assertIn(QUESTION, user_messages[0].content)
        self.assertNotIn("list_dir", user_messages[0].content)
        self.assertNotIn(GOLD_ANSWER, user_messages[0].content)

    def test_trace_kinds_keep_distinct_roles_in_order(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(TraceStep(kind=StepKind.DECISION, detail="决定去列目录", tool_name="list_dir"))
        trace.append(
            TraceStep(kind=StepKind.TOOL_RESULT, detail="列目录得到 api-limits.md", tool_name="list_dir")
        )
        trace.append(TraceStep(kind=StepKind.STOP, detail="停止意见哨兵：先停一下"))

        messages = ContextAssembler().assemble(task_with_gold(), trace, [ListDirTool().spec()])
        roles = [message.role for message in messages]
        self.assertEqual(
            roles,
            [Role.SYSTEM, Role.USER, Role.ASSISTANT, Role.TOOL, Role.SYSTEM],
        )
        self.assertIn("决定去列目录", messages[2].content)
        self.assertIn("list_dir", messages[2].content)
        self.assertIn("列目录得到 api-limits.md", messages[3].content)
        self.assertIn("list_dir", messages[3].content)
        self.assertIn("停止意见哨兵：先停一下", messages[4].content)
        self.assertNotIn("不是长期记忆", messages[4].content)
        self.assertEqual(sum(message.content.count("不是长期记忆") for message in messages), 1)

    def test_recent_steps_stay_and_older_steps_stay_out(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(TraceStep(kind=StepKind.DECISION, detail="OMITTED_STEP_不应出现"))
        trace.append(TraceStep(kind=StepKind.DECISION, detail="KEPT_DECISION_应出现", tool_name="read_file"))
        trace.append(TraceStep(kind=StepKind.TOOL_RESULT, detail="KEPT_TOOL_应出现", tool_name="read_file"))

        messages = ContextAssembler(max_trace_steps=2).assemble(task_with_gold(), trace, [])
        text = joined(messages)
        self.assertNotIn("OMITTED_STEP_不应出现", text)
        self.assertIn("KEPT_DECISION_应出现", text)
        self.assertIn("KEPT_TOOL_应出现", text)
        self.assertIn("更早的 1 步仍留在轨迹里，但不进入这一步的上下文。", text)
        self.assertLess(text.index("KEPT_DECISION_应出现"), text.index("KEPT_TOOL_应出现"))

    def test_short_trace_keeps_every_step(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(TraceStep(kind=StepKind.DECISION, detail="仅有的一步"))
        messages = ContextAssembler(max_trace_steps=2).assemble(task_with_gold(), trace, [])
        text = joined(messages)
        self.assertIn("仅有的一步", text)
        self.assertIn("没有更早的步骤被留在上下文之外。", text)
        self.assertNotIn("仍留在轨迹里，但不进入", text)

    def test_default_window_drops_only_the_steps_past_the_budget(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        for index in range(7):
            trace.append(TraceStep(kind=StepKind.DECISION, detail=f"窗口步骤-{index}"))
        text = joined(ContextAssembler().assemble(task_with_gold(), trace, []))
        self.assertNotIn("窗口步骤-0", text)
        for index in range(1, 7):
            self.assertIn(f"窗口步骤-{index}", text)
        self.assertIn("更早的 1 步仍留在轨迹里，但不进入这一步的上下文。", text)

    def test_disallowed_and_duplicate_tool_specs_do_not_enter(self) -> None:
        allowed = ListDirTool().spec()
        duplicate = ToolSpec(
            name="list_dir",
            description=DUPLICATE_SPEC,
            parameters=(),
        )
        blocked = ToolSpec(
            name="shell",
            description=DISALLOWED_SPEC,
            parameters=(),
        )
        messages = ContextAssembler().assemble(
            task_with_gold(),
            Trace(task_id="q-rate-limit"),
            [allowed, duplicate, blocked],
        )
        text = joined(messages)
        self.assertIn(allowed.description, text)
        self.assertNotIn(DUPLICATE_SPEC, text)
        self.assertNotIn(DISALLOWED_SPEC, text)
        self.assertNotIn("shell", text)
        self.assertEqual(text.count(allowed.description), 1)


class GoldLeakTest(unittest.TestCase):
    def test_eval_side_fields_are_absent_from_every_message(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.final_answer = FINAL_ANSWER
        trace.append(TraceStep(kind=StepKind.TOOL_RESULT, detail="工具结果里没有金标准", tool_name="read_file"))
        messages = ContextAssembler().assemble(
            task_with_gold(),
            trace,
            [ListDirTool().spec(), ReadFileTool().spec()],
        )
        text = joined(messages)
        self.assertIn(QUESTION, text)
        self.assertIn("工具结果里没有金标准", text)
        for secret in (
            GOLD_ANSWER,
            REQUIRED_POINT,
            "REQUIRED_POINT_乙不应出现",
            EXPECTED_FILE,
            CORPUS_PATH,
            FINAL_ANSWER,
        ):
            self.assertNotIn(secret, text)

    def test_assemble_does_not_mutate_the_trace_or_read_the_corpus(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        step = TraceStep(kind=StepKind.DECISION, detail="保持原样")
        trace.append(step)
        before = list(trace.steps)
        ContextAssembler().assemble(task_with_gold(), trace, [])
        self.assertEqual(trace.steps, before)
        self.assertIs(trace.steps[0], step)
        self.assertIsNone(trace.final_answer)


class ExampleScriptTest(unittest.TestCase):
    def test_example_prints_assembled_context_without_a_model(self) -> None:
        example = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "assemble_context.py")],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(example.returncode, 0, example.stderr)
        self.assertEqual(example.stderr, "")
        self.assertIn("role=system", example.stdout)
        self.assertIn("role=user", example.stdout)
        self.assertIn("role=assistant", example.stdout)
        self.assertIn("role=tool", example.stdout)
        self.assertIn("messages=4", example.stdout)
        self.assertIn("创建订单和查询订单的每分钟限额分别是多少？", example.stdout)
        self.assertIn("KEPT_TOOL_示例正文", example.stdout)
        self.assertIn("不是长期记忆", example.stdout)
        self.assertIn("不是知识库", example.stdout)
        self.assertIn("上限 2", example.stdout)
        for secret in (
            "GOLD_ANSWER_不应出现",
            "REQUIRED_POINT_不应出现",
            "EXPECTED_FILE_不应出现.md",
            "CORPUS_PATH_不应出现",
            "OMITTED_STEP_不应出现",
            "DISALLOWED_SPEC_不应出现",
        ):
            self.assertNotIn(secret, example.stdout)


if __name__ == "__main__":
    unittest.main()
