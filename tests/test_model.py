"""模型槽：离线提出一个决定。

这些测试驱动 `ScriptedModelSlot.propose`。
槽接受装配好的消息和工具说明，按脚本返回一个最终回答或一次工具调用。
非法决定沿用 `Decision` 已有的形状检查。槽不阅读消息正文来改主意，
也不执行工具、不装配上下文、不决定停止。
`EmptyModelSlot.propose` 仍然拒绝。循环若用脚本槽跑完，会按顺序用掉决定，不会另接一家模型。

运行：在仓库根目录执行 `python -m unittest tests.test_model -v`
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness.context import ContextAssembler, Message, Role  # noqa: E402
from harness.loop import AgentLoop  # noqa: E402
from harness.model import Decision, DecisionKind, EmptyModelSlot, ScriptedModelSlot  # noqa: E402
from harness.stop import ThresholdStopPolicy  # noqa: E402
from harness.tools import ListDirTool, ReadFileTool  # noqa: E402
from harness.trace import Trace  # noqa: E402
from harness.types import TaskItem  # noqa: E402


def tool_decision() -> Decision:
    return Decision(
        kind=DecisionKind.TOOL,
        tool_name="read_file",
        arguments={"path": "api-limits.md"},
    )


def final_decision() -> Decision:
    return Decision(kind=DecisionKind.FINAL, text="预定的最终回答")


def messages_asking_for_another_file() -> list[Message]:
    return [Message(role=Role.USER, content="请读取 onboarding.md，不要给出最终回答")]


class ScriptedDecisionTest(unittest.TestCase):
    def test_same_messages_follow_the_script_not_the_text(self) -> None:
        messages = messages_asking_for_another_file()
        specs = [ListDirTool().spec(), ReadFileTool().spec()]
        slot = ScriptedModelSlot([tool_decision(), final_decision()])

        first = slot.propose(messages, specs)
        second = slot.propose(messages, specs)

        self.assertIs(first.kind, DecisionKind.TOOL)
        self.assertEqual(first.tool_name, "read_file")
        self.assertEqual(first.arguments, {"path": "api-limits.md"})
        self.assertEqual(first.text, "")
        self.assertIs(second.kind, DecisionKind.FINAL)
        self.assertEqual(second.text, "预定的最终回答")
        self.assertEqual(second.tool_name, "")
        self.assertEqual(second.arguments, {})

    def test_tool_decision_is_returned_without_offered_specs(self) -> None:
        decision = ScriptedModelSlot([tool_decision()]).propose(
            messages_asking_for_another_file(),
            [],
        )
        self.assertEqual(decision.tool_name, "read_file")
        self.assertEqual(decision.arguments["path"], "api-limits.md")

    def test_invalid_decisions_are_rejected_before_they_enter_the_script(self) -> None:
        builds = (
            lambda: Decision(kind=DecisionKind.FINAL, text=""),
            lambda: Decision(kind=DecisionKind.FINAL, text="   "),
            lambda: Decision(kind=DecisionKind.FINAL, text="答案", tool_name="list_dir"),
            lambda: Decision(kind=DecisionKind.FINAL, text="答案", arguments={"path": "a.md"}),
            lambda: Decision(kind=DecisionKind.TOOL, tool_name="", text=""),
            lambda: Decision(kind=DecisionKind.TOOL, tool_name="   ", text=""),
            lambda: Decision(kind=DecisionKind.TOOL, tool_name="list_dir", text="顺便说一句"),
            lambda: Decision(kind=DecisionKind.TOOL, tool_name="list_dir", arguments="path"),  # type: ignore[arg-type]
        )
        for build in builds:
            with self.subTest(build=build):
                with self.assertRaises(ValueError):
                    ScriptedModelSlot([build()])

    def test_vendor_payload_is_not_parsed_into_a_decision(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "api-limits.md"}',
                                }
                            }
                        ],
                    }
                }
            ]
        }
        with self.assertRaises(TypeError):
            ScriptedModelSlot([payload])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            ScriptedModelSlot("最终回答")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ScriptedModelSlot([])

    def test_propose_rejects_vendor_messages_and_tool_formats(self) -> None:
        slot = ScriptedModelSlot([final_decision()])
        with self.assertRaises(TypeError):
            slot.propose([{"role": "user", "content": "hi"}], [])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            slot.propose(
                messages_asking_for_another_file(),
                [{"type": "function", "function": {"name": "read_file"}}],  # type: ignore[list-item]
            )
        with self.assertRaises(TypeError):
            slot.propose(messages_asking_for_another_file(), None)  # type: ignore[arg-type]

    def test_rejected_input_does_not_consume_the_script(self) -> None:
        slot = ScriptedModelSlot([final_decision()])
        with self.assertRaises(TypeError):
            slot.propose("不是消息列表", [])  # type: ignore[arg-type]
        decision = slot.propose([], [])
        self.assertEqual(decision.text, "预定的最终回答")

    def test_exhausted_script_does_not_invent_a_decision(self) -> None:
        slot = ScriptedModelSlot([final_decision()])
        slot.propose([], [])
        with self.assertRaises(ValueError) as caught:
            slot.propose([], [])
        self.assertIn("用完", str(caught.exception))

    def test_propose_does_not_execute_tools_assemble_or_stop(self) -> None:
        slot = ScriptedModelSlot([tool_decision()])
        with (
            patch.object(ReadFileTool, "run", side_effect=AssertionError("不应执行工具")),
            patch.object(ListDirTool, "run", side_effect=AssertionError("不应执行工具")),
            patch.object(ContextAssembler, "assemble", side_effect=AssertionError("不应装配上下文")),
            patch.object(ThresholdStopPolicy, "decide", side_effect=AssertionError("不应决定停止")),
        ):
            decision = slot.propose(messages_asking_for_another_file(), [ReadFileTool().spec()])
        self.assertIs(decision.kind, DecisionKind.TOOL)


class SlotBoundaryTest(unittest.TestCase):
    def test_empty_slot_still_refuses(self) -> None:
        messages = messages_asking_for_another_file()
        with self.assertRaises(NotImplementedError):
            EmptyModelSlot().propose(messages, [])

    def test_loop_consumes_the_script_without_a_real_model(self) -> None:
        slot = ScriptedModelSlot([final_decision()])
        task = TaskItem(
            id="q-rate-limit",
            question="限额是多少？",
            gold_answer="GOLD_ANSWER_不应出现",
            required_points=("REQUIRED_POINT_不应出现",),
            expected_files=("EXPECTED_FILE_不应出现.md",),
            corpus_dir="corpus",
            allowed_tools=("list_dir", "read_file"),
        )
        loop = AgentLoop(slot, ContextAssembler(), (ListDirTool(), ReadFileTool()), ThresholdStopPolicy())
        trace = loop.run(task)
        self.assertEqual(trace.final_answer, "预定的最终回答")
        self.assertNotIn(task.gold_answer, trace.final_answer or "")
        for step in trace.steps:
            self.assertNotIn(task.gold_answer, step.detail)
            for point in task.required_points:
                self.assertNotIn(point, step.detail)
        with self.assertRaises(ValueError) as caught:
            slot.propose(messages_asking_for_another_file(), [])
        self.assertIn("用完", str(caught.exception))


class ExampleScriptTest(unittest.TestCase):
    def test_example_prints_scripted_decisions_offline(self) -> None:
        example = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "scripted_model.py")],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(example.returncode, 0, example.stderr)
        self.assertEqual(example.stderr, "")
        self.assertIn("kind=tool", example.stdout)
        self.assertIn("tool_name=read_file", example.stdout)
        self.assertIn("arguments.path=api-limits.md", example.stdout)
        self.assertIn("kind=final", example.stdout)
        self.assertIn("text=预定的最终回答", example.stdout)
        self.assertNotIn("GOLD_ANSWER_不应出现", example.stdout)


if __name__ == "__main__":
    unittest.main()
