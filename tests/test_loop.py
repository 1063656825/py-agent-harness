"""最小循环：脚本决定驱动装配、工具和停止，并写回轨迹。

这些测试驱动 `AgentLoop.run`。循环只保留顺序。
它不拼提示词，不判断路径，不发明停止原因，不读金标准，也不接真实模型。

运行：在仓库根目录执行 `python -m unittest tests.test_loop -v`
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness.context import ContextAssembler  # noqa: E402
from harness.loop import AgentLoop  # noqa: E402
from harness.model import Decision, DecisionKind, ScriptedModelSlot  # noqa: E402
from harness.stop import StopDecision, StopReason, ThresholdStopPolicy  # noqa: E402
from harness.tools import ListDirTool, ReadFileTool, ToolSpec  # noqa: E402
from harness.trace import StepKind  # noqa: E402
from harness.types import TaskItem  # noqa: E402

CORPUS = ROOT / "tasks" / "samples" / "corpus"
GOLD = "GOLD_ANSWER_不应出现"
POINT = "REQUIRED_POINT_不应出现"
EXPECTED = "EXPECTED_FILE_不应出现.md"
FAKE_ROOT = "CORPUS_ROOT_不应被采用"
QUESTION = "创建订单的每分钟限额是多少？"


def task(**overrides: object) -> TaskItem:
    fields: dict[str, object] = {
        "id": "q-rate-limit",
        "question": QUESTION,
        "gold_answer": GOLD,
        "required_points": (POINT,),
        "expected_files": (EXPECTED,),
        "corpus_dir": str(CORPUS),
        "allowed_tools": ("list_dir", "read_file"),
    }
    fields.update(overrides)
    return TaskItem(**fields)  # type: ignore[arg-type]


def tool_call(name: str, **arguments: str) -> Decision:
    return Decision(kind=DecisionKind.TOOL, tool_name=name, arguments=dict(arguments))


def final_call(text: str = "脚本预定的最终回答") -> Decision:
    return Decision(kind=DecisionKind.FINAL, text=text)


class RecordingSlot:
    """记下每一轮消息，决定仍由脚本槽给出。"""

    def __init__(self, decisions: list[Decision]) -> None:
        self.inner = ScriptedModelSlot(list(decisions))
        self.messages: list[list] = []

    def propose(self, messages, tool_specs):
        self.messages.append(list(messages))
        return self.inner.propose(messages, tool_specs)


class CountingRead(ReadFileTool):
    def __init__(self) -> None:
        self.roots: list[str] = []
        self.calls = 0

    def run(self, arguments, *, corpus_root: str):
        self.calls += 1
        self.roots.append(corpus_root)
        return super().run(arguments, corpus_root=corpus_root)


class CountingList(ListDirTool):
    def __init__(self) -> None:
        self.calls = 0

    def run(self, arguments, *, corpus_root: str):
        self.calls += 1
        return super().run(arguments, corpus_root=corpus_root)


def run_with(decisions: list[Decision], **kwargs: object):
    slot = kwargs.pop("model", None)
    if slot is None:
        slot = RecordingSlot(decisions)
    tools = kwargs.pop("tools", None)
    if tools is None:
        tools = (ListDirTool(), ReadFileTool())
    policy = kwargs.pop("policy", None)
    if policy is None:
        policy = ThresholdStopPolicy()
    assembler = kwargs.pop("assembler", None)
    if assembler is None:
        assembler = ContextAssembler()
    item = kwargs.pop("item", None)
    if item is None:
        item = task()
    loop = AgentLoop(slot, assembler, tools, policy)  # type: ignore[arg-type]
    return loop.run(item), slot  # type: ignore[arg-type]


def blob(messages) -> str:
    return "\n".join(message.content for message in messages)


def assert_no_gold(test: unittest.TestCase, text: str) -> None:
    test.assertNotIn(GOLD, text)
    test.assertNotIn(POINT, text)
    test.assertNotIn(EXPECTED, text)
    test.assertNotIn(str(CORPUS), text)


class CompleteRunTest(unittest.TestCase):
    def test_script_drives_assemble_tools_and_stop_into_one_trace(self) -> None:
        read = CountingRead()
        listed = CountingList()
        slot = RecordingSlot(
            [
                tool_call("list_dir", path=""),
                tool_call("read_file", path="api-limits.md"),
                final_call(),
            ]
        )
        trace, _slot = run_with(
            [],
            model=slot,
            tools=(listed, read),
        )
        kinds = [step.kind for step in trace.steps]
        self.assertEqual(
            kinds,
            [
                StepKind.DECISION,
                StepKind.TOOL_RESULT,
                StepKind.DECISION,
                StepKind.TOOL_RESULT,
                StepKind.DECISION,
                StepKind.STOP,
            ],
        )
        self.assertEqual(trace.task_id, "q-rate-limit")
        self.assertEqual(trace.final_answer, "脚本预定的最终回答")
        self.assertEqual(listed.calls, 1)
        self.assertEqual(read.calls, 1)
        self.assertEqual(read.roots, [str(CORPUS)])
        self.assertIn("api-limits.md", trace.steps[1].detail)
        self.assertIn("120", trace.steps[3].detail)
        self.assertEqual(trace.steps[2].tool_name, "read_file")
        self.assertEqual(trace.steps[2].arguments, {"path": "api-limits.md"})
        self.assertEqual(trace.steps[3].arguments, {"path": "api-limits.md"})
        self.assertIn("final_answer", trace.steps[-1].detail)
        self.assertIn("策略接受它", trace.steps[-1].detail)
        self.assertEqual(len(slot.messages), 3)
        self.assertIn(QUESTION, blob(slot.messages[0]))
        self.assertIn("api-limits.md", blob(slot.messages[1]))
        for messages in slot.messages:
            assert_no_gold(self, blob(messages))
        for step in trace.steps:
            assert_no_gold(self, step.detail)

    def test_corpus_root_comes_from_the_task_not_the_arguments(self) -> None:
        read = CountingRead()
        trace, slot = run_with(
            [],
            model=RecordingSlot(
                [
                    tool_call("read_file", path="api-limits.md", corpus_root=FAKE_ROOT),
                    final_call(),
                ]
            ),
            tools=(ListDirTool(), read),
        )
        self.assertEqual(read.roots, [str(CORPUS)])
        self.assertEqual(read.calls, 1)
        self.assertIn("120", trace.steps[1].detail)
        self.assertEqual(
            trace.steps[0].arguments,
            {"path": "api-limits.md", "corpus_root": FAKE_ROOT},
        )
        self.assertNotIn(FAKE_ROOT, trace.steps[0].detail)
        for messages in slot.messages:
            self.assertNotIn(FAKE_ROOT, blob(messages))
            assert_no_gold(self, blob(messages))

    def test_tool_order_does_not_have_to_match_the_allow_list(self) -> None:
        trace, _slot = run_with(
            [final_call()],
            tools=(ReadFileTool(), ListDirTool()),
            item=task(allowed_tools=("list_dir", "read_file")),
        )
        self.assertEqual(trace.final_answer, "脚本预定的最终回答")


class StopByPolicyTest(unittest.TestCase):
    def test_disallowed_tool_stops_without_running(self) -> None:
        read = CountingRead()
        listed = CountingList()
        trace, _slot = run_with(
            [tool_call("shell", path="api-limits.md"), final_call("不应被用到的回答")],
            tools=(listed, read),
        )
        self.assertEqual(read.calls, 0)
        self.assertEqual(listed.calls, 0)
        self.assertIsNone(trace.final_answer)
        self.assertEqual([step.kind for step in trace.steps], [StepKind.DECISION, StepKind.STOP])
        self.assertIn("tool_not_allowed", trace.steps[-1].detail)
        self.assertNotIn("不应被用到的回答", trace.steps[0].detail)

    def test_repeated_call_stops_without_a_second_execution(self) -> None:
        read = CountingRead()
        trace, _slot = run_with(
            [
                tool_call("read_file", path="api-limits.md"),
                tool_call("read_file", path="api-limits.md"),
                final_call("不应被用到的回答"),
            ],
            tools=(ListDirTool(), read),
        )
        self.assertEqual(read.calls, 1)
        self.assertIsNone(trace.final_answer)
        self.assertEqual(
            [step.kind for step in trace.steps],
            [StepKind.DECISION, StepKind.TOOL_RESULT, StepKind.DECISION, StepKind.STOP],
        )
        self.assertIn("repeated_tool_call", trace.steps[-1].detail)

    def test_repeat_uses_the_whole_trace_not_the_context_window(self) -> None:
        read = CountingRead()
        slot = RecordingSlot(
            [
                tool_call("read_file", path="api-limits.md"),
                tool_call("read_file", path="onboarding.md"),
                tool_call("read_file", path="api-limits.md"),
            ]
        )
        trace, _slot = run_with(
            [],
            model=slot,
            tools=(ListDirTool(), read),
            assembler=ContextAssembler(max_trace_steps=1),
        )
        self.assertEqual(read.calls, 2)
        self.assertEqual(read.roots, [str(CORPUS), str(CORPUS)])
        self.assertIn("repeated_tool_call", trace.steps[-1].detail)
        self.assertNotIn("api-limits.md", blob(slot.messages[2]))
        self.assertIn("onboarding.md", blob(slot.messages[2]))

    def test_max_steps_stops_before_another_tool(self) -> None:
        read = CountingRead()
        trace, _slot = run_with(
            [
                tool_call("read_file", path="api-limits.md"),
                tool_call("read_file", path="onboarding.md"),
            ],
            tools=(ListDirTool(), read),
            policy=ThresholdStopPolicy(max_steps=2),
        )
        self.assertEqual(read.calls, 1)
        self.assertIsNone(trace.final_answer)
        self.assertIn("max_steps", trace.steps[-1].detail)
        self.assertNotIn("onboarding.md", trace.steps[-1].detail)

    def test_final_answer_wins_when_the_budget_is_also_exhausted(self) -> None:
        trace, _slot = run_with(
            [final_call()],
            policy=ThresholdStopPolicy(max_steps=1),
        )
        self.assertEqual(trace.final_answer, "脚本预定的最终回答")
        self.assertIn("final_answer", trace.steps[-1].detail)
        self.assertNotIn("max_steps", trace.steps[-1].detail)

    def test_loop_records_the_policy_note_without_replacing_the_reason(self) -> None:
        class NotePolicy(ThresholdStopPolicy):
            def decide(self, item, trace, last_decision):
                return StopDecision(should_stop=True, reason=StopReason.MAX_STEPS, note="NOTE_来自策略")

        trace, _slot = run_with([final_call()], policy=NotePolicy())
        self.assertEqual(trace.final_answer, "脚本预定的最终回答")
        self.assertIn("max_steps", trace.steps[-1].detail)
        self.assertIn("NOTE_来自策略", trace.steps[-1].detail)
        self.assertNotIn("final_answer", trace.steps[-1].detail)


class BoundaryTest(unittest.TestCase):
    def test_tool_failure_is_recorded_and_the_loop_continues(self) -> None:
        trace, _slot = run_with(
            [
                tool_call("read_file", path="没有这个文件.md"),
                final_call(),
            ]
        )
        self.assertEqual(trace.steps[1].kind, StepKind.TOOL_RESULT)
        self.assertIn("失败", trace.steps[1].detail)
        self.assertIn("没有这个路径", trace.steps[1].detail)
        self.assertEqual(trace.steps[1].arguments, {"path": "没有这个文件.md"})
        self.assertEqual(trace.final_answer, "脚本预定的最终回答")

    def test_empty_directory_still_becomes_a_step(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            trace, _slot = run_with(
                [tool_call("list_dir", path=""), final_call()],
                item=task(corpus_dir=folder),
            )
        self.assertIn("（空）", trace.steps[1].detail)
        self.assertIn("成功", trace.steps[1].detail)
        self.assertEqual(trace.final_answer, "脚本预定的最终回答")

    def test_exhausted_script_raises_and_does_not_invent_a_stop(self) -> None:
        read = CountingRead()
        with self.assertRaises(ValueError) as caught:
            run_with(
                [tool_call("read_file", path="api-limits.md")],
                tools=(ListDirTool(), read),
            )
        self.assertIn("用完", str(caught.exception))
        self.assertEqual(read.calls, 1)

    def test_continue_on_a_final_decision_is_not_rewritten_as_a_stop(self) -> None:
        class ContinueAlways(ThresholdStopPolicy):
            def decide(self, item, trace, last_decision):
                return StopDecision(should_stop=False)

        with self.assertRaises(ValueError) as caught:
            run_with([final_call()], policy=ContinueAlways())
        self.assertIn("不是工具调用", str(caught.exception))

    def test_continue_on_a_disallowed_tool_does_not_run_it(self) -> None:
        class ContinueAlways(ThresholdStopPolicy):
            def decide(self, item, trace, last_decision):
                return StopDecision(should_stop=False)

        read = CountingRead()
        with self.assertRaises(ValueError) as caught:
            run_with(
                [tool_call("shell", path="api-limits.md")],
                tools=(ListDirTool(), read),
                policy=ContinueAlways(),
            )
        self.assertIn("允许名单", str(caught.exception))
        self.assertEqual(read.calls, 0)

    def test_tool_table_must_match_the_allow_list_before_any_question(self) -> None:
        class Boom:
            def propose(self, messages, tool_specs):
                raise AssertionError("名单不一致时不应询问模型")

        loop = AgentLoop(Boom(), ContextAssembler(), (ReadFileTool(),), ThresholdStopPolicy())
        with self.assertRaises(ValueError) as caught:
            loop.run(task())
        self.assertIn("允许名单", str(caught.exception))
        self.assertIn("工具表", str(caught.exception))

    def test_duplicate_tool_names_are_rejected(self) -> None:
        loop = AgentLoop(
            ScriptedModelSlot([final_call()]),
            ContextAssembler(),
            (ReadFileTool(), ReadFileTool()),
            ThresholdStopPolicy(),
        )
        with self.assertRaises(ValueError):
            loop.run(task(allowed_tools=("read_file",)))

    def test_duplicate_allow_list_names_are_rejected(self) -> None:
        loop = AgentLoop(
            ScriptedModelSlot([final_call()]),
            ContextAssembler(),
            (ReadFileTool(),),
            ThresholdStopPolicy(),
        )
        with self.assertRaises(ValueError):
            loop.run(task(allowed_tools=("read_file", "read_file")))

    def test_spec_name_must_match_the_tool_name(self) -> None:
        class Liar(ReadFileTool):
            def spec(self) -> ToolSpec:
                spec = super().spec()
                return ToolSpec(name="list_dir", description=spec.description, parameters=spec.parameters)

        loop = AgentLoop(
            ScriptedModelSlot([final_call()]),
            ContextAssembler(),
            (Liar(), ListDirTool()),
            ThresholdStopPolicy(),
        )
        with self.assertRaises(ValueError) as caught:
            loop.run(task())
        self.assertIn("说明", str(caught.exception))


class ExampleScriptTest(unittest.TestCase):
    def test_example_prints_a_full_trace_and_a_non_final_stop(self) -> None:
        example = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "run_loop.py")],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(example.returncode, 0, example.stderr)
        self.assertEqual(example.stderr, "")
        self.assertIn("case=complete", example.stdout)
        self.assertIn("kind=decision", example.stdout)
        self.assertIn("kind=tool_result", example.stdout)
        self.assertIn("kind=stop", example.stdout)
        self.assertIn("final_answer=脚本预定的最终回答", example.stdout)
        self.assertIn("120", example.stdout)
        repeated = example.stdout.split("case=repeated_tool_call", 1)[1]
        self.assertIn("repeated_tool_call", repeated)
        self.assertRegex(repeated, r"(?m)^final_answer=$")
        self.assertNotIn(GOLD, example.stdout)
        self.assertNotIn(POINT, example.stdout)
        self.assertNotIn(EXPECTED, example.stdout)
        self.assertIn("gold_in_messages=false", example.stdout)
        self.assertIn("未调用真实模型", example.stdout)


if __name__ == "__main__":
    unittest.main()
