"""停止策略：离线给出继续或停止。

这些测试驱动 `ThresholdStopPolicy.decide`。
策略看着题目的允许名单、整条轨迹和最近一次决定。
四类原因是最终回答、步数上限、工具不在名单、重复调用。
多条原因同时成立时只留下优先级更高的一个。
策略不修改轨迹，不执行工具，不调用模型。
循环会先追加决定再询问它；策略自己仍然不写停止步，也不写最终回答。

运行：在仓库根目录执行 `python -m unittest tests.test_stop -v`
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness.context import ContextAssembler  # noqa: E402
from harness.loop import AgentLoop  # noqa: E402
from harness.model import Decision, DecisionKind, ScriptedModelSlot  # noqa: E402
from harness.stop import StopReason, ThresholdStopPolicy  # noqa: E402
from harness.tools import ListDirTool, ReadFileTool  # noqa: E402
from harness.trace import StepKind, Trace, TraceStep  # noqa: E402
from harness.types import TaskItem  # noqa: E402

GOLD = "GOLD_ANSWER_不应出现"


def task(allowed: tuple[str, ...] = ("list_dir", "read_file")) -> TaskItem:
    return TaskItem(
        id="q-rate-limit",
        question="限额是多少？",
        gold_answer=GOLD,
        required_points=("REQUIRED_POINT_不应出现",),
        expected_files=("EXPECTED_FILE_不应出现.md",),
        corpus_dir="不存在的语料根",
        allowed_tools=allowed,
    )


def tool_call(name: str = "read_file", **arguments: str) -> Decision:
    if not arguments:
        arguments = {"path": "api-limits.md"}
    return Decision(kind=DecisionKind.TOOL, tool_name=name, arguments=dict(arguments))


def final_call(text: str = "预定的最终回答") -> Decision:
    return Decision(kind=DecisionKind.FINAL, text=text)


def step(
    kind: StepKind,
    detail: str,
    tool_name: str = "",
    **arguments: str,
) -> TraceStep:
    return TraceStep(kind=kind, detail=detail, tool_name=tool_name, arguments=dict(arguments))


def decision_step(name: str = "read_file", detail: str = "提出一次读取", **arguments: str) -> TraceStep:
    if not arguments:
        arguments = {"path": "api-limits.md"}
    return step(StepKind.DECISION, detail, name, **arguments)


def fill(trace: Trace, count: int) -> None:
    for index in range(count):
        trace.append(decision_step("read_file", f"读取另一份文件 {index}", path=f"other-{index}.md"))


class ContinueAndReasonsTest(unittest.TestCase):
    def test_continue_when_the_call_is_allowed_new_and_under_budget(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step("list_dir", "先看目录", path=""))
        opinion = ThresholdStopPolicy().decide(task(), trace, tool_call("read_file", path="api-limits.md"))

        self.assertFalse(opinion.should_stop)
        self.assertIsNone(opinion.reason)
        self.assertNotIn(GOLD, opinion.note)
        self.assertIsNone(trace.final_answer)

    def test_same_tool_with_different_arguments_continues(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(path="api-limits.md"))
        opinion = ThresholdStopPolicy(max_steps=8).decide(
            task(),
            trace,
            tool_call(path="onboarding.md"),
        )
        self.assertFalse(opinion.should_stop)
        self.assertIsNone(opinion.reason)

    def test_trailing_space_in_an_argument_is_a_different_call(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(path="api-limits.md"))
        opinion = ThresholdStopPolicy().decide(task(), trace, tool_call(path="api-limits.md "))
        self.assertFalse(opinion.should_stop)

    def test_stop_on_final_answer_without_writing_it_onto_the_trace(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        opinion = ThresholdStopPolicy().decide(task(), trace, final_call())
        self.assertTrue(opinion.should_stop)
        self.assertIs(opinion.reason, StopReason.FINAL_ANSWER)
        self.assertIsNone(trace.final_answer)
        self.assertEqual(trace.steps, [])
        self.assertNotIn(GOLD, opinion.note)

    def test_stop_when_the_tool_is_not_on_the_list(self) -> None:
        opinion = ThresholdStopPolicy().decide(task(), Trace(task_id="q-rate-limit"), tool_call("shell"))
        self.assertTrue(opinion.should_stop)
        self.assertIs(opinion.reason, StopReason.TOOL_NOT_ALLOWED)
        self.assertIn("shell", opinion.note)

    def test_tool_name_match_is_exact(self) -> None:
        opinion = ThresholdStopPolicy().decide(task(), Trace(task_id="q-rate-limit"), tool_call("Read_File"))
        self.assertIs(opinion.reason, StopReason.TOOL_NOT_ALLOWED)

    def test_stop_when_the_same_call_is_already_in_the_trace(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(detail="第一次读取限额说明", path="api-limits.md"))
        trace.append(step(StepKind.TOOL_RESULT, "后来列了别的目录", "list_dir", path=""))
        opinion = ThresholdStopPolicy().decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertTrue(opinion.should_stop)
        self.assertIs(opinion.reason, StopReason.REPEATED_TOOL_CALL)

    def test_argument_key_order_does_not_hide_a_repeat(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(path="api-limits.md", note="甲"))
        trace.append(step(StepKind.TOOL_RESULT, "后来列了别的目录", "list_dir", path=""))
        opinion = ThresholdStopPolicy().decide(
            task(),
            trace,
            tool_call(note="甲", path="api-limits.md"),
        )
        self.assertIs(opinion.reason, StopReason.REPEATED_TOOL_CALL)

    def test_detail_prose_is_not_parsed_for_a_repeat(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(detail="请再次读取 api-limits.md", path="onboarding.md"))
        opinion = ThresholdStopPolicy().decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertFalse(opinion.should_stop)

    def test_tool_result_with_the_same_arguments_counts_as_a_prior_call(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(step(StepKind.TOOL_RESULT, "读到了正文", "read_file", path="api-limits.md"))
        opinion = ThresholdStopPolicy().decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertIs(opinion.reason, StopReason.REPEATED_TOOL_CALL)

    def test_repeat_sees_a_call_that_would_fall_outside_the_context_window(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(detail="最早的一次读取", path="api-limits.md"))
        fill(trace, 6)
        self.assertEqual(len(trace.steps), 7)
        opinion = ThresholdStopPolicy(max_steps=20).decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertIs(opinion.reason, StopReason.REPEATED_TOOL_CALL)

    def test_decision_just_appended_is_not_its_own_repeat(self) -> None:
        chosen = tool_call(path="api-limits.md")
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(detail="刚刚追加的当前决定", path="api-limits.md"))
        opinion = ThresholdStopPolicy(max_steps=8).decide(task(), trace, chosen)
        self.assertFalse(opinion.should_stop)
        self.assertIsNone(opinion.reason)

    def test_appended_decision_still_repeats_an_earlier_call(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(detail="上一轮的决定", path="api-limits.md"))
        trace.append(step(StepKind.TOOL_RESULT, "上一轮的结果", "read_file", path="api-limits.md"))
        trace.append(decision_step(detail="这一轮刚追加的决定", path="api-limits.md"))
        opinion = ThresholdStopPolicy().decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertIs(opinion.reason, StopReason.REPEATED_TOOL_CALL)

    def test_stop_when_recorded_steps_reach_the_budget(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        fill(trace, 2)
        trace.append(step(StepKind.STOP, "一条停止意见也算一步"))
        opinion = ThresholdStopPolicy(max_steps=3).decide(task(), trace, tool_call(path="fresh.md"))
        self.assertTrue(opinion.should_stop)
        self.assertIs(opinion.reason, StopReason.MAX_STEPS)
        self.assertIn("3", opinion.note)

    def test_one_step_under_the_budget_can_continue(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        fill(trace, 2)
        opinion = ThresholdStopPolicy(max_steps=3).decide(task(), trace, tool_call(path="fresh.md"))
        self.assertFalse(opinion.should_stop)

    def test_missing_decision_continues_until_the_budget(self) -> None:
        opinion = ThresholdStopPolicy(max_steps=2).decide(task(), Trace(task_id="q-rate-limit"), None)
        self.assertFalse(opinion.should_stop)
        self.assertIsNone(opinion.reason)

    def test_missing_decision_stops_when_the_budget_is_already_full(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        fill(trace, 2)
        opinion = ThresholdStopPolicy(max_steps=2).decide(task(), trace, None)
        self.assertIs(opinion.reason, StopReason.MAX_STEPS)


class PriorityTest(unittest.TestCase):
    def test_final_answer_wins_when_the_budget_is_also_full(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        fill(trace, 2)
        opinion = ThresholdStopPolicy(max_steps=2).decide(task(), trace, final_call())
        self.assertIs(opinion.reason, StopReason.FINAL_ANSWER)

    def test_disallowed_tool_wins_over_a_repeat_and_the_budget(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step("shell", "早先越权的一次", path="api-limits.md"))
        fill(trace, 2)
        opinion = ThresholdStopPolicy(max_steps=2).decide(task(), trace, tool_call("shell", path="api-limits.md"))
        self.assertIs(opinion.reason, StopReason.TOOL_NOT_ALLOWED)

    def test_repeat_wins_over_the_budget(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(path="api-limits.md"))
        fill(trace, 2)
        opinion = ThresholdStopPolicy(max_steps=2).decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertIs(opinion.reason, StopReason.REPEATED_TOOL_CALL)


class PolicyBoundaryTest(unittest.TestCase):
    def test_decide_does_not_mutate_the_trace_or_call_collaborators(self) -> None:
        trace = Trace(task_id="q-rate-limit")
        trace.append(decision_step(path="onboarding.md"))
        before = list(trace.steps)
        with (
            patch.object(ReadFileTool, "run", side_effect=AssertionError("不应执行工具")),
            patch.object(ListDirTool, "run", side_effect=AssertionError("不应执行工具")),
            patch.object(ContextAssembler, "assemble", side_effect=AssertionError("不应装配上下文")),
            patch.object(ScriptedModelSlot, "propose", side_effect=AssertionError("不应询问模型槽")),
            patch.object(AgentLoop, "run", side_effect=AssertionError("不应运行循环")),
        ):
            opinion = ThresholdStopPolicy().decide(task(), trace, tool_call(path="api-limits.md"))
        self.assertFalse(opinion.should_stop)
        self.assertEqual(trace.steps, before)
        self.assertIsNone(trace.final_answer)

    def test_arguments_on_a_step_stay_put_after_the_caller_mutates_the_dict(self) -> None:
        arguments = {"path": "api-limits.md"}
        recorded = TraceStep(
            kind=StepKind.DECISION,
            detail="记下参数",
            tool_name="read_file",
            arguments=arguments,
        )
        arguments["path"] = "onboarding.md"
        self.assertEqual(recorded.arguments, {"path": "api-limits.md"})

    def test_step_rejects_arguments_that_are_not_a_string_dict(self) -> None:
        builds = (
            lambda: TraceStep(kind=StepKind.DECISION, detail="坏参数", arguments=["path"]),  # type: ignore[arg-type]
            lambda: TraceStep(kind=StepKind.DECISION, detail="坏参数", arguments={"path": 1}),  # type: ignore[dict-item]
            lambda: TraceStep(kind=StepKind.DECISION, detail="坏参数", arguments={1: "a"}),  # type: ignore[dict-item]
        )
        for build in builds:
            with self.subTest(build=build):
                with self.assertRaises(ValueError):
                    build()

    def test_decide_rejects_the_wrong_kinds_of_objects(self) -> None:
        ready = Trace(task_id="q-rate-limit")
        policy = ThresholdStopPolicy()
        with self.assertRaises(TypeError):
            policy.decide("不是题目", ready, None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            policy.decide(task(), [], None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            policy.decide(task(), ready, "最终回答")  # type: ignore[arg-type]

    def test_loop_asks_the_policy_after_appending_and_keeps_its_reason(self) -> None:
        class RecordingPolicy(ThresholdStopPolicy):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0
                self.final_answer_during = "尚未询问"
                self.last_kind = None

            def decide(self, item, trace, last_decision):
                self.calls += 1
                self.final_answer_during = trace.final_answer
                self.last_kind = None if not trace.steps else trace.steps[-1].kind
                self.saw_stop = any(step.kind is StepKind.STOP for step in trace.steps)
                return super().decide(item, trace, last_decision)

        policy = RecordingPolicy()
        loop = AgentLoop(
            ScriptedModelSlot([final_call()]),
            ContextAssembler(),
            (ListDirTool(), ReadFileTool()),
            policy,
        )
        trace = loop.run(task())
        self.assertEqual(policy.calls, 1)
        self.assertIsNone(policy.final_answer_during)
        self.assertIs(policy.last_kind, StepKind.DECISION)
        self.assertFalse(policy.saw_stop)
        self.assertEqual(trace.final_answer, "预定的最终回答")
        self.assertIs(trace.steps[-1].kind, StepKind.STOP)
        self.assertIn(StopReason.FINAL_ANSWER.value, trace.steps[-1].detail)
        self.assertNotIn(GOLD, trace.steps[-1].detail)


class ExampleScriptTest(unittest.TestCase):
    def test_example_prints_continue_and_four_stops_offline(self) -> None:
        example = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "stop_policy.py")],
            check=False,
            capture_output=True,
            text=True,
            cwd=ROOT,
        )
        self.assertEqual(example.returncode, 0, example.stderr)
        self.assertEqual(example.stderr, "")
        self.assertIn("case=continue", example.stdout)
        self.assertIn("should_stop=false", example.stdout)
        self.assertIn("reason=final_answer", example.stdout)
        self.assertIn("reason=max_steps", example.stdout)
        self.assertIn("reason=tool_not_allowed", example.stdout)
        self.assertIn("reason=repeated_tool_call", example.stdout)
        priority = example.stdout.split("case=priority", 1)[1].split("---", 1)[0]
        self.assertIn("reason=repeated_tool_call", priority)
        self.assertNotIn("reason=max_steps", priority)
        self.assertNotIn(GOLD, example.stdout)
        self.assertIn("未调用循环", example.stdout)
        self.assertIn("未执行工具", example.stdout)


if __name__ == "__main__":
    unittest.main()
