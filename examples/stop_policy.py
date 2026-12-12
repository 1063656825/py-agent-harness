"""离线打印停止策略的继续和四类停止。

运行：在仓库根目录执行 `python examples/stop_policy.py`

这个脚本不调用 AgentLoop，不执行工具，不调用模型，也不访问网络。
顺序和 loop.py 以后要写的一样：先把这次决定追加进轨迹，再询问策略。
刚刚追加的那一步不会被自己判成重复调用。
金标准写在 TaskItem 上，是为了让你对照源代码：那些字段不会出现在输出里。
最后一条同时满足「重复调用」和「步数已经到顶」。策略只留下重复调用。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 未执行 pip install -e . 时，用这行找到 src/harness。这行不属于脚手架规则。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.model import Decision, DecisionKind
from harness.stop import StopDecision, ThresholdStopPolicy
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem


def main() -> None:
    task = TaskItem(
        id="q-rate-limit",
        question="创建订单的每分钟限额是多少？",
        gold_answer="GOLD_ANSWER_不应出现",
        required_points=("REQUIRED_POINT_不应出现",),
        expected_files=("EXPECTED_FILE_不应出现.md",),
        corpus_dir="CORPUS_PATH_不应出现",
        allowed_tools=("list_dir", "read_file"),
    )
    show(
        "continue",
        ThresholdStopPolicy().decide(
            task,
            trace_with(
                task.id,
                call_step("list_dir", "先看目录", path=""),
                call_step("read_file", "再读限额说明", path="api-limits.md"),
            ),
            tool_call("read_file", path="api-limits.md"),
        ),
    )
    show(
        "final_answer",
        ThresholdStopPolicy().decide(
            task,
            trace_with(task.id, TraceStep(kind=StepKind.DECISION, detail="给出最终回答")),
            Decision(kind=DecisionKind.FINAL, text="预定的最终回答"),
        ),
    )
    show(
        "max_steps",
        ThresholdStopPolicy(max_steps=2).decide(
            task,
            trace_with(
                task.id,
                call_step("list_dir", "先看目录", path=""),
                call_step("read_file", "读取另一份文件", path="onboarding.md"),
            ),
            tool_call("read_file", path="onboarding.md"),
        ),
    )
    show(
        "tool_not_allowed",
        ThresholdStopPolicy().decide(
            task,
            trace_with(task.id, call_step("shell", "想跑一条命令", path="api-limits.md")),
            tool_call("shell", path="api-limits.md"),
        ),
    )
    show(
        "repeated_tool_call",
        ThresholdStopPolicy().decide(
            task,
            trace_with(
                task.id,
                call_step("read_file", "上一轮已经读过", path="api-limits.md"),
                TraceStep(
                    kind=StepKind.TOOL_RESULT,
                    detail="上一轮的结果",
                    tool_name="read_file",
                    arguments={"path": "api-limits.md"},
                ),
                call_step("read_file", "这一轮又要读同一份", path="api-limits.md"),
            ),
            tool_call("read_file", path="api-limits.md"),
        ),
    )
    show(
        "priority",
        ThresholdStopPolicy(max_steps=2).decide(
            task,
            trace_with(
                task.id,
                call_step("read_file", "已经读过一次", path="api-limits.md"),
                call_step("read_file", "步数也到顶了，但又在读同一份", path="api-limits.md"),
            ),
            tool_call("read_file", path="api-limits.md"),
        ),
    )
    print("未调用循环。未执行工具。")


def show(name: str, opinion: StopDecision) -> None:
    reason = "" if opinion.reason is None else opinion.reason.value
    stopped = "true" if opinion.should_stop else "false"
    print(f"case={name}")
    print(f"should_stop={stopped}")
    print(f"reason={reason}")
    print(f"note={opinion.note}")
    print("---")


def trace_with(task_id: str, *steps: TraceStep) -> Trace:
    trace = Trace(task_id=task_id)
    for item in steps:
        trace.append(item)
    return trace


def call_step(name: str, detail: str, **arguments: str) -> TraceStep:
    return TraceStep(kind=StepKind.DECISION, detail=detail, tool_name=name, arguments=dict(arguments))


def tool_call(name: str, **arguments: str) -> Decision:
    return Decision(kind=DecisionKind.TOOL, tool_name=name, arguments=dict(arguments))


if __name__ == "__main__":
    main()
