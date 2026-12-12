"""停止策略。宣布停止的是脚手架。模型只提出决定。

`decide` 看着允许名单、整条轨迹和最近一次决定，返回继续，或停止以及一个原因。
原因有四类。同时成立时只留一个。优先级见 `docs/02-阶段1最小循环.md`。
步数上限按记录条数计。上下文窗口按完整交互计。单位不同。
策略不修改轨迹，不写 `final_answer`，不调用模型，也不执行工具。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from harness.model import Decision, DecisionKind
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem

# 整次运行的记录条数上限。上下文窗口按完整交互计，单位不同。见 docs/02。
DEFAULT_MAX_STEPS = 8


class StopReason(Enum):
    """停止原因。含义和优先级见 `docs/02-阶段1最小循环.md`。写入轨迹的是这个值。"""

    FINAL_ANSWER = "final_answer"
    MAX_STEPS = "max_steps"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    REPEATED_TOOL_CALL = "repeated_tool_call"


@dataclass(frozen=True)
class StopDecision:
    """策略的一次意见。

    `should_stop` 为真时必须带 `reason`。为假时 `reason` 留空，表示继续下一轮。
    `note` 是给人读的短句，可空。
    """

    should_stop: bool
    reason: StopReason | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.should_stop and self.reason is None:
            raise ValueError("决定停止时要写明 StopReason")
        if not self.should_stop and self.reason is not None:
            raise ValueError("继续运行时不要填写停止原因")


class ThresholdStopPolicy:
    """按步数上限和另外三条规则停止。

    名字里的阈值指 `max_steps`。四条规则放在同一个 `decide` 里。它们共同回答还要不要继续。
    多条规则同时成立时，留下优先级更高的那一个原因。顺序见 `docs/02-阶段1最小循环.md`。
    """

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS) -> None:
        if max_steps < 1:
            raise ValueError("步数上限至少为 1")
        self.max_steps = max_steps

    def decide(
        self,
        task: TaskItem,
        trace: Trace,
        last_decision: Decision | None,
    ) -> StopDecision:
        """给出继续或停止。不修改轨迹，不调用模型，不执行工具。"""
        _require_task(task)
        _require_trace(trace)
        _require_decision(last_decision)

        # 优先级见 docs/02-阶段1最小循环.md。先看更具体的原因，步数上限留到最后。
        if last_decision is not None and last_decision.kind is DecisionKind.FINAL:
            return _stop(StopReason.FINAL_ANSWER, "最近的决定是最终回答。策略接受它，并停止。")

        if last_decision is not None and last_decision.kind is DecisionKind.TOOL:
            if last_decision.tool_name not in task.allowed_tools:
                return _stop(
                    StopReason.TOOL_NOT_ALLOWED,
                    f"工具 {last_decision.tool_name} 不在这道题的允许名单里。",
                )
            if _prior_call_count(trace, last_decision) >= 1:
                rendered = _render_arguments(last_decision.arguments)
                return _stop(
                    StopReason.REPEATED_TOOL_CALL,
                    f"同样的工具名和参数已经在轨迹里出现过：{last_decision.tool_name}（{rendered}）。",
                )

        if len(trace.steps) >= self.max_steps:
            return _stop(
                StopReason.MAX_STEPS,
                f"轨迹已有 {len(trace.steps)} 步，达到上限 {self.max_steps}。",
            )

        return StopDecision(should_stop=False, note="这一步可以继续。")


def _stop(reason: StopReason, note: str) -> StopDecision:
    return StopDecision(should_stop=True, reason=reason, note=note)


def _require_task(task: TaskItem) -> None:
    if not isinstance(task, TaskItem):
        raise TypeError("task 需要是 TaskItem")


def _require_trace(trace: Trace) -> None:
    if not isinstance(trace, Trace):
        raise TypeError("trace 需要是 Trace")


def _require_decision(last_decision: Decision | None) -> None:
    if last_decision is not None and not isinstance(last_decision, Decision):
        raise TypeError("last_decision 需要是 Decision，或者 None")


def _prior_call_count(trace: Trace, decision: Decision) -> int:
    """数轨迹里已经出现过几次同样的工具名和参数。

    决定步和工具结果步都算。停止步不算。
    最后一步若是与这次决定相同的决定步，少算一次：循环会先追加再询问，
    这一步是当前决定自己，不是更早的一次调用。
    """
    matched = [
        index
        for index, step in enumerate(trace.steps)
        if _is_recorded_call(step, decision)
    ]
    if not matched:
        return 0
    last_index = len(trace.steps) - 1
    if matched[-1] == last_index and trace.steps[last_index].kind is StepKind.DECISION:
        return len(matched) - 1
    return len(matched)


def _is_recorded_call(step: TraceStep, decision: Decision) -> bool:
    if step.kind not in (StepKind.DECISION, StepKind.TOOL_RESULT):
        return False
    if not step.tool_name:
        return False
    return step.tool_name == decision.tool_name and step.arguments == decision.arguments


def _render_arguments(arguments: dict[str, str]) -> str:
    if not arguments:
        return "无参数"
    return "，".join(f"{key}={value}" for key, value in sorted(arguments.items()))
