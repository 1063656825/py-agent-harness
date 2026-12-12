"""停止策略。宣布停止的是脚手架，模型只负责提出决定。

这一层负责：看着题目的允许名单、整条轨迹和最近一次决定，给出「继续」或「停止以及原因」。

为什么单独成层：停止若写在循环的 `if` 里，每加一种原因都要改循环，也容易和「上下文能放几次交互」合成同一个数字。
`DEFAULT_MAX_STEPS` 管整次运行最多走几条记录，按 `len(trace.steps)` 计。决定、工具结果和停止意见都算一条。
上下文窗口由 `context.DEFAULT_MAX_TRACE_STEPS` 管，单位是完整交互，不是记录条数。默认 6 表示最多 6 次交互。一次成功的工具调用在轨迹里是两条记录，在上下文里只算一次。
两个上限数字不同，单位也不同，就是为了让这两件事保持两个主人。
重复调用看的是整条轨迹，包括已经滑出上下文窗口的交互。窗口只影响模型看见什么，不影响要不要停。

常见做法：模型说自己做完了就停；或者请求抛错了才停。模型可能在还没读到文件时就给出一段像答案的话，也可能用同一组参数反复要工具。
本设计把原因定成四类，由 `decide` 离线判断。循环先把决定追加进轨迹，再调用这里：

- `FINAL_ANSWER`：最近的决定是最终回答。策略接受它，并记上这个原因。
- `MAX_STEPS`：轨迹里的步数已经达到 `max_steps`。用来结束不肯停的运行。
- `TOOL_NOT_ALLOWED`：工具名不在 `task.allowed_tools` 里。阶段 1 的样例名单只有 `list_dir` 和 `read_file`。比较的是完整工具名。
- `REPEATED_TOOL_CALL`：同样的工具名和参数已经在轨迹里出现过。用来结束原地打转。参数用 `TraceStep.arguments` 和 `Decision.arguments` 比较，不从 `detail` 的句子里猜。

多条原因同时成立时只留下一个，方便以后的自我迭代指着一个词说话。优先级从高到低：

1. `FINAL_ANSWER`。这一步已经有答案。步数刚好到顶只是同时发生。
2. `TOOL_NOT_ALLOWED`。第一次越权就该停。重复只是越权之后的后遗症。
3. `REPEATED_TOOL_CALL`。能说出「在原地打转」时，就不把原因写成「步数到了」。
4. `MAX_STEPS`。这是兜底，用来结束不肯停、也没有更具体原因的运行。

其余情况继续。`decide` 不往轨迹里追加停止步，也不写入 `final_answer`。那是循环的事。它也不读取金标准，不读语料。

`loop.py` 的顺序是先把决定追加进轨迹，再询问策略。因此若最后一步是决定、且工具名和参数与这次决定相同，这一步视为刚刚追加的当前决定，不把自己算成「已经出现过」。更早的决定步和工具结果步仍然算。
若你没有追加当前决定，但轨迹最后一步恰好就是早先同一条决定、中间没有别的步骤，策略会少算这一次。示例和循环都按「先追加、再询问」来写。

通用脚手架多半提供最大轮数，再加上「没有工具调用就算结束」。原因通常不作为一等数据留下来。
本项目把原因写进 `StopDecision`，以后自我迭代才能说「这次是因为重复调用而停」，而不是「对话看起来结束了」。评测看的是轨迹里的最终回答和停止原因，策略本身不算分。

本阶段停在哪里：`decide` 可以离线给出继续或上述四类停止。它不调用模型，不执行工具，不读语料，不落盘。
它不往轨迹里追加停止步，也不写入 `final_answer`。那是循环的事。
`AgentLoop.run` 会按「先追加决定，再询问」来调用它。
想看见继续和四类停止，运行 `examples/stop_policy.py`。想看见循环把意见写进轨迹，运行 `examples/run_loop.py`。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from harness.model import Decision, DecisionKind
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem

# 整次运行的步数上限。和上下文里展示的步数是两件事。
DEFAULT_MAX_STEPS = 8


class StopReason(Enum):
    """停止原因。含义见模块文档，这里的名字就是以后写入轨迹的那一个词。"""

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
    """按阈值和规则停止。

    名字里的阈值指 `max_steps`。另外三条规则和阈值放在同一个 `decide` 里，因为它们共同回答「还要不要继续」。
    多条规则同时成立时，留下优先级更高的那一个原因。顺序写在模块文档里。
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

        # 优先级见模块文档。先看更具体的原因，步数上限留到最后。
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
