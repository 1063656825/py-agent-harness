"""停止策略。宣布停止的是脚手架，模型只负责提出决定。

这一层负责：列出停止原因，并留下策略对象的位置。策略看着轨迹和最近一次决定，给出「继续」或「停止以及原因」。

为什么单独成层：停止若写在循环的 `if` 里，每加一种原因都要改循环，也容易和「上下文能放几步」合成同一个数字。
`DEFAULT_MAX_STEPS` 管整次运行最多走几步。上下文里展示几步由 `context.DEFAULT_MAX_TRACE_STEPS` 管。两个数不同，就是为了让这两件事保持两个主人。

常见做法：模型说自己做完了就停；或者请求抛错了才停。模型可能在还没读到文件时就给出一段像答案的话，也可能用同一组参数反复要工具。
本设计先把原因定成四类，实现留到循环一起写：

- `FINAL_ANSWER`：最近的决定是最终回答。策略接受它，并记上这个原因。
- `MAX_STEPS`：步数达到 `max_steps`。用来结束不肯停的运行。
- `TOOL_NOT_ALLOWED`：工具名不在 `task.allowed_tools` 里。阶段 1 的样例名单只有 `list_dir` 和 `read_file`。
- `REPEATED_TOOL_CALL`：同样的工具名和参数已经在轨迹里出现过。用来结束原地打转。

通用脚手架多半提供最大轮数，再加上「没有工具调用就算结束」。原因通常不作为一等数据留下来。
本项目把原因写进 `StopDecision`，以后自我迭代才能说「这次是因为重复调用而停」，而不是「对话看起来结束了」。评测看的是轨迹里的最终回答和停止原因，策略本身不算分。

本阶段停在哪里：构造器保存 `max_steps`。`StopDecision` 的形状会检查「停的时候必须有原因」。`decide` 抛出 `NotImplementedError`，不做上面四条判断。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from harness.model import Decision
from harness.trace import Trace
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
    """按阈值和规则停止的策略占位。

    名字里的阈值指 `max_steps`。另外三条规则（最终回答、名单、重复调用）和阈值放在同一个 `decide` 里，因为它们共同回答「还要不要继续」。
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
        """给出继续或停止。阶段 1 不判断。"""
        raise NotImplementedError(
            "停止策略还没有写。以后根据轨迹判断四类原因："
            "最终回答、步数上限、工具不在名单、重复调用。"
            f"当前上限 {self.max_steps} 步，题目允许的工具是 {task.allowed_tools!r}，"
            f"已有轨迹 {len(trace.steps)} 步，最近决定是否存在：{last_decision is not None}。"
        )
