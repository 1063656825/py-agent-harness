"""轨迹。一次运行留下的步骤。

每一步有种类，和一句人能读的 `detail`。工具步可以带 `tool_name` 和 `arguments`。
步骤只追加。空的 `detail` 会被拒绝。
本文件不判断回答对不对，不决定停不停，也不把轨迹写入磁盘。
步骤上记什么、停止策略怎样使用 `arguments`，见 `docs/02-阶段1最小循环.md`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class StepKind(Enum):
    """步骤种类。阶段 1 只区分这三种，足够以后指到「决定 / 工具结果 / 停止」。"""

    DECISION = "decision"
    TOOL_RESULT = "tool_result"
    STOP = "stop"


@dataclass(frozen=True)
class TraceStep:
    """轨迹中的一步。

    `detail` 用短句写出这一步是什么，例如「提出读取 api-limits.md」。
    `arguments` 记下这次工具调用的参数。不调用工具时留空字典。
    键和值都是字符串。构造时会抄一份，避免事后改掉已经记下的参数。
    """

    kind: StepKind
    detail: str
    tool_name: str = ""
    arguments: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.arguments, dict):
            raise ValueError("arguments 需要是 dict[str, str]")
        copied: dict[str, str] = {}
        for key, value in self.arguments.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise ValueError("arguments 的键和值都需要是字符串")
            copied[key] = value
        object.__setattr__(self, "arguments", copied)


@dataclass
class Trace:
    """一次运行的轨迹。

    `steps` 按发生顺序只追加。已写入的步骤不再改写。
    本类不负责把轨迹写进磁盘。
    """

    task_id: str
    steps: list[TraceStep] = field(default_factory=list)
    final_answer: str | None = None

    def append(self, step: TraceStep) -> None:
        """追加一步。已有步骤保持原样。"""
        if not isinstance(step, TraceStep):
            raise TypeError("只能追加 TraceStep")
        if not step.detail.strip():
            raise ValueError("每一步都要有人能读的 detail")
        self.steps.append(step)
