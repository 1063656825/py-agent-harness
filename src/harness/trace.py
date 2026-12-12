"""轨迹。一次运行留下的结构化步骤。

这一层负责：用带种类的步骤记录发生过的决定、工具结果和停止意见。步骤只追加，供以后的评测和归因指到某一步。

为什么单独成层：记录若是循环里的 `print`，进程结束就没了。若只保存聊天消息，模型的散文和工具输出混在一起，自我迭代无法说「错在第 3 步的那次读文件」。

常见做法：打印日志，或把消息列表原样存成 JSON。复查的人要重新猜测每一段文字当时扮演什么角色。
本设计：每一步有 `StepKind` 和一句人能读的 `detail`。工具步可以带 `tool_name`，也可以带一份 `arguments`。
`arguments` 和 `Decision.arguments` 同形，是字符串到字符串的字典。停止策略用它判断「同一工具、同一组参数」是否已经出现过，不从 `detail` 的句子里猜。
句子是给人读的，同一次调用可以写成很多句；只留下工具名，又分不清读的是哪一份文件。
步骤里不嵌入整个 `Decision`，这样轨迹不必依赖模型槽的类型。
`Trace.final_answer` 留出最终回答的位置。循环在策略要求停止、且决定是最终回答时写入。本类型不判断回答对不对，也不决定停不停。

通用脚手架的追踪多半是给界面看的事件流，字段随框架版本变化。
本项目的轨迹是普通数据类，评测门和自我迭代以后都读它。落盘格式等到真有运行结果再定，避免阶段 1 发明一套没有写入者的文件协议。

本阶段停在哪里：你可以手工 `append`，循环也会追加决定、工具结果和停止意见。
空的 `detail` 会被拒绝，这是「每一步都要能被人指认」的形状约束。
`arguments` 只接受字符串字典，构造时会抄一份，避免调用方事后改掉已经记下的参数。
这里没有文件写入。停止策略可以来读这些字段，轨迹自己不调用它，也不决定停不停。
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
    键和值都是字符串，对应阶段 1 里工具参数的形状。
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
