"""上下文装配。决定模型这一轮允许看见什么。

这一层负责：把合法材料收成消息列表。循环以后只拿这个列表去问模型槽，自己不拼接提示词。

为什么单独成层：记忆和知识库以后都会想把自己的片段放进同一次请求。
若拼接发生在循环里，每增加一种材料都要修改循环，金标准也容易跟着题面一起被贴进去。
装配器是唯一的门。新材料要进上下文，就改这一个地方，并在这里写明它为什么有资格进入。

常见做法：把历史对话、打开过的文件、临时笔记尽量拼进同一次请求，长度靠感觉砍。
本设计在阶段 1 只承认三种材料：题面、允许使用的工具说明、已经发生的轨迹。
`gold_answer`、`required_points`、`expected_files` 留在评测侧。
记忆检索结果和知识库片段各有自己的目录，本阶段不进消息列表。

通用脚手架通常把「状态」当成一段会增长的对话，调用方再自行追加系统提示。
本项目把预算做成装配器的构造参数：默认只准备把最近 `DEFAULT_MAX_TRACE_STEPS` 步放进上下文。
这个数字管「看见多长」，不管「整次运行何时停止」。停止的步数上限在 `stop.py`，两个数故意不同。

本阶段停在哪里：构造器保存步数上限。`assemble` 抛出 `NotImplementedError`，不裁剪轨迹，也不生成消息。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from harness.tools import ToolSpec
from harness.trace import Trace
from harness.types import TaskItem

# 放进上下文的轨迹步数。停止策略的步数上限是另一件事，见 stop.py。
DEFAULT_MAX_TRACE_STEPS = 6


class Role(Enum):
    """消息的说话者。取值用英文，是为了和以后常见的对话接口对齐。

    SYSTEM 表示脚手架写的规则，USER 表示题面或用户侧材料，
    ASSISTANT 表示模型已经给出的决定的文本形式，TOOL 表示工具结果的文本形式。
    阶段 1 还不会生成这些消息。工具调用本身用 `model.Decision` 表示，不塞进厂商私有字段。
    """

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True)
class Message:
    """装配结果中的一条消息。正文是纯文本。"""

    role: Role
    content: str


class ContextAssembler:
    """把一道题和当前轨迹收成消息列表。

    以后的合法输入只有 `task.question`、工具说明和 `trace` 里最近若干步。
    调用方即使持有整道 `TaskItem`，实现时也必须忽略金标准三项。
    """

    def __init__(self, max_trace_steps: int = DEFAULT_MAX_TRACE_STEPS) -> None:
        if max_trace_steps < 1:
            raise ValueError("放进上下文的轨迹至少保留 1 步，否则模型看不见自己刚做的事")
        self.max_trace_steps = max_trace_steps

    def assemble(
        self,
        task: TaskItem,
        trace: Trace,
        tool_specs: list[ToolSpec],
    ) -> list[Message]:
        """返回这一轮的消息列表。阶段 1 不装配。"""
        raise NotImplementedError(
            "上下文装配还没有写。以后只放入题面、工具说明和最近 "
            f"{self.max_trace_steps} 步轨迹。金标准、要点、预期文件、记忆和知识库片段不进这里。"
            f"当前题目 id 为 {task.id!r}，已有轨迹 {len(trace.steps)} 步，"
            f"工具说明 {len(tool_specs)} 份。"
        )
