"""上下文装配。决定模型这一步能看见什么。

`assemble` 把题面、允许的工具说明，和最近若干次完整交互，收成消息列表。
一次工具调用和紧随的结果算一次。金标准三项不进入消息。
本文件不调用模型，不读语料，不执行工具，也不决定停止。
分组规则，以及窗口和停止上限为什么单位不同，见 `docs/02-阶段1最小循环.md`。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from harness.tools import ToolSpec
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem

# 放进上下文的完整交互次数，不是记录条数。
# 一次成功的工具调用在轨迹里是两条记录，在这里只算一次。
# 停止策略的上限按 len(trace.steps) 计，见 stop.py。单位不同，不是同一个数字的两种叫法。
DEFAULT_MAX_TRACE_STEPS = 6


class Role(Enum):
    """消息的说话者。取值用英文，以便和以后常见的对话接口对齐。

    SYSTEM 是脚手架写的规则，也是轨迹里已经记下的停止意见。
    USER 是题面。ASSISTANT 是模型已经给出的决定的文本。
    TOOL 是工具结果的文本。
    工具调用本身用 `model.Decision` 表示，不塞进厂商私有字段。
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

    只读取 `task.question` 和允许名单。金标准三项不读。
    `max_trace_steps` 的单位是完整交互次数。名字沿用调用处，不另起一个平行参数。
    分组规则见 `docs/02-阶段1最小循环.md`。
    """

    def __init__(self, max_trace_steps: int = DEFAULT_MAX_TRACE_STEPS) -> None:
        if max_trace_steps < 1:
            raise ValueError("放进上下文的完整交互至少保留 1 次，否则模型看不见自己刚做的事")
        self.max_trace_steps = max_trace_steps

    def assemble(
        self,
        task: TaskItem,
        trace: Trace,
        tool_specs: list[ToolSpec],
    ) -> list[Message]:
        """返回这一步的消息列表。不调用模型，也不读语料。"""
        if not isinstance(task, TaskItem):
            raise TypeError("task 需要是 TaskItem")
        if not isinstance(trace, Trace):
            raise TypeError("trace 需要是 Trace")
        if not isinstance(tool_specs, list):
            raise TypeError("tool_specs 需要是 ToolSpec 的列表")

        # 只读题面和允许名单。金标准三项、语料根路径、trace.final_answer 都不读。
        question = task.question
        admitted = _admit_tool_specs(task.allowed_tools, tool_specs)
        groups = _interaction_groups(trace.steps)
        visible_groups = groups[-self.max_trace_steps :]
        visible = [step for group in visible_groups for step in group]
        messages = [
            Message(
                role=Role.SYSTEM,
                content=_system_text(
                    admitted,
                    total_steps=len(trace.steps),
                    total_interactions=len(groups),
                    kept_interactions=len(visible_groups),
                    kept_steps=len(visible),
                    max_interactions=self.max_trace_steps,
                ),
            ),
            Message(role=Role.USER, content=f"题面：\n{question}"),
        ]
        messages.extend(_step_message(step) for step in visible)
        return messages


def _admit_tool_specs(allowed: tuple[str, ...], tool_specs: list[ToolSpec]) -> list[ToolSpec]:
    """留下同时出现在允许名单和传入说明里的工具，同名只留第一次。

    不在允许名单里的说明连名字都不写进消息，避免被拒绝的工具变成另一条提示。
    允许名单里有、但调用方没送来的说明，这里不补写。名单和工具表是否一致，是循环的事。
    """
    allowed_names = set(allowed)
    admitted: list[ToolSpec] = []
    seen: set[str] = set()
    for spec in tool_specs:
        if not isinstance(spec, ToolSpec):
            raise TypeError("工具说明必须是 ToolSpec")
        if spec.name not in allowed_names or spec.name in seen:
            continue
        seen.add(spec.name)
        admitted.append(spec)
    return admitted


def _interaction_groups(steps: list[TraceStep]) -> list[list[TraceStep]]:
    """从旧到新把轨迹收成完整交互。窗口只取末尾的整组。

    分组规则见 `docs/02-阶段1最小循环.md`。这里只实现那四条边界，不读取金标准，也不改轨迹。
    """
    groups: list[list[TraceStep]] = []
    index = 0
    while index < len(steps):
        step = steps[index]
        follower = steps[index + 1] if index + 1 < len(steps) else None
        if _is_tool_call(step) and follower is not None and follower.kind is StepKind.TOOL_RESULT:
            groups.append([step, follower])
            index += 2
            continue
        groups.append([step])
        index += 1
    return groups


def _is_tool_call(step: TraceStep) -> bool:
    """循环里的工具决定带非空工具名。最终回答的工具名是空字符串。"""
    return step.kind is StepKind.DECISION and bool(step.tool_name.strip())


def _system_text(
    admitted: list[ToolSpec],
    total_steps: int,
    total_interactions: int,
    kept_interactions: int,
    kept_steps: int,
    max_interactions: int,
) -> str:
    lines = [
        "这是模型在这一步看见的上下文。它只属于这一步，不是长期记忆，也不是知识库。",
        "有资格进入的材料只有三样：题面、这道题允许使用的工具说明、轨迹里最近的若干次完整交互。",
        "gold_answer、required_points、expected_files 留在评测侧，不会写进这些消息。",
        "记忆检索结果和知识库片段本阶段不进入。",
        "语料是这道题附带的本地文档目录，由工具在语料根内只读访问。填写参数时只能给出相对路径，不能指定语料根的真实位置。",
        "",
        "允许使用的工具：",
    ]
    if not admitted:
        lines.append("（这一步没有被允许进入的工具说明。）")
    else:
        for spec in admitted:
            lines.extend(_format_tool_spec(spec))
    lines.append("")
    lines.append(
        _budget_note(
            total_steps,
            total_interactions,
            kept_interactions,
            kept_steps,
            max_interactions,
        )
    )
    return "\n".join(lines)


def _format_tool_spec(spec: ToolSpec) -> list[str]:
    lines = [f"- {spec.name}：{spec.description}"]
    for param in spec.parameters:
        requirement = "必填" if param.required else "选填"
        lines.append(f"  参数 {param.name}（{requirement}）：{param.description}")
    return lines


def _budget_note(
    total_steps: int,
    total_interactions: int,
    kept_interactions: int,
    kept_steps: int,
    max_interactions: int,
) -> str:
    omitted = total_interactions - kept_interactions
    lines = [
        f"轨迹目前共 {total_steps} 条记录，分成 {total_interactions} 次完整交互。",
        f"这一步放入最近 {kept_interactions} 次（上限 {max_interactions} 次），共 {kept_steps} 条记录。",
        "按单条记录切片会把一次调用和它的结果拆开。这里按完整交互计数，不从一次交互中间切开。",
    ]
    if omitted:
        lines.append(f"更早的 {omitted} 次完整交互仍留在轨迹里，但不进入这一步的上下文。")
    else:
        lines.append("没有更早的完整交互被留在上下文之外。")
    return "\n".join(lines)


def _step_message(step: TraceStep) -> Message:
    """按步骤种类选择说话者。决定不是工具结果，停止意见也不是模型说过的话。

    `arguments` 不写进正文。停止策略直接读轨迹上的字典。
    模型若要在上下文里看见参数，以后再改这里，并写明它为什么有资格进入。
    """
    if step.kind is StepKind.DECISION:
        lines = [step.detail]
        if step.tool_name:
            lines.append(f"工具名：{step.tool_name}")
        return Message(role=Role.ASSISTANT, content="\n".join(lines))
    if step.kind is StepKind.TOOL_RESULT:
        if step.tool_name:
            content = f"工具结果（{step.tool_name}）：\n{step.detail}"
        else:
            content = f"工具结果：\n{step.detail}"
        return Message(role=Role.TOOL, content=content)
    if step.kind is StepKind.STOP:
        return Message(role=Role.SYSTEM, content=f"停止意见：{step.detail}")
    raise ValueError(f"未知的轨迹步骤种类：{step.kind!r}")
