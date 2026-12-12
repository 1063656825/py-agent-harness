"""上下文装配。决定模型这一步允许看见什么。

这一层负责：把合法材料收成消息列表。循环只拿这个列表去问模型槽，自己不拼接提示词。
装配结果是模型这一步看见的上下文。它不是长期记忆，也不是知识库。

为什么单独成层：记忆和知识库以后都会想把自己的片段放进同一次请求。
若拼接发生在循环里，每增加一种材料都要修改循环，金标准也容易跟着题面一起被贴进去。
装配器是唯一的门。新材料要进上下文，就改这一个地方，并在这里写明它为什么有资格进入。

常见做法：在循环里面用字符串拼接，再按消息条数从最旧的一头砍。
砍的时候按单条记录切片。窗口只留 1 条时，可能留下 `read_file` 的结果，却丢掉前面发起调用的那条决定。
模型看见一段正文，却看不见自己为什么去读它。

本设计只承认三种材料：题面、这道题允许使用的工具说明、轨迹里最近 `max_trace_steps` 次完整交互。
`DEFAULT_MAX_TRACE_STEPS = 6` 表示最多 6 次交互，不是最多 6 条记录。
参数名仍叫 steps，是因为调用处已经用这个名字；单位写在这里，避免再引入一个平行参数。

一次完整交互按循环实际写下的轨迹来分组：

- 成功或失败的工具调用：带非空工具名的决定，紧接着一条工具结果。两条记录算 1 次。
  循环先追加决定，策略允许继续后才追加结果，所以结果贴在那次决定后面。
  配对看相邻两条的种类，不比较两边的工具名是否相同，也不读 `arguments`。
- 最终回答：没有工具名的决定。它自己是 1 次。循环紧接着写的停止意见是另 1 次。
- 被停止策略拒绝、没有执行的工具调用：带工具名的决定后面跟着停止步，不是工具结果。
  决定和停止意见各自是 1 次，不配成一对。窗口只留 1 次时，留下的是停止意见。
- 手工轨迹里落单的工具结果、没有后继结果的决定、空白工具名的决定，也各自是 1 次。

从新到旧取整组。不从一次交互中间切开，也不改成「仍按记录条数计数、只是切口退到组的边界」。
后一种在上限为 2 条记录时，仍然只会留下最近一对调用和结果，再早的一整次交互进不来。

`gold_answer`、`required_points`、`expected_files` 留在评测侧，这里不读取它们。
语料根的路径也不写入消息；模型只能在工具参数里填相对路径。
记忆检索结果和知识库片段各有自己的目录，本阶段不进消息列表。

通用脚手架通常把「状态」当成一段会增长的对话，调用方再自行追加系统提示，长度用条数或 token 砍。
本项目把预算做成装配器的构造参数。这个数字管「看见多少次交互」，不管「整次运行何时停止」。
停止的上限在 `stop.py`，按 `len(trace.steps)` 计记录条数。两个数故意不同，单位也不同。

本阶段停在哪里：`assemble` 会生成消息，并丢掉窗口之外的整次交互。
它不调用模型，不读语料，不执行工具，不检索记忆或知识库，也不决定是否停止。
轨迹步骤上的 `arguments` 不写进消息。那份字典归停止策略比较重复调用，不在这里改写成另一段提示。
`AgentLoop.run` 会在每一步调用它。循环不在自己里面拼接提示词，也不第二次过滤金标准。
想看见装配结果本身，运行 `examples/assemble_context.py`。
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
    """消息的说话者。取值用英文，是为了和以后常见的对话接口对齐。

    SYSTEM 表示脚手架写的规则，也表示轨迹里已经记下的停止意见。
    USER 表示题面。ASSISTANT 表示模型已经给出的决定的文本形式。
    TOOL 表示工具结果的文本形式。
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

    合法输入只有 `task.question`、允许名单里的工具说明，和 `trace` 里最近若干次完整交互。
    `max_trace_steps` 的单位是交互次数。名字沿用调用处，避免再开一个平行参数。
    调用方即使持有整道 `TaskItem`，实现也只读取题面和允许名单，忽略金标准三项。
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

    分组规则写在模块文档里。这里只实现那四条边界，不读取金标准，也不改轨迹。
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
