"""教学用智能体脚手架，阶段 1。

导入本包不会访问网络，也不会读取样例语料。
上下文可以离线装配成消息列表。脚本模型槽可以离线返回一个决定。
停止策略可以离线给出继续或停止。
`AgentLoop.run` 可以用脚本槽离线跑完一道题，把决定、工具结果和停止意见写入轨迹。
空的模型槽被问到时仍然拒绝。这是「不接真实模型」的边界，不是循环还没写。

各层的职责、常见做法和以后要补的内容写在对应模块的文档字符串里。
阅读顺序见仓库 `README.md`。
"""

from harness.context import ContextAssembler, Message, Role
from harness.loop import AgentLoop
from harness.model import Decision, DecisionKind, EmptyModelSlot, ScriptedModelSlot
from harness.stop import StopDecision, StopReason, ThresholdStopPolicy
from harness.tools import (
    STAGE1_TOOL_NAMES,
    ListDirTool,
    ReadFileTool,
    Tool,
    ToolSpec,
)
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem

__version__ = "0.1.0"

STAGE = 1
STAGE_NOTE = (
    "阶段 1 有类型、接口和说明。"
    "list_dir 与 read_file 可以在语料根内只读执行，并拒绝越界路径。"
    "上下文装配可以把题面、允许的工具说明和最近若干次完整交互收成消息，并且不放入金标准。"
    "一次工具调用和紧随的结果算一次交互。停止策略的步数上限仍按轨迹里的记录条数计。"
    "脚本模型槽可以离线返回一个最终回答或一次工具调用。它不执行工具，不装配上下文，也不决定停止。"
    "停止策略可以离线给出继续，或按最终回答、步数上限、工具不在名单、重复调用停止。"
    "循环按这个顺序调用上面几层，把决定、工具结果和停止意见写入轨迹，并返回整条轨迹。"
    "语料根来自题目，不从模型参数里取。循环不发明停止原因，也不读取金标准。"
    "空的模型槽被问到时仍然拒绝。没有密钥，也不调用真实模型。"
    "记忆、知识库、评测、自我迭代和 HTTP 服务都还没有运行逻辑。"
    "轨迹可以记下工具参数，供停止策略比较；轨迹仍不落盘。"
    "厂商协议留到以后的适配器，这一步不解析它们。"
)

__all__ = [
    "STAGE",
    "STAGE_NOTE",
    "AgentLoop",
    "ContextAssembler",
    "Decision",
    "DecisionKind",
    "EmptyModelSlot",
    "ScriptedModelSlot",
    "ListDirTool",
    "Message",
    "ReadFileTool",
    "Role",
    "STAGE1_TOOL_NAMES",
    "StepKind",
    "StopDecision",
    "StopReason",
    "TaskItem",
    "ThresholdStopPolicy",
    "Tool",
    "ToolSpec",
    "Trace",
    "TraceStep",
]
