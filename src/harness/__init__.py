"""教学用智能体脚手架，阶段 1。

导入本包不会访问网络，也不会读取样例语料。
上下文可以离线装配成消息列表。脚本模型槽可以离线返回一个决定。
停止策略可以离线给出继续或停止。
`AgentLoop.run` 会拒绝执行。这是阶段边界，不是未完成的疏忽。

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
    "上下文装配可以把题面、允许的工具说明和最近若干步轨迹收成消息，并且不放入金标准。"
    "脚本模型槽可以离线返回一个最终回答或一次工具调用。它不执行工具，不装配上下文，也不决定停止。"
    "停止策略可以离线给出继续，或按最终回答、步数上限、工具不在名单、重复调用停止。"
    "循环入口仍会拒绝执行，因此不会询问模型槽、装配器、工具或停止策略。"
    "空的模型槽仍然拒绝。记忆、知识库、评测、自我迭代和 HTTP 服务都还没有运行逻辑。"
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
