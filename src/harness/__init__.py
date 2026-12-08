"""教学用智能体脚手架，阶段 1。

导入本包不会访问网络，也不会读取样例语料。
上下文可以离线装配成消息列表。`AgentLoop.run` 会拒绝执行。这是阶段边界，不是未完成的疏忽。

各层的职责、常见做法和以后要补的内容写在对应模块的文档字符串里。
阅读顺序见仓库 `README.md`。
"""

from harness.context import ContextAssembler, Message, Role
from harness.loop import AgentLoop
from harness.model import Decision, DecisionKind, EmptyModelSlot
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
    "循环入口仍会拒绝执行，因此不会询问模型，也不会自己去调用工具或装配器。"
    "模型槽、停止策略、记忆、知识库、评测、自我迭代和 HTTP 服务都还没有逻辑。"
)

__all__ = [
    "STAGE",
    "STAGE_NOTE",
    "AgentLoop",
    "ContextAssembler",
    "Decision",
    "DecisionKind",
    "EmptyModelSlot",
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
