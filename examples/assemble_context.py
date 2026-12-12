"""离线装配这一步的上下文并打印。

运行：在仓库根目录执行 `python examples/assemble_context.py`

这个脚本不调用 AgentLoop，不调用模型，也不读语料。
它手工放好题面、金标准、一份不允许的工具说明和两条完整的工具交互，然后只打印装配结果。
窗口是 1 次交互：最近一次调用和它的结果会一起出现，更早的那一次整组留下但不进入打印。
按单条记录只留最后一行的话，会只看见结果、看不见发起调用的那一条。
打印出来的是模型这一步会看见的消息。它不是长期记忆，也不是知识库。
金标准写在 TaskItem 上，是为了让你对照源代码：那些字段不会出现在输出里。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 未执行 pip install -e . 时，用这行找到 src/harness。这行不属于脚手架规则。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.context import ContextAssembler
from harness.tools import ListDirTool, ReadFileTool, ToolSpec
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem


def main() -> None:
    task = TaskItem(
        id="q-rate-limit",
        question="创建订单和查询订单的每分钟限额分别是多少？",
        gold_answer="GOLD_ANSWER_不应出现",
        required_points=("REQUIRED_POINT_不应出现",),
        expected_files=("EXPECTED_FILE_不应出现.md",),
        corpus_dir="CORPUS_PATH_不应出现",
        allowed_tools=("list_dir", "read_file"),
    )
    trace = Trace(task_id=task.id)
    trace.append(TraceStep(kind=StepKind.DECISION, detail="OMITTED_STEP_不应出现", tool_name="list_dir"))
    trace.append(TraceStep(kind=StepKind.TOOL_RESULT, detail="OMITTED_RESULT_不应出现", tool_name="list_dir"))
    trace.append(TraceStep(kind=StepKind.DECISION, detail="提出读取限额说明", tool_name="read_file"))
    trace.append(
        TraceStep(
            kind=StepKind.TOOL_RESULT,
            detail="KEPT_TOOL_示例正文",
            tool_name="read_file",
        )
    )
    specs = [
        ListDirTool().spec(),
        ReadFileTool().spec(),
        ToolSpec(name="shell", description="DISALLOWED_SPEC_不应出现", parameters=()),
    ]
    messages = ContextAssembler(max_trace_steps=1).assemble(task, trace, specs)
    print(f"task_id={task.id}")
    print(f"messages={len(messages)}")
    for message in messages:
        print(f"role={message.role.value}")
        print(message.content)
        print("---")


if __name__ == "__main__":
    main()
