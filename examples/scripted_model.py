"""离线打印脚本模型槽的两个决定。

运行：在仓库根目录执行 `python examples/scripted_model.py`

这个脚本不调用 AgentLoop，不执行工具，不决定停止，也不访问网络。
消息由装配器准备。模型槽只按事先写好的顺序给出决定，不阅读正文来改主意。
同一份消息会被询问两次：第一次是工具调用，第二次是最终回答。
金标准写在 TaskItem 上，是为了让你对照源代码：那些字段不会出现在输出里。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 未执行 pip install -e . 时，用这行找到 src/harness。这行不属于脚手架规则。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.context import ContextAssembler
from harness.model import Decision, DecisionKind, ScriptedModelSlot
from harness.tools import ListDirTool, ReadFileTool
from harness.trace import Trace
from harness.types import TaskItem


def main() -> None:
    task = TaskItem(
        id="q-rate-limit",
        question="创建订单的每分钟限额是多少？",
        gold_answer="GOLD_ANSWER_不应出现",
        required_points=("REQUIRED_POINT_不应出现",),
        expected_files=("EXPECTED_FILE_不应出现.md",),
        corpus_dir="CORPUS_PATH_不应出现",
        allowed_tools=("list_dir", "read_file"),
    )
    specs = [ListDirTool().spec(), ReadFileTool().spec()]
    messages = ContextAssembler().assemble(task, Trace(task_id=task.id), specs)
    slot = ScriptedModelSlot(
        [
            Decision(
                kind=DecisionKind.TOOL,
                tool_name="read_file",
                arguments={"path": "api-limits.md"},
            ),
            Decision(kind=DecisionKind.FINAL, text="预定的最终回答"),
        ]
    )
    print(f"task_id={task.id}")
    print(f"messages={len(messages)}")
    print(f"tool_specs={len(specs)}")
    for index, decision in enumerate((slot.propose(messages, specs), slot.propose(messages, specs)), start=1):
        print(f"decision={index}")
        print(f"kind={decision.kind.value}")
        if decision.kind is DecisionKind.TOOL:
            print(f"tool_name={decision.tool_name}")
            for name, value in decision.arguments.items():
                print(f"arguments.{name}={value}")
        else:
            print(f"text={decision.text}")
        print("---")
    print("未执行工具。未决定停止。")


if __name__ == "__main__":
    main()
