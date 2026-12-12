"""离线跑完一道题，打印整条轨迹。

运行：在仓库根目录执行 `python examples/run_loop.py`

这个脚本调用 AgentLoop.run。模型槽是事先写好的脚本，不访问网络，也不使用密钥。
第一段是一次完整运行：列出语料、读限额说明、给出脚本里的最终回答。
第二段再次列出同一个目录。停止策略因重复调用停下，第二次不会执行。
金标准写在 TaskItem 上，是为了让你对照源代码：那些字段不会出现在输出里，也不会进入送给槽的消息。
脚本外面包的那一层只负责记下消息正文，好让你看见金标准没有漏进去。它不改决定。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 未执行 pip install -e . 时，用这行找到 src/harness。这行不属于脚手架规则。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.context import ContextAssembler
from harness.loop import AgentLoop
from harness.model import Decision, DecisionKind, ScriptedModelSlot
from harness.stop import ThresholdStopPolicy
from harness.tools import ListDirTool, ReadFileTool
from harness.trace import Trace
from harness.types import TaskItem

CORPUS = Path(__file__).resolve().parents[1] / "tasks" / "samples" / "corpus"
GOLD = "GOLD_ANSWER_不应出现"
POINT = "REQUIRED_POINT_不应出现"
EXPECTED = "EXPECTED_FILE_不应出现.md"
FINAL = "脚本预定的最终回答"


class ShowingSlot:
    """记下每一轮消息的正文。决定仍按脚本顺序取出。"""

    def __init__(self, decisions: list[Decision]) -> None:
        self._inner = ScriptedModelSlot(decisions)
        self._texts: list[str] = []

    def propose(self, messages, tool_specs):
        self._texts.append("\n".join(message.content for message in messages))
        return self._inner.propose(messages, tool_specs)

    def leaked(self, *needles: str) -> bool:
        text = "\n".join(self._texts)
        return any(needle in text for needle in needles)


def main() -> None:
    task = TaskItem(
        id="q-rate-limit",
        question="创建订单和查询订单的每分钟限额分别是多少？超出限额之后，两者分别怎么处理？",
        gold_answer=GOLD,
        required_points=(POINT,),
        expected_files=(EXPECTED,),
        corpus_dir=str(CORPUS),
        allowed_tools=("list_dir", "read_file"),
    )
    tools = (ListDirTool(), ReadFileTool())
    show(
        "complete",
        task,
        tools,
        [
            Decision(kind=DecisionKind.TOOL, tool_name="list_dir", arguments={"path": ""}),
            Decision(
                kind=DecisionKind.TOOL,
                tool_name="read_file",
                arguments={"path": "api-limits.md"},
            ),
            Decision(kind=DecisionKind.FINAL, text=FINAL),
        ],
    )
    show(
        "repeated_tool_call",
        task,
        tools,
        [
            Decision(kind=DecisionKind.TOOL, tool_name="list_dir", arguments={"path": ""}),
            Decision(kind=DecisionKind.TOOL, tool_name="list_dir", arguments={"path": ""}),
        ],
    )
    print("未调用真实模型。")


def show(name: str, task: TaskItem, tools: tuple[ListDirTool, ReadFileTool], decisions: list[Decision]) -> None:
    slot = ShowingSlot(decisions)
    trace = AgentLoop(slot, ContextAssembler(), tools, ThresholdStopPolicy()).run(task)
    print(f"case={name}")
    print(f"task_id={trace.task_id}")
    for index, step in enumerate(trace.steps, start=1):
        print(f"step={index}")
        print(f"kind={step.kind.value}")
        print(f"tool_name={step.tool_name}")
        if step.arguments:
            for key, value in sorted(step.arguments.items()):
                print(f"arguments.{key}={value}")
        else:
            print("arguments=")
        print("detail=")
        print(step.detail)
    answer = "" if trace.final_answer is None else trace.final_answer
    print(f"final_answer={answer}")
    gold = "true" if slot.leaked(GOLD, POINT, EXPECTED) else "false"
    corpus = "true" if slot.leaked(str(CORPUS)) else "false"
    print(f"gold_in_messages={gold}")
    print(f"corpus_path_in_messages={corpus}")
    print("---")


if __name__ == "__main__":
    main()
