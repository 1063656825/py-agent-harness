"""手工组装一条轨迹，用来看清数据形状。

运行：在仓库根目录执行 `python examples/build_trace.py`

这个脚本不调用 AgentLoop，不读语料，不访问网络。
它存在，是因为阶段 1 仍应该能用手碰到 Trace，而不必等到循环写完。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 未执行 pip install -e . 时，用这行找到 src/harness。这行不属于脚手架规则。
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness.model import Decision, DecisionKind
from harness.trace import StepKind, Trace, TraceStep


def main() -> None:
    decision = Decision(kind=DecisionKind.FINAL, text="手写的占位回答，用来观察 final_answer 字段。")
    trace = Trace(task_id="demo")
    trace.append(
        TraceStep(kind=StepKind.DECISION, detail="手写一条最终回答，用来看轨迹的形状")
    )
    trace.final_answer = decision.text
    print(f"task_id={trace.task_id}")
    print(f"steps={len(trace.steps)}")
    print(f"final_answer={trace.final_answer}")


if __name__ == "__main__":
    main()
