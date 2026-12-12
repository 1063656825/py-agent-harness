"""循环。把各层按固定顺序串起来。

这一层负责：持有模型槽、装配器、工具表和停止策略，并在以后按下面的顺序调用它们。
它不决定模型能看见什么，不定义工具参数，不发明停止原因，也不计算分数。

为什么单独成层：顺序需要一个明显的入口，否则读代码的人不知道一次运行从哪开始。
入口若同时包含各层的规则，脚手架就退回成一个大函数。

常见做法：一个 `while` 里完成拼接提示词、调用 SDK、执行工具、打印和停止。
本设计的下一阶段才会按这个顺序实现。阶段 1 把顺序写在这里，`run` 不去执行：

1. 核对 `task.allowed_tools` 与工具表一致。样例题只允许 `list_dir` 和 `read_file`。
2. 建立一条空的 `Trace`，`task_id` 来自题目。
3. 用装配器把题面、工具说明和已有轨迹收成消息。装配器排除金标准三项。
4. 把消息交给模型槽，得到一个 `Decision`，并追加到轨迹。
5. 把题目、轨迹和这个决定交给停止策略。
6. 策略要求停止时，把停止意见写入轨迹。若决定是最终回答，写入 `final_answer`，然后返回轨迹。
7. 决定是工具调用时，先核对工具名在允许名单里，再调用对应工具的 `run`。`corpus_root` 使用 `task.corpus_dir`，不从模型参数里取。
8. 把工具结果追加到轨迹，回到第 3 步。

通用脚手架会把这个 `while` 做成可运行的默认循环，并带上一家模型 SDK。
本项目的循环以后仍然只调用旁边几层。记忆、知识库、评分和自我迭代不写进这个函数：记忆和知识若要进入模型视线，走装配器；评分走 `eval/`；改系统走 `iterate/`。

本阶段停在哪里：构造器只保存协作者。`run` 的第一行就抛出 `NotImplementedError`，因此不会调用模型槽、装配器、工具或停止策略。`ContextAssembler.assemble` 已经可以单独调用。`ScriptedModelSlot.propose` 也可以单独调用，它只返回预定的 `Decision`。`ThresholdStopPolicy.decide` 也可以单独调用，它只返回继续或停止。循环仍然不会去调用这三层。
"""

from __future__ import annotations

from harness.context import ContextAssembler
from harness.model import EmptyModelSlot
from harness.stop import ThresholdStopPolicy
from harness.tools import Tool
from harness.trace import Trace
from harness.types import TaskItem


class AgentLoop:
    """一次任务的入口。阶段 1 的实例可以创建，不能跑题。

    构造参数的类型标注是阶段 1 手里的空槽和占位类。
    `ScriptedModelSlot` 已经有同一个 `propose`，返回 `Decision`。循环以后只使用这个决定。`run` 现在不调用它。
    下一阶段可以换成带同样方法的对象：模型槽提供 `propose`，装配器提供 `assemble`，
    工具提供 `spec` 与 `run`，策略提供 `decide`。
    构造器只保存这些对象，不检查方法，也不调用它们。
    """

    def __init__(
        self,
        model: EmptyModelSlot,
        assembler: ContextAssembler,
        tools: tuple[Tool, ...],
        stop_policy: ThresholdStopPolicy,
    ) -> None:
        self.model = model
        self.assembler = assembler
        self.tools = tools
        self.stop_policy = stop_policy

    def run(self, task: TaskItem) -> Trace:
        """按模块文档里的顺序运行一道题。阶段 1 拒绝运行。"""
        raise NotImplementedError(
            "阶段 1 的循环还没有写，因此不会询问模型，也不会执行工具。"
            f"题目 id 为 {task.id!r}。请先阅读 docs/02-阶段1最小循环.md。"
        )
