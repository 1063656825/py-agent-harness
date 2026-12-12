"""循环。把各层按固定顺序串起来，并成为轨迹的写入者。

这一层负责：持有模型槽、装配器、工具表和停止策略，按下面的顺序调用它们，
把决定、工具结果和停止意见追加进 `Trace`。策略要求停止且决定是最终回答时，写入 `final_answer`。
它不决定模型能看见什么，不定义工具参数，不发明停止原因，也不计算分数。

为什么单独成层：顺序需要一个明显的入口，否则读代码的人不知道一次运行从哪开始。
入口若同时包含各层的规则，脚手架就退回成一个大函数。

常见做法：一个 `while` 里完成拼接提示词、调用 SDK、执行工具、打印和停止。
本设计的 `run` 只保留顺序：

1. 核对 `task.allowed_tools` 与工具表一致。工具的名字、说明上的名字、允许名单，要是同一组名字。样例题只允许 `list_dir` 和 `read_file`。名单和工具表对不上时，还没有询问模型就失败。循环不在中途补工具，也不替题目删名字。
2. 建立一条空的 `Trace`，`task_id` 来自题目。
3. 用装配器把题面、工具说明和已有轨迹收成消息。装配器排除金标准三项。循环不第二次扫描消息正文。排除若在这里再做一遍，规则就有了两个主人。
4. 把消息交给模型槽，得到一个 `Decision`，并追加到轨迹。先追加，再询问策略。策略约定最后一步若是刚刚追加的决定，不把自己算成重复。
5. 把题目、轨迹和这个决定交给停止策略。
6. 策略要求停止时，把停止意见写入轨迹。意见里的原因用策略返回的那个词，循环不另选。若决定是最终回答，写入 `final_answer`，然后返回轨迹。最终回答写不写，看的是决定的种类，不是循环再判一次该不该停。
7. 决定是工具调用时，先核对工具名在允许名单里，再调用对应工具的 `run`。`corpus_root` 使用 `task.corpus_dir`，不从模型参数里取。参数原样送进工具；多出来的键，包括假的 `corpus_root`，由工具丢掉。
8. 把工具结果追加到轨迹，回到第 3 步。

给人读的 `detail` 只写工具名和 `path`。整份 `arguments` 留在步骤上，供停止策略比较。句子里不重抄其余的键，避免句子变成第二个参数表，也避免假的语料根顺着 `detail` 进下一轮上下文。装配器仍然只展示 `detail` 和工具名，循环不改装配器。

脚本用完时，槽抛出的 `ValueError` 原样冒出来。循环不把它改写成第五种停止原因，这次调用也不返回轨迹。已经执行过的工具调用是真实发生的读盘，只是没有一条返回值把它们交出去。成功只有一个出口：返回 `Trace`。

工具失败已经是 `ok=False` 的 `ToolResult`。循环把它写成工具结果步，然后继续，直到策略说停。模型填错路径是预期内的失败，不在这里打崩运行，也不提升成停止原因。空目录的正文是空字符串。轨迹拒绝空的 `detail`，所以正文为空时写上「（空）」。这不改变工具的成功或失败。

策略若对最终回答说继续，或对名单外的工具说继续，循环不执行，也不改口成停止。默认策略不会走到这两处。它们是执行前的门，防止另一套停止权从循环里长出来。

循环自己不设第二套步数上限。停不停只看策略。策略一直继续、槽也一直给出新决定时，循环会一直走。这是把停止权留在策略里的代价。

通用脚手架会把这个 `while` 做成可运行的默认循环，并带上一家模型 SDK。
本项目的循环只调用旁边几层，只接收 `Decision`。记忆、知识库、评分和自我迭代不写进这个函数：记忆和知识若要进入模型视线，走装配器；评分走 `eval/`；改系统走 `iterate/`。

本阶段停在哪里：`run` 可以用 `ScriptedModelSlot` 离线跑完一道题并返回整条轨迹。
构造器的模型标注是 `EmptyModelSlot | ScriptedModelSlot`。这一步只有这两个槽，读代码的人应该在构造器上直接看见它们，而不是先去读一个只有方法签名的类型。两者都提供 `propose(messages, tool_specs) -> Decision`。空槽放进来，要到 `run` 问它时才拒绝；循环不把这次拒绝换成一个编造的决定。构造器只保存对象，不检查方法，也不调用它们。运行时若传入另一个带同样 `propose` 的对象，循环仍然只调用这个方法。
这里没有密钥，没有网络，没有厂商适配器，没有轨迹落盘，也没有评分。
想看见一次完整运行和一种非最终回答的停止，运行 `examples/run_loop.py`。
"""

from __future__ import annotations

from harness.context import ContextAssembler
from harness.model import Decision, DecisionKind, EmptyModelSlot, ScriptedModelSlot
from harness.stop import StopDecision, ThresholdStopPolicy
from harness.tools import Tool, ToolResult, ToolSpec
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem


class AgentLoop:
    """一次任务的入口。`run` 按模块文档里的顺序跑完一道题，返回整条轨迹。

    模型标注写成 `EmptyModelSlot | ScriptedModelSlot`，是因为这一步只有这两个槽。
    不另建抽象基类。构造器不检查 `propose` 在不在，也不在这里调用它。
    装配器提供 `assemble`，工具提供 `spec` 与 `run`，策略提供 `decide`。
    """

    def __init__(
        self,
        model: EmptyModelSlot | ScriptedModelSlot,
        assembler: ContextAssembler,
        tools: tuple[Tool, ...],
        stop_policy: ThresholdStopPolicy,
    ) -> None:
        self.model = model
        self.assembler = assembler
        self.tools = tools
        self.stop_policy = stop_policy

    def run(self, task: TaskItem) -> Trace:
        """按模块文档里的顺序运行一道题，返回整条轨迹。"""
        if not isinstance(task, TaskItem):
            raise TypeError("task 需要是 TaskItem")
        specs = _match_tool_table(self.tools, task.allowed_tools)
        trace = Trace(task_id=task.id)
        while True:
            messages = self.assembler.assemble(task, trace, specs)
            decision = self.model.propose(messages, specs)
            if not isinstance(decision, Decision):
                raise TypeError("模型槽需要返回 Decision。循环不解析厂商报文。")
            # 先追加，再询问。策略不会把刚刚记下的这一步算成重复调用。
            trace.append(_decision_step(decision))
            opinion = self.stop_policy.decide(task, trace, decision)
            if not isinstance(opinion, StopDecision):
                raise TypeError("停止策略需要返回 StopDecision。循环不替它发明原因。")
            if opinion.should_stop:
                trace.append(_stop_step(opinion))
                if decision.kind is DecisionKind.FINAL:
                    trace.final_answer = decision.text
                return trace
            result = _execute_tool(self.tools, task, decision)
            trace.append(_tool_result_step(decision, result))


def _match_tool_table(tools: tuple[Tool, ...], allowed: tuple[str, ...]) -> list[ToolSpec]:
    """允许名单和工具表必须是同一组名字。对不上就不要开始问模型。"""
    names: list[str] = []
    specs: list[ToolSpec] = []
    for tool in tools:
        name = getattr(tool, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ValueError("工具表里的每一项都需要有名字。循环不替它起名。")
        spec_method = getattr(tool, "spec", None)
        if not callable(spec_method):
            raise TypeError("工具需要提供 spec。循环不替它编写说明。")
        spec = spec_method()
        if not isinstance(spec, ToolSpec):
            raise TypeError("工具的 spec 需要返回 ToolSpec。循环不解析别的说明格式。")
        if spec.name != name:
            raise ValueError(
                f"工具 {name} 的说明写成了 {spec.name}。"
                "循环不替它改名。模型看见的名字和循环准备调用的名字必须是同一个。"
            )
        names.append(name)
        specs.append(spec)
    if len(names) != len(set(names)):
        raise ValueError("工具表里的名字不能重复。循环不决定该调用哪一件同名工具。")
    if len(allowed) != len(set(allowed)):
        raise ValueError("题目的允许名单里有重复的工具名。循环不替题目删掉重复。")
    if set(names) != set(allowed):
        raise ValueError(
            "题目的允许名单要和工具表一致。"
            f"允许名单是 {allowed!r}，工具表是 {tuple(names)!r}。"
            "循环不在运行中途补一件工具，也不替题目删掉名单里的名字。"
        )
    return specs


def _execute_tool(tools: tuple[Tool, ...], task: TaskItem, decision: Decision) -> ToolResult:
    """策略已经要求继续。这里只执行，不另写停止原因。"""
    if decision.kind is not DecisionKind.TOOL:
        raise ValueError(
            "策略要求继续，但最近的决定不是工具调用。"
            "循环不执行工具，也不把继续改写成停止。"
        )
    if decision.tool_name not in task.allowed_tools:
        raise ValueError(
            f"策略要求继续，但工具 {decision.tool_name} 不在允许名单里。"
            "循环不执行它，也不另写一个停止原因。"
        )
    tool = _find_tool(tools, decision.tool_name)
    # 语料根来自题目。arguments 里的同名键留给工具丢掉，循环不读。
    result = tool.run(decision.arguments, corpus_root=task.corpus_dir)
    if not isinstance(result, ToolResult):
        raise TypeError("工具需要返回 ToolResult。循环不把别的返回值收成轨迹。")
    return result


def _find_tool(tools: tuple[Tool, ...], name: str) -> Tool:
    for tool in tools:
        if tool.name == name:
            return tool
    raise ValueError(f"允许名单里有 {name}，工具表里没有同名工具。循环不临时制造工具。")


def _decision_step(decision: Decision) -> TraceStep:
    if decision.kind is DecisionKind.FINAL:
        return TraceStep(kind=StepKind.DECISION, detail=f"最终回答：{decision.text}")
    return TraceStep(
        kind=StepKind.DECISION,
        detail=_call_detail("提出调用", decision.tool_name, decision.arguments),
        tool_name=decision.tool_name,
        arguments=dict(decision.arguments),
    )


def _tool_result_step(decision: Decision, result: ToolResult) -> TraceStep:
    status = "成功" if result.ok else "失败"
    name = result.name or decision.tool_name
    body = result.content if result.content else "（空）"
    where = _path_clause(decision.arguments)
    return TraceStep(
        kind=StepKind.TOOL_RESULT,
        detail=f"{name}{status}{where}：\n{body}",
        tool_name=name,
        arguments=dict(decision.arguments),
    )


def _stop_step(opinion: StopDecision) -> TraceStep:
    reason = "" if opinion.reason is None else opinion.reason.value
    note = opinion.note.strip()
    if note:
        detail = f"停止：{reason}。{note}"
    else:
        detail = f"停止：{reason}。"
    return TraceStep(kind=StepKind.STOP, detail=detail)


def _call_detail(prefix: str, tool_name: str, arguments: dict[str, str]) -> str:
    return f"{prefix} {tool_name}{_path_clause(arguments)}"


def _path_clause(arguments: dict[str, str]) -> str:
    """只把 path 写进人读的句子。其余键留在 arguments 里。"""
    if "path" not in arguments:
        return ""
    path = arguments["path"]
    if path == "":
        return "，路径为语料根"
    return f"，路径为 {path}"
