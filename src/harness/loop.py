"""循环。按固定顺序调用各层，并把结果写入轨迹。

`AgentLoop.run` 核对工具表，装配消息，询问模型槽，再询问停止策略。策略要求继续时，才执行工具。
它不拼接提示词，不判断路径是否越界，不发明停止原因，也不读取金标准。
顺序，以及循环不做什么，见 `docs/02-阶段1最小循环.md`。
"""

from __future__ import annotations

from harness.context import ContextAssembler
from harness.model import Decision, DecisionKind, EmptyModelSlot, ScriptedModelSlot
from harness.stop import StopDecision, ThresholdStopPolicy
from harness.tools import Tool, ToolResult, ToolSpec
from harness.trace import StepKind, Trace, TraceStep
from harness.types import TaskItem


class AgentLoop:
    """一次任务的入口。`run` 的顺序见 `docs/02-阶段1最小循环.md`。

    类型标注写成 `EmptyModelSlot | ScriptedModelSlot`，因为这一步只有这两个槽。
    不另建抽象基类。构造器不检查 `propose` 在不在，也不在这里调用它。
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
        """运行一道题，返回整条轨迹。顺序见 `docs/02-阶段1最小循环.md`。"""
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
