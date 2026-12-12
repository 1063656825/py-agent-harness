"""模型槽。循环只认识「给我一个决定」，不认识某一家厂商的 SDK。

这一层负责：规定脚手架面向的决定形状。`propose(messages, tool_specs)` 接受
装配好的消息和工具说明，返回恰好一个 `Decision`：要么是最终回答，要么是一次工具调用。
`EmptyModelSlot` 仍然拒绝。`ScriptedModelSlot` 按事先写好的决定依次返回，用来在没有网络时看清这个边界。

为什么单独成层：循环若直接调用某家聊天接口，停止条件和轨迹都得去解析那家返回的散文或私有字段。
换模型时，循环会被一起改掉。

有人会问：这一槽是不是必须适配每一家厂商，或者先支持 OpenAI 格式和另外几种常见格式？
这一步都不是。这里只定义脚手架面向的决定形状。厂商协议，包括 OpenAI 兼容接口，
是以后可以放在这个槽后面的适配器。这一步不实现那些适配器，也不解析任何厂商的请求或响应。

常见做法：循环直接调用某一家厂商 SDK，并把 SDK 返回的对象原样往下传。
本设计：循环只依赖 `Decision`。槽只提出决定。它不执行工具，不装配上下文，也不决定停止。
消息从装配器来，工具由循环去执行，停不停由策略宣布。

一次决定要么是最终回答（`DecisionKind.FINAL` 加非空 `text`），要么是一次工具调用
（`DecisionKind.TOOL` 加 `tool_name` 与字符串参数）。两种字段不能同时出现。
这个约束现在就检查，因为它是数据的形状，不是循环，也不是厂商报文。

通用脚手架通常在这里绑好 SDK、重试和流式输出。
本项目的槽只承诺一个方法：`propose(messages, tool_specs) -> Decision`。
重试、超时、厂商报文都留到以后的适配器里，不泄漏进循环。
这一步没有密钥，没有网络客户端，也没有 OpenAI / Anthropic 客户端。

本阶段停在哪里：`ScriptedModelSlot` 可以离线给出最终回答和工具调用两种决定。
脚本不阅读消息正文来改主意；脚本用完就拒绝，不会自己编一个新决定。循环不把这次拒绝改成停止原因。
非法决定在进入脚本之前就被 `Decision` 拒绝。`EmptyModelSlot.propose` 仍然拒绝。
`AgentLoop.run` 会调用 `propose`，并且只使用返回的 `Decision`。槽仍然不执行工具，不装配上下文，也不决定停止。
记忆、知识库、评测、自我迭代和 HTTP 服务都不在这里。
想看见预定决定，运行 `examples/scripted_model.py`。想看见循环怎样使用这些决定，运行 `examples/run_loop.py`。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from harness.context import Message
from harness.tools import ToolSpec


class DecisionKind(Enum):
    """模型本轮的两种决定。比较时用枚举成员，例如 `DecisionKind.FINAL`。"""

    FINAL = "final"
    TOOL = "tool"


@dataclass(frozen=True)
class Decision:
    """一个已经结构化的决定。

    FINAL：读 `text`。`tool_name` 必须是空字符串，`arguments` 必须是空字典。
    TOOL：读 `tool_name` 和 `arguments`。`text` 必须是空字符串。参数值在阶段 1 只用字符串，对应两件工具的 `path`。
    """

    kind: DecisionKind
    text: str = ""
    tool_name: str = ""
    arguments: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.arguments, dict):
            raise ValueError("arguments 需要是 dict[str, str]")
        if self.kind is DecisionKind.FINAL:
            if not self.text.strip():
                raise ValueError("最终回答需要非空的 text")
            if self.tool_name or self.arguments:
                raise ValueError("最终回答只保留 text，工具名和参数留空")
            return
        if self.kind is DecisionKind.TOOL:
            if not self.tool_name.strip():
                raise ValueError("工具调用需要 tool_name")
            if self.text.strip():
                raise ValueError("工具调用只保留工具名和参数，text 留空")
            return
        raise ValueError("未知的决定类型")


class EmptyModelSlot:
    """空的模型槽。放在循环里，用来标明「这里可以先不接任何决定」。"""

    def propose(self, messages: list[Message], tool_specs: list[ToolSpec]) -> Decision:
        """根据这一轮上下文给出一个决定。空槽不给出。"""
        raise NotImplementedError(
            "模型槽是空的。这里不连接模型服务，也没有密钥可以配置。"
            f"这次若执行，将看到 {len(messages)} 条消息和 {len(tool_specs)} 份工具说明。"
            "离线看决定形状，用 ScriptedModelSlot。"
        )


class ScriptedModelSlot:
    """按事先写好的决定依次作答。不访问网络，也不阅读消息正文来改主意。

    调用形状与以后的槽相同：`propose(messages, tool_specs) -> Decision`。
    消息和工具说明只用来核对是不是脚手架自己的类型。正文不参与选择，工具说明也不用来筛工具名。
    工具名在不在允许名单里，这个槽不检查。停止策略决定要不要为此停下，循环在执行前再核对一次。
    这个槽不执行工具，不装配上下文，也不决定停止。
    脚本用完之后拒绝继续，避免在没有决定时自己编一个。
    """

    def __init__(self, decisions: list[Decision]) -> None:
        if not isinstance(decisions, list):
            raise TypeError("脚本需要是 Decision 的列表。模型槽不解析厂商返回的报文。")
        if not decisions:
            raise ValueError("脚本至少要有一个决定。空脚本不是模型自己想一个。")
        for decision in decisions:
            if not isinstance(decision, Decision):
                raise TypeError("脚本里的每一项都需要是 Decision。模型槽不解析厂商返回的报文。")
        self._decisions = list(decisions)
        self._index = 0

    def propose(self, messages: list[Message], tool_specs: list[ToolSpec]) -> Decision:
        """返回脚本中的下一个决定。不执行工具，不装配上下文，也不决定停止。"""
        _require_messages(messages)
        _require_tool_specs(tool_specs)
        if self._index >= len(self._decisions):
            raise ValueError(
                "脚本里的决定已经用完。模型槽不会另外编一个决定，也不会改去执行工具或宣布停止。"
            )
        decision = self._decisions[self._index]
        self._index += 1
        return decision


def _require_messages(messages: list[Message]) -> None:
    """只接受装配器交出的 `Message`。厂商的消息字典留在以后的适配器里。"""
    if not isinstance(messages, list):
        raise TypeError("messages 需要是 Message 的列表。模型槽不解析厂商报文。")
    for message in messages:
        if not isinstance(message, Message):
            raise TypeError("messages 里的每一项都需要是 Message。模型槽不解析厂商报文。")


def _require_tool_specs(tool_specs: list[ToolSpec]) -> None:
    """只接受脚手架自己的 `ToolSpec`。厂商的工具 schema 留在以后的适配器里。"""
    if not isinstance(tool_specs, list):
        raise TypeError("tool_specs 需要是 ToolSpec 的列表。模型槽不解析厂商的工具格式。")
    for spec in tool_specs:
        if not isinstance(spec, ToolSpec):
            raise TypeError("tool_specs 里的每一项都需要是 ToolSpec。模型槽不解析厂商的工具格式。")
