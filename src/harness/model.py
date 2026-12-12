"""模型槽。循环只接收一个 `Decision`，不接收某一家厂商的返回值。

`propose(messages, tool_specs)` 返回恰好一个决定：最终回答，或一次工具调用。
`ScriptedModelSlot` 按事先写好的决定依次返回。`EmptyModelSlot` 被问到时拒绝。
槽不执行工具，不装配上下文，也不决定停止。
厂商协议留在以后的适配器里。这一步不解析它们。见 `docs/02-阶段1最小循环.md`。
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
    """按事先写好的决定依次返回。不访问网络，也不根据消息正文改决定。

    `propose(messages, tool_specs)` 只核对类型。正文不参与选择。工具说明不用来筛工具名。
    工具名是否在允许名单里，这个槽不检查。
    这个槽不执行工具，不装配上下文，也不决定停止。
    脚本用完之后拒绝，避免自己编一个决定。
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
