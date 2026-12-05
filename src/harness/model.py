"""模型槽。循环只认识「给我一个决定」，不认识某一家厂商的 SDK。

这一层负责：规定模型适配器的形状，并提供一个明确为空的槽 `EmptyModelSlot`。

为什么单独成层：循环若直接调用某家聊天接口，停止条件和轨迹都得去解析那家返回的散文或私有字段。
换模型时，循环会被一起改掉。

常见做法：让模型返回一段自由文本，再由人眼或正则判断它是想调工具还是已经答完。
本设计：一次决定要么是最终回答（`DecisionKind.FINAL` 加非空 `text`），要么是一次工具调用（`DecisionKind.TOOL` 加 `tool_name` 与字符串参数）。两种字段不能同时出现。这个约束现在就检查，因为它是数据的形状，不是循环。

通用脚手架通常在这里绑好 SDK、重试和流式输出。
本项目的槽以后只承诺一个方法：`propose(messages, tool_specs) -> Decision`。重试、超时、厂商报文都留在槽的实现里，不泄漏进循环。阶段 1 不提供任何实现，因此没有密钥、没有网络客户端。

本阶段停在哪里：你可以构造合法或非法的 `Decision` 来理解形状。`EmptyModelSlot.propose` 永远拒绝，即使你把消息已经准备好。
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
    """空的模型槽。放在循环里，用来标明「这里以后才接模型」。"""

    def propose(self, messages: list[Message], tool_specs: list[ToolSpec]) -> Decision:
        """根据这一轮上下文给出一个决定。阶段 1 不给出。"""
        raise NotImplementedError(
            "模型槽是空的。阶段 1 不连接模型服务，也没有密钥可以配置。"
            f"这次若执行，将看到 {len(messages)} 条消息和 {len(tool_specs)} 份工具说明。"
        )
