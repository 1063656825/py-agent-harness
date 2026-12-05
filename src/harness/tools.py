"""工具接口。阶段 1 只有两件只读工具的契约。

这一层负责：说明工具叫什么、模型可以填哪些参数、循环必须另外传入什么、一次调用的尺寸上限是多少。

为什么单独成层：工具若写在循环内部，每加一件工具都要改循环，路径检查也会散落在提示词里。
行动空间应该能被题目的允许名单点名。

常见做法：给模型一个 shell，或在发请求前把整个目录读进提示词。两条路都让「模型到底做了什么」难以复查。
本设计：模型只能提出 `list_dir` 或 `read_file`，并且只能填相对路径 `path`。
语料根 `corpus_root` 由循环从题目取出，作为单独参数传入。模型即使在参数表里写了别的键，下一阶段的实现也应只读取 `path`。
绝对路径，以及借助 `..` 离开语料根的路径，都在契约里被排除。检查代码和真正的读盘留到下一阶段，避免本阶段看起来像已经能执行。

通用脚手架的工具表通常是开放的，由一次运行临时挑选，路径往往直接交给操作系统。
本项目的第一份工件把名单收成这两件工具，并把名单放在题目数据里。评测以后对比的是「在这个行动空间里做出的回答」。

本阶段停在哪里：`spec()` 返回上面的契约。`run()` 抛出 `NotImplementedError`，不列出目录，也不读取文件。
"""

from __future__ import annotations

from dataclasses import dataclass

# 尺寸上限写在接口旁边。执行代码下一阶段再写，避免上限只出现在提示词里。
LIST_DIR_MAX_ENTRIES = 200
READ_FILE_MAX_CHARS = 20_000

STAGE1_TOOL_NAMES = ("list_dir", "read_file")


@dataclass(frozen=True)
class Param:
    """一个参数的说明。本类不检查调用方是否真的传了这个参数。"""

    name: str
    description: str
    required: bool = True


@dataclass(frozen=True)
class ToolSpec:
    """一件工具的对外说明，给读代码的人和以后的模型槽看。"""

    name: str
    description: str
    parameters: tuple[Param, ...]


@dataclass(frozen=True)
class ToolResult:
    """工具返回给轨迹的结果。阶段 1 还不会产生它。"""

    name: str
    content: str
    ok: bool


LIST_DIR_SPEC = ToolSpec(
    name="list_dir",
    description=(
        "列出语料目录里的一层条目（文件和子目录的名字）。"
        "path 是相对语料根的路径，空字符串表示根目录。"
        "拒绝绝对路径，也拒绝借助 .. 离开语料根的路径。"
        f"一次最多返回 {LIST_DIR_MAX_ENTRIES} 个条目。"
    ),
    parameters=(
        Param(
            name="path",
            description="相对语料根目录的路径。根目录用空字符串。",
            required=True,
        ),
    ),
)

READ_FILE_SPEC = ToolSpec(
    name="read_file",
    description=(
        "读取语料目录里的一个文本文件，并返回正文。"
        "path 是相对语料根的文件路径。"
        "拒绝绝对路径，也拒绝借助 .. 离开语料根的路径。"
        f"正文最长 {READ_FILE_MAX_CHARS} 个字符，超出部分在实现时应截断并注明。"
    ),
    parameters=(
        Param(
            name="path",
            description="相对语料根目录的文件路径。",
            required=True,
        ),
    ),
)


class Tool:
    """工具基类。

    子类提供 `name` 和 `spec()`。`run()` 在阶段 1 一律拒绝。
    任何带有同样两个方法的对象，以后都可以放进循环的工具表；这里用普通类，方便直接读。
    """

    name = ""

    def spec(self) -> ToolSpec:
        raise NotImplementedError("子类要返回自己的 ToolSpec")

    def run(self, arguments: dict[str, str], *, corpus_root: str) -> ToolResult:
        """执行一次调用。

        `arguments` 里阶段 1 只约定键 `path`（字符串）。
        `corpus_root` 由循环传入，不从 `arguments` 里取。
        """
        raise NotImplementedError(
            "工具执行留到下一阶段。阶段 1 不读磁盘。"
            f"收到的工具名是 {self.name!r}，语料根参数已单独传入。"
        )


class ListDirTool(Tool):
    """列出语料目录的一层。见模块文档。"""

    name = "list_dir"

    def spec(self) -> ToolSpec:
        return LIST_DIR_SPEC

    def run(self, arguments: dict[str, str], *, corpus_root: str) -> ToolResult:
        raise NotImplementedError(
            "list_dir 还不会列目录。模型只能提供相对 path；"
            "corpus_root 由循环传入。绝对路径和逃出语料根的路径留到实现时拒绝。"
        )


class ReadFileTool(Tool):
    """读取语料目录里的一个文本文件。见模块文档。"""

    name = "read_file"

    def spec(self) -> ToolSpec:
        return READ_FILE_SPEC

    def run(self, arguments: dict[str, str], *, corpus_root: str) -> ToolResult:
        raise NotImplementedError(
            "read_file 还不会读文件。模型只能提供相对 path；"
            "corpus_root 由循环传入。绝对路径和逃出语料根的路径留到实现时拒绝。"
        )
