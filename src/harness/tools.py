"""只读工具。阶段 1 的行动空间是 `list_dir` 和 `read_file`。

这一层负责：说明工具叫什么、模型可以填哪些参数、循环必须另外传入什么、
一次调用的尺寸上限是多少，并且真正在语料根里面列目录、读文本。
路径是否越界，也由这一层拒绝。

为什么沙箱放在这一层，而不是写进循环：工具若写在循环内部，每加一件工具都要改循环，
路径检查也会散落在提示词或循环的各个分支里。循环以后若重写、模型槽以后若换一家，
沙箱都容易被漏掉。行动空间应该能被题目的允许名单点名；
点名之后，执行和拒绝都发生在被点名的那一件工具上。

常见做法：给模型一个 shell，或在发请求前把整个目录读进提示词。
另一条常见捷径是在循环里直接 `os.listdir(os.path.join(corpus_root, path))`。
`os.path.join` 在 `path` 为绝对路径时会丢掉语料根；只用 `startswith(语料根)`
又会把 `.../corpus` 和 `.../corpus_evil` 当成同一棵树；只搜索字符串 `..`
则会误伤文件名里的两个点，同时放过指向语料外的符号链接。
本设计：模型只能提出 `list_dir` 或 `read_file`，并且只能填相对路径 `path`。
语料根 `corpus_root` 由循环从题目取出，作为单独参数传入。
`arguments` 里除 `path` 以外的键一律不读，所以模型在参数表里写 `corpus_root` 也不会改根。
绝对路径直接拒绝，即使它碰巧落在语料根里面——模型不允许指定真实位置。
相对路径先 `resolve` 成真实路径（符号链接会被跟上），再用「是否仍位于语料根之内」判断，
而不是用字符串前缀。留在根内的 `子目录/../文件` 可以读到；
借 `..` 或链接离开语料根的，返回失败结果，不带回目标正文，也不回显解析后的绝对路径。

尺寸写在常量旁边，由 `run` 执行，避免上限只活在提示词里：

- `list_dir` 最多返回 200 个条目。先按名字的码点排序，再保留前 200 个，
  并在结果末尾另起一行注明已截断。截断说明不算一条目录条目。空目录返回空字符串。
- `read_file` 最多返回 20000 个字符的正文（按 Unicode 字符计，不按字节）。
  超出时截断正文并另起一行注明；超出的部分不放进结果。注明文字不占用这 20000 个字符。
  正好 20000 个字符时不注明截断。

读到的不是 UTF-8 文本、路径不存在、或类型不对（把文件当目录、把目录当文件），
都返回 `ok=False` 的 `ToolResult`。模型填错路径是预期内的失败，应该能写进轨迹，
而不是把调用方打崩。本层因此不把沙箱失败抛出去。

打开前的 `resolve` 挡住「符号链接把根外文件接进来」。它不是内核级的打开竞争防护；
阶段 1 的语料是本地教学目录，竞态留到真有不受信任的并发写入者时再说。

通用脚手架的工具表通常是开放的，由一次运行临时挑选，路径往往直接交给操作系统。
本项目的第一份工件把名单收成这两件工具，并把名单放在题目数据里。
评测以后对比的是「在这个行动空间里做出的回答」。

本阶段停在哪里：两件只读工具的 `run()` 会在语料根内执行。
`AgentLoop.run` 会调用它们，并把 `task.corpus_dir` 作为 `corpus_root` 传入。路径是否越界仍由这一层判断，不搬进循环。
基类 `Tool.run` 仍拒绝，避免没写沙箱的新工具误继承成「直接读磁盘」。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# 尺寸上限写在接口旁边，并由 run 执行。不要只把数字留在提示词里。
LIST_DIR_MAX_ENTRIES = 200
READ_FILE_MAX_CHARS = 20_000

STAGE1_TOOL_NAMES = ("list_dir", "read_file")


class _Rejected(Exception):
    """一次调用被工具层拒绝。`run` 把它收成 `ok=False` 的结果，不继续往外抛。"""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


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
    """工具返回给轨迹的结果。

    `ok=False` 时 `content` 是给轨迹看的拒绝原因，不是语料正文。
    拒绝原因不包含解析后的绝对路径，避免失败结果把语料根外面的位置带出去。
    """

    name: str
    content: str
    ok: bool


LIST_DIR_SPEC = ToolSpec(
    name="list_dir",
    description=(
        "列出语料目录里的一层条目（文件和子目录的名字），不递归。"
        "名字按码点排序，一行一个。"
        "path 是相对语料根的路径，空字符串表示根目录。"
        "拒绝绝对路径，也拒绝解析后离开语料根的路径（包括借 .. 或符号链接离开）。"
        f"一次最多返回 {LIST_DIR_MAX_ENTRIES} 个条目；超出时截断，并在结果末尾注明。"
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
        "读取语料目录里的一个 UTF-8 文本文件，并返回正文。"
        "path 是相对语料根的文件路径。"
        "拒绝绝对路径，也拒绝解析后离开语料根的路径（包括借 .. 或符号链接离开）。"
        f"正文最长 {READ_FILE_MAX_CHARS} 个字符；超出时截断正文并注明，超出部分不放进结果。"
    ),
    parameters=(
        Param(
            name="path",
            description="相对语料根目录的文件路径。",
            required=True,
        ),
    ),
)


def _path_from_arguments(arguments: object) -> str:
    """只取 `path`。模型多写的键，包括假的 `corpus_root`，都在这里被丢掉。"""
    if not isinstance(arguments, dict):
        raise _Rejected("参数必须是字典，并且只读取其中的 path。")
    if "path" not in arguments:
        raise _Rejected("缺少必填参数 path。")
    raw = arguments["path"]
    if not isinstance(raw, str):
        raise _Rejected("参数 path 必须是字符串。")
    if "\x00" in raw:
        raise _Rejected("拒绝：path 含有非法字符。")
    return raw


def _resolve_inside(corpus_root: str, raw_path: str) -> Path:
    """把相对路径解析成语料根内的真实路径。

    不使用 `os.path.join`：绝对路径会把根丢掉。
    不使用 `startswith`：`corpus` 与 `corpus_evil` 会撞车。
    不使用「字符串里有没有 `..`」：`foo..bar.md` 会被误伤，根外符号链接会漏掉。
    """
    if not isinstance(corpus_root, str) or corpus_root.strip() == "":
        raise _Rejected("语料根不可用。")
    if "\x00" in corpus_root:
        raise _Rejected("语料根不可用。")
    try:
        root = Path(corpus_root).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _Rejected("语料根不存在或无法解析。") from exc
    if not root.is_dir():
        raise _Rejected("语料根不是目录。")

    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise _Rejected("拒绝：path 必须是相对语料根的路径，不能是绝对路径。")
    try:
        resolved = (root / candidate).resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise _Rejected("拒绝：无法在语料根内解析该路径。") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise _Rejected("拒绝：路径离开了语料根。") from exc
    return resolved


def _list_directory(target: Path) -> str:
    if not target.exists():
        raise _Rejected("语料根内没有这个路径。")
    if not target.is_dir():
        raise _Rejected("这是文件，不是目录。")
    try:
        names = sorted(entry.name for entry in target.iterdir())
    except OSError as exc:
        raise _Rejected("无法列出该目录。") from exc
    shown = names[:LIST_DIR_MAX_ENTRIES]
    if len(names) <= LIST_DIR_MAX_ENTRIES:
        return "\n".join(shown)
    note = (
        f"[已截断] 目录共有 {len(names)} 个条目，"
        f"只返回按名字排序后的前 {LIST_DIR_MAX_ENTRIES} 个。"
    )
    return "\n".join(shown + [note])


def _read_text(target: Path) -> str:
    if not target.exists():
        raise _Rejected("语料根内没有这个路径。")
    if target.is_dir():
        raise _Rejected("这是目录，不是文件。")
    if not target.is_file():
        raise _Rejected("只能读取普通文本文件。")
    try:
        # newline="" 让字符数按文件里的字符计，不把 \r\n 先换成 \n。
        with target.open("r", encoding="utf-8", newline="") as handle:
            body = handle.read(READ_FILE_MAX_CHARS)
            extra = handle.read(1)
    except UnicodeDecodeError as exc:
        raise _Rejected("拒绝：文件不是 UTF-8 文本。") from exc
    except OSError as exc:
        raise _Rejected("无法读取该文件。") from exc
    if extra == "":
        return body
    return (
        body
        + f"\n[已截断] 只返回前 {READ_FILE_MAX_CHARS} 个字符。"
        "超出部分没有放进结果。"
    )


def _run(
    name: str,
    arguments: object,
    corpus_root: str,
    read: Callable[[Path], str],
) -> ToolResult:
    try:
        target = _resolve_inside(corpus_root, _path_from_arguments(arguments))
        content = read(target)
    except _Rejected as rejected:
        return ToolResult(name=name, content=rejected.message, ok=False)
    return ToolResult(name=name, content=content, ok=True)


class Tool:
    """工具基类。

    子类提供 `name`、`spec()` 和真正检查过路径的 `run()`。
    基类的 `run()` 仍然拒绝：没写沙箱的新工具不能靠继承直接读磁盘。
    任何带有同样方法的对象，以后都可以放进循环的工具表；这里用普通类，方便直接读。
    """

    name = ""

    def spec(self) -> ToolSpec:
        raise NotImplementedError("子类要返回自己的 ToolSpec")

    def run(self, arguments: dict[str, str], *, corpus_root: str) -> ToolResult:
        """执行一次调用。

        `arguments` 里只约定键 `path`（字符串）。其他键不读。
        `corpus_root` 由循环传入，不从 `arguments` 里取。
        子类实现读盘；基类不读。
        """
        raise NotImplementedError(
            "基类不读磁盘。请使用 ListDirTool 或 ReadFileTool。"
            f"收到的工具名是 {self.name!r}，语料根参数已单独传入。"
        )


class ListDirTool(Tool):
    """列出语料目录的一层。见模块文档。"""

    name = "list_dir"

    def spec(self) -> ToolSpec:
        return LIST_DIR_SPEC

    def run(self, arguments: dict[str, str], *, corpus_root: str) -> ToolResult:
        """列出 `corpus_root` 内一层条目。越界路径返回 `ok=False`。"""
        return _run(self.name, arguments, corpus_root, _list_directory)


class ReadFileTool(Tool):
    """读取语料目录里的一个文本文件。见模块文档。"""

    name = "read_file"

    def spec(self) -> ToolSpec:
        return READ_FILE_SPEC

    def run(self, arguments: dict[str, str], *, corpus_root: str) -> ToolResult:
        """读取 `corpus_root` 内的一个 UTF-8 文本文件。越界路径返回 `ok=False`。"""
        return _run(self.name, arguments, corpus_root, _read_text)
