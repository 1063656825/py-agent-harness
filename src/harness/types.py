"""题目 `TaskItem`。一次运行要接收的那一道题。

循环、上下文装配和停止策略会读取它。工具读不到整道题。
这里可以手工构造一道题。没有从 JSON 读入并开始运行的函数。
字段谁能进入上下文，见 `docs/04-目录导读.md`。字段表见 `tasks/README.md`。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskItem:
    """一道题。

    `corpus_dir` 是语料根。循环把它传给工具的 `corpus_root`。
    `allowed_tools` 是这道题允许使用的工具。阶段 1 的样例只用 `list_dir` 和 `read_file`。

    上下文装配只读取 `question`，以及 `allowed_tools` 对应的工具说明。它不把语料根路径写进消息。
    `gold_answer`、`required_points`、`expected_files` 只给以后的评测和复盘。
    """

    id: str
    question: str
    gold_answer: str
    required_points: tuple[str, ...]
    expected_files: tuple[str, ...]
    corpus_dir: str
    allowed_tools: tuple[str, ...]
