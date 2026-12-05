"""题目这一个名词。

这一层负责：定义 `TaskItem`，也就是一次运行要接收的那道题。
循环、上下文装配、停止策略都会读到它。工具读不到整道题。

为什么单独成文件：题目若定义在 `loop.py` 里，循环文件会变成「什么都放」的抽屉。
其他名词放在使用它们的那一层旁边：

- 消息在 `context.py`
- 决定在 `model.py`
- 工具说明在 `tools.py`
- 停止意见在 `stop.py`
- 轨迹在 `trace.py`

常见做法：用一个字典传递题目，金标准、题面、文件路径混在同一些键里，全靠调用方记得哪些键不能给模型看。
本设计：`TaskItem` 把字段写明。`question` 可以进入上下文。`gold_answer`、`required_points`、`expected_files` 只给以后的评测和复盘。

通用脚手架常常把题目藏进框架自己的任务对象，字段由框架解释。
本项目把题目留成普通数据类。以后记忆和评测会新增自己的类型，题目仍然表示「这一次要回答的问题」，不会改成聊天记录。

本阶段停在哪里：你可以手工构造一道题。这里没有「从 JSON 读入并开始运行」的函数，运行器不在这个文件，也不在阶段 1。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskItem:
    """一道题。

    `corpus_dir` 是语料根目录，以后由循环传给工具的 `corpus_root`。
    `allowed_tools` 是这道题的行动空间。阶段 1 的样例只用 `list_dir` 和 `read_file`。

    上下文装配以后只能拿走 `question`、`corpus_dir` 的用途说明和 `allowed_tools` 对应的工具说明。
    `gold_answer`、`required_points`、`expected_files` 留在评测侧。
    """

    id: str
    question: str
    gold_answer: str
    required_points: tuple[str, ...]
    expected_files: tuple[str, ...]
    corpus_dir: str
    allowed_tools: tuple[str, ...]
