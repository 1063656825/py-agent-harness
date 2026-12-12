"""打印阶段说明。

运行：`PYTHONPATH=src python -m harness`

这个入口不调用 `AgentLoop.run`，不读取样例，也不访问网络。
它用来确认当前是阶段 1。
"""

from harness import STAGE, STAGE_NOTE


def main() -> None:
    print(f"agent-harness 阶段 {STAGE}")
    print(STAGE_NOTE)
    print("从 README.md 读起，然后是 docs/01-为什么是脚手架.md。")
    print("样例题目在 tasks/samples/items.json。")


if __name__ == "__main__":
    main()
