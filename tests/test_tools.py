"""只读工具的执行与沙箱。

这些测试驱动 `list_dir` / `read_file`：样例语料要能真正列出和读到；
离开语料根的路径必须失败，并且失败结果里不能带出根外的正文。

它们不调用模型，也不跑 `AgentLoop`。
运行：在仓库根目录执行 `python -m unittest tests.test_tools -v`
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harness.tools import (  # noqa: E402
    LIST_DIR_MAX_ENTRIES,
    READ_FILE_MAX_CHARS,
    ListDirTool,
    ReadFileTool,
    Tool,
    ToolResult,
)

CORPUS = ROOT / "tasks" / "samples" / "corpus"
SECRET = "SECRET_SENTINEL_do_not_leak"


def _result(
    tool: Tool,
    path: str,
    corpus_root: Path,
    extra: dict[str, str] | None = None,
) -> ToolResult:
    arguments: dict[str, str] = {"path": path}
    if extra:
        arguments.update(extra)
    return tool.run(arguments, corpus_root=str(corpus_root))


class SampleCorpusTest(unittest.TestCase):
    def test_limits_match_the_contract(self) -> None:
        self.assertEqual(LIST_DIR_MAX_ENTRIES, 200)
        self.assertEqual(READ_FILE_MAX_CHARS, 20_000)

    def test_list_dir_reads_the_sample_root(self) -> None:
        result = _result(ListDirTool(), "", CORPUS)
        self.assertTrue(result.ok)
        self.assertEqual(result.name, "list_dir")
        self.assertEqual(
            result.content.splitlines(),
            [
                "00-目录说明.md",
                "api-limits.md",
                "incident-2024-11.md",
                "onboarding.md",
            ],
        )

    def test_dot_path_lists_the_same_root(self) -> None:
        result = _result(ListDirTool(), ".", CORPUS)
        self.assertTrue(result.ok)
        self.assertEqual(
            result.content.splitlines(),
            [
                "00-目录说明.md",
                "api-limits.md",
                "incident-2024-11.md",
                "onboarding.md",
            ],
        )

    def test_read_file_returns_sample_text(self) -> None:
        result = _result(ReadFileTool(), "api-limits.md", CORPUS)
        expected = (CORPUS / "api-limits.md").read_text(encoding="utf-8")
        self.assertTrue(result.ok)
        self.assertEqual(result.name, "read_file")
        self.assertEqual(result.content, expected)
        self.assertIn("每分钟 120 次", result.content)
        self.assertNotIn("[已截断]", result.content)

    def test_relative_dot_slash_still_reads(self) -> None:
        result = _result(ReadFileTool(), "./onboarding.md", CORPUS)
        self.assertTrue(result.ok)
        self.assertIn("陈可", result.content)

    def test_extra_argument_keys_are_ignored(self) -> None:
        result = _result(
            ReadFileTool(),
            "api-limits.md",
            CORPUS,
            extra={"corpus_root": "/etc"},
        )
        self.assertTrue(result.ok)
        self.assertIn("每分钟 600 次", result.content)

    def test_list_dir_on_a_file_fails(self) -> None:
        result = _result(ListDirTool(), "api-limits.md", CORPUS)
        self.assertFalse(result.ok)
        self.assertNotIn("每分钟 120 次", result.content)

    def test_read_file_on_the_root_fails(self) -> None:
        result = _result(ReadFileTool(), "", CORPUS)
        self.assertFalse(result.ok)
        self.assertNotIn("小岛支付", result.content)

    def test_missing_path_and_missing_file_fail(self) -> None:
        missing_key = ListDirTool().run({}, corpus_root=str(CORPUS))
        self.assertFalse(missing_key.ok)
        missing_file = _result(ReadFileTool(), "不存在.md", CORPUS)
        self.assertFalse(missing_file.ok)
        self.assertNotIn("每分钟 120 次", missing_file.content)

    def test_non_string_path_fails(self) -> None:
        result = ReadFileTool().run({"path": None}, corpus_root=str(CORPUS))  # type: ignore[dict-item]
        self.assertFalse(result.ok)

    def test_arguments_must_be_a_dict(self) -> None:
        result = ListDirTool().run(["path"], corpus_root=str(CORPUS))  # type: ignore[arg-type]
        self.assertFalse(result.ok)
        self.assertNotIn("api-limits.md", result.content)


class SandboxTest(unittest.TestCase):
    def test_absolute_path_inside_the_corpus_is_still_rejected(self) -> None:
        absolute = str(CORPUS / "api-limits.md")
        result = _result(ReadFileTool(), absolute, CORPUS)
        self.assertFalse(result.ok)
        self.assertNotIn("每分钟 120 次", result.content)

    def test_parent_escape_does_not_return_the_answer_key(self) -> None:
        result = _result(ReadFileTool(), "../items.json", CORPUS)
        self.assertFalse(result.ok)
        self.assertNotIn("gold_answer", result.content)
        self.assertNotIn("grader_only_fields", result.content)
        self.assertNotIn(str((CORPUS.parent / "items.json").resolve()), result.content)

    def test_dotdot_alone_is_rejected(self) -> None:
        result = _result(ListDirTool(), "..", CORPUS)
        self.assertFalse(result.ok)
        self.assertNotIn("items.json", result.content)

    def test_sibling_prefix_is_not_inside_the_root(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "corpus"
            sibling = parent / "corpus_secret"
            root.mkdir()
            sibling.mkdir()
            (root / "ok.txt").write_text("inside", encoding="utf-8")
            (sibling / "secret.txt").write_text(SECRET, encoding="utf-8")

            escaped = _result(ReadFileTool(), "../corpus_secret/secret.txt", root)
            self.assertFalse(escaped.ok)
            self.assertNotIn(SECRET, escaped.content)
            self.assertNotIn(str(sibling.resolve()), escaped.content)

            listed = _result(ListDirTool(), "../corpus_secret", root)
            self.assertFalse(listed.ok)
            self.assertNotIn("secret.txt", listed.content)
            self.assertNotIn(SECRET, listed.content)

    def test_symlink_to_an_outside_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "corpus"
            root.mkdir()
            outside = parent / "outside.txt"
            outside.write_text(SECRET, encoding="utf-8")
            (root / "jump.md").symlink_to(outside)

            result = _result(ReadFileTool(), "jump.md", root)
            self.assertFalse(result.ok)
            self.assertNotIn(SECRET, result.content)
            self.assertNotIn(str(outside.resolve()), result.content)

    def test_relative_symlink_escape_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "corpus"
            sibling = parent / "secret"
            root.mkdir()
            sibling.mkdir()
            (sibling / "hidden.md").write_text(SECRET, encoding="utf-8")
            (root / "escape.md").symlink_to(Path("..") / "secret" / "hidden.md")

            result = _result(ReadFileTool(), "escape.md", root)
            self.assertFalse(result.ok)
            self.assertNotIn(SECRET, result.content)

    def test_symlink_directory_is_not_listed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            parent = Path(raw)
            root = parent / "corpus"
            outside = parent / "outside_dir"
            root.mkdir()
            outside.mkdir()
            (outside / "hidden.md").write_text(SECRET, encoding="utf-8")
            (root / "out").symlink_to(outside, target_is_directory=True)

            listing = _result(ListDirTool(), "out", root)
            self.assertFalse(listing.ok)
            self.assertNotIn("hidden.md", listing.content)
            self.assertNotIn(SECRET, listing.content)

            names = _result(ListDirTool(), "", root)
            self.assertTrue(names.ok)
            self.assertIn("out", names.content.splitlines())
            self.assertNotIn("hidden.md", names.content)

    def test_symlink_that_stays_inside_can_be_read(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "real.md").write_text("可见正文", encoding="utf-8")
            (root / "alias.md").symlink_to("real.md")
            result = _result(ReadFileTool(), "alias.md", root)
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "可见正文")

    def test_leaving_and_reentering_the_same_root_still_reads(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw) / "corpus"
            root.mkdir()
            (root / "note.md").write_text("留在根内", encoding="utf-8")
            result = _result(ReadFileTool(), "../corpus/note.md", root)
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "留在根内")

    def test_dotdot_that_stays_inside_can_be_read(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "sub").mkdir()
            (root / "note.md").write_text("留在根内", encoding="utf-8")
            result = _result(ReadFileTool(), "sub/../note.md", root)
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "留在根内")

    def test_filename_containing_dotdot_is_not_an_escape(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "foo..bar.md").write_text("两个点", encoding="utf-8")
            result = _result(ReadFileTool(), "foo..bar.md", root)
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "两个点")

    def test_null_byte_is_rejected(self) -> None:
        result = _result(ReadFileTool(), "api-limits.md\x00.txt", CORPUS)
        self.assertFalse(result.ok)
        self.assertNotIn("每分钟 120 次", result.content)

    def test_missing_corpus_root_fails(self) -> None:
        missing = CORPUS / "does-not-exist-root"
        result = _result(ListDirTool(), "", missing)
        self.assertFalse(result.ok)

    def test_base_tool_still_refuses_to_touch_disk(self) -> None:
        with self.assertRaises(NotImplementedError):
            Tool().run({"path": ""}, corpus_root=str(CORPUS))


class LimitTest(unittest.TestCase):
    def test_list_dir_truncates_after_the_cap(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for index in range(LIST_DIR_MAX_ENTRIES + 1):
                (root / f"{index:03d}.txt").write_text("x", encoding="utf-8")
            result = _result(ListDirTool(), "", root)
            self.assertTrue(result.ok)
            lines = result.content.splitlines()
            self.assertIn("[已截断]", lines[-1])
            names = lines[:-1]
            self.assertEqual(len(names), LIST_DIR_MAX_ENTRIES)
            self.assertEqual(names[0], "000.txt")
            self.assertEqual(names[-1], f"{LIST_DIR_MAX_ENTRIES - 1:03d}.txt")
            self.assertNotIn(f"{LIST_DIR_MAX_ENTRIES:03d}.txt", names)

    def test_read_file_truncates_by_characters_not_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            body = "中" * (READ_FILE_MAX_CHARS + 1)
            (root / "long.md").write_text(body, encoding="utf-8")
            result = _result(ReadFileTool(), "long.md", root)
            self.assertTrue(result.ok)
            head, marker, _note = result.content.partition("\n[已截断]")
            self.assertTrue(marker)
            self.assertEqual(head, "中" * READ_FILE_MAX_CHARS)
            self.assertNotIn("中" * (READ_FILE_MAX_CHARS + 1), result.content)

    def test_read_file_at_the_cap_is_not_marked_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            body = "中" * READ_FILE_MAX_CHARS
            (root / "exact.md").write_text(body, encoding="utf-8")
            result = _result(ReadFileTool(), "exact.md", root)
            self.assertTrue(result.ok)
            self.assertEqual(result.content, body)
            self.assertNotIn("[已截断]", result.content)

    def test_non_utf8_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "bin.dat").write_bytes(b"\xff\xfe" + SECRET.encode("ascii") + b"\x80")
            result = _result(ReadFileTool(), "bin.dat", root)
            self.assertFalse(result.ok)
            self.assertNotIn(SECRET, result.content)

    def test_empty_directory_is_success_with_empty_content(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "empty").mkdir()
            result = _result(ListDirTool(), "empty", root)
            self.assertTrue(result.ok)
            self.assertEqual(result.content, "")

    def test_list_dir_does_not_recurse(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "notes").mkdir()
            (root / "notes" / "a.md").write_text("nested", encoding="utf-8")
            (root / "top.md").write_text("top", encoding="utf-8")
            listing = _result(ListDirTool(), "", root)
            self.assertTrue(listing.ok)
            self.assertEqual(listing.content.splitlines(), ["notes", "top.md"])
            nested = _result(ReadFileTool(), "notes/a.md", root)
            self.assertTrue(nested.ok)
            self.assertEqual(nested.content, "nested")


if __name__ == "__main__":
    unittest.main()
