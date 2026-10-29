"""Tests for the file/search/command tools."""

import sys

import pytest

from toku.tools import Tools, ToolError


@pytest.fixture
def project(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text(
        "def add(a, b):\n    return a + b\n\n\nclass Adder:\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_core.py").write_text(
        "from pkg.core import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("hello\n", encoding="utf-8")
    (tmp_path / ".hidden").write_text("secret\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("def ignored():\n    pass\n", encoding="utf-8")
    (tmp_path / "old.py.bak").write_text("def stale():\n    pass\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def tools(project):
    return Tools(project)


def test_list_files_skips_hidden_and_ignored(tools):
    names = {entry["name"] for entry in tools.list_files(".")}
    assert names == {"pkg", "tests", "notes.txt"}


def test_read_file_returns_content(tools):
    assert tools.read_file("pkg/core.py").startswith("def add")


def test_read_file_rejects_escape(project, tools):
    outside = project.parent / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    with pytest.raises(ToolError):
        tools.read_file("../outside.txt")
    with pytest.raises(ToolError):
        tools.read_file(str(outside))


def test_read_file_reports_missing(tools):
    with pytest.raises(ToolError):
        tools.read_file("does_not_exist.py")


def test_search_code_respects_ignore_rules(tools):
    files = {hit["file"].replace("\\", "/") for hit in tools.search_code("def")}
    assert files == {"pkg/core.py", "tests/test_core.py"}


def test_find_symbols(tools):
    hits = tools.find_symbols("add")
    assert {"file": "pkg/core.py", "line": 1, "symbol": "add", "type": "function",
            "content": "def add(a, b):"} in hits


def test_project_summary_categories(tools):
    summary = tools.get_project_info()
    assert summary["categories"]["source"] == 1
    assert summary["categories"]["tests"] == 1
    assert summary["categories"]["docs"] == 1
    assert summary["total_files"] == 3


def test_edit_file_writes_and_backs_up(tools, project):
    result = tools.edit_file("pkg/core.py", "def add(a, b):\n    return b + a\n")
    assert result["success"] is True
    assert (project / "pkg" / "core.py").read_text(encoding="utf-8").endswith("return b + a\n")
    assert (project / "pkg" / "core.py.bak").exists()


def test_edit_file_rejects_escape(tools):
    with pytest.raises(ToolError):
        tools.edit_file("../escape.py", "x = 1\n")


def test_run_command_and_tests(tools):
    result = tools.run_command(f'"{sys.executable}" -c "print(\'hi\')"')
    assert result["success"] is True
    assert "hi" in result["stdout"]

    test_result = tools.run_tests(f'"{sys.executable}" -c "print(\'ok\')"')
    assert test_result["returncode"] == 0


def test_unknown_tool_rejected(tools):
    with pytest.raises(ToolError):
        tools.execute_tool("rm_rf", {})
