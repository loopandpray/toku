"""Tests for the file/search/command tools."""

import sys

import pytest

from toku.tools import Tools, ToolError, MAX_COMMAND_OUTPUT, MAX_SEARCH_RESULTS, MAX_LIST_FILES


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


def test_run_command_truncates_large_output(tools, project):
    """Command output is truncated to MAX_COMMAND_OUTPUT characters."""
    # Write a script that generates large output to avoid command line length limits
    script = project / "gen_output.py"
    large_output = "x" * (MAX_COMMAND_OUTPUT + 1000)
    script.write_text(f"print('{large_output}')", encoding="utf-8")
    
    result = tools.run_command(f'"{sys.executable}" {script}')
    assert len(result["stdout"]) <= MAX_COMMAND_OUTPUT + len("\n... (truncated)")
    assert result["stdout"].endswith("(truncated)")


def test_run_command_stderr_truncated(tools, project):
    """Stderr is also truncated."""
    script = project / "gen_error.py"
    large_error = "e" * (MAX_COMMAND_OUTPUT + 500)
    script.write_text(f"import sys; sys.stderr.write('{large_error}')", encoding="utf-8")
    
    result = tools.run_command(f'"{sys.executable}" {script}')
    assert len(result["stderr"]) <= MAX_COMMAND_OUTPUT + len("\n... (truncated)")
    assert result["stderr"].endswith("(truncated)")


def test_search_code_limits_results(tools, project):
    """search_code returns at most MAX_SEARCH_RESULTS results plus truncation indicator."""
    # Create a file with many matching lines
    large_file = project / "large.py"
    lines = [f"def func_{i}():\n    pass\n" for i in range(MAX_SEARCH_RESULTS + 10)]
    large_file.write_text("".join(lines), encoding="utf-8")

    results = tools.search_code("def func_", path="large.py")
    # Should have MAX_SEARCH_RESULTS real results + 1 truncation indicator
    assert len(results) == MAX_SEARCH_RESULTS + 1
    # Last entry should be the truncation indicator
    assert results[-1]["file"] == "... (truncated)"
    assert results[-1]["line"] == 0
    assert "shown" in results[-1]["content"].lower()


def test_search_code_small_results_not_truncated(tools, project):
    """Small search results are not truncated."""
    large_file = project / "small.py"
    lines = [f"def func_{i}():\n    pass\n" for i in range(5)]
    large_file.write_text("".join(lines), encoding="utf-8")

    results = tools.search_code("def func_", path="small.py")
    assert len(results) == 5
    assert all(r["file"] != "... (truncated)" for r in results)


def test_list_files_truncates_large_directory(tools, project):
    """list_files returns exactly MAX_LIST_FILES entries when truncated."""
    # Create many files
    for i in range(MAX_LIST_FILES + 10):
        (project / f"file_{i}.py").write_text(f"x = {i}\n", encoding="utf-8")

    results = tools.list_files(".")
    # Should have exactly MAX_LIST_FILES entries (including truncated marker)
    assert len(results) == MAX_LIST_FILES
    assert results[-1]["type"] == "truncated"
    assert "more entries" in results[-1]["name"]


def test_list_files_small_directory_not_truncated(tools):
    """Small directories are not truncated."""
    results = tools.list_files(".")
    assert len(results) == 3  # pkg, tests, notes.txt
    assert all(r["type"] != "truncated" for r in results)


def test_run_command_small_output_not_truncated(tools):
    """Small command output is returned as-is."""
    result = tools.run_command(f'"{sys.executable}" -c "print(\'small\')"')
    assert result["stdout"] == "small\n"
    assert not result["stdout"].endswith("(truncated)")


def test_run_tests_inherits_truncation(tools, project):
    """run_tests uses run_command and inherits truncation."""
    # Create a test that produces large output
    test_file = project / "test_large.py"
    large_output = "x" * (MAX_COMMAND_OUTPUT + 100)
    test_file.write_text(
        f"def test_large():\n    print('{large_output}')\n",
        encoding="utf-8",
    )
    result = tools.run_tests(f'"{sys.executable}" -m pytest {test_file} -v')
    # The test output should be truncated
    assert len(result["stdout"]) <= MAX_COMMAND_OUTPUT + len("\n... (truncated)")


def test_run_command_timeout_parameter(tools):
    """run_command accepts timeout parameter."""
    result = tools.run_command(f'"{sys.executable}" -c "import time; time.sleep(0.1)"', timeout=10)
    assert result["returncode"] == 0


def test_run_tests_timeout_parameter(tools):
    """run_tests accepts timeout parameter."""
    result = tools.run_tests(f'"{sys.executable}" -c "print(\'ok\')"', timeout=10)
    assert result["returncode"] == 0


def test_command_streams_share_budget(tools):
    size = MAX_COMMAND_OUTPUT * 30
    cmd = f'"{sys.executable}" -c "import sys; print(\'a\' * {size}); sys.stderr.write(\'b\' * {size}); sys.exit(7)"'
    result = tools.run_command(cmd)
    assert result["returncode"] == 7
    assert len(result["stdout"]) + len(result["stderr"]) <= MAX_COMMAND_OUTPUT
    for stream, prefix in (("stdout", "a"), ("stderr", "b")):
        assert result[stream].startswith(prefix)
        assert result[stream].endswith("(truncated)")


def test_command_timeout(tools):
    with pytest.raises(ToolError, match="timed out"):
        tools.run_command(f'"{sys.executable}" -c "import time; time.sleep(1)"', timeout=0.1)


def test_command_inside_running_event_loop(tools):
    import asyncio

    async def call_tool():
        return tools.run_command(f'"{sys.executable}" -c "print(42)"')

    assert asyncio.run(call_tool())["stdout"] == "42\n"


def test_context_returns_contents_and_respects_budget(tools):
    result = tools.execute_tool("get_context", {"files": ["notes.txt", "pkg/core.py"]})
    assert "path: notes.txt" in result and "hello\n" in result and "def add" in result
    assert len(tools.get_context(["missing.txt", "pkg/core.py"], max_chars=58)) <= 58
    with pytest.raises(ToolError, match="outside project root"):
        tools.get_context(["../outside.txt"])
    with pytest.raises(ToolError, match="outside project root"):
        tools.find_symbols("outside", "..")


def test_file_tools_enforce_boundary_for_links(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    outside = tmp_path / "fixture.py"
    outside.write_text("def fixture(): pass", encoding="utf-8")
    try:
        (project / "source.py").symlink_to(outside)
        (project / "notes.txt.bak").symlink_to(outside)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    notes = project / "notes.txt"
    notes.write_text("original", encoding="utf-8")
    tools = Tools(project)
    assert tools.search_code("fixture") == []
    assert tools.find_symbols("fixture") == []
    with pytest.raises(ToolError, match="outside project root"):
        tools.edit_file("notes.txt", "updated")
    assert notes.read_text() == "original"
    assert outside.read_text() == "def fixture(): pass"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows directory junction")
def test_windows_junctions_respect_project_boundary(tmp_path):
    import _winapi

    project = tmp_path / "project"
    outside = tmp_path / "outside"
    project.mkdir()
    outside.mkdir()
    (outside / "fixture.py").write_text("def fixture(): pass", encoding="utf-8")
    (project / "notes.txt").write_text("original", encoding="utf-8")
    for name in ("linked", "notes.txt.bak"):
        _winapi.CreateJunction(str(outside), str(project / name))
    tools = Tools(project)
    assert tools.search_code("fixture") == []
    assert tools.find_symbols("fixture") == []
    assert "linked" not in {entry["name"] for entry in tools.list_files()}
    with pytest.raises(ToolError, match="outside project root"):
        tools.get_context(["linked/fixture.py"])
    with pytest.raises(ToolError, match="outside project root"):
        tools.edit_file("notes.txt", "updated")
    assert (project / "notes.txt").read_text() == "original"
    assert list(outside.iterdir()) == [outside / "fixture.py"]
