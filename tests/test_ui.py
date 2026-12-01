"""Tests for the terminal rendering layer."""

import io

from rich.console import Console

from toku.ui import AgentUI, format_tool_call, summarize_result


def make_ui(thinking=True, terminal=False):
    console = Console(file=io.StringIO(), force_terminal=terminal, width=80, no_color=True)
    return AgentUI(console, thinking=thinking), console


def output(console):
    return console.file.getvalue()


def test_reasoning_is_hidden_when_thinking_off():
    ui, console = make_ui(thinking=False)
    ui.reasoning_delta("hidden chain of thought")
    ui.finish()

    assert ui.reasoning_shown is False
    assert "hidden chain" not in output(console)


def test_reasoning_is_shown_when_thinking_on():
    ui, console = make_ui(thinking=True)
    ui.reasoning_delta("checking the file first")
    ui.finish()

    assert ui.reasoning_shown is True
    assert "checking the file first" in output(console)


def test_reasoning_summary_is_printed_once():
    ui, console = make_ui(thinking=True, terminal=True)
    ui.reasoning_delta("checking things")
    ui.finish()
    ui.finish()

    assert output(console).count("thought for") == 1


def test_answer_accumulates_and_marks_streamed():
    ui, _ = make_ui()
    ui.text_delta("Hello ")
    ui.text_delta("world")

    assert ui.finish() == "Hello world"
    assert ui.streamed is True


def test_boundary_splits_on_blank_line_outside_fence():
    ui, _ = make_ui()
    assert ui._boundary("one\n\ntwo\n") is not None
    assert ui._boundary("one\ntwo\n") is None


def test_boundary_ignores_blank_lines_inside_code_fence():
    ui, _ = make_ui()
    # The blank line inside the fence must not end the block early.
    assert ui._boundary("```python\nx = 1\n\ny = 2\n```\nafter\n") is None
    assert ui._boundary("```python\nx = 1\n\ny = 2\n```\n\nafter\n") == 28


def test_boundary_force_splits_a_very_long_block():
    ui, _ = make_ui()
    assert ui._boundary("\n".join(f"line {i}" for i in range(80)) + "\n") is not None


def test_format_tool_call_prefers_paths_and_commands():
    assert format_tool_call("read_file", {"path": "src/toku/ui.py"}).plain == "◇ Read  src/toku/ui.py"
    assert format_tool_call("run_command", {"command": "pytest -q"}).plain == "◇ Run  pytest -q"
    assert format_tool_call("get_project_info", {}).plain == "◇ Inspect project"


def test_redirected_stream_separates_answer_and_tool_output():
    ui, console = make_ui()
    ui.text_delta("checking")
    ui.tool_start("read_file", {"path": "[notes].txt"})
    ui.tool_end("read_file", False, "file missing", 0.2)
    assert "checking\n◇ Read  [notes].txt\n" in output(console)
    assert "× file missing" in output(console)


def test_summarize_result_covers_common_shapes():
    assert summarize_result(["a", "b"]) == "2 results"
    assert summarize_result("a\nb\n") == "3 lines"
    assert "passed" in summarize_result({"command": "x", "stdout": "ok", "returncode": 0, "success": True})
    assert "exit 1" in summarize_result({"stdout": "", "stderr": "bad", "returncode": 1, "success": False})
