"""Tests for CLI completion and @file tagging."""

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document

from toku.cli import SLASH_COMMANDS, TokuCompleter, extract_attachments


def completions(completer, text):
    event = CompleteEvent()
    document = Document(text, len(text))
    return [c.text for c in completer.get_completions(document, event)]


def test_slash_command_completion(tmp_path):
    completer = TokuCompleter(tmp_path)
    assert completions(completer, "/di") == ["/diff"]
    assert completions(completer, "/") == list(SLASH_COMMANDS)
    assert completions(completer, "/zzz") == []


def test_path_completion_at_root(tmp_path):
    (tmp_path / "agent.py").write_text("", encoding="utf-8")
    (tmp_path / "cli.py").write_text("", encoding="utf-8")
    (tmp_path / "src").mkdir()
    completer = TokuCompleter(tmp_path)

    assert completions(completer, "@cl") == ["cli.py"]
    assert sorted(completions(completer, "@c")) == ["cli.py"]


def test_path_completion_in_directory(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "cli.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "agent.py").write_text("", encoding="utf-8")
    completer = TokuCompleter(tmp_path)

    results = completions(completer, "@src/cl")
    assert results == ["src/cli.py"]
    assert "src/" in completions(completer, "@sr")


def test_hidden_files_are_not_completed(tmp_path):
    (tmp_path / ".env").write_text("", encoding="utf-8")
    completer = TokuCompleter(tmp_path)
    assert completions(completer, "@") == []


def test_extract_attachments(tmp_path):
    (tmp_path / "notes.md").write_text("# notes\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    text = "explain @notes.md and @src/app.py please"
    attachments, warnings = extract_attachments(text, tmp_path)

    assert warnings == []
    assert attachments == [
        ("notes.md", "# notes\n"),
        ("src/app.py", "x = 1\n"),
    ]


def test_extract_attachments_dedupes(tmp_path):
    (tmp_path / "a.py").write_text("x\n", encoding="utf-8")
    attachments, _ = extract_attachments("@a.py @a.py", tmp_path)
    assert len(attachments) == 1


def test_extract_attachments_rejects_outside_paths(tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    attachments, warnings = extract_attachments("look @../outside.txt", tmp_path)
    assert attachments == []
    assert warnings and "outside project root" in warnings[0]


def test_extract_attachments_ignores_prose_mentions(tmp_path):
    attachments, warnings = extract_attachments("thanks @team", tmp_path)
    assert attachments == []
    assert warnings == []


def test_extract_attachments_warns_on_missing_file(tmp_path):
    attachments, warnings = extract_attachments("see @missing.py", tmp_path)
    assert attachments == []
    assert warnings and "missing.py" in warnings[0]


def test_workspace_header_and_toolbar_at_different_widths(monkeypatch):
    import io
    from pathlib import Path
    from types import SimpleNamespace
    from rich.cells import cell_len
    from rich.console import Console
    from toku import cli

    agent = SimpleNamespace(
        llm=SimpleNamespace(model="[model]"), tools=SimpleNamespace(project_root=Path("workspace")),
        ui=SimpleNamespace(thinking=True), session_title="Session title", allow_all_tools=True,
    )
    for width in (42, 88):
        screen = io.StringIO()
        monkeypatch.setattr(cli, "console", Console(file=screen, width=width))
        output = SimpleNamespace(get_size=lambda: SimpleNamespace(columns=width))
        monkeypatch.setattr(cli, "get_app", lambda: SimpleNamespace(output=output))
        cli._print_banner(agent)
        lines = screen.getvalue().splitlines()
        assert all(cell_len(line) <= width for line in lines)
        assert "Ctrl+C cancel" in lines[-1]
        assert "[model]" in screen.getvalue()
        assert ("▀█████▀" in screen.getvalue()) == (width >= 56)
        toolbar = "".join(text for _, text in cli._toolbar(agent)())
        assert toolbar.startswith(" Auto-approve")
        assert cell_len(toolbar) < width
        if width == 88:
            assert "Session title" in toolbar and "think on" in toolbar
