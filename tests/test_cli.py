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
