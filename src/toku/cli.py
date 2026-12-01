"""CLI entry point for Toku."""

import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import typer
from rich.console import Console, Group
from rich import box
from rich.prompt import Prompt
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

# Windows consoles and redirected output often default to a legacy code page
# (cp1252/cp437), where box-drawing and status glyphs raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None and hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory

from .agent import Agent
from .permissions import PathPermissionError, PermissionManager
from .select import SelectorUnavailable, select_option
from .ui import AgentUI
from .theme import ACCENT, INPUT_STYLE, assistant_label

app = typer.Typer(
    name="toku",
    help="Toku - A terminal-based AI coding agent",
    add_completion=False,
)
console = Console()

SLASH_COMMANDS = {
    "/help": "Show available commands",
    "/clear": "Clear conversation history",
    "/diff": "Show git diff of uncommitted changes",
    "/save": "Save the current session",
    "/sessions": "List saved sessions",
    "/history": "Load a previous session",
    "/status": "Show agent status",
    "/think": "Toggle streamed reasoning (on/off)",
    "/compact": "Summarize older turns to free up context",
    "/mcp": "List MCP servers (/mcp restart to reconnect)",
    "/exit": "Exit the agent",
}

MENTION_RE = re.compile(r"@([^\s@]+)")
MAX_ATTACHMENT_BYTES = 200_000


def _input_prompt() -> FormattedText:
    width = min(88, get_app().output.get_size().columns - 1)
    return FormattedText([("class:rule", "─" * width + "\n"), ("class:prompt", "❯ ")])


class TokuCompleter(Completer):
    """Tab completion for slash commands and @file tags."""

    def __init__(self, project_root: Path):
        self.perm = PermissionManager(project_root)
        self.project_root = self.perm.project_root

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor

        stripped = text.lstrip()
        if stripped.startswith("/"):
            word = stripped.split()[0]
            for command, description in SLASH_COMMANDS.items():
                if command.startswith(word):
                    yield Completion(
                        command,
                        start_position=-len(word),
                        display_meta=description,
                    )
            return

        match = re.search(r"@([^\s@]*)$", text)
        if match:
            yield from self._path_completions(match.group(1))

    def _path_completions(self, fragment: str):
        fragment = fragment.replace("\\", "/")
        if "/" in fragment:
            dir_part, prefix = fragment.rsplit("/", 1)
            base = self.project_root / dir_part
        else:
            prefix = fragment
            base = self.project_root

        try:
            base = self.perm.validate_path(base)
            entries = sorted((p for p in base.iterdir() if self.perm.is_safe_path(p)),
                             key=lambda p: (p.is_file(), p.name.lower()))
        except (OSError, PathPermissionError):
            return

        for entry in entries:
            if entry.name.startswith("."):
                continue
            if not entry.name.lower().startswith(prefix.lower()):
                continue
            try:
                relative = entry.relative_to(self.project_root).as_posix()
            except ValueError:
                continue
            suffix = "/" if entry.is_dir() else ""
            yield Completion(
                relative + suffix,
                start_position=-len(fragment),
                display_meta="dir" if entry.is_dir() else "file",
            )


def extract_attachments(
    text: str, project_root: Path, max_bytes: int = MAX_ATTACHMENT_BYTES
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Resolve @path tags into (relative path, content) pairs."""
    permissions = PermissionManager(project_root)
    attachments: List[Tuple[str, str]] = []
    warnings: List[str] = []
    seen = set()

    for match in MENTION_RE.finditer(text):
        raw = match.group(1).replace("\\", "/").rstrip("/,.;:")
        if not raw or raw in seen:
            continue
        seen.add(raw)

        try:
            path = permissions.validate_path(raw)
        except PathPermissionError as e:
            warnings.append(str(e))
            continue

        if not path.is_file():
            # `@` may just be prose; only complain when it looks like a path.
            if "/" in raw or "." in raw:
                warnings.append(f"Not a file, skipping: {raw}")
            continue

        try:
            if path.stat().st_size > max_bytes:
                warnings.append(f"Skipped {raw}: larger than {max_bytes} bytes")
                continue
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            warnings.append(f"Skipped {raw}: not readable text")
            continue

        attachments.append((path.relative_to(permissions.project_root).as_posix(), content))

    return attachments, warnings


def _make_session(project_root: Path, toolbar=None) -> Optional[PromptSession]:
    """Build a REPL prompt with history and completion, or None without a TTY."""
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None

    history_dir = Path.home() / ".toku"
    history_dir.mkdir(parents=True, exist_ok=True)
    try:
        return PromptSession(
            completer=TokuCompleter(project_root),
            history=FileHistory(str(history_dir / "history")),
            # Open the menu as soon as "/" or "@" is typed, not just on Tab.
            complete_while_typing=True,
            reserve_space_for_menu=4,
            style=INPUT_STYLE,
            bottom_toolbar=toolbar,
        )
    except Exception:
        # e.g. Git Bash / a TERM without a real Windows console buffer.
        return None


def _approval_mode(agent: Agent, auto_approve: bool) -> str:
    if auto_approve or agent.allow_all_tools:
        return "Auto-approve"
    if agent.session_approved:
        return "Session approvals"
    return "Ask for all tools" if agent.approve_reads else "Ask before edits & commands"


def _print_banner(agent: Agent, auto_approve: bool = False) -> None:
    from . import __version__

    width = min(88, console.width)
    wide = width >= 56
    grid = Table.grid(padding=(0, 2), pad_edge=False)
    if wide:
        grid.add_column(width=7)
    grid.add_column(style="dim")
    grid.add_column(overflow="fold")
    for mark, key, value in (
        ("▀█████▀", "Project", str(agent.tools.project_root)),
        ("  ███", "Model", agent.llm.model),
        ("  ▀▀▀", "Tools", _approval_mode(agent, auto_approve)),
    ):
        cells = [Text(key), Text(value)]
        if wide:
            cells.insert(0, Text(mark, style=ACCENT))
        grid.add_row(*cells)
    brand = Text.assemble(("Toku ", f"bold {ACCENT}"), (f"v{__version__}", "dim"))
    console.print()
    console.print(Panel(grid, title=brand, title_align="left", width=width,
                        border_style=ACCENT, padding=(1, 2) if wide else (0, 1)))
    hints = Text.assemble(("  /", "bold"), (" commands   ", "dim"), ("@", "bold"),
                          (" attach file" if wide else " files", "dim"))
    if width >= 36:
        hints.append("   Ctrl+C", style="bold")
        hints.append(" cancel", style="dim")
    console.print(hints)


def _toolbar(agent: Agent, auto_approve: bool = False):
    def render():
        width = get_app().output.get_size().columns
        mode = _approval_mode(agent, auto_approve)
        mode_label = Text(" " + mode)
        mode_label.truncate(max(0, width - 1), overflow="ellipsis")
        line = FormattedText([("class:toolbar-mode", mode_label.plain)])
        used = mode_label.cell_len
        for value in (agent.session_title or agent.tools.project_root.name, agent.llm.model,
                      "think on" if agent.ui.thinking else "think off"):
            label = Text(value.splitlines()[0] if value else "")
            label.truncate(30, overflow="ellipsis")
            length = label.cell_len + 3
            if label.plain and used + length < width:
                line.extend([("class:toolbar-muted", " · "), ("", label.plain)])
                used += length
        return line

    return render


def _format_when(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return (timestamp or "")[:16]


def _session_turns(agent: Agent) -> int:
    return sum(1 for m in agent.messages if m.get("role") == "user")


def _section_table(title: str, *, headers: bool = False) -> Table:
    return Table(title=Text(title, style=f"bold {ACCENT}"), title_justify="left", box=box.SIMPLE,
                 show_header=headers, header_style="dim", pad_edge=False, padding=(0, 1))


def _replay_session(agent: Agent) -> None:
    """Print the restored conversation so the user can see where it left off."""
    title = agent.session_title or agent.session_name
    console.print()
    console.print(
        Panel(
            Group(Text(title, style="bold"), Text(f"{agent.session_name} · {_session_turns(agent)} turns · "
                                                  f"{len(agent.messages)} messages", style="dim")),
            border_style=ACCENT,
            title="Resumed session", title_align="left",
            padding=(0, 2),
            expand=False,
        )
    )
    for message in agent.messages:
        role = message.get("role")
        content = str(message.get("content") or "")
        if role == "user":
            content = content.split("\n\n<attached_file")[0].strip()
            console.print()
            console.print(Text(f"\u276f {content}", style="bold"))
        elif role == "assistant" and content.strip():
            console.print(assistant_label())
            if len(content) > 2000:
                console.print(Markdown(content[:2000]))
                console.print("[dim]\u2026 truncated[/dim]")
            else:
                console.print(Markdown(content))
    console.print()


def _choose_session(agent: Agent) -> Optional[str]:
    """Interactive picker over this project's saved sessions."""
    sessions = agent.list_sessions(project_only=True)
    if not sessions:
        console.print("[dim]No saved sessions for this project yet.[/dim]")
        return None

    labels = [
        f"{session['title'][:60]}  ({session['messages']} msgs, {_format_when(session['timestamp'])})"
        for session in sessions
    ]

    if sys.stdin.isatty():
        try:
            selected = select_option(
                "Load which session?",
                [(session["name"], label) for session, label in zip(sessions, labels)],
            )
        except SelectorUnavailable:
            pass  # fall through to the numbered list
        else:
            return selected

    table = _section_table("Session history", headers=True)
    table.add_column("#", justify="right")
    table.add_column("Session")
    for index, label in enumerate(labels, start=1):
        table.add_row(str(index), Text(label))
    console.print(table)

    try:
        choice = Prompt.ask("Load which session? (blank to cancel)", default="", show_default=False)
    except (KeyboardInterrupt, EOFError):
        return None
    if not choice.strip().isdigit():
        return None
    index = int(choice.strip())
    if 1 <= index <= len(sessions):
        return sessions[index - 1]["name"]
    return None


def _print_mcp_status(agent: Agent) -> None:
    manager = agent.mcp
    if not manager.configs:
        console.print(Text("MCP servers", style=f"bold {ACCENT}"))
        console.print("No servers configured. Add a server to .toku/mcp.json in this project "
                      "or ~/.toku/mcp.json for all projects.")
        console.print(Syntax('{\n  "mcpServers": {\n    "filesystem": {\n      "command": "npx",\n'
                             '      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]\n'
                             '    }\n  }\n}', "json", theme="ansi_dark", background_color="default", word_wrap=True))
        return

    manager.start_all()
    table = _section_table("MCP servers", headers=True)
    table.add_column("Server")
    table.add_column("Status")
    table.add_column("Tools")

    for name in manager.configured:
        if name in manager.clients:
            status = "[green]connected[/green]"
            tools = str(len(manager.clients[name].tools))
        elif name in manager.errors:
            status = Text(manager.errors[name], style="red")
            tools = "-"
        else:
            status = "[yellow]not started[/yellow]"
            tools = "-"
        table.add_row(Text(name), status, tools)

    console.print(table)
    tool_names = [tool.full_name for tool in manager.tools()]
    if tool_names:
        console.print("[dim]Available MCP tools:[/dim] " + ", ".join(tool_names))


def _run_slash_command(agent: Agent, command: str) -> bool:
    """Handle a slash command. Returns True if the session should continue."""
    line = command.strip()
    parts = line.split(maxsplit=1)
    name = parts[0]
    argument = parts[1].strip() if len(parts) > 1 else ""

    if name == "/help":
        table = _section_table("Commands")
        table.add_column(style="bold", no_wrap=True)
        table.add_column()
        for cmd, desc in SLASH_COMMANDS.items():
            table.add_row(cmd, desc)
        console.print(table)
        console.print(Text("Type / for commands or @ to attach a file. Tab completes either.", style="dim"))
    elif name == "/clear":
        previous = agent.clear_history()
        console.print("[dim]History cleared; started a new session[/dim]")
        console.print(f"[dim]Previous session kept as {previous}[/dim]")
    elif name == "/diff":
        try:
            result = subprocess.run(
                ["git", "diff"], cwd=agent.tools.project_root, capture_output=True, text=True
            )
            if result.stdout:
                console.print(Panel(Syntax(result.stdout, "diff", theme="monokai"),
                                    title="Git Diff", border_style="yellow"))
            else:
                console.print("[dim]No uncommitted changes[/dim]")
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
    elif name == "/save":
        try:
            path = agent.save_session(argument or None)
            console.print(f"[green]Session saved to:[/green] {path}")
        except Exception as e:
            console.print(f"[red]Error saving session:[/red] {e}")
    elif name == "/sessions":
        try:
            sessions = agent.list_sessions()
            if not sessions:
                console.print("[dim]No saved sessions[/dim]")
            else:
                table = _section_table("Saved sessions", headers=True)
                table.add_column("Session")
                table.add_column("Messages", justify="right")
                table.add_column("Last used")
                for session in sessions:
                    title = Text(session["title"])
                    if session["name"] == agent.session_name:
                        title.append("  current", style=ACCENT)
                    table.add_row(
                        title,
                        str(session["messages"]),
                        _format_when(session["timestamp"]),
                    )
                console.print(table)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
    elif name == "/history":
        chosen = _choose_session(agent)
        if not chosen:
            return True
        if agent.load_session(chosen):
            _replay_session(agent)
        else:
            console.print(f"[red]Could not load session:[/red] {chosen}")
    elif name == "/status":
        status = agent.get_status()
        table = _section_table("Session status")
        table.add_column(style="dim", no_wrap=True)
        table.add_column(overflow="fold")
        for label, value in (
            ("Session", status["session_title"] or status["session"]),
            ("Project", status["project_root"]), ("Model", status["model"]),
            ("Messages", f"{status['messages']:,}"), ("Tokens", f"{status['total_tokens']:,}"),
            ("Display", f"Streaming {'on' if status['streaming'] else 'off'} · "
                        f"thinking {'on' if status['thinking'] else 'off'}"),
            ("MCP", f"{len(agent.mcp.clients)} connected / {len(agent.mcp.configs)} configured"),
            ("Saved to", status["session_file"]),
        ):
            table.add_row(label, Text(str(value)))
        console.print(table)
    elif name == "/compact":
        console.print("[dim]Compacting conversation...[/dim]")
        try:
            result = agent.compact()
        except Exception as e:
            console.print(f"[red]Compaction failed:[/red] {e}")
        else:
            console.print(
                f"[green]Compacted[/green] {result['messages_before']} -> "
                f"{result['messages_after']} messages "
                f"({result['chars_before']:,} -> {result['chars_after']:,} characters)"
            )
    elif name == "/think":
        if argument in ("on", "off"):
            agent.ui.thinking = argument == "on"
        else:
            agent.ui.thinking = not agent.ui.thinking
        state = "on" if agent.ui.thinking else "off"
        console.print(f"[dim]Reasoning display {state}.[/dim]")
    elif name == "/mcp":
        if argument in ("restart", "reload", "connect"):
            agent.mcp.restart()
        _print_mcp_status(agent)
    elif name in ("/exit", "/quit"):
        return False

    return True


@app.callback(invoke_without_command=True)
def main(
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions (dangerous)"),
    project_root: Optional[str] = typer.Option(None, "--project", "-p", help="Project root directory"),
    load_session: Optional[str] = typer.Option(None, "--load", "-l", help="Load a saved session"),
    ask_reads: bool = typer.Option(False, "--ask-reads", help="Ask before read-only tools too"),
    no_thinking: bool = typer.Option(False, "--no-thinking", help="Hide streamed model reasoning"),
    continue_session: bool = typer.Option(False, "--continue", "-c", help="Resume this project's most recent session"),
    show_history: bool = typer.Option(False, "--history", help="Pick a previous session to resume"),
    ctx: typer.Context = typer.Context,
):
    """Toku - A terminal-based AI coding agent."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(
            chat,
            auto_approve=auto_approve,
            project_root=project_root,
            load_session=load_session,
            ask_reads=ask_reads,
            no_thinking=no_thinking,
            continue_session=continue_session,
            show_history=show_history,
        )


@app.command()
def chat(
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions (dangerous)"),
    project_root: Optional[str] = typer.Option(None, "--project", "-p", help="Project root directory"),
    load_session: Optional[str] = typer.Option(None, "--load", "-l", help="Load a saved session"),
    ask_reads: bool = typer.Option(False, "--ask-reads", help="Ask before read-only tools too"),
    no_thinking: bool = typer.Option(False, "--no-thinking", help="Hide streamed model reasoning"),
    continue_session: bool = typer.Option(False, "--continue", "-c", help="Resume this project's most recent session"),
    show_history: bool = typer.Option(False, "--history", help="Pick a previous session to resume"),
):
    """Start an interactive chat session with the agent."""
    thinking = not no_thinking and os.getenv("TOKU_THINKING", "1").lower() not in (
        "0",
        "false",
        "no",
    )
    ui = AgentUI(console, thinking=thinking)
    autosave = os.getenv("TOKU_AUTOSAVE", "1").lower() not in ("0", "false", "no")
    resumed = False
    notice = ""

    try:
        agent = Agent(
            project_root=project_root,
            approve_reads=ask_reads,
            ui=ui,
            autosave=autosave,
        )
    except Exception as e:
        console.print(f"[bold red]Error initializing agent:[/bold red] {e}")
        console.print("[yellow]Make sure you have set LLM_API_KEY in your .env file[/yellow]")
        raise typer.Exit(1)

    _print_banner(agent, auto_approve)

    if load_session:
        if agent.load_session(load_session):
            resumed = True
        else:
            notice = f"Failed to load session: {load_session}"
    elif show_history:
        chosen = _choose_session(agent)
        if chosen and agent.load_session(chosen):
            resumed = True
        elif chosen:
            notice = f"Could not load session: {chosen}"
    elif continue_session:
        chosen = agent.latest_session()
        if chosen and agent.load_session(chosen):
            resumed = True
        else:
            notice = "No previous session to resume for this project."

    if notice:
        console.print(f"[yellow]{notice}[/yellow]")
    if resumed:
        _replay_session(agent)
    session = _make_session(agent.tools.project_root, _toolbar(agent, auto_approve))

    try:
        while True:
            try:
                if session is not None:
                    user_input = session.prompt(_input_prompt)
                else:
                    user_input = input("\nYou: ")
            except KeyboardInterrupt:
                console.print("\n[dim]Goodbye![/dim]")
                break
            except EOFError:
                console.print("\n[dim]Goodbye![/dim]")
                break

            if user_input.lower().strip() in ("exit", "quit", "q"):
                console.print("[dim]Goodbye![/dim]")
                break

            if user_input.strip().startswith("/"):
                if not _run_slash_command(agent, user_input):
                    console.print("[dim]Goodbye![/dim]")
                    break
                continue

            if not user_input.strip():
                continue

            attachments, warnings = extract_attachments(
                user_input, agent.tools.project_root
            )
            for warning in warnings:
                console.print(f"[yellow]warning:[/yellow] {warning}")
            if attachments:
                names = ", ".join(path for path, _ in attachments)
                console.print(f"[dim]Attached: {names}[/dim]")

            ui.streamed = False
            try:
                response = agent.chat(
                    user_input,
                    auto_approve=auto_approve,
                    attachments=attachments,
                )
            except KeyboardInterrupt:
                ui.stop_live()
                console.print("\n[dim]Cancelled.[/dim]")
                continue

            ui.finish()
            if response.startswith("Error:"):
                # An error after partial streaming still needs to be reported.
                console.print(f"[red]{response}[/red]")
            elif ui.streamed:
                # Already rendered while streaming.
                pass
            elif response == "Cancelled.":
                console.print("[dim]Cancelled.[/dim]")
            elif response == "Done.":
                console.print("[dim]Task completed.[/dim]")
            elif response:
                console.print()
                console.print(assistant_label())
                console.print(Markdown(response))
                console.print()
    finally:
        agent.mcp.close_all()


@app.command()
def version():
    """Show version information."""
    from . import __version__
    console.print(f"Toku version {__version__}")


if __name__ == "__main__":
    app()
