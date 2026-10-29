"""CLI entry point for Toku."""

import re
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

# Windows consoles and redirected output often default to a legacy code page
# (cp1252/cp437), where box-drawing and status glyphs raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None and hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory

from .agent import Agent
from .mcp import TOOL_PREFIX
from .permissions import PathPermissionError, PermissionManager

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
    "/status": "Show agent status",
    "/mcp": "List MCP servers (/mcp restart to reconnect)",
    "/exit": "Exit the agent",
}

MENTION_RE = re.compile(r"@([^\s@]+)")
MAX_ATTACHMENT_BYTES = 200_000


class TokuCompleter(Completer):
    """Tab completion for slash commands and @file tags."""

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root)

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
            entries = sorted(base.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError:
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


def _make_session(project_root: Path) -> Optional[PromptSession]:
    """Build a REPL prompt with history and completion, or None without a TTY."""
    if not sys.stdin.isatty():
        return None

    history_dir = Path.home() / ".toku"
    history_dir.mkdir(parents=True, exist_ok=True)
    try:
        return PromptSession(
            completer=TokuCompleter(project_root),
            history=FileHistory(str(history_dir / "history")),
            # Open the menu as soon as "/" or "@" is typed, not just on Tab.
            complete_while_typing=True,
            reserve_space_for_menu=8,
        )
    except Exception:
        # e.g. Git Bash / a TERM without a real Windows console buffer.
        return None


def _print_mcp_status(agent: Agent) -> None:
    manager = agent.mcp
    if not manager.configs:
        console.print(Panel(
            "No MCP servers configured.\n\n"
            "Add servers to [cyan]<project>/.toku/mcp.json[/cyan] or "
            "[cyan]~/.toku/mcp.json[/cyan]:\n\n"
            '{\n  "mcpServers": {\n    "filesystem": {\n'
            '      "command": "npx",\n'
            '      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]\n'
            "    }\n  }\n}",
            title="MCP",
            border_style="cyan",
        ))
        return

    manager.start_all()
    table = Table(title="MCP servers")
    table.add_column("Server")
    table.add_column("Status")
    table.add_column("Tools")

    for name in manager.configured:
        if name in manager.clients:
            status = "[green]connected[/green]"
            tools = str(len(manager.clients[name].tools))
        elif name in manager.errors:
            status = f"[red]{manager.errors[name]}[/red]"
            tools = "-"
        else:
            status = "[yellow]not started[/yellow]"
            tools = "-"
        table.add_row(name, status, tools)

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
        rows = "\n".join(f"  [cyan]{cmd}[/cyan] - {desc}" for cmd, desc in SLASH_COMMANDS.items())
        console.print(Panel(
            "[bold]Commands[/bold]\n"
            f"{rows}\n\n"
            "[bold]Tips[/bold]\n"
            "  Type / for the command menu and @ for file paths (Tab also completes)\n"
            "  @path/to/file attaches that file to your message\n"
            "  Read-only tools run without asking; edits and commands need approval",
            border_style="cyan",
        ))
    elif name == "/clear":
        agent.clear_history()
        console.print("[dim]History cleared[/dim]")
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
                table = Table(title="Saved Sessions")
                table.add_column("Name")
                table.add_column("Timestamp")
                table.add_column("Messages")
                for session in sessions:
                    table.add_row(session["name"], session["timestamp"], str(session["messages"]))
                console.print(table)
        except Exception as e:
            console.print(f"[red]Error:[/red] {e}")
    elif name == "/status":
        status = agent.get_status()
        console.print(Panel(
            f"[bold]Messages:[/bold] {status['messages']}\n"
            f"[bold]Total tokens:[/bold] {status['total_tokens']}\n"
            f"[bold]Model:[/bold] {status['model']}\n"
            f"[bold]Project root:[/bold] {status['project_root']}\n"
            f"[bold]MCP servers:[/bold] {len(agent.mcp.clients)} connected"
            f" / {len(agent.mcp.configs)} configured",
            title="Agent Status",
            border_style="cyan",
        ))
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
        )


@app.command()
def chat(
    auto_approve: bool = typer.Option(False, "--auto-approve", help="Auto-approve all tool executions (dangerous)"),
    project_root: Optional[str] = typer.Option(None, "--project", "-p", help="Project root directory"),
    load_session: Optional[str] = typer.Option(None, "--load", "-l", help="Load a saved session"),
    ask_reads: bool = typer.Option(False, "--ask-reads", help="Ask before read-only tools too"),
):
    """Start an interactive chat session with the agent."""
    console.print(Panel.fit(
        "[bold cyan]Toku[/bold cyan] - Terminal Coding Agent\n"
        "[dim]Type / for commands, @ for files (Tab also completes)[/dim]\n"
        "[dim]Read-only tools run without asking; edits and commands need approval[/dim]\n"
        "[dim]/help for commands, exit or Ctrl+C to quit[/dim]",
        border_style="cyan",
    ))

    try:
        agent = Agent(project_root=project_root, approve_reads=ask_reads)
        if load_session:
            if agent.load_session(load_session):
                console.print(f"[green]Loaded session:[/green] {load_session}")
            else:
                console.print(f"[red]Failed to load session:[/red] {load_session}")
    except Exception as e:
        console.print(f"[bold red]Error initializing agent:[/bold red] {e}")
        console.print("[yellow]Make sure you have set LLM_API_KEY in your .env file[/yellow]")
        raise typer.Exit(1)

    session = _make_session(agent.tools.project_root)

    try:
        while True:
            try:
                if session is not None:
                    user_input = session.prompt("\nYou: ")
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

            console.print("[bold blue]Agent[/bold blue] is thinking...", style="dim")

            # Stream tokens as they arrive so long answers never look frozen.
            # No live spinner: it would redraw over approval prompts.
            streamed = {"started": False}

            def on_text(chunk: str, _streamed=streamed) -> None:
                if not _streamed["started"]:
                    console.print("\n[bold blue]Agent[/bold blue]")
                    _streamed["started"] = True
                console.print(chunk, end="", markup=False, highlight=False)

            try:
                response = agent.chat(
                    user_input,
                    auto_approve=auto_approve,
                    attachments=attachments,
                    stream_callback=on_text,
                )
            except KeyboardInterrupt:
                console.print("\n[dim]Cancelled.[/dim]")
                continue

            if streamed["started"]:
                console.print()
            elif response == "Cancelled.":
                console.print("[dim]Cancelled.[/dim]")
            elif response and response != "Done.":
                console.print(Panel(
                    Markdown(response),
                    border_style="blue",
                    title="[bold blue]Agent[/bold blue]",
                    padding=(1, 2),
                ))
            elif response == "Done.":
                console.print("[dim]Task completed.[/dim]")
    finally:
        agent.mcp.close_all()


@app.command()
def version():
    """Show version information."""
    from . import __version__
    console.print(f"Toku version {__version__}")


if __name__ == "__main__":
    app()
