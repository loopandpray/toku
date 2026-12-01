"""Terminal rendering for the agent loop.

Streaming is done in two layers: finished markdown blocks are printed once to
scrollback, and only the unfinished block is redrawn live. That keeps formatted
output readable while never duplicating text in the scrollback.
"""

import json
import time
from typing import Any, Dict, Optional

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.text import Text

from .theme import ACCENT, SUCCESS, assistant_label

# A live region taller than this is force-flushed so it can never outgrow the
# screen and hide the tail of the answer.
MAX_LIVE_LINES = 24


class AgentUI:
    """Renders the agent's progress, reasoning and streamed answers."""

    def __init__(self, console: Optional[Console] = None, thinking: bool = True):
        self.console = console or Console()
        self.thinking = thinking
        self._live: Optional[Live] = None
        self._mode: Optional[str] = None
        self._pending = ""
        self._reasoning = ""
        self._reasoning_started = 0.0
        self.answer = ""
        self.streamed = False
        self.reasoning_shown = False

    # ---------------------------------------------------------------- live bits

    def stop_live(self) -> None:
        """Stop the transient region (spinner or streaming preview)."""
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:  # noqa: BLE001 - never let rendering break a turn
                pass
            self._live = None

    def _start_live(self, renderable) -> None:
        if not self.console.is_terminal:
            return
        self._live = Live(
            renderable,
            console=self.console,
            refresh_per_second=12,
            transient=True,
            vertical_overflow="crop",
        )
        self._live.start()

    def status(self, label: str = "thinking") -> None:
        """Show a spinner with ``label`` until the next output replaces it."""
        if not self.console.is_terminal:
            return
        spinner = Spinner("dots", style=ACCENT, text=Text(f" {label}", style="dim"))
        if self._mode == "status" and self._live is not None:
            self._live.update(spinner)
            return
        self.stop_live()
        self._mode = "status"
        self._start_live(spinner)

    def print(self, *args: Any, **kwargs: Any) -> None:
        """Print something, making sure it does not collide with live output."""
        self.stop_live()
        self.console.print(*args, **kwargs)

    # ---------------------------------------------------------------- reasoning

    def reasoning_delta(self, chunk: str) -> None:
        """Stream a reasoning/thinking chunk (hidden when thinking is off)."""
        if not self.thinking or not chunk:
            return

        if self._mode != "reasoning":
            self.stop_live()
            self._reasoning = ""
            self._reasoning_started = time.time()
            self._mode = "reasoning"
            self.reasoning_shown = True
            if self.console.is_terminal:
                self._start_live(self._reasoning_view())

        self._reasoning += chunk
        if self.console.is_terminal:
            if self._live is not None:
                self._live.update(self._reasoning_view())
        else:
            self.console.print(chunk, end="", markup=False, highlight=False)

    def _reasoning_view(self) -> Text:
        lines = self._reasoning.splitlines()[-MAX_LIVE_LINES:]
        text = Text()
        text.append("◇ Thinking\n", style=ACCENT)
        text.append("\n".join(lines), style="dim italic")
        return text

    def _finish_reasoning(self) -> None:
        if self._mode != "reasoning":
            return
        self.stop_live()
        if self.reasoning_shown and self.console.is_terminal:
            elapsed = max(0.0, time.time() - self._reasoning_started)
            self.console.print(
                Text(f"◇ thought for {elapsed:.1f}s", style="dim"),
            )
        elif not self.console.is_terminal and not self._reasoning.endswith("\n"):
            self.console.print()
        self._reasoning = ""
        # Leave reasoning mode so finish() cannot print the summary twice.
        self._mode = None

    # ------------------------------------------------------------------- answer

    def text_delta(self, chunk: str) -> None:
        """Stream a piece of the visible answer."""
        if not chunk:
            return
        self._finish_reasoning()

        if self._mode != "text":
            self.stop_live()
            self._mode = "text"
            self._pending = ""
            self.answer = ""
            self.streamed = True
            self.console.print()
            self.console.print(assistant_label())
            if self.console.is_terminal:
                self._start_live(Text(""))

        self._pending += chunk
        self.answer += chunk

        if not self.console.is_terminal:
            # Redirected output: pass the text straight through.
            self.console.print(chunk, end="", markup=False, highlight=False)
            self._pending = ""
            return

        self._flush_blocks()
        if self._live is not None:
            self._live.update(Markdown(self._pending) if self._pending.strip() else Text(""))

    def _flush_blocks(self) -> None:
        """Print every finished markdown block to scrollback exactly once."""
        while True:
            cut = self._boundary(self._pending)
            if cut is None:
                return
            block = self._pending[:cut].strip("\n")
            self._pending = self._pending[cut:].lstrip("\n")
            if not block.strip():
                continue
            self.stop_live()
            self.console.print(Markdown(block))
            if self.console.is_terminal:
                self._start_live(
                    Markdown(self._pending) if self._pending.strip() else Text("")
                )

    @staticmethod
    def _boundary(text: str) -> Optional[int]:
        """Index to split at: a blank line outside a fence, or a long block."""
        fence = False
        newlines = []
        position = 0
        for line in text.split("\n")[:-1]:
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fence = not fence
            position += len(line) + 1
            if fence:
                continue
            if not stripped:
                return position
            newlines.append(position)
        if len(newlines) > MAX_LIVE_LINES:
            return newlines[MAX_LIVE_LINES - 1]
        return None

    def finish(self) -> str:
        """Flush any remaining streamed output."""
        self._finish_reasoning()
        if self._mode == "text":
            self.stop_live()
            if self._pending.strip():
                self.console.print(Markdown(self._pending))
            self._pending = ""
            self._mode = None
            if self.console.is_terminal or not self.answer.endswith("\n"):
                self.console.print()
        self.stop_live()
        return self.answer

    # -------------------------------------------------------------------- tools

    def approval_preview(self, name: str, arguments: Dict[str, Any]) -> None:
        """Show the exact shell arguments before the approval selector opens."""
        if name in {"run_command", "run_tests"}:
            key = "command" if name == "run_command" else "test_command"
            command = arguments.get(key, "pytest" if name == "run_tests" else None)
            literal = command if isinstance(command, str) and command.isprintable() else json.dumps(command)
            content = Text(literal, overflow="fold")
            if "timeout" in arguments:
                content.append(f"\nTimeout  {json.dumps(arguments['timeout'])}s", style="dim")
        elif name == "edit_file" and isinstance(arguments.get("content"), str):
            path = str(arguments.get("path", ""))
            source = arguments["content"]
            code = Syntax(source[:500], Syntax.guess_lexer(path), theme="ansi_dark",
                          background_color="default", word_wrap=True)
            parts = [Text(path, style="bold"), code]
            if len(source) > 500:
                parts.append(Text(f"Previewing 500 of {len(source):,} characters", style="dim"))
            content = Group(*parts)
        else:
            content = Text(compact_json(arguments), overflow="fold")
        self.print(Panel(content, title=Text("Approval required", style="bold"),
                         title_align="left", subtitle=Text(name), subtitle_align="right",
                         border_style=ACCENT, padding=(0, 1)))

    def tool_start(self, name: str, arguments: Dict[str, Any]) -> None:
        """Announce a tool call before it runs."""
        self.finish()
        self.print(format_tool_call(name, arguments))
        self.status(f"running {name}")

    def tool_end(self, name: str, ok: bool, detail: str, elapsed: float) -> None:
        """Report the outcome of a tool call."""
        self.stop_live()
        self.console.print(Text.assemble(("  └ ", "dim"), ("✓ " if ok else "× ", SUCCESS if ok else "red"),
                                         (detail, "dim" if ok else "red"), (f"  {elapsed:.1f}s", "dim")))


def format_tool_call(name: str, arguments: Dict[str, Any]) -> Text:
    """Render the action first, followed by its target."""
    labels = {"read_file": "Read", "edit_file": "Edit", "list_files": "List files",
              "search_code": "Search", "find_symbols": "Find symbols", "get_context": "Read context",
              "find_relevant_files": "Find files", "get_project_info": "Inspect project",
              "run_command": "Run", "run_tests": "Test"}
    line = Text.assemble(("◇ ", ACCENT), (labels.get(name, name), "bold"))
    for key in ("command", "test_command", "query", "path", "files"):
        if key in arguments:
            value = arguments[key]
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(item) for item in value[:3])
            label = str(value).replace("\n", " ").strip()
            if len(label) > 70:
                label = label[:67] + "..."
            line.append("  " + label, style="dim")
            break
    return line


def summarize_result(result: Any) -> str:
    """Short human summary of a tool's return value."""
    if isinstance(result, str):
        lines = result.count("\n") + 1 if result else 0
        return f"{lines} lines"
    if isinstance(result, list):
        return f"{len(result)} result{'s' if len(result) != 1 else ''}"
    if isinstance(result, dict):
        if "returncode" in result:
            state = "passed" if result.get("success") else f"exit {result.get('returncode')}"
            output = (result.get("stdout") or result.get("stderr") or "").strip()
            first = output.splitlines()[-1][:70] if output else "no output"
            return f"{state} · {first}"
        if "success" in result and len(result) <= 3:
            return f"{result.get('path', 'done')}"
        return ", ".join(list(result)[:4]) + ("..." if len(result) > 4 else "")
    return str(result)[:70]


def tool_detail(result: Any) -> str:
    """Detail line for a completed tool call."""
    try:
        if isinstance(result, str):
            lines = result.splitlines()
            if len(lines) == 1 and len(lines[0]) <= 70:
                return lines[0]
            return summarize_result(result)
        return summarize_result(result)
    except Exception:  # noqa: BLE001
        return "done"


def compact_json(value: Any, limit: int = 90) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."
