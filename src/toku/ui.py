"""Terminal rendering for the agent loop.

Streaming is done in two layers: finished markdown blocks are printed once to
scrollback, and only the unfinished block is redrawn live. That keeps formatted
output readable while never duplicating text in the scrollback.
"""

import json
import time
from typing import Any, Dict, Optional

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.spinner import Spinner
from rich.text import Text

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
        spinner = Spinner("dots", text=Text(f" {label}", style="dim"))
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
        text.append("✻ thinking\n", style="dim cyan")
        text.append("\n".join(lines), style="dim italic")
        return text

    def _finish_reasoning(self) -> None:
        if self._mode != "reasoning":
            return
        self.stop_live()
        if self.reasoning_shown and self.console.is_terminal:
            elapsed = max(0.0, time.time() - self._reasoning_started)
            self.console.print(
                Text(f"✻ thought for {elapsed:.1f}s", style="dim"),
            )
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
            self.console.print(Text("● Toku", style="bold cyan"))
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
            if self.console.is_terminal:
                self.console.print()
        self.stop_live()
        return self.answer

    # -------------------------------------------------------------------- tools

    def tool_start(self, name: str, arguments: Dict[str, Any]) -> None:
        """Announce a tool call before it runs."""
        self.finish()
        self.print(Text(f"⏺ {format_tool_call(name, arguments)}", style="bold"))
        self.status(f"running {name}")

    def tool_end(self, name: str, ok: bool, detail: str, elapsed: float) -> None:
        """Report the outcome of a tool call."""
        self.stop_live()
        if ok:
            self.console.print(Text(f"  ⎿  {detail} · {elapsed:.1f}s", style="dim"))
        else:
            self.console.print(Text(f"  ⎿  {detail}", style="red"))


def format_tool_call(name: str, arguments: Dict[str, Any]) -> str:
    """One-line rendering of a tool call, e.g. read_file(src/toku/ui.py)."""
    for key in ("path", "command", "query", "test_command", "files"):
        if key in arguments:
            value = arguments[key]
            if isinstance(value, (list, tuple)):
                value = ", ".join(str(item) for item in value[:3])
            label = str(value).replace("\n", " ").strip()
            if len(label) > 70:
                label = label[:67] + "..."
            return f"{name}({label})"
    return f"{name}()"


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
