"""Agent core - conversation state and tool-use loop."""

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, List, Dict, Any, Optional, Sequence, Tuple
from datetime import datetime

from rich.console import Console
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.text import Text

from .llm import LLMClient, LLMError
from .mcp import MCPManager, MCPServerConfig
from .select import SelectorUnavailable, select_option
from .tools import Tools
from .ui import AgentUI, compact_json, tool_detail

BASE_SYSTEM_PROMPT = """You are Toku, a terminal-based coding agent working inside a user's project.

Working rules:
- The project root is {root}. All paths you pass to tools are relative to it; never try to read or write outside it.
- The host is {platform}. Shell commands run through {shell} - use that shell's syntax (for example `mkdir a b` on Windows, not `mkdir -p a/b`).
- Inspect before you act: list or search the project, then read the files you intend to change.
- `edit_file` replaces the entire file, so always write the complete new contents, never a fragment or a diff.
- Every edit and every shell command requires user approval. If the user declines, adapt or ask instead of retrying.
- Prefer the project's own tests or build commands to verify changes, and report the real result - if something failed or you could not verify it, say so plainly.
- Be concise. Explain what you changed and why, not a transcript of every tool call.
- Never print, request, or copy secrets such as API keys, tokens, or private keys.
"""


COMPACT_SYSTEM_PROMPT = """You compress coding-agent conversations into a dense handoff note.

Preserve: the user's goals and constraints, decisions made, files read or changed (with paths), commands run and their outcomes, errors encountered, and what is still unfinished. Drop pleasantries, repeated tool output and narration. Write compact bullet points with no preamble.
"""

DEFAULT_COMPACT_THRESHOLD = 240_000
MAX_TRANSCRIPT_CHARS = 120_000

# Tools that cannot change the project or run code. Approving every one of
# these is pure friction, so they run without a prompt by default.
READ_ONLY_TOOLS = frozenset({
    "list_files",
    "read_file",
    "search_code",
    "find_symbols",
    "get_context",
    "find_relevant_files",
    "get_project_info",
})


class Agent:
    """Main agent class handling conversation and tool execution."""

    def __init__(
        self,
        project_root: Optional[str] = None,
        approve_reads: bool = False,
        ui: Optional[AgentUI] = None,
        session_dir: Optional[str] = None,
        autosave: bool = True,
    ):
        self.llm = LLMClient(stream=True)
        root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
        self.mcp = MCPManager.from_config(root, approve_start=self._approve_mcp_start)
        self.tools = Tools(root, mcp_manager=self.mcp)
        self.approve_reads = approve_reads
        self.console = Console()
        self.ui = ui if ui is not None else AgentUI(self.console)
        # Share one console so prompts and streamed output stay in sync.
        self.console = self.ui.console
        self.messages: List[Dict[str, Any]] = []
        self.max_iterations = 100
        self.session_dir = Path(session_dir) if session_dir else Path.home() / '.toku' / 'sessions'
        self.session_dir.mkdir(parents=True, exist_ok=True)
        # Every launch starts a new session; it is saved after each turn.
        self.autosave_enabled = autosave
        self._start_new_session_name()
        self.total_tokens = 0
        self.total_cost = 0.0
        # Tools approved for the rest of this session via the approval menu.
        self.session_approved: set[str] = set()
        self.allow_all_tools = False
        self._ensure_system_message()

    # ---------------------------------------------------------------- approvals

    def _approve_mcp_start(self, config: MCPServerConfig) -> bool:
        self.ui.print(Text(f"Project MCP server {ascii(config.name)} requests startup."))
        self.ui.print(Text(json.dumps([config.command, *config.args]), overflow="fold"))
        if config.env:
            self.ui.print(Text("Environment overrides in .toku/mcp.json: " + json.dumps(sorted(config.env))))
        try:
            return Confirm.ask("Start this server?", default=False, console=self.console)
        except EOFError:
            return False

    def _reset_session_approvals(self) -> None:
        self.session_approved.clear()
        self.allow_all_tools = False
        self.mcp.reset()

    def _ask_approval(self, tool_name: str) -> str:
        """Select an approval from a list; returns run, remember, all or skip."""
        options: List[Tuple[str, str]] = [
            ("run", "Yes, run it now"),
            ("remember", f"Yes, allow {tool_name} for this session"),
            ("all", "Yes, allow all tools for this session"),
            ("skip", "No, skip it"),
        ]

        # Inline arrow-key menu on a real terminal (no full-screen overlay).
        if sys.stdin.isatty():
            try:
                selected = select_option(f"Approve {tool_name}?", options)
                return selected or "skip"
            except SelectorUnavailable:
                pass  # fall through to the numbered prompt
            except (KeyboardInterrupt, EOFError):
                raise

        # Fallback for piped input, dumb terminals and tests.
        self.ui.print(f"\n[bold]Approve [cyan]{tool_name}[/cyan]?[/bold]")
        for index, (_, label) in enumerate(options, start=1):
            self.ui.print(f"  [bold]{index}[/bold]  {label}")

        choice = Prompt.ask(
            "Choice",
            choices=["1", "2", "3", "4"],
            default="4",
            show_choices=False,
            show_default=False,
        )
        return {"1": "run", "2": "remember", "3": "all", "4": "skip"}[choice]

    def _needs_approval(self, tool_name: str, auto_approve: bool) -> bool:
        """Decide whether a tool call needs to be confirmed."""
        if auto_approve or self.allow_all_tools:
            return False
        if tool_name in self.session_approved:
            return False
        return self.approve_reads or tool_name not in READ_ONLY_TOOLS

    # ------------------------------------------------------------------ prompts

    @staticmethod
    def _compose_user_message(
        text: str, attachments: Optional[Sequence[Tuple[str, str]]] = None
    ) -> str:
        """Attach tagged files (@path) to the user message."""
        if not attachments:
            return text
        blocks = [text or "", ""]
        for path, content in attachments:
            blocks.append(f'<attached_file path="{path}">\n{content}\n</attached_file>')
        return "\n".join(blocks)

    def _build_system_prompt(self) -> str:
        """Build the system prompt, including AGENTS.md guidance when present."""
        if os.name == "nt":
            host, shell = "Windows", "cmd.exe (backslash paths, no POSIX flags)"
        else:
            host, shell = sys.platform, "/bin/sh"
        prompt = BASE_SYSTEM_PROMPT.format(
            root=self.tools.project_root, platform=host, shell=shell
        )
        guidance = self.tools.ctx.load_guidance()
        if guidance:
            prompt += f"\nProject guidance (from AGENTS.md):\n\n{guidance}\n"
        return prompt

    def _ensure_system_message(self) -> None:
        """Guarantee the system prompt is the first message and is current."""
        system_message = {"role": "system", "content": self._build_system_prompt()}
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0] = system_message
        else:
            self.messages.insert(0, system_message)

    # ----------------------------------------------------------------- sessions

    def add_message(self, role: str, content: str, **kwargs):
        """Add a message to conversation history."""
        msg = {"role": role, "content": content}
        msg.update(kwargs)
        self.messages.append(msg)

    def _session_payload(self) -> Dict[str, Any]:
        return {
            "messages": self.messages,
            "timestamp": datetime.now().isoformat(),
            "project_root": str(self.tools.project_root),
            "title": self.session_title,
        }

    def save_session(self, name: Optional[str] = None) -> str:
        """Save a named snapshot of the current session."""
        if name is None:
            name = datetime.now().strftime("%Y%m%d_%H%M%S")

        session_file = self.session_dir / f"{name}.json"
        session_file.parent.mkdir(parents=True, exist_ok=True)
        with open(session_file, 'w', encoding='utf-8') as f:
            json.dump(self._session_payload(), f, indent=2)

        return str(session_file)

    @property
    def session_file(self) -> Path:
        """File backing the current session (named after its first message)."""
        return self.session_dir / f"{self.session_name}.json"

    def _start_new_session_name(self) -> None:
        """Pick a fresh, unique session name for a brand new conversation."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = stamp
        counter = 2
        while (self.session_dir / f"{name}.json").exists():
            name = f"{stamp}-{counter}"
            counter += 1
        self._session_stamp = stamp
        self.session_name = name
        self.session_title = ""
        self._named = False

    @staticmethod
    def _title_from(text: str, limit: int = 70) -> str:
        for line in (text or "").splitlines():
            line = line.strip()
            if line:
                return line[:limit]
        return ""

    @staticmethod
    def _slug(text: str, limit: int = 40) -> str:
        slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
        return slug[:limit].rstrip("-") or "session"

    def _first_user_message(self) -> str:
        for message in self.messages:
            if message.get("role") == "user":
                return str(message.get("content") or "")
        return ""

    def _ensure_session_name(self) -> None:
        """Name the session after its first message, once there is one."""
        if self._named:
            return
        title = self.session_title or self._title_from(self._first_user_message())
        if not title:
            return
        self.session_title = title
        base = f"{self._session_stamp}-{self._slug(title)}"
        name = base
        counter = 2
        while name != self.session_name and (self.session_dir / f"{name}.json").exists():
            name = f"{base}-{counter}"
            counter += 1
        self.session_name = name
        self._named = True

    def autosave(self) -> Optional[str]:
        """Persist the transcript so it can be resumed later."""
        if not self.autosave_enabled or len(self.messages) <= 1:
            return None

        self._ensure_session_name()
        path = self.session_file
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".json.tmp")
            with open(temp, 'w', encoding='utf-8') as f:
                json.dump(self._session_payload(), f, indent=2)
            temp.replace(path)
        except OSError as e:
            self.console.print(f"[yellow]warning:[/yellow] could not save session: {e}")
            return None
        return str(path)

    def load_session(self, name: str) -> bool:
        """Load a session and keep writing to it from now on."""
        session_file = self.session_dir / f"{name}.json"
        if not session_file.exists():
            session_file = self.session_dir / name
            if not session_file.exists():
                return False

        try:
            with open(session_file, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False

        self._reset_session_approvals()
        self.messages = session_data.get("messages") or []
        self._ensure_system_message()
        self.session_name = session_file.stem
        self.session_title = (
            session_data.get("title")
            or self._title_from(self._first_user_message())
            or session_file.stem
        )
        self._named = True
        return True

    def latest_session(self) -> Optional[str]:
        """Name of this project's most recent session."""
        sessions = self.list_sessions(project_only=True)
        return sessions[0]["name"] if sessions else None

    def resume_session(self) -> Optional[int]:
        """Load this project's latest session; returns its message count."""
        name = self.latest_session()
        if name is None or not self.load_session(name):
            return None
        return len(self.messages) - 1

    def list_sessions(self, project_only: bool = False) -> List[Dict[str, Any]]:
        """List sessions, newest first, titled by their first message."""
        sessions = []
        root = str(self.tools.project_root)
        for session_file in self.session_dir.glob("*.json"):
            try:
                with open(session_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                messages = data.get("messages") or []
                project = str(data.get("project_root") or "")
                if project_only and project and project != root:
                    continue
                title = data.get("title") or ""
                if not title:
                    title = self._title_from(
                        next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
                    )
                modified = session_file.stat().st_mtime
                sessions.append({
                    "name": session_file.stem,
                    "title": title or session_file.stem,
                    "timestamp": data.get("timestamp") or datetime.fromtimestamp(modified).isoformat(),
                    "modified": modified,
                    "messages": len(messages),
                    "project_root": project,
                })
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(sessions, key=lambda item: item["modified"], reverse=True)

    # -------------------------------------------------------------- compaction

    @staticmethod
    def _estimate_chars(messages: Sequence[Dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            total += len(str(message.get("content") or ""))
            for call in message.get("tool_calls") or []:
                total += len(str(call.get("function", {}).get("arguments", "")))
        return total

    @staticmethod
    def _transcript(history: Sequence[Dict[str, Any]]) -> str:
        blocks = []
        for message in history:
            content = str(message.get("content") or "")
            if message.get("tool_calls"):
                calls = ", ".join(
                    f"{call['function'].get('name')}({call['function'].get('arguments', '')})"
                    for call in message["tool_calls"]
                )
                content = f"{content}\n[tool calls: {calls}]".strip()
            blocks.append(f"{message.get('role', '?').upper()}: {content[:4000]}")
        return "\n\n".join(blocks)[:MAX_TRANSCRIPT_CHARS]

    @staticmethod
    def _compact_split(history: Sequence[Dict[str, Any]], keep_turns: int) -> int:
        """Index where the kept tail starts; always a user boundary."""
        user_positions = [i for i, m in enumerate(history) if m.get("role") == "user"]
        if len(user_positions) <= keep_turns:
            return 0
        return user_positions[-keep_turns]

    def compact(self, keep_turns: int = 2) -> Dict[str, Any]:
        """Replace old turns with a model-written summary, keeping recent turns."""
        history = [m for m in self.messages if m.get("role") != "system"]
        if not history:
            raise ValueError("nothing to compact yet")

        cut = self._compact_split(history, keep_turns)
        older, recent = history[:cut], history[cut:]
        if not older:
            raise ValueError("not enough conversation to compact")

        messages_before = len(self.messages)
        chars_before = self._estimate_chars(self.messages)

        response = self.llm.chat(
            [
                {"role": "system", "content": COMPACT_SYSTEM_PROMPT},
                {"role": "user", "content": self._transcript(older)},
            ],
            stream=False,
        )
        summary = (self.llm.get_response_text(response) or "").strip()
        if not summary:
            raise ValueError("the model returned an empty summary")

        note = {
            "role": "user",
            "content": (
                "[Summary of the earlier conversation, compacted to save context]\n\n"
                f"{summary}\n\n"
                "[End of summary. The messages below are the most recent turns, verbatim.]"
            ),
        }
        self.messages = [note] + recent
        self._ensure_system_message()
        self.autosave()

        return {
            "summary": summary,
            "turns_removed": len(older),
            "messages_before": messages_before,
            "messages_after": len(self.messages),
            "chars_before": chars_before,
            "chars_after": self._estimate_chars(self.messages),
        }

    def _maybe_compact(self) -> None:
        """Compact automatically once the transcript grows past the threshold."""
        threshold = _env_int("LLM_COMPACT_AT_CHARS", DEFAULT_COMPACT_THRESHOLD)
        if threshold <= 0 or self._estimate_chars(self.messages) < threshold:
            return
        try:
            result = self.compact()
        except Exception as e:  # noqa: BLE001 - compaction must never block a turn
            self.ui.print(f"[yellow]warning:[/yellow] context compaction failed: {e}")
            return
        self.ui.print(
            f"[dim]Context compacted automatically "
            f"({result['messages_before']} -> {result['messages_after']} messages)[/dim]"
        )

    # --------------------------------------------------------------- agent loop

    def chat(
        self,
        user_message: str,
        auto_approve: bool = False,
        attachments: Optional[Sequence[Tuple[str, str]]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Send a message, run the agent loop, and autosave the transcript."""
        try:
            return self._chat(
                user_message,
                auto_approve=auto_approve,
                attachments=attachments,
                stream_callback=stream_callback,
            )
        finally:
            # Also runs on Ctrl+C, so an interrupted turn is still recoverable.
            self.autosave()

    def _chat(
        self,
        user_message: str,
        auto_approve: bool = False,
        attachments: Optional[Sequence[Tuple[str, str]]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Run one user turn and the tool loop that follows it."""
        self._ensure_system_message()
        self.add_message("user", self._compose_user_message(user_message, attachments))
        self._maybe_compact()

        for _ in range(self.max_iterations):
            self.ui.status("thinking")

            def on_text(chunk: str) -> None:
                self.ui.text_delta(chunk)
                if stream_callback is not None:
                    stream_callback(chunk)

            try:
                response = self.llm.chat(
                    self.messages,
                    tools=self.tools.get_tool_definitions(),
                    on_text=on_text,
                    on_reasoning=self.ui.reasoning_delta,
                )
            except KeyboardInterrupt:
                self.ui.finish()
                self.ui.print("[dim]Cancelled.[/dim]")
                return "Cancelled."
            except LLMError as e:
                self.ui.finish()
                return f"Error: {e}"
            finally:
                self.ui.stop_live()

            # Non-streamed providers only hand back reasoning with the response.
            get_reasoning = getattr(self.llm, "get_reasoning", None)
            if get_reasoning is not None:
                self.ui.reasoning_delta(get_reasoning(response))

            # Track token usage if available
            if getattr(response, 'usage', None):
                self.total_tokens += getattr(response.usage, 'total_tokens', 0) or 0

            tool_calls = self.llm.get_tool_calls(response)
            response_text = self.llm.get_response_text(response)

            if not tool_calls:
                self.ui.finish()
                if response_text:
                    self.add_message("assistant", response_text)
                return response_text or "Done."

            # Record the assistant turn, including the requested tool calls.
            self.messages.append({
                "role": "assistant",
                # OpenAI-compatible APIs expect null, not "", for tool-call turns.
                "content": response_text or None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": tc["type"],
                        "function": tc["function"],
                    } for tc in tool_calls
                ]
            })

            for tool_call in tool_calls:
                tool_name = tool_call["function"]["name"]
                try:
                    arguments = json.loads(tool_call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    arguments = {}

                if self._needs_approval(tool_name, auto_approve):
                    self.ui.print(f"\n[bold yellow]Tool request:[/bold yellow] {tool_name}")
                    if tool_name in {"run_command", "run_tests"}:
                        preview_args = dict(arguments)
                        if tool_name == "run_tests":
                            preview_args.setdefault("test_command", "pytest")
                        self.ui.print(Text(json.dumps(preview_args), overflow="fold"))
                    else:
                        self.ui.print(f"[dim]Arguments:[/dim] {compact_json(arguments)}")

                    if tool_name == "edit_file" and "content" in arguments:
                        new_content = arguments["content"]
                        self.ui.print(f"\n[bold]Proposed contents of {arguments.get('path')}:[/bold]")
                        preview = new_content[:500]
                        if len(new_content) > 500:
                            preview += "\n... (truncated)"
                        self.ui.print(Syntax(preview, "python", theme="monokai"))

                    try:
                        decision = self._ask_approval(tool_name)
                    except (KeyboardInterrupt, EOFError):
                        self.add_message(
                            "tool",
                            f"Tool {tool_name} was not run: user interrupted the approval prompt.",
                            tool_call_id=tool_call["id"],
                        )
                        self.ui.print("[dim]Cancelled.[/dim]")
                        return "Cancelled."

                    if decision == "remember":
                        self.session_approved.add(tool_name)
                        self.ui.print(f"[dim]{tool_name} allowed for this session.[/dim]")
                    elif decision == "all":
                        self.allow_all_tools = True
                        self.ui.print("[dim]All tools allowed for this session.[/dim]")
                    elif decision == "skip":
                        self.add_message(
                            "tool",
                            f"Tool {tool_name} was not run: the user declined.",
                            tool_call_id=tool_call["id"],
                        )
                        continue

                self.ui.tool_start(tool_name, arguments)
                started = time.monotonic()
                try:
                    result = self.tools.execute_tool(tool_name, arguments)
                    result_str = json.dumps(result, indent=2) if isinstance(result, (dict, list)) else str(result)
                    self.add_message("tool", result_str, tool_call_id=tool_call["id"])
                    self.ui.tool_end(
                        tool_name, True, tool_detail(result), time.monotonic() - started
                    )
                except KeyboardInterrupt:
                    # Interrupting a tool should abort the task, not the session.
                    self.add_message(
                        "tool",
                        f"Tool {tool_name} was cancelled by the user while running.",
                        tool_call_id=tool_call["id"],
                    )
                    self.ui.tool_end(
                        tool_name, False, "cancelled", time.monotonic() - started
                    )
                    return "Cancelled."
                except Exception as e:
                    error_msg = f"Error executing {tool_name}: {e}"
                    self.add_message("tool", error_msg, tool_call_id=tool_call["id"])
                    self.ui.tool_end(
                        tool_name, False, f"{e}", time.monotonic() - started
                    )

        self.ui.finish()
        return "Maximum iterations reached."

    def clear_history(self) -> str:
        """Drop history and start a new session, keeping the system prompt."""
        previous = self.session_name
        self._reset_session_approvals()
        self.messages = []
        self._ensure_system_message()
        self._start_new_session_name()
        return previous

    def get_status(self) -> Dict[str, Any]:
        """Get agent status information."""
        return {
            "messages": len(self.messages),
            "total_tokens": self.total_tokens,
            "project_root": str(self.tools.project_root),
            "model": self.llm.model,
            "has_guidance": bool(self.tools.ctx.load_guidance()),
            "thinking": self.ui.thinking,
            "streaming": bool(getattr(self.llm, "stream", False)),
            "session": self.session_name,
            "session_title": self.session_title,
            "session_file": str(self.session_file),
        }


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default
