"""Agent core - conversation state and tool-use loop."""

import json
import sys
from pathlib import Path
from typing import Callable, List, Dict, Any, Optional, Sequence, Tuple
from datetime import datetime

from rich.console import Console
from rich.prompt import Prompt
from rich.syntax import Syntax

from .llm import LLMClient, LLMError
from .mcp import MCPManager
from .tools import Tools

BASE_SYSTEM_PROMPT = """You are Toku, a terminal-based coding agent working inside a user's project.

Working rules:
- The project root is {root}. All paths you pass to tools are relative to it; never try to read or write outside it.
- Inspect before you act: list or search the project, then read the files you intend to change.
- `edit_file` replaces the entire file, so always write the complete new contents, never a fragment or a diff.
- Every edit and every shell command requires user approval. If the user declines, adapt or ask instead of retrying.
- Prefer the project's own tests or build commands to verify changes, and report the real result - if something failed or you could not verify it, say so plainly.
- Be concise. Explain what you changed and why, not a transcript of every tool call.
- Never print, request, or copy secrets such as API keys, tokens, or private keys.
"""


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

    def __init__(self, project_root: Optional[str] = None, approve_reads: bool = False):
        self.llm = LLMClient(stream=True)
        root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
        self.mcp = MCPManager.from_config(root)
        self.tools = Tools(root, mcp_manager=self.mcp)
        self.approve_reads = approve_reads
        self.console = Console()
        self.messages: List[Dict[str, Any]] = []
        self.max_iterations = 10
        self.session_dir = Path.home() / '.toku' / 'sessions'
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.total_tokens = 0
        self.total_cost = 0.0
        # Tools approved for the rest of this session via the approval menu.
        self.session_approved: set[str] = set()
        self.allow_all_tools = False
        self._ensure_system_message()

    # ---------------------------------------------------------------- approvals

    def _ask_approval(self, tool_name: str) -> str:
        """Select an approval from a list; returns run, remember, all or skip."""
        options: List[Tuple[str, str]] = [
            ("run", "Yes, run it now"),
            ("remember", f"Yes, allow {tool_name} for this session"),
            ("all", "Yes, allow all tools for this session"),
            ("skip", "No, skip it"),
        ]

        # Arrow-key selector when we have a real terminal.
        if sys.stdin.isatty():
            try:
                from prompt_toolkit.shortcuts import radiolist_dialog

                selected = radiolist_dialog(
                    title=f"Approve {tool_name}?",
                    text="Up/Down to choose, Enter to confirm, Ctrl+C to skip.",
                    values=options,
                ).run()
                return selected or "skip"
            except (KeyboardInterrupt, EOFError):
                raise
            except Exception:
                pass  # fall through to the numbered prompt

        # Fallback for piped input, dumb terminals and tests.
        self.console.print(f"\n[bold]Approve [cyan]{tool_name}[/cyan]?[/bold]")
        for index, (_, label) in enumerate(options, start=1):
            self.console.print(f"  [bold]{index}[/bold]  {label}")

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
        prompt = BASE_SYSTEM_PROMPT.format(root=self.tools.project_root)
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

    def save_session(self, name: Optional[str] = None) -> str:
        """Save current session to disk."""
        if name is None:
            name = datetime.now().strftime("%Y%m%d_%H%M%S")

        session_file = self.session_dir / f"{name}.json"
        session_data = {
            "messages": self.messages,
            "timestamp": datetime.now().isoformat(),
            "project_root": str(self.tools.project_root),
        }

        with open(session_file, 'w') as f:
            json.dump(session_data, f, indent=2)

        return str(session_file)

    def load_session(self, name: str) -> bool:
        """Load a session from disk."""
        session_file = self.session_dir / f"{name}.json"
        if not session_file.exists():
            # Try without extension
            session_file = self.session_dir / name
            if not session_file.exists():
                return False

        try:
            with open(session_file, 'r') as f:
                session_data = json.load(f)
            self.messages = session_data.get("messages", [])
            self._ensure_system_message()
            return True
        except Exception:
            return False

    def list_sessions(self) -> List[Dict[str, Any]]:
        """List saved sessions."""
        sessions = []
        for session_file in self.session_dir.glob("*.json"):
            try:
                with open(session_file, 'r') as f:
                    data = json.load(f)
                sessions.append({
                    "name": session_file.stem,
                    "timestamp": data.get("timestamp", ""),
                    "messages": len(data.get("messages", [])),
                })
            except Exception:
                continue
        return sorted(sessions, key=lambda x: x["timestamp"], reverse=True)

    # --------------------------------------------------------------- agent loop

    def chat(
        self,
        user_message: str,
        auto_approve: bool = False,
        attachments: Optional[Sequence[Tuple[str, str]]] = None,
        stream_callback: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Send user message and run agent loop with tool use."""
        self._ensure_system_message()
        self.add_message("user", self._compose_user_message(user_message, attachments))

        for _ in range(self.max_iterations):
            self.console.print("[dim]waiting for model...[/dim]")
            try:
                response = self.llm.chat(
                    self.messages,
                    tools=self.tools.get_tool_definitions(),
                    on_text=stream_callback,
                )
            except KeyboardInterrupt:
                self.console.print("[dim]Request cancelled.[/dim]")
                return "Cancelled."
            except LLMError as e:
                return f"Error: {e}"

            # Track token usage if available
            if getattr(response, 'usage', None):
                self.total_tokens += getattr(response.usage, 'total_tokens', 0) or 0

            tool_calls = self.llm.get_tool_calls(response)
            response_text = self.llm.get_response_text(response)

            if not tool_calls:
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
                    self.console.print(f"\n[bold yellow]Tool request:[/bold yellow] {tool_name}")
                    self.console.print(f"[dim]Arguments:[/dim] {json.dumps(arguments, indent=2)}")

                    if tool_name == "edit_file" and "content" in arguments:
                        new_content = arguments["content"]
                        self.console.print(f"\n[bold]Proposed contents of {arguments.get('path')}:[/bold]")
                        preview = new_content[:500]
                        if len(new_content) > 500:
                            preview += "\n... (truncated)"
                        self.console.print(Syntax(preview, "python", theme="monokai"))

                    try:
                        decision = self._ask_approval(tool_name)
                    except (KeyboardInterrupt, EOFError):
                        self.add_message(
                            "tool",
                            f"Tool {tool_name} was not run: user interrupted the approval prompt.",
                            tool_call_id=tool_call["id"],
                        )
                        self.console.print("[dim]Cancelled.[/dim]")
                        return "Cancelled."

                    if decision == "remember":
                        self.session_approved.add(tool_name)
                        self.console.print(f"[dim]{tool_name} allowed for this session.[/dim]")
                    elif decision == "all":
                        self.allow_all_tools = True
                        self.console.print("[dim]All tools allowed for this session.[/dim]")
                    elif decision == "skip":
                        self.add_message(
                            "tool",
                            f"Tool {tool_name} was not run: the user declined.",
                            tool_call_id=tool_call["id"],
                        )
                        continue

                try:
                    self.console.print(f"[dim]Executing {tool_name}...[/dim]")
                    result = self.tools.execute_tool(tool_name, arguments)
                    result_str = json.dumps(result, indent=2) if isinstance(result, (dict, list)) else str(result)
                    self.add_message("tool", result_str, tool_call_id=tool_call["id"])
                    self.console.print(f"[green]ok[/green] {tool_name}")
                except KeyboardInterrupt:
                    # Interrupting a tool should abort the task, not the session.
                    self.add_message(
                        "tool",
                        f"Tool {tool_name} was cancelled by the user while running.",
                        tool_call_id=tool_call["id"],
                    )
                    self.console.print("[dim]Tool cancelled.[/dim]")
                    return "Cancelled."
                except Exception as e:
                    error_msg = f"Error executing {tool_name}: {e}"
                    self.add_message("tool", error_msg, tool_call_id=tool_call["id"])
                    self.console.print(f"[red]error[/red] {error_msg}")

        return "Maximum iterations reached."

    def clear_history(self):
        """Clear conversation history but keep the system prompt."""
        self.messages = []
        self._ensure_system_message()

    def get_status(self) -> Dict[str, Any]:
        """Get agent status information."""
        return {
            "messages": len(self.messages),
            "total_tokens": self.total_tokens,
            "project_root": str(self.tools.project_root),
            "model": self.llm.model,
            "has_guidance": bool(self.tools.ctx.load_guidance()),
        }
