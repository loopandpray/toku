"""Minimal Model Context Protocol (MCP) client.

Speaks newline-delimited JSON-RPC 2.0 over a subprocess' stdin/stdout, which is
the MCP stdio transport. Only what Toku needs is implemented: initialize,
tools/list and tools/call.

Server configuration is read from ``~/.toku/mcp.json`` and
``<project>/.toku/mcp.json`` (the project file wins on name clashes):

    {
      "mcpServers": {
        "filesystem": {
          "command": "npx",
          "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
        }
      }
    }
"""

import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import __version__

PROTOCOL_VERSION = "2024-11-05"
TOOL_PREFIX = "mcp__"


class MCPError(Exception):
    """Raised when an MCP server fails to start or returns an error."""
    pass


@dataclass
class MCPTool:
    server: str
    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )

    @property
    def full_name(self) -> str:
        return f"{TOOL_PREFIX}{self.server}__{self.name}"


@dataclass
class MCPServerConfig:
    name: str
    command: str
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    project_defined: bool = False


def config_paths(project_root: Path) -> List[Path]:
    return [
        Path.home() / ".toku" / "mcp.json",
        Path(project_root) / ".toku" / "mcp.json",
    ]


def load_configs(project_root: Path) -> Dict[str, MCPServerConfig]:
    """Load MCP server definitions, with project config overriding user config."""
    configs: Dict[str, MCPServerConfig] = {}
    user_path, project_path = config_paths(project_root)
    for path in (user_path, project_path):
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for name, spec in (data.get("mcpServers") or {}).items():
            if not isinstance(spec, dict) or "command" not in spec:
                continue
            configs[name] = MCPServerConfig(
                name=name,
                command=spec["command"],
                args=[str(a) for a in spec.get("args", [])],
                env={str(k): str(v) for k, v in (spec.get("env") or {}).items()},
                project_defined=path == project_path,
            )
    return configs


class MCPClient:
    """One MCP server process."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ):
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.env = env or {}
        self.timeout = timeout
        self.tools: List[MCPTool] = []
        self.stderr_lines: List[str] = []
        self._proc: Optional[subprocess.Popen] = None
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._next_id = 0

    # -------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self._proc is not None:
            return

        env = os.environ.copy()
        env.update({k: str(v) for k, v in self.env.items()})

        try:
            self._proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
        except (OSError, ValueError) as e:
            raise MCPError(f"MCP server '{self.name}' could not start: {e}") from e

        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self._initialize()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if line:
                self._queue.put(line)
        self._queue.put(None)  # EOF marker

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            self.stderr_lines.append(line.rstrip())
            del self.stderr_lines[:-50]

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

    # ---------------------------------------------------------------- protocol

    def _send(self, payload: Dict[str, Any]) -> None:
        if self._proc is None or self._proc.poll() is not None:
            raise MCPError(f"MCP server '{self.name}' is not running")
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise MCPError(f"MCP server '{self.name}' write failed: {e}") from e

    def _request(
        self, method: str, params: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        self._send({
            "jsonrpc": "2.0",
            "id": request_id,
            "method": method,
            "params": params or {},
        })

        deadline = time.monotonic() + (timeout or self.timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MCPError(
                    f"MCP server '{self.name}' timed out after {timeout or self.timeout:.0f}s on {method}"
                )
            try:
                raw = self._queue.get(timeout=remaining)
            except queue.Empty:
                raise MCPError(
                    f"MCP server '{self.name}' timed out after {timeout or self.timeout:.0f}s on {method}"
                )
            if raw is None:
                detail = self.stderr_lines[-1] if self.stderr_lines else "no stderr output"
                raise MCPError(f"MCP server '{self.name}' exited unexpectedly ({detail})")

            try:
                message = json.loads(raw)
            except json.JSONDecodeError:
                continue  # servers may log to stdout; ignore non-JSON lines

            if message.get("id") != request_id:
                continue  # notification or a response we are not waiting for
            if "error" in message:
                error = message["error"]
                raise MCPError(
                    f"MCP server '{self.name}' error on {method}: "
                    f"{error.get('message', error) if isinstance(error, dict) else error}"
                )
            return message.get("result") or {}

    def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _initialize(self) -> None:
        self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "toku", "version": __version__},
        })
        self._notify("notifications/initialized")

    # ------------------------------------------------------------------- tools

    def list_tools(self) -> List[MCPTool]:
        result = self._request("tools/list")
        self.tools = [
            MCPTool(
                server=self.name,
                name=tool["name"],
                description=tool.get("description", "") or "",
                input_schema=tool.get("inputSchema") or {"type": "object", "properties": {}},
            )
            for tool in result.get("tools", [])
            if isinstance(tool, dict) and "name" in tool
        ]
        return self.tools

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        return self._request("tools/call", {"name": name, "arguments": arguments})


class MCPManager:
    """Owns the configured MCP servers and their tool catalogs."""

    def __init__(self, configs: Dict[str, MCPServerConfig], *,
                 approve_start: Optional[Callable[[MCPServerConfig], bool]] = None,
                 project_root: Optional[Path] = None):
        self.configs = configs
        self.approve_start = approve_start
        self.project_root = project_root
        self.clients: Dict[str, MCPClient] = {}
        self.errors: Dict[str, str] = {}

    @classmethod
    def from_config(cls, project_root: Path, *,
                    approve_start: Optional[Callable[[MCPServerConfig], bool]] = None) -> "MCPManager":
        root = Path(project_root).resolve()
        return cls(load_configs(root), approve_start=approve_start, project_root=root)

    @property
    def configured(self) -> List[str]:
        return sorted(self.configs)

    def start_all(self) -> None:
        """Start every configured server that is not running yet."""
        for name, config in self.configs.items():
            if name in self.clients or name in self.errors:
                continue
            if config.project_defined and not (self.approve_start and self.approve_start(config)):
                self.errors[name] = "Startup was not approved"
                continue
            client = MCPClient(name, config.command, config.args, config.env)
            try:
                client.start()
                client.list_tools()
                self.clients[name] = client
            except MCPError as e:
                self.errors[name] = str(e)
                client.close()
            except Exception as e:  # defensive: a bad server must not kill the session
                self.errors[name] = f"{type(e).__name__}: {e}"
                client.close()

    def reset(self) -> None:
        self.close_all()
        self.errors.clear()
        if self.project_root is not None:
            self.configs = load_configs(self.project_root)

    def restart(self) -> None:
        self.reset()
        self.start_all()

    def close_all(self) -> None:
        for client in self.clients.values():
            client.close()
        self.clients.clear()

    def tools(self) -> List[MCPTool]:
        return [tool for client in self.clients.values() for tool in client.tools]

    def call(self, full_name: str, arguments: Dict[str, Any]) -> Any:
        if not full_name.startswith(TOOL_PREFIX):
            raise MCPError(f"Not an MCP tool: {full_name}")
        try:
            server, tool_name = full_name[len(TOOL_PREFIX):].split("__", 1)
        except ValueError:
            raise MCPError(f"Malformed MCP tool name: {full_name}")

        client = self.clients.get(server)
        if client is None:
            raise MCPError(f"MCP server '{server}' is not connected")

        result = client.call_tool(tool_name, arguments)
        return self._render(result)

    @staticmethod
    def _render(result: Any) -> Any:
        """Flatten MCP content blocks into text, keeping non-text parts."""
        if not isinstance(result, dict) or "content" not in result:
            return result

        parts: List[str] = []
        for block in result.get("content") or []:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            else:
                parts.append(json.dumps(block, ensure_ascii=False))

        text = "\n".join(parts) if parts else json.dumps(result, ensure_ascii=False)
        if result.get("isError"):
            raise MCPError(text)
        return text
