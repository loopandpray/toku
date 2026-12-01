"""Tools for file operations, searching, and command execution."""

import asyncio
import locale
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Any, Optional

from .permissions import PathPermissionError
from .context import ContextManager
from .mcp import MCPManager, TOOL_PREFIX


class ToolError(Exception):
    """Raised when a tool execution fails."""
    pass


# Output size limits to prevent context overflow
MAX_COMMAND_OUTPUT = 10 * 1024  # 10 KB total for stdout+stderr
MAX_SEARCH_RESULTS = 50  # Maximum search results to return
MAX_LIST_FILES = 200  # Maximum files to list


class _CommandOutput(asyncio.SubprocessProtocol):
    """Drain both pipes, sharing the prefix budget when both produce output."""

    def __init__(self):
        self.buffers = {1: bytearray(), 2: bytearray()}
        self.received = {1: 0, 2: 0}
        self.closed = asyncio.get_running_loop().create_future()

    def pipe_data_received(self, fd: int, data: bytes) -> None:
        self.received[fd] += len(data)
        current = self.buffers[fd]
        other = self.buffers[2 if fd == 1 else 1]
        # Either stream can borrow the unused part of the other's half.
        capacity = MAX_COMMAND_OUTPUT - min(len(other), MAX_COMMAND_OUTPUT // 2)
        count = min(len(data), capacity - len(current))
        del other[MAX_COMMAND_OUTPUT - len(current) - count:]
        current.extend(memoryview(data)[:count])

    def connection_lost(self, exc) -> None:
        if not self.closed.done():
            if exc is None:
                self.closed.set_result(None)
            else:
                self.closed.set_exception(exc)

    def text(self, fd: int) -> str:
        data = self.buffers[fd]
        if self.received[fd] > len(data):
            marker = b"\n... (truncated)"
            data = data[:max(0, len(data) - len(marker))] + marker[:len(data)]
        text = data.decode(locale.getpreferredencoding(False), errors="replace")
        return text.replace("\r\n", "\n").replace("\r", "\n")


async def _run_command(command: str, cwd: Path, timeout: int) -> Dict[str, Any]:
    loop = asyncio.get_running_loop()
    transport, output = await loop.subprocess_shell(
        _CommandOutput, command, cwd=cwd, stdin=None, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        await asyncio.wait_for(asyncio.shield(output.closed), timeout)
        returncode = transport.get_returncode()
        return {
            "command": command,
            "stdout": output.text(1),
            "stderr": output.text(2),
            "returncode": returncode,
            "success": returncode == 0,
        }
    finally:
        transport.close()
        await output.closed


class Tools:
    """Collection of tools available to the agent."""
    
    def __init__(self, project_root: Optional[Path] = None, mcp_manager: Optional[MCPManager] = None):
        self.project_root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
        self.ctx = ContextManager(self.project_root)
        self.perm = self.ctx.perm
        self.mcp = mcp_manager
        self.ignore_patterns = self.ctx.ignore_patterns
    
    def _should_ignore(self, path: Path) -> bool:
        """Check if a path should be ignored (single source of truth: ContextManager)."""
        return self.ctx.should_ignore(path)
    
    def list_files(self, path: str = ".") -> List[Dict[str, Any]]:
        """List files and directories within the selected project."""
        try:
            target = self.perm.validate_path(path)
            if not target.exists():
                raise ToolError(f"Path does not exist: {path}")
            if not target.is_dir():
                raise ToolError(f"Path is not a directory: {path}")
            
            results = []
            for item in target.iterdir():
                if self._should_ignore(item):
                    continue
                results.append({
                    "name": item.name,
                    "path": str(item.relative_to(self.project_root)),
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else None,
                })
            results.sort(key=lambda x: (x["type"] != "directory", x["name"]))
            if len(results) > MAX_LIST_FILES:
                # Replace the last entry with a truncated marker to keep count at MAX_LIST_FILES
                truncated_count = len(results) - MAX_LIST_FILES + 1
                return results[:MAX_LIST_FILES - 1] + [{
                    "name": f"... ({truncated_count} more entries)",
                    "path": "",
                    "type": "truncated",
                    "size": None,
                }]
            return results
        except Exception as e:
            raise ToolError(f"list_files failed: {e}")
    
    def read_file(self, path: str, max_size: int = 1024 * 1024) -> str:
        """Read text files inside the project root."""
        try:
            target = self.perm.validate_path(path)
            if not target.exists():
                raise ToolError(f"File does not exist: {path}")
            if not target.is_file():
                raise ToolError(f"Path is not a file: {path}")
            
            # Check file size
            if target.stat().st_size > max_size:
                raise ToolError(f"File too large (> {max_size} bytes): {path}")
            
            try:
                with open(target, 'r', encoding='utf-8') as f:
                    content = f.read()
                return content
            except UnicodeError:
                raise ToolError(f"File is not valid UTF-8 text: {path}")
        except ToolError:
            raise
        except Exception as e:
            raise ToolError(f"read_file failed: {e}")
    
    def search_code(self, query: str, path: str = ".") -> List[Dict[str, Any]]:
        """Search project text for matching terms."""
        try:
            target = self.perm.validate_path(path)
            results = []
            
            if target.is_file():
                files_to_search = [target]
            else:
                files_to_search = []
                for root, dirs, files in os.walk(target):
                    # Filter directories
                    dirs[:] = [d for d in dirs if not self._should_ignore(Path(root) / d)]
                    for file in files:
                        file_path = Path(root) / file
                        if not self._should_ignore(file_path):
                            files_to_search.append(file_path)
                            if len(files_to_search) > 1000:
                                break
                    if len(files_to_search) > 1000:
                        break
            
            for file_path in files_to_search:
                if len(results) >= MAX_SEARCH_RESULTS:
                    break
                try:
                    resolved = self.perm.validate_path(file_path)
                    if resolved.stat().st_size > 1024 * 1024:
                        continue
                    with resolved.open(encoding='utf-8') as f:
                        for i, line in enumerate(f, 1):
                            if query.lower() in line.lower():
                                results.append({
                                    "file": str(file_path.relative_to(self.project_root)),
                                    "line": i,
                                    "content": line.rstrip(),
                                })
                                if len(results) >= MAX_SEARCH_RESULTS:
                                    break
                except (UnicodeError, OSError, PathPermissionError):
                    continue
            
            # Add truncation indicator if we hit the limit
            if len(results) == MAX_SEARCH_RESULTS:
                results.append({
                    "file": "... (truncated)",
                    "line": 0,
                    "content": f"Only first {MAX_SEARCH_RESULTS} results shown",
                })
            
            return results
        except Exception as e:
            raise ToolError(f"search_code failed: {e}")
    
    def find_symbols(self, query: str, path: str = ".", max_results: int = 30) -> List[Dict[str, Any]]:
        """Find function/class/method definitions matching a query."""
        try:
            return self.ctx.find_symbols(query, path, max_results)
        except Exception as e:
            raise ToolError(f"find_symbols failed: {e}")
    
    def get_context(self, files: List[str], max_chars: int = 50000) -> str:
        """Get content from specific files as context."""
        try:
            return self.ctx.get_context_window(files, max_chars)
        except Exception as e:
            raise ToolError(f"get_context failed: {e}")
    
    def get_project_info(self) -> Dict[str, Any]:
        """Get project summary and information."""
        try:
            return self.ctx.get_project_summary()
        except Exception as e:
            raise ToolError(f"get_project_info failed: {e}")
    
    def find_relevant_files(self, query: str, max_files: int = 10) -> List[str]:
        """Find files relevant to a query."""
        try:
            return self.ctx.find_relevant_files(query, max_files)
        except Exception as e:
            raise ToolError(f"find_relevant_files failed: {e}")
    
    def edit_file(self, path: str, content: str, create_backup: bool = True) -> Dict[str, Any]:
        """Replace the complete contents of a file."""
        try:
            target = self.perm.validate_path(path)
            
            # Create backup if file exists
            backup_path = None
            if target.exists() and create_backup:
                backup_path = self.perm.validate_path(target.with_suffix(target.suffix + '.bak'))
                if backup_path.is_dir():
                    raise ToolError(f"Backup destination is a directory: {backup_path}")
                import shutil
                shutil.copy2(target, backup_path)
            
            # Create parent directories if needed
            target.parent.mkdir(parents=True, exist_ok=True)
            
            with open(target, 'w', encoding='utf-8') as f:
                f.write(content)
            
            return {
                "path": str(target.relative_to(self.project_root)),
                "success": True,
                "backup": str(backup_path.relative_to(self.project_root)) if backup_path and backup_path.exists() else None,
            }
        except Exception as e:
            raise ToolError(f"edit_file failed: {e}")
    
    def run_command(self, command: str, timeout: int = 60) -> Dict[str, Any]:
        """Run a shell command."""
        try:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(_run_command(command, self.project_root, timeout))
            # Synchronous callers embedded in an async host need a separate loop.
            with ThreadPoolExecutor(max_workers=1) as worker:
                return worker.submit(asyncio.run, _run_command(command, self.project_root, timeout)).result()
        except TimeoutError:
            raise ToolError(f"Command timed out after {timeout} seconds: {command}")
        except Exception as e:
            raise ToolError(f"run_command failed: {e}")
    
    def run_tests(self, test_command: str = "pytest", timeout: int = 300) -> Dict[str, Any]:
        """Run tests and capture results."""
        return self.run_command(test_command, timeout)
    
    def _mcp_tool_definitions(self) -> List[Dict[str, Any]]:
        """Tool definitions contributed by connected MCP servers."""
        if self.mcp is None:
            return []
        self.mcp.start_all()
        definitions = []
        for tool in self.mcp.tools():
            definitions.append({
                "type": "function",
                "function": {
                    "name": tool.full_name,
                    "description": f"[MCP {tool.server}] {tool.description}".strip(),
                    "parameters": tool.input_schema or {"type": "object", "properties": {}},
                },
            })
        return definitions

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Get OpenAI function/tool definitions for all tools."""
        return self._local_tool_definitions() + self._mcp_tool_definitions()

    def _local_tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List files and directories in a path within the project",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Directory path to list (default is current directory)",
                                "default": "."
                            }
                        },
                        "required": []
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read the contents of a text file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Path to the file to read"
                            },
                            "max_size": {
                                "type": "integer",
                                "description": "Maximum file size in bytes (default 1048576)",
                                "default": 1048576
                            }
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_code",
                    "description": "Search for text in the codebase",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Text to search for"
                            },
                            "path": {
                                "type": "string",
                                "description": "Directory to search in (default is project root)",
                                "default": "."
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "find_symbols",
                    "description": "Find function, class, or method definitions matching a query",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Symbol name to search for"
                            },
                            "path": {
                                "type": "string",
                                "description": "Directory to search in (default is project root)",
                                "default": "."
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Maximum number of results (default 30)",
                                "default": 30
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_context",
                    "description": "Get file contents for context (useful for multiple files)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "files": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of file paths to read"
                            },
                            "max_chars": {
                                "type": "integer",
                                "description": "Maximum characters to return (default 50000)",
                                "default": 50000
                            }
                        },
                        "required": ["files"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "find_relevant_files",
                    "description": "Find files relevant to a query using path and name matching",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Query to find relevant files"
                            },
                            "max_files": {
                                "type": "integer",
                                "description": "Maximum number of files (default 10)",
                                "default": 10
                            }
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_project_info",
                    "description": "Get project summary and information",
                    "parameters": {
                        "type": "object",
                        "properties": {}
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace the entire contents of a file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Path to the file to edit"
                            },
                            "content": {
                                "type": "string",
                                "description": "New content for the file"
                            }
                        },
                        "required": ["path", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Run a shell command in the project directory",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {
                                "type": "string",
                                "description": "Command to run"
                            },
                            "timeout": {
                                "type": "integer",
                                "description": "Timeout in seconds (default 60)",
                                "default": 60
                            }
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_tests",
                    "description": "Run project tests (defaults to pytest)",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "test_command": {
                                "type": "string",
                                "description": "Test command to run (default: pytest)",
                                "default": "pytest"
                            },
                            "timeout": {
                                "type": "integer",
                                "description": "Timeout in seconds (default 300)",
                                "default": 300
                            }
                        },
                        "required": []
                    }
                }
            }
        ]
    
    def execute_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Execute a tool by name."""
        if tool_name.startswith(TOOL_PREFIX):
            if self.mcp is None:
                raise ToolError(f"MCP is not configured; cannot run {tool_name}")
            try:
                return self.mcp.call(tool_name, arguments)
            except Exception as e:
                raise ToolError(f"{tool_name} failed: {e}")
        if tool_name == "list_files":
            return self.list_files(arguments.get("path", "."))
        elif tool_name == "read_file":
            return self.read_file(arguments["path"])
        elif tool_name == "search_code":
            return self.search_code(arguments["query"], arguments.get("path", "."))
        elif tool_name == "find_symbols":
            return self.find_symbols(
                arguments["query"],
                arguments.get("path", "."),
                arguments.get("max_results", 30)
            )
        elif tool_name == "get_context":
            return self.get_context(
                arguments["files"],
                arguments.get("max_chars", 50000)
            )
        elif tool_name == "find_relevant_files":
            return self.find_relevant_files(
                arguments["query"],
                arguments.get("max_files", 10)
            )
        elif tool_name == "get_project_info":
            return self.get_project_info()
        elif tool_name == "edit_file":
            return self.edit_file(arguments["path"], arguments["content"])
        elif tool_name == "run_command":
            return self.run_command(arguments["command"], arguments.get("timeout", 60))
        elif tool_name == "run_tests":
            return self.run_tests(arguments.get("test_command", "pytest"), arguments.get("timeout", 300))
        else:
            raise ToolError(f"Unknown tool: {tool_name}")
