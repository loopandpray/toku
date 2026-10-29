"""Tests for the MCP client and its integration with Tools."""

import json
import sys

import pytest

from toku.mcp import MCPClient, MCPError, MCPManager, load_configs
from toku.tools import Tools

FAKE_SERVER = '''
import json, sys

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        continue
    if msg.get("id") is None:
        continue
    method = msg.get("method")
    if method == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "echo", "description": "Echo text",
                             "inputSchema": {"type": "object",
                                             "properties": {"text": {"type": "string"}},
                                             "required": ["text"]}}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": msg["params"]["arguments"].get("text", "")}]}
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
'''


@pytest.fixture
def fake_server(tmp_path):
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    return str(script)


@pytest.fixture
def project_with_mcp(tmp_path, fake_server):
    config_dir = tmp_path / ".toku"
    config_dir.mkdir()
    (config_dir / "mcp.json").write_text(
        json.dumps({
            "mcpServers": {
                "fake": {"command": sys.executable, "args": [fake_server]}
            }
        }),
        encoding="utf-8",
    )
    return tmp_path


def test_config_loading(project_with_mcp, fake_server):
    configs = load_configs(project_with_mcp)
    assert "fake" in configs
    assert configs["fake"].command == sys.executable
    assert configs["fake"].args == [fake_server]


def test_client_handshake_and_tool_call(fake_server):
    client = MCPClient("fake", sys.executable, [fake_server], timeout=20)
    try:
        client.start()
        tools = client.list_tools()
        assert [t.name for t in tools] == ["echo"]
        assert tools[0].full_name == "mcp__fake__echo"
        result = client.call_tool("echo", {"text": "hello mcp"})
        assert result["content"][0]["text"] == "hello mcp"
    finally:
        client.close()


def test_manager_renders_text(project_with_mcp):
    manager = MCPManager.from_config(project_with_mcp)
    manager.start_all()
    try:
        assert "fake" in manager.clients
        assert manager.call("mcp__fake__echo", {"text": "rendered"}) == "rendered"
    finally:
        manager.close_all()


def test_manager_reports_start_failure(tmp_path):
    (tmp_path / ".toku").mkdir()
    (tmp_path / ".toku" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"broken": {"command": "definitely-not-a-real-command-xyz"}}}),
        encoding="utf-8",
    )
    manager = MCPManager.from_config(tmp_path)
    manager.start_all()
    assert "broken" in manager.errors
    assert manager.tools() == []


def test_bad_tool_name_raises(project_with_mcp):
    manager = MCPManager.from_config(project_with_mcp)
    manager.start_all()
    try:
        with pytest.raises(MCPError):
            manager.call("mcp__missing__tool", {})
        with pytest.raises(MCPError):
            manager.call("read_file", {})
    finally:
        manager.close_all()


def test_tools_expose_and_run_mcp_tools(project_with_mcp):
    manager = MCPManager.from_config(project_with_mcp)
    tools = Tools(project_with_mcp, mcp_manager=manager)
    try:
        names = [d["function"]["name"] for d in tools.get_tool_definitions()]
        assert "mcp__fake__echo" in names
        assert "read_file" in names

        definition = next(d for d in tools.get_tool_definitions()
                          if d["function"]["name"] == "mcp__fake__echo")
        assert definition["function"]["parameters"]["required"] == ["text"]

        assert tools.execute_tool("mcp__fake__echo", {"text": "via tools"}) == "via tools"
    finally:
        manager.close_all()
