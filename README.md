# Toku

A terminal-based AI coding agent: it inspects your project, reads and edits files, runs commands and tests, and iterates on the results.

## Setup

1. Create a virtual environment:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Unix
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -e .
```

3. Configure environment variables in `.env` (see `.env.example`):

```dotenv
LLM_API_KEY=your_api_key
LLM_BASE_URL=https://your-provider.example/v1
LLM_MODEL=your-tool-capable-model
```

The model must support tool/function calling. Responses stream token by token, and `Ctrl+C` cancels the in-flight request immediately.

Optional tuning:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_TIMEOUT` | `60` | Seconds before a request attempt is abandoned |
| `LLM_MAX_RETRIES` | `2` | Retries for timeouts, connection errors, 5xx and 429 |
| `LLM_STREAM` | `1` | Set to `0` if your provider rejects `stream=true` |

## Usage

Start the agent in the current directory:

```bash
toku
```

Options:

| Option | Description |
|---|---|
| `-p`, `--project PATH` | Project root (defaults to the current directory) |
| `--auto-approve` | Run tools without asking first — dangerous, use only in a throwaway checkout |
| `-l`, `--load NAME` | Resume a saved session |
| `--ask-reads` | Ask before read-only tools too |
| `--help` | Show help |

In-session commands:

| Command | Action |
|---|---|
| `/help` | Show available commands |
| `/clear` | Clear conversation history |
| `/diff` | Show `git diff` of uncommitted changes |
| `/save [name]` | Save the current session |
| `/sessions` | List saved sessions |
| `/status` | Show model, message count, tokens, project root and MCP servers |
| `/mcp` | List configured MCP servers and their tools (`/mcp restart` reconnects) |
| `exit`, `quit` | Leave the session |

Sessions are stored under `~/.toku/sessions`, and input history under `~/.toku/history`.

### Completion and file tagging

- Typing `/` opens the command menu immediately (and `@` opens the file menu); `Tab` completes too.
- `@path/to/file` attaches that file's contents to your message, so you do not spend turns on reads:

```
You: explain the retry logic @src/toku/llm.py
```

  Attachments are read through the same project-root check as the tools, so paths outside the project are rejected.

## MCP servers

Toku can connect to MCP servers over stdio and exposes their tools to the model as `mcp__<server>__<tool>`. Add servers to `<project>/.toku/mcp.json` (or `~/.toku/mcp.json` for all projects):

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
    }
  }
}
```

Servers start on first use; `/mcp` shows connection status, tool counts and any startup error, and `/mcp restart` reconnects after you edit the config. MCP tool calls require approval like any other mutating tool.

## Safety

- File tools refuse paths that resolve outside the project root, including symlinks.
- Every edit and command asks for approval unless `--auto-approve` is passed.
- `edit_file` writes a `.bak` backup next to the file it replaces.
- Run the agent on a clean Git tree so changes can be reviewed (`/diff`) and reverted.
- `.gitignore` patterns and hidden files are excluded from file discovery and search.

Project guidance is read from `AGENTS.md` (or `CLAUDE.md`) in the project root and added to the system prompt.

Approval model:

- Read-only tools (`list_files`, `read_file`, `search_code`, `find_symbols`, `get_context`, `find_relevant_files`, `get_project_info`) run without asking.
- Anything that can change the machine (`edit_file`, `run_command`, `run_tests`, MCP tools) opens a selection list — arrow keys to move, Enter to confirm:

```
Approve edit_file?
 > Yes, run it now
   Yes, allow edit_file for this session
   Yes, allow all tools for this session
   No, skip it
```

  The last two options last until the session ends; "run it now" re-prompts next time. When input is piped (no terminal), the same choices appear as a numbered prompt.
- `--ask-reads` restores a prompt for read-only tools; `--auto-approve` removes all prompts.

## Using Toku on other projects

`pip install -e .` (what the setup above does) installs the `toku` command for the Python it was run with, so it is already available in any directory - `cd` into a repo and run `toku`, or point it at one:

```bash
toku --project C:/path/to/repo
```

For a cleaner, isolated install that does not depend on this checkout, use [pipx](https://pipx.pypa.io/):

```bash
pipx install .
```

Or build a wheel you can install anywhere:

```bash
python -m pip install build
python -m build --wheel
pip install dist/toku-0.1.0-py3-none-any.whl
```

A wheel or pipx install copies the package, so later edits to this checkout will not affect the installed command until you reinstall. The editable install does track your edits.

Configuration is per user: `toku` loads `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` from the environment or from a `.env` in the current directory.

## Development

Run the tests:

```bash
pytest
```
