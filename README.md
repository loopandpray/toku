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

| Variable               | Default | Meaning                                                                                       |
| ---------------------- | ------- | --------------------------------------------------------------------------------------------- |
| `LLM_TIMEOUT`          | `300`   | Seconds of silence before a request attempt is abandoned (raise it for slow reasoning models) |
| `LLM_MAX_RETRIES`      | `2`     | Retries for timeouts, connection errors, 5xx and 429                                          |
| `LLM_STREAM`           | `1`     | Set to `0` if your provider rejects `stream=true`                                             |
| `LLM_REASONING_EFFORT` | unset   | Sent as `reasoning_effort` when set (`low`/`medium`/`high`), for providers that support it    |
| `TOKU_THINKING`        | `1`     | Set to `0` to hide streamed model reasoning by default                                        |

## Usage

Start the agent in the current directory:

```bash
toku
```

Options:

| Option                 | Description                                                                  |
| ---------------------- | ---------------------------------------------------------------------------- |
| `-p`, `--project PATH` | Project root (defaults to the current directory)                             |
| `--auto-approve`       | Run tools without asking first — dangerous, use only in a throwaway checkout |
| `-l`, `--load NAME`    | Resume a specific saved session                                              |
| `-c`, `--continue`     | Resume this project's most recent session                                    |
| `--history`            | Pick a previous session from a list                                          |
| `--ask-reads`          | Ask before read-only tools too                                               |
| `--no-thinking`        | Hide streamed model reasoning                                                |
| `--help`               | Show help                                                                    |

In-session commands:

| Command            | Action                                                                           |
| ------------------ | -------------------------------------------------------------------------------- |
| `/help`            | Show available commands                                                          |
| `/clear`           | Clear conversation history                                                       |
| `/diff`            | Show `git diff` of uncommitted changes                                           |
| `/save [name]`     | Save the current session                                                         |
| `/sessions`        | List saved sessions with their titles                                            |
| `/history`         | Pick a previous session to load, then show its messages                          |
| `/status`          | Show model, message count, tokens, project root, streaming state and MCP servers |
| `/think [on\|off]` | Toggle display of the model's streamed reasoning                                 |
| `/compact`         | Summarize older turns and keep only recent ones                                  |
| `/mcp`             | List configured MCP servers and their tools (`/mcp restart` reconnects)          |
| `exit`, `quit`     | Leave the session                                                                |

### Sessions

Every run starts a **new** session, so plain `toku` never drops you into old context by surprise. The transcript is saved automatically after every turn — including cancelled turns — under `~/.toku/sessions/`.

Sessions are named after their first message, so history is readable rather than a pile of timestamps:

```
20261030_142501-add-a-solar-landing-page.json
20261030_130210-fix-the-login-redirect-bug.json
```

To pick a conversation back up:

- `toku -c` / `--continue` resumes this project's most recent session.
- `toku --history` shows this project's sessions (title, size, last used) and loads the one you pick.
- `/history` does the same from inside a session; `/sessions` just lists them.
- `-l/--load NAME` opens a specific session by name.

Whenever a session is restored, Toku prints which session it is and replays the stored user and assistant messages, so you can see exactly where the conversation stands. `/status` shows the active session title and file, and the bottom status bar shows the session title.

- `/clear` starts a new session; the old transcript stays on disk as history.
- `/save [name]` creates an extra named snapshot; input history lives in `~/.toku/history`.

Writes go to a temporary file and are then renamed, so a crash mid-write cannot corrupt the transcript. Set `TOKU_AUTOSAVE=0` in the environment to disable saving.

### Context compaction

Long sessions grow past the model's context window. `/compact` asks the model for a handoff summary of the older turns, keeps the two most recent turns verbatim, and replaces the rest with that summary — valid tool-call pairs are preserved because the kept tail always starts at a user message.

Compaction also runs automatically before a turn when the transcript passes `LLM_COMPACT_AT_CHARS` characters (default `240000`, roughly 60k tokens). Set it to `0` to disable, or run `/compact` yourself at any time.

### Reasoning and streaming

When the provider sends reasoning tokens (`reasoning_content` or `reasoning` deltas), Toku streams them under a dim `✻ thinking` line and collapses the block to `✻ thought for N.Ns` when the answer starts. Answers themselves stream as formatted Markdown: finished paragraphs and code blocks are printed once to the scrollback while only the unfinished block is redrawn, so nothing is duplicated and long answers never look frozen.

Reasoning display is off-by-default only if you ask for it: toggle it in a session with `/think`, start with `--no-thinking`, or set `TOKU_THINKING=0`. The bottom status line always shows the current `think on|off` state.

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

Servers configured in `~/.toku/mcp.json` start on first use. Before launching a project-defined server, Toku shows its executable, arguments and environment override names and asks for confirmation. This also applies to project overrides of user-defined servers and runs with `--auto-approve`. Declining keeps the server offline. Use `/mcp` to see its status or `/mcp restart` to reload the configuration and review startup again. MCP tool calls use the usual tool approval settings.

## Safety

- File tools refuse paths that resolve outside the project root, including symlinks.
- Every edit and command asks for approval unless `--auto-approve` is passed.
- `edit_file` writes a `.bak` backup next to the file it replaces.
- Run the agent on a clean Git tree so changes can be reviewed (`/diff`) and reverted.
- `.gitignore` patterns and hidden files are excluded from file discovery and search.

Project guidance is read from `AGENTS.md` (or `CLAUDE.md`) in the project root and added to the system prompt.

Approval model:

- Read-only tools (`list_files`, `read_file`, `search_code`, `find_symbols`, `get_context`, `find_relevant_files`, `get_project_info`) run without asking.
- Anything that can change the machine (`edit_file`, `run_command`, `run_tests`, MCP tools) opens an inline selection list below the conversation — arrow keys to move, Enter to confirm, Esc to skip. It is not a full-screen dialog and disappears once you choose:

```
Approve edit_file?
 > Yes, run it now
   Yes, allow edit_file for this session
   Yes, allow all tools for this session
   No, skip it
```

Remembered approvals expire when you clear or load a session. Toku also disconnects MCP servers when you switch sessions. When input is piped, the same tool approval choices appear as a numbered prompt.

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
pip install dist/toku-0.0.2-py3-none-any.whl
```

A wheel or pipx install copies the package, so later edits to this checkout will not affect the installed command until you reinstall. The editable install does track your edits.

Configuration is per user: `toku` loads `LLM_API_KEY`, `LLM_BASE_URL` and `LLM_MODEL` from the environment or from a `.env` in the current directory.

## Development

Run the tests:

```bash
pytest
```
