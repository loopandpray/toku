"""Tests for the agent loop: system prompt, guidance, tools and cancellation."""

import json

import pytest

from toku.agent import Agent


class StubLLM:
    model = "stub-model"

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, messages, tools=None, on_text=None, on_reasoning=None, **kwargs):
        self.seen.append(messages)
        self.on_reasoning = on_reasoning
        return self.script.pop(0)

    def get_response_text(self, response):
        return response.get("text", "")

    def get_tool_calls(self, response):
        return response.get("tool_calls", [])


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    return Agent(project_root=str(tmp_path), session_dir=str(tmp_path / "sessions"))


def test_system_prompt_is_first_message(agent, tmp_path):
    assert agent.messages[0]["role"] == "system"
    assert str(tmp_path) in agent.messages[0]["content"]
    assert "edit_file" in agent.messages[0]["content"]


def test_agents_md_is_included(monkeypatch, tmp_path):
    (tmp_path / "AGENTS.md").write_text("Always run pytest.", encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    agent = Agent(project_root=str(tmp_path), session_dir=str(tmp_path / "sessions"))
    assert "Always run pytest." in agent.messages[0]["content"]
    assert agent.get_status()["has_guidance"] is True


def test_plain_response(agent):
    agent.llm = StubLLM([{"text": "Hello there"}])
    assert agent.chat("hi") == "Hello there"
    assert agent.messages[-1] == {"role": "assistant", "content": "Hello there"}


def test_tool_call_is_executed_and_result_returned(agent, tmp_path):
    call = {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "edit_file",
            "arguments": json.dumps({"path": "new.py", "content": "x = 1\n"}),
        },
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "Done."}])

    assert agent.chat("create new.py", auto_approve=True) == "Done."
    assert (tmp_path / "new.py").read_text(encoding="utf-8") == "x = 1\n"

    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert tool_messages and tool_messages[0]["tool_call_id"] == "call_1"
    # The second model call must include the tool result.
    assert any(m["role"] == "tool" for m in agent.llm.seen[1])


def test_interrupted_tool_cancels_task_but_not_history(agent):
    call = {
        "id": "call_2",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "x.py"})},
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}])

    def boom(_name, _args):
        raise KeyboardInterrupt

    agent.tools.execute_tool = boom

    assert agent.chat("read x.py", auto_approve=True) == "Cancelled."
    # History stays valid: every tool_call id has a matching tool message.
    tool_ids = {m["tool_call_id"] for m in agent.messages if m["role"] == "tool"}
    assert tool_ids == {"call_2"}


def test_declined_tool_is_reported_to_model(agent, monkeypatch):
    call = {
        "id": "call_3",
        "type": "function",
        "function": {"name": "run_command", "arguments": json.dumps({"command": "ls"})},
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "Okay."}])
    monkeypatch.setattr("toku.agent.Prompt.ask", lambda *a, **k: "4")

    def fail(*_a, **_k):
        raise AssertionError("tool should not run when declined")

    agent.tools.execute_tool = fail
    assert agent.chat("run ls", auto_approve=False) == "Okay."
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert "declined" in tool_messages[0]["content"]


def test_read_only_tools_run_without_approval(agent, monkeypatch):
    call = {
        "id": "call_r1",
        "type": "function",
        "function": {"name": "list_files", "arguments": json.dumps({"path": "."})},
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "Here they are."}])

    def must_not_prompt(*_a, **_k):
        raise AssertionError("read-only tools must not require approval")

    monkeypatch.setattr("toku.agent.Prompt.ask", must_not_prompt)
    assert agent.chat("what files are here?", auto_approve=False) == "Here they are."


def test_ask_reads_prompts_for_read_tools(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    agent = Agent(
        project_root=str(tmp_path),
        approve_reads=True,
        session_dir=str(tmp_path / "sessions"),
    )
    call = {
        "id": "call_r2",
        "type": "function",
        "function": {"name": "get_project_info", "arguments": "{}"},
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "Skipped."}])
    monkeypatch.setattr("toku.agent.Prompt.ask", lambda *a, **k: "4")

    assert agent.chat("summarize", auto_approve=False) == "Skipped."
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert "declined" in tool_messages[0]["content"]


def test_edit_still_requires_approval_by_default(agent, monkeypatch):
    call = {
        "id": "call_e1",
        "type": "function",
        "function": {
            "name": "edit_file",
            "arguments": json.dumps({"path": "a.py", "content": "x = 1\n"}),
        },
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "Not applied."}])
    monkeypatch.setattr("toku.agent.Prompt.ask", lambda *a, **k: "4")

    assert agent.chat("write a.py", auto_approve=False) == "Not applied."
    assert not (agent.tools.project_root / "a.py").exists()


def test_choice_one_runs_only_that_call(agent, monkeypatch):
    calls = [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "run_command", "arguments": json.dumps({"command": "echo one"})},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "run_command", "arguments": json.dumps({"command": "echo two"})},
        },
    ]
    agent.llm = StubLLM([{"text": "", "tool_calls": calls}, {"text": "Done."}])
    prompts = []
    monkeypatch.setattr("toku.agent.Prompt.ask", lambda *a, **k: prompts.append(1) or "1")

    assert agent.chat("echo twice", auto_approve=False) == "Done."
    assert len(prompts) == 2  # both calls asked because nothing was remembered
    assert agent.session_approved == set()


def test_choice_two_remembers_tool_for_session(agent, monkeypatch):
    calls = [
        {
            "id": "call_a",
            "type": "function",
            "function": {"name": "run_command", "arguments": json.dumps({"command": "echo one"})},
        },
        {
            "id": "call_b",
            "type": "function",
            "function": {"name": "run_command", "arguments": json.dumps({"command": "echo two"})},
        },
    ]
    agent.llm = StubLLM([{"text": "", "tool_calls": calls}, {"text": "Done."}])
    monkeypatch.setattr("toku.agent.Prompt.ask", lambda *a, **k: "2")

    assert agent.chat("echo twice", auto_approve=False) == "Done."
    assert agent.session_approved == {"run_command"}
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert len(tool_messages) == 2


def test_choice_three_allows_everything_for_session(agent, monkeypatch):
    call = {
        "id": "call_a",
        "type": "function",
        "function": {"name": "run_command", "arguments": json.dumps({"command": "echo one"})},
    }
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "Done."}])
    monkeypatch.setattr("toku.agent.Prompt.ask", lambda *a, **k: "3")

    assert agent.chat("echo", auto_approve=False) == "Done."
    assert agent.allow_all_tools is True
    assert agent._needs_approval("edit_file", auto_approve=False) is False


def test_clear_history_keeps_system_prompt(agent):
    agent.llm = StubLLM([{"text": "hi"}])
    agent.chat("hello")
    agent.clear_history()
    assert len(agent.messages) == 1
    assert agent.messages[0]["role"] == "system"


@pytest.mark.parametrize("tool,key", [("run_tests", "test_command"), ("run_command", "command")])
def test_full_command_visible_before_approval(agent, monkeypatch, tool, key):
    import io
    from rich.console import Console

    command = "echo " + "x" * 110 + " [red]literal :smile: suffix[/red]"
    output = io.StringIO()
    agent.ui.console = Console(file=output, width=240)
    call = {"id": "long", "type": "function",
            "function": {"name": tool, "arguments": json.dumps({key: command})}}
    agent.llm = StubLLM([{"tool_calls": [call]}, {"text": "Skipped."}])

    def decline(name):
        assert command in output.getvalue()
        return "skip"

    monkeypatch.setattr(agent, "_ask_approval", decline)
    assert agent.chat("review") == "Skipped."


@pytest.mark.parametrize("switch", ["clear", "load"])
def test_session_switch_expires_approvals(agent, switch):
    agent.save_session("snapshot")
    agent.session_approved.add("run_command")
    agent.allow_all_tools = True
    if switch == "clear":
        agent.clear_history()
    else:
        assert agent.load_session("snapshot")
    assert agent._needs_approval("run_command", auto_approve=False)
    assert agent._needs_approval("edit_file", auto_approve=False)


def test_mcp_prompt_precedes_start_even_with_auto_approve(agent, monkeypatch):
    from toku.mcp import MCPClient, MCPServerConfig

    agent.mcp.configs["local"] = MCPServerConfig("local", "unused", project_defined=True)
    agent.llm = StubLLM([{"text": "Done."}])
    prompts = []
    monkeypatch.setattr("toku.agent.Confirm.ask", lambda *a, **kw: prompts.append(a) or False)
    monkeypatch.setattr(MCPClient, "start", lambda self: pytest.fail("unapproved startup"))
    assert agent.chat("hello", auto_approve=True) == "Done."
    assert len(prompts) == 1
    assert "local" in agent.mcp.errors


class StreamingStub(StubLLM):
    """Stub that drives the stream callbacks like a real provider would."""

    def chat(self, messages, tools=None, on_text=None, on_reasoning=None, **kwargs):
        self.seen.append(messages)
        if on_reasoning is not None:
            on_reasoning("pondering the request")
        if on_text is not None:
            on_text("Hel")
            on_text("lo")
        return {"text": "Hello"}


def test_streamed_text_and_reasoning_go_through_the_ui(agent):
    agent.llm = StreamingStub([{}])
    agent.ui.thinking = True

    assert agent.chat("hi") == "Hello"
    assert agent.ui.answer == "Hello"
    assert agent.ui.streamed is True
    assert agent.ui.reasoning_shown is True


def test_reasoning_hidden_when_thinking_is_off(agent):
    agent.llm = StreamingStub([{}])
    agent.ui.thinking = False

    assert agent.chat("hi") == "Hello"
    assert agent.ui.reasoning_shown is False


def test_status_reports_thinking_and_streaming(agent):
    agent.ui.thinking = False
    status = agent.get_status()
    assert status["thinking"] is False
    assert status["streaming"] is True


def test_chat_autosaves_and_resumes(agent, tmp_path, monkeypatch):
    agent.llm = StubLLM([{"text": "Hello there"}])
    agent.chat("hi")

    assert agent.session_file.exists()

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    reloaded = Agent(
        project_root=str(agent.tools.project_root),
        session_dir=str(tmp_path / "sessions"),
    )
    assert reloaded.resume_session() == 2
    assert reloaded.messages[-1] == {"role": "assistant", "content": "Hello there"}


def test_session_is_named_after_first_message(agent):
    agent.llm = StubLLM([{"text": "ok"}])
    agent.chat("Fix the login redirect bug")

    assert "fix-the-login-redirect-bug" in agent.session_name
    assert agent.session_title == "Fix the login redirect bug"

    sessions = agent.list_sessions(project_only=True)
    assert sessions[0]["title"] == "Fix the login redirect bug"
    assert sessions[0]["name"] == agent.session_name


def test_load_session_restores_title_and_keeps_writing(agent, tmp_path, monkeypatch):
    agent.llm = StubLLM([{"text": "ok"}])
    agent.chat("Add a landing page")
    name = agent.session_name

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    reloaded = Agent(
        project_root=str(agent.tools.project_root),
        session_dir=str(tmp_path / "sessions"),
    )
    assert reloaded.load_session(name) is True
    assert reloaded.session_name == name
    assert reloaded.session_title == "Add a landing page"

    reloaded.llm = StubLLM([{"text": "continued"}])
    reloaded.chat("next step")
    assert reloaded.session_file.exists()
    assert not (tmp_path / "sessions" / f"{reloaded.session_name}-2.json").exists()


def test_sessions_are_per_project(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    sessions = tmp_path / "sessions"
    first = Agent(project_root=str(tmp_path / "one"), session_dir=str(sessions))
    second = Agent(project_root=str(tmp_path / "two"), session_dir=str(sessions))

    first.llm = StubLLM([{"text": "one"}])
    first.chat("hi")

    assert first.session_file.exists()
    assert second.resume_session() is None
    assert second.list_sessions(project_only=True) == []


def test_clear_history_starts_a_new_session(agent):
    agent.llm = StubLLM([{"text": "Hello there"}])
    agent.chat("hi")
    old_name = agent.session_name
    old_file = agent.session_file

    previous = agent.clear_history()

    assert previous == old_name
    assert old_file.exists()  # history is kept, not deleted
    assert agent.session_name != old_name
    assert len(agent.messages) == 1


def test_autosave_can_be_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    agent = Agent(
        project_root=str(tmp_path),
        session_dir=str(tmp_path / "sessions"),
        autosave=False,
    )
    agent.llm = StubLLM([{"text": "Hello"}])
    agent.chat("hi")
    assert not agent.session_file.exists()


def test_compact_summarizes_older_turns(agent):
    agent.llm = StubLLM([{"text": "one"}, {"text": "two"}, {"text": "three"}])
    agent.chat("first")
    agent.chat("second")
    agent.chat("third")

    agent.llm = StubLLM([{"text": "Goal: three turns. No files changed."}])
    result = agent.compact(keep_turns=1)

    assert result["messages_after"] < result["messages_before"]
    assert agent.messages[0]["role"] == "system"
    assert "Summary of the earlier conversation" in agent.messages[1]["content"]
    assert "Goal: three turns." in agent.messages[1]["content"]
    # The summarizer saw the older turns.
    assert "second" in agent.llm.seen[0][1]["content"]
    # The most recent turn is kept verbatim.
    assert agent.messages[-1]["content"] == "three"
    assert agent.session_file.exists()


def test_compact_keeps_tool_call_pairs_valid(agent):
    call = {
        "id": "call_c1",
        "type": "function",
        "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})},
    }
    (agent.tools.project_root / "a.py").write_text("x = 1\n", encoding="utf-8")
    agent.llm = StubLLM([
        {"text": "", "tool_calls": [call]},
        {"text": "Read it."},
        {"text": "Next."},
        {"text": "Later."},
        {"text": "Last."},
    ])
    agent.chat("read a.py", auto_approve=True)
    agent.chat("again")
    agent.chat("once more")

    agent.llm = StubLLM([{"text": "summary"}])
    agent.compact(keep_turns=1)

    tool_ids = {m["tool_call_id"] for m in agent.messages if m["role"] == "tool"}
    requested = {
        call["id"]
        for message in agent.messages
        for call in message.get("tool_calls") or []
    }
    assert tool_ids == requested


def test_compaction_runs_automatically_past_threshold(agent, monkeypatch):
    agent.llm = StubLLM([{"text": "a"}, {"text": "b"}])
    agent.chat("one")
    agent.chat("two")

    monkeypatch.setenv("LLM_COMPACT_AT_CHARS", "1")
    agent.llm = StubLLM([{"text": "auto summary"}, {"text": "c"}])
    assert agent.chat("three") == "c"

    assert "Summary of the earlier conversation" in agent.messages[1]["content"]
    assert "auto summary" in agent.messages[1]["content"]


def test_compact_refuses_tiny_history(agent):
    agent.llm = StubLLM([{"text": "only"}])
    agent.chat("hi")
    agent.llm = StubLLM([])
    with pytest.raises(ValueError):
        agent.compact(keep_turns=2)


def test_iteration_limit(agent):
    call = {
        "id": "call_x",
        "type": "function",
        "function": {"name": "list_files", "arguments": "{}"},
    }
    agent.max_iterations = 2
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "", "tool_calls": [call]}])
    assert agent.chat("loop", auto_approve=True) == "Maximum iterations reached."
