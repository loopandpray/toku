"""Tests for the agent loop: system prompt, guidance, tools and cancellation."""

import json

import pytest

from toku.agent import Agent


class StubLLM:
    model = "stub-model"

    def __init__(self, script):
        self.script = list(script)
        self.seen = []

    def chat(self, messages, tools=None, on_text=None):
        self.seen.append(messages)
        return self.script.pop(0)

    def get_response_text(self, response):
        return response.get("text", "")

    def get_tool_calls(self, response):
        return response.get("tool_calls", [])


@pytest.fixture
def agent(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    return Agent(project_root=str(tmp_path))


def test_system_prompt_is_first_message(agent, tmp_path):
    assert agent.messages[0]["role"] == "system"
    assert str(tmp_path) in agent.messages[0]["content"]
    assert "edit_file" in agent.messages[0]["content"]


def test_agents_md_is_included(monkeypatch, tmp_path):
    (tmp_path / "AGENTS.md").write_text("Always run pytest.", encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    agent = Agent(project_root=str(tmp_path))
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
    agent = Agent(project_root=str(tmp_path), approve_reads=True)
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


def test_iteration_limit(agent):
    call = {
        "id": "call_x",
        "type": "function",
        "function": {"name": "list_files", "arguments": "{}"},
    }
    agent.max_iterations = 2
    agent.llm = StubLLM([{"text": "", "tool_calls": [call]}, {"text": "", "tool_calls": [call]}])
    assert agent.chat("loop", auto_approve=True) == "Maximum iterations reached."
