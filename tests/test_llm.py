"""Tests for LLM client retry and error handling."""

from types import SimpleNamespace

import pytest

import toku.llm as llm_module
from toku.llm import LLMClient, LLMError


class TransientError(Exception):
    """Stand-in for a retryable provider error."""


class FakeCompletions:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm_module, "RETRYABLE_ERRORS", (TransientError,))
    monkeypatch.setattr(llm_module.time, "sleep", lambda _seconds: None)
    return LLMClient(max_retries=2, backoff_base=0)


def install(client, outcomes):
    completions = FakeCompletions(outcomes)
    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return completions


def test_retries_transient_errors_then_succeeds(client):
    completions = install(client, [TransientError("a"), TransientError("b"), "response"])
    result = client.chat([{"role": "user", "content": "hi"}])
    assert result == "response"
    assert len(completions.calls) == 3


def test_gives_up_after_max_retries(client):
    completions = install(client, [TransientError("a"), TransientError("b"), TransientError("c")])
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(completions.calls) == 3


def test_non_retryable_error_fails_immediately(client):
    completions = install(client, [ValueError("bad request")])
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(completions.calls) == 1


def test_request_carries_timeout_and_tools(client):
    completions = install(client, ["ok"])
    client.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
    call = completions.calls[0]
    assert call["timeout"] == client.timeout
    assert call["tools"] == [{"type": "function"}]


def test_default_timeout_allows_slow_reasoning(client):
    # Reasoning models can think for over a minute before the first token.
    assert client.timeout >= 300


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr(llm_module, "load_dotenv", lambda *a, **k: None)
    with pytest.raises(ValueError):
        LLMClient()


class StreamCompletions:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return iter(self.chunks)


def chunk(content=None, tool_calls=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=tool_calls))]
    )


def streaming_client(chunks):
    client = LLMClient.__new__(LLMClient)
    client.model = "stub"
    client.timeout = 5
    client.max_retries = 0
    client.backoff_base = 0
    client.stream = True
    completions = StreamCompletions(chunks)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return client, completions


def test_streaming_forwards_text_and_assembles_response():
    client, completions = streaming_client([chunk("Hel"), chunk("lo")])
    seen = []
    response = client.chat([{"role": "user", "content": "hi"}], on_text=seen.append)

    assert seen == ["Hel", "lo"]
    assert client.get_response_text(response) == "Hello"
    assert completions.calls[0]["stream"] is True


def test_streaming_assembles_tool_call_deltas():
    client, _ = streaming_client([
        chunk(tool_calls=[SimpleNamespace(
            index=0, id="call_1",
            function=SimpleNamespace(name="read_file", arguments='{"path": "a'),
        )]),
        chunk(tool_calls=[SimpleNamespace(
            index=0, id=None,
            function=SimpleNamespace(name=None, arguments='.py"}'),
        )]),
    ])
    response = client.chat([{"role": "user", "content": "hi"}])
    calls = client.get_tool_calls(response)

    assert len(calls) == 1
    assert calls[0]["id"] == "call_1"
    assert calls[0]["function"]["name"] == "read_file"
    assert calls[0]["function"]["arguments"] == '{"path": "a.py"}'




def reasoning_chunk(reasoning):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(
            content=None, tool_calls=None, reasoning_content=reasoning,
        ))]
    )


def test_streaming_forwards_reasoning_separately_from_text():
    client, _ = streaming_client([
        reasoning_chunk("Let me "),
        reasoning_chunk("think."),
        chunk("Answer"),
    ])
    reasoning, text = [], []
    response = client.chat(
        [{"role": "user", "content": "hi"}],
        on_text=text.append,
        on_reasoning=reasoning.append,
    )

    assert reasoning == ["Let me ", "think."]
    assert text == ["Answer"]
    assert client.get_response_text(response) == "Answer"


def test_reasoning_is_read_from_non_streamed_message():
    client = LLMClient.__new__(LLMClient)
    message = SimpleNamespace(content="hi", reasoning_content="pondering")
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    assert client.get_reasoning(response) == "pondering"


def test_reasoning_absent_is_empty_string():
    client = LLMClient.__new__(LLMClient)
    message = SimpleNamespace(content="hi", tool_calls=None)
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    assert client.get_reasoning(response) == ""


def test_parses_text_and_tool_calls():
    client = LLMClient.__new__(LLMClient)  # no client needed for parsing
    message = SimpleNamespace(
        content="hello",
        tool_calls=[
            SimpleNamespace(
                id="call_1",
                type="function",
                function=SimpleNamespace(name="read_file", arguments='{"path": "a.py"}'),
            )
        ],
    )
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    assert client.get_response_text(response) == "hello"
    assert client.get_tool_calls(response) == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
        }
    ]
