"""LLM provider configuration and API client."""

import os
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from rich.console import Console

load_dotenv()

# Errors that are worth retrying: network hiccups, timeouts, 5xx, 429.
RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

_notices = Console(stderr=True)

# Streaming reasoning models can think for a minute or more before the first
# content token, so a short read timeout cuts off perfectly healthy requests.
DEFAULT_TIMEOUT = 300.0
DEFAULT_MAX_RETRIES = 2


class LLMError(Exception):
    """Raised when a model request fails after retries."""
    pass


class LLMClient:
    """Client for interacting with OpenAI-compatible LLM providers."""

    def __init__(
        self,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        backoff_base: float = 2.0,
        stream: bool = False,
    ):
        self.api_key = os.getenv("LLM_API_KEY")
        self.base_url = os.getenv("LLM_BASE_URL")
        self.model = os.getenv("LLM_MODEL", "gpt-4")
        self.timeout = timeout if timeout is not None else _env_float("LLM_TIMEOUT", DEFAULT_TIMEOUT)
        self.max_retries = (
            max_retries if max_retries is not None else _env_int("LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES)
        )
        self.backoff_base = backoff_base
        # Providers that reject stream=true can opt out with LLM_STREAM=0.
        if os.getenv("LLM_STREAM", "").lower() in ("0", "false", "no"):
            stream = False
        self.stream = stream

        if not self.api_key:
            raise ValueError("LLM_API_KEY not found in environment variables")

        # Retries are handled in chat() so backoff and errors stay in our control.
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url if self.base_url else None,
            timeout=self.timeout,
            max_retries=0,
        )

    # ------------------------------------------------------------- request core

    def _create_interruptible(self, kwargs: Dict[str, Any]) -> Any:
        """Run one request off the main thread so Ctrl+C is handled immediately.

        A blocking socket read on Windows can ignore SIGINT until data arrives,
        which made cancelling a hung request take minutes. Waiting on a queue
        with a short timeout keeps the main thread responsive.
        """
        outcome: "queue.Queue[Tuple[bool, Any]]" = queue.Queue(maxsize=1)

        def worker() -> None:
            try:
                outcome.put((True, self.client.chat.completions.create(**kwargs)))
            except BaseException as e:  # noqa: BLE001 - forwarded to the caller
                outcome.put((False, e))

        threading.Thread(target=worker, name="toku-llm-request", daemon=True).start()

        while True:
            try:
                ok, value = outcome.get(timeout=0.2)
            except queue.Empty:
                continue
            if ok:
                return value
            raise value

    def _stream_request(
        self,
        kwargs: Dict[str, Any],
        on_text: Optional[Callable[[str], None]],
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Stream a request, forwarding deltas, while staying cancellable."""
        outcome: "queue.Queue[Tuple[str, Any]]" = queue.Queue()

        def worker() -> None:
            try:
                stream = self.client.chat.completions.create(**kwargs)
                content_parts: List[str] = []
                calls: Dict[int, Dict[str, str]] = {}

                for chunk in stream:
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue

                    thinking = _reasoning_text(delta)
                    if thinking:
                        outcome.put(("reasoning", thinking))

                    text = getattr(delta, "content", None)
                    if text:
                        content_parts.append(text)
                        outcome.put(("text", text))

                    for call in getattr(delta, "tool_calls", None) or []:
                        index = getattr(call, "index", 0) or 0
                        entry = calls.setdefault(
                            index, {"id": "", "type": "function", "name": "", "arguments": ""}
                        )
                        if getattr(call, "id", None):
                            entry["id"] = call.id
                        function = getattr(call, "function", None)
                        if function is not None:
                            if getattr(function, "name", None):
                                entry["name"] = function.name
                            if getattr(function, "arguments", None):
                                entry["arguments"] += function.arguments

                outcome.put(("done", self._build_response("".join(content_parts), calls)))
            except BaseException as e:  # noqa: BLE001 - forwarded to the caller
                outcome.put(("error", e))

        threading.Thread(target=worker, name="toku-llm-stream", daemon=True).start()

        while True:
            try:
                kind, value = outcome.get(timeout=0.2)
            except queue.Empty:
                continue
            if kind == "text":
                if on_text is not None:
                    on_text(value)
                continue
            if kind == "reasoning":
                if on_reasoning is not None:
                    on_reasoning(value)
                continue
            if kind == "error":
                raise value
            return value

    @staticmethod
    def _build_response(content: str, calls: Dict[int, Dict[str, str]]) -> Any:
        tool_calls = [
            SimpleNamespace(
                id=entry["id"] or f"call_{index}",
                type=entry["type"],
                function=SimpleNamespace(name=entry["name"], arguments=entry["arguments"]),
            )
            for index, entry in sorted(calls.items())
        ]
        message = SimpleNamespace(
            role="assistant",
            content=content or None,
            tool_calls=tool_calls or None,
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        timeout: Optional[float] = None,
        stream: Optional[bool] = None,
        on_text: Optional[Callable[[str], None]] = None,
        on_reasoning: Optional[Callable[[str], None]] = None,
    ) -> Any:
        """Send a chat completion request, retrying transient failures."""
        kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "timeout": timeout if timeout is not None else self.timeout,
        }
        if tools:
            kwargs["tools"] = tools
        # Providers that support OpenAI's reasoning_effort can be tuned from the
        # environment; unknown values are ignored rather than hard-failing.
        effort = os.getenv("LLM_REASONING_EFFORT", "").strip()
        if effort:
            kwargs["reasoning_effort"] = effort

        use_stream = self.stream if stream is None else stream
        if use_stream:
            kwargs["stream"] = True

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                if use_stream:
                    return self._stream_request(kwargs, on_text, on_reasoning)
                return self._create_interruptible(kwargs)
            except RETRYABLE_ERRORS as e:
                last_error = e
                if attempt == self.max_retries:
                    break
                delay = min(self.backoff_base ** attempt, 8.0)
                _notices.print(
                    f"[yellow]model request failed ({type(e).__name__}); "
                    f"retrying in {delay:.0f}s ({attempt + 1}/{self.max_retries})[/yellow]"
                )
                time.sleep(delay)
            except Exception as e:
                raise LLMError(f"LLM API error: {e}") from e

        message = f"LLM API error after {self.max_retries + 1} attempts: {last_error}"
        if isinstance(last_error, APITimeoutError):
            message += (
                f" (no data for {self.timeout:.0f}s; slow reasoning models may need "
                "a larger LLM_TIMEOUT)"
            )
        raise LLMError(message)

    # ------------------------------------------------------------------ parsing

    def get_response_text(self, response: Any) -> str:
        """Extract text content from response."""
        if response.choices and response.choices[0].message:
            content = response.choices[0].message.content
            return content if content is not None else ""
        return ""

    def get_reasoning(self, response: Any) -> str:
        """Extract reasoning text from a non-streamed response, if present."""
        if not response.choices or not response.choices[0].message:
            return ""
        return _reasoning_text(response.choices[0].message)

    def get_tool_calls(self, response: Any) -> List[Dict[str, Any]]:
        """Extract tool calls from response."""
        tool_calls = []
        if response.choices and response.choices[0].message.tool_calls:
            for tool_call in response.choices[0].message.tool_calls:
                tool_calls.append({
                    "id": tool_call.id,
                    "type": tool_call.type,
                    "function": {
                        "name": tool_call.function.name,
                        "arguments": tool_call.function.arguments,
                    }
                })
        return tool_calls


def _reasoning_text(obj: Any) -> str:
    """Reasoning text from a delta/message, across the provider dialects."""
    for attribute in ("reasoning_content", "reasoning"):
        value = getattr(obj, attribute, None)
        if isinstance(value, str) and value:
            return value
    return ""


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default
