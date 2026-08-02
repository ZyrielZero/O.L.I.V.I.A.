"""
Unit tests for Ollama ConversationManager.
Tests history management, payload building, and connection handling.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from olivia.core.llm.ollama_client import (
    GEN_PARAMS,
    STOP_TOKENS,
    ConversationManager,
    check_ollama_connection,
    check_ollama_connection_async,
)

# ===== Test 1: History Management =====


@pytest.mark.unit
def test_conversation_manager_history_management():
    """History is properly maintained and trimmed."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    # Initial state: only system prompt
    assert len(manager.history) == 1
    assert manager.history[0]["role"] == "system"

    # Simulate 25 committed turns (history is only written after a
    # successful stream, never by _build_payload)
    for i in range(25):
        manager.history.append({"role": "user", "content": f"Message {i}"})

    assert len(manager.history) == 26

    # Trim to last 20
    manager.trim_history(keep=20)

    # Should have system + 20 messages = 21 total
    assert len(manager.history) == 21
    assert manager.history[0]["role"] == "system"
    assert manager.history[0]["content"] == "Test prompt"


# ===== Test 2: System Prompt Update =====


@pytest.mark.unit
def test_conversation_manager_system_prompt_update():
    """System prompt can be updated mid-conversation."""
    manager = ConversationManager(model="test-model", system_prompt="Original prompt")

    # Verify initial prompt
    assert manager.system_prompt == "Original prompt"
    assert manager.history[0]["content"] == "Original prompt"

    # Update prompt
    manager.update_system_prompt("New updated prompt")

    # Verify update
    assert manager.system_prompt == "New updated prompt"
    assert manager.history[0]["content"] == "New updated prompt"


# ===== Test 3: Payload Building =====


@pytest.mark.unit
def test_conversation_manager_payload_building():
    """Payload includes all parameters correctly."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    # Build payload with custom parameters
    payload = manager._build_payload(
        user_input="Test message", context="Some context", temperature=0.8, max_tokens=200
    )

    # Verify structure
    assert payload["model"] == "test-model"
    assert payload["stream"] is True

    # Verify messages
    messages = payload["messages"]
    assert messages[0]["role"] == "system"

    # Context injection should be present
    context_msgs = [m for m in messages if "[Background:" in m.get("content", "")]
    assert len(context_msgs) == 1

    # Verify options
    options = payload["options"]
    assert options["temperature"] == 0.8
    assert options["num_predict"] == 200
    assert options["stop"] == STOP_TOKENS
    assert options["top_p"] == GEN_PARAMS["top_p"]
    assert options["top_k"] == GEN_PARAMS["top_k"]


# ===== Test 4: Connection Timeout Handling =====


@pytest.mark.unit
def test_check_ollama_connection_timeout():
    """Connection check fails gracefully on timeout."""
    with patch("httpx.Client") as mock_client_class:
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.get.side_effect = httpx.TimeoutException("Connection timeout")
        mock_client_class.return_value = mock_client

        # Should return False, not raise exception
        result = check_ollama_connection("http://localhost:11434")
        assert result is False


# ===== Additional Tests =====


@pytest.mark.unit
def test_conversation_manager_clear_history():
    """Clear history resets to just system prompt."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    # Add some committed history
    manager.history.append({"role": "user", "content": "Message 1"})
    manager.history.append({"role": "assistant", "content": "Reply 1"})

    assert len(manager.history) > 1

    # Clear history
    manager.clear_history()

    # Should only have system prompt
    assert len(manager.history) == 1
    assert manager.history[0]["role"] == "system"


@pytest.mark.unit
def test_conversation_manager_default_params():
    """Default generation parameters are sensible."""
    # Verify defaults match expected values
    assert GEN_PARAMS["temperature"] == 0.3
    assert GEN_PARAMS["top_p"] == 0.7
    assert GEN_PARAMS["top_k"] == 15
    assert GEN_PARAMS["repeat_penalty"] == 1.3
    assert GEN_PARAMS["num_ctx"] == 4096
    assert GEN_PARAMS["num_predict"] == 100


@pytest.mark.unit
def test_conversation_manager_stop_tokens():
    """Stop tokens are configured to prevent template bleeding."""
    expected_stops = [
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
    ]

    for stop in expected_stops:
        assert stop in STOP_TOKENS


@pytest.mark.unit
@pytest.mark.asyncio
async def test_check_ollama_connection_async_success():
    """Async connection check returns True when Ollama is available."""
    with patch("httpx.AsyncClient") as mock_client_class:
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_client.get.return_value = mock_response
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_class.return_value = mock_client

        result = await check_ollama_connection_async("http://localhost:11434")
        assert result is True


@pytest.mark.unit
@pytest.mark.asyncio
async def test_check_ollama_connection_async_failure():
    """Async connection check returns False when Ollama is unavailable."""
    with patch("httpx.AsyncClient") as mock_client_class:
        mock_client = AsyncMock()
        mock_client.get.side_effect = httpx.ConnectError("Connection refused")
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        mock_client_class.return_value = mock_client

        result = await check_ollama_connection_async("http://localhost:11434")
        assert result is False


# ===== History Desync (Phase 0.5) =====


class _FakeStreamResponse:
    """Minimal stand-in for httpx's streaming response."""

    def __init__(self, lines):
        self._lines = lines

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeStreamCM:
    """Async context manager mimicking httpx.AsyncClient.stream()."""

    def __init__(self, lines):
        self._resp = _FakeStreamResponse(lines)

    async def __aenter__(self):
        return self._resp

    async def __aexit__(self, *args):
        return False


@pytest.mark.unit
def test_build_payload_does_not_mutate_history():
    """Building a payload must not commit the user turn to history."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    payload = manager._build_payload("Hello there")

    assert len(manager.history) == 1  # system prompt only
    # ...but the payload still carries the new user message
    assert payload["messages"][-1] == {"role": "user", "content": "Hello there"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_history_unchanged_when_request_fails():
    """A failed request must not leave an orphaned user turn in history."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")
    manager._client = MagicMock()
    manager._client.stream = MagicMock(side_effect=httpx.ConnectError("refused"))

    from olivia.core.llm.ollama_client import OllamaConnectionError

    with pytest.raises(OllamaConnectionError):
        async for _ in manager.chat_stream_async("Hello?"):
            pass

    assert manager.history == [{"role": "system", "content": "Test prompt"}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_history_commits_both_turns_after_successful_stream():
    """User and assistant turns are committed together after success."""
    import json as _json

    manager = ConversationManager(model="test-model", system_prompt="Test prompt")
    lines = [
        _json.dumps({"message": {"content": "Hi"}}),
        _json.dumps({"message": {"content": " there"}}),
        _json.dumps({"done": True}),
    ]
    manager._client = MagicMock()
    manager._client.stream = MagicMock(return_value=_FakeStreamCM(lines))

    tokens = [tok async for tok in manager.chat_stream_async("Hello?")]

    assert tokens == ["Hi", " there"]
    assert manager.history[1] == {"role": "user", "content": "Hello?"}
    assert manager.history[2] == {"role": "assistant", "content": "Hi there"}


# ===== Falsy-Zero Parameters (Phase 0.7) =====


@pytest.mark.unit
def test_zero_temperature_is_respected():
    """temperature=0.0 must not silently fall back to the default."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    payload = manager._build_payload("Test", temperature=0.0)

    assert payload["options"]["temperature"] == 0.0


@pytest.mark.unit
def test_zero_max_tokens_is_respected():
    """max_tokens=0 must not silently fall back to the default."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    payload = manager._build_payload("Test", max_tokens=0)

    assert payload["options"]["num_predict"] == 0


@pytest.mark.unit
def test_payload_without_context():
    """Payload built correctly without context."""
    manager = ConversationManager(model="test-model", system_prompt="Test prompt")

    payload = manager._build_payload(
        user_input="Test message", context=None, temperature=None, max_tokens=None
    )

    # No context injection
    messages = payload["messages"]
    context_msgs = [m for m in messages if "[Background:" in m.get("content", "")]
    assert len(context_msgs) == 0

    # Default values used
    options = payload["options"]
    assert options["temperature"] == GEN_PARAMS["temperature"]
    assert options["num_predict"] == GEN_PARAMS["num_predict"]


# ===== chat_simple_async failure modes =====


class _FakeResponse:
    """Minimal httpx.Response stand-in for the one-off chat helper."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeClientCM:
    """Async context manager yielding a client whose post() is scripted."""

    def __init__(self, result):
        self._result = result

    async def __aenter__(self):
        client = MagicMock()

        async def post(*_args, **_kwargs):
            if isinstance(self._result, Exception):
                raise self._result
            return self._result

        client.post = post
        return client

    async def __aexit__(self, *_exc):
        return False


@pytest.mark.unit
async def test_chat_simple_async_returns_empty_on_transport_failure(monkeypatch):
    """An unreachable Ollama degrades to an empty reply."""
    from olivia.core.llm import ollama_client

    monkeypatch.setattr(
        ollama_client.httpx,
        "AsyncClient",
        lambda **_kw: _FakeClientCM(httpx.ConnectError("connection refused")),
    )

    assert await ollama_client.chat_simple_async("hello") == ""


@pytest.mark.unit
async def test_chat_simple_async_returns_empty_on_http_status_error(monkeypatch):
    """A non-2xx status degrades to an empty reply."""
    from olivia.core.llm import ollama_client

    request = httpx.Request("POST", "http://localhost:11434/api/chat")
    error = httpx.HTTPStatusError(
        "404", request=request, response=httpx.Response(404, request=request)
    )
    monkeypatch.setattr(
        ollama_client.httpx, "AsyncClient", lambda **_kw: _FakeClientCM(error)
    )

    assert await ollama_client.chat_simple_async("hello") == ""


@pytest.mark.unit
async def test_chat_simple_async_propagates_unexpected_response_shape(monkeypatch):
    """A 200 whose body lacks message.content is a contract bug, not an empty reply."""
    from olivia.core.llm import ollama_client

    monkeypatch.setattr(
        ollama_client.httpx,
        "AsyncClient",
        lambda **_kw: _FakeClientCM(_FakeResponse({"response": "wrong key"})),
    )

    with pytest.raises(KeyError, match="message"):
        await ollama_client.chat_simple_async("hello")


@pytest.mark.unit
async def test_chat_simple_async_returns_content_on_success(monkeypatch):
    """The happy path still strips and returns the assistant content."""
    from olivia.core.llm import ollama_client

    monkeypatch.setattr(
        ollama_client.httpx,
        "AsyncClient",
        lambda **_kw: _FakeClientCM(_FakeResponse({"message": {"content": "  hi  "}})),
    )

    assert await ollama_client.chat_simple_async("hello") == "hi"
