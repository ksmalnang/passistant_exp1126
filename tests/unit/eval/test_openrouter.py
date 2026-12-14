"""Unit tests for OpenRouter transport, accounting, and the RAGAS judge adapter."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest

from src.eval.models import OpenRouterSettings
from src.eval.openrouter import (
    InsufficientCreditsError,
    OpenRouterClient,
    OpenRouterEmbeddings,
    OpenRouterRagasLLM,
    Usage,
    UsageTrackingChatModel,
    _is_retryable,
    is_insufficient_credits_error,
)


def _chat_response(prompt: int, completion: int, cost: float) -> Any:
    usage = SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )
    return SimpleNamespace(usage=usage, model_dump=lambda: {"usage": {"cost": cost}})


def test_usage_accumulates_tokens_and_cost() -> None:
    usage = Usage()

    usage.record_chat_response(_chat_response(10, 5, 0.01))
    usage.record_embedding_response(_chat_response(4, 0, 0.0))
    usage.record_message({"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})

    assert usage.chat_requests == 2
    assert usage.embedding_requests == 1
    assert usage.request_count == 3
    assert usage.prompt_tokens == 17
    assert usage.total_tokens == 24
    assert usage.as_dict()["cost_usd"] == 0.01


def test_retryable_error_detection() -> None:
    assert _is_retryable(_HttpError(429)) is True
    assert _is_retryable(_HttpError(503)) is True
    assert _is_retryable(RuntimeError("rate limit exceeded")) is True
    assert _is_retryable(ValueError("invalid request")) is False


def test_client_retries_transient_failure_then_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OpenRouterClient(OpenRouterSettings(api_key="test"))
    monkeypatch.setattr(client, "_wait_for_slot", lambda: None)
    monkeypatch.setattr("src.eval.openrouter.time.sleep", lambda _seconds: None)

    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise RuntimeError("temporarily unavailable")
        return "ok"

    assert client._request(flaky, kind="chat", model="m") == "ok"
    assert attempts["count"] == 2


def test_client_does_not_retry_permanent_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OpenRouterClient(OpenRouterSettings(api_key="test"))
    monkeypatch.setattr(client, "_wait_for_slot", lambda: None)

    def boom() -> str:
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        client._request(boom, kind="chat", model="m")


class _FakeClient:
    def __init__(self) -> None:
        self.calls = 0
        self.last_kwargs: dict[str, Any] = {}

    def chat(self, **kwargs: Any) -> str:
        self.calls += 1
        self.last_kwargs = kwargs
        return f"completion-{self.calls}"

    def embed(self, *, model: str, texts: list[str], **_kwargs: Any) -> list[list[float]]:
        return [[0.0] for _ in texts]


def test_judge_adapter_issues_one_call_per_completion() -> None:
    fake = _FakeClient()
    llm = OpenRouterRagasLLM(fake, model="judge")

    result = llm.generate_text("prompt", n=3)

    assert [generation.text for generation in result.generations[0]] == [
        "completion-1",
        "completion-2",
        "completion-3",
    ]
    assert llm.is_finished(result) is True
    assert fake.last_kwargs["json_mode"] is True


async def test_embeddings_adapter_can_embed_without_set_run_config() -> None:
    embeddings = OpenRouterEmbeddings(_FakeClient(), model="embed")

    assert await embeddings.embed_text("hello") == [0.0]


def test_judge_adapter_forwards_reasoning_controls() -> None:
    fake = _FakeClient()
    extra_body = {"reasoning": {"exclude": True}}
    llm = OpenRouterRagasLLM(fake, model="judge", extra_body=extra_body)

    llm.generate_text("prompt")

    assert fake.last_kwargs["extra_body"] == extra_body


class _FakeMessage:
    usage_metadata = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}


class _FakeChatModel:
    def invoke(self, _messages: Any, **_kwargs: Any) -> _FakeMessage:
        return _FakeMessage()

    async def ainvoke(self, _messages: Any, **_kwargs: Any) -> _FakeMessage:
        return _FakeMessage()


def test_usage_tracking_chat_model_counts_invoke() -> None:
    usage = Usage()

    UsageTrackingChatModel(_FakeChatModel(), usage).invoke([])

    assert usage.chat_requests == 1
    assert usage.total_tokens == 5


async def test_usage_tracking_chat_model_counts_ainvoke() -> None:
    usage = Usage()

    await UsageTrackingChatModel(_FakeChatModel(), usage).ainvoke([])

    assert usage.chat_requests == 1
    assert usage.prompt_tokens == 3


class _HttpError(Exception):
    def __init__(self, status_code: int, message: str | None = None):
        super().__init__(message or f"HTTP {status_code}")
        self.status_code = status_code


def test_insufficient_credits_error_detection() -> None:
    assert is_insufficient_credits_error(_HttpError(402)) is True
    assert is_insufficient_credits_error(_HttpError(403, "Key limit exceeded")) is True
    assert is_insufficient_credits_error(RuntimeError("Error code: 402 - Insufficient credits"))
    assert is_insufficient_credits_error(RuntimeError("Error code: 403 - Key limit exceeded"))
    assert is_insufficient_credits_error(_HttpError(429)) is False


def test_client_fails_fast_on_402_and_blocks_subsequent_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = OpenRouterClient(OpenRouterSettings(api_key="test"))
    monkeypatch.setattr(client, "_wait_for_slot", lambda: None)

    calls = {"count": 0}

    def out_of_credits() -> str:
        calls["count"] += 1
        raise _HttpError(402, "Insufficient credits")

    with pytest.raises(InsufficientCreditsError, match="Insufficient credits"):
        client._request(out_of_credits, kind="chat", model="m")
    assert calls["count"] == 1
    assert client.credits_exhausted is not None

    with pytest.raises(InsufficientCreditsError):
        client._request(out_of_credits, kind="chat", model="m")
    assert calls["count"] == 1


def test_client_aborts_immediately_when_stop_event_is_set() -> None:
    stop = threading.Event()
    stop.set()
    client = OpenRouterClient(OpenRouterSettings(api_key="test"), stop_event=stop)

    calls = {"count": 0}

    def never_called() -> str:
        calls["count"] += 1
        return "ok"

    with pytest.raises(InterruptedError):
        client._request(never_called, kind="chat", model="m")
    assert calls["count"] == 0


async def test_usage_tracking_chat_model_reports_credits_exhausted() -> None:
    seen: list[str] = []

    class _BrokeModel:
        async def ainvoke(self, _messages: Any, **_kwargs: Any) -> Any:
            raise _HttpError(402, "Payment Required: insufficient credits")

    tracked = UsageTrackingChatModel(
        _BrokeModel(),
        Usage(),
        on_credits_exhausted=seen.append,
    )
    with pytest.raises(_HttpError):
        await tracked.ainvoke([])
    assert len(seen) == 1
    assert "insufficient credits" in seen[0].lower()


def test_usage_is_thread_safe_under_concurrent_updates() -> None:
    usage = Usage()
    workers = 8
    per_worker = 50

    def bump() -> None:
        for _ in range(per_worker):
            usage.record_chat_response(_chat_response(2, 1, 0.001))

    threads = [threading.Thread(target=bump) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    payload = usage.as_dict()
    assert payload["chat_requests"] == workers * per_worker
    assert payload["prompt_tokens"] == workers * per_worker * 2
    assert payload["total_tokens"] == workers * per_worker * 3
    assert payload["cost_usd"] == round(workers * per_worker * 0.001, 6)
