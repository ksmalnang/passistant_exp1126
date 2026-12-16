"""Unit tests for RemoteReranker with OpenRouter provider and Jina fallback."""

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from src.clients.reranker import RemoteReranker, get_reranker


def test_unit_reranker_openrouter_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenRouter returns scores aligned to original document order."""
    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        assert "openrouter.ai" in url
        request = httpx.Request("POST", url)
        data = {
            "id": "gen-rerank-123",
            "model": "cohere/rerank-v3.5",
            "results": [
                {"index": 1, "relevance_score": 0.92, "document": {"text": "Doc B"}},
                {"index": 0, "relevance_score": 0.35, "document": {"text": "Doc A"}},
            ],
        }
        return httpx.Response(200, json=data, request=request)

    monkeypatch.setattr(httpx, "post", fake_post)

    reranker = RemoteReranker(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-test",
        model="cohere/rerank-v3.5",
        provider_name="openrouter",
    )

    scores = reranker.rerank(query="test query", documents=["Doc A", "Doc B"])
    # Scores must be ordered matching input docs: Doc A (0.35), Doc B (0.92)
    assert scores == [0.35, 0.92]


def test_unit_reranker_fallback_to_jina_on_openrouter_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When OpenRouter fails, it falls back to Jina and returns fallback scores."""
    called_endpoints: list[str] = []

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        called_endpoints.append(url)
        request = httpx.Request("POST", url)
        if "openrouter.ai" in url:
            return httpx.Response(502, text="Bad Gateway", request=request)
        if "api.jina.ai" in url:
            data = {
                "model": "jina-reranker-v3",
                "results": [
                    {"index": 0, "relevance_score": 0.88},
                    {"index": 1, "relevance_score": 0.15},
                ],
            }
            return httpx.Response(200, json=data, request=request)
        raise ValueError(f"Unexpected endpoint: {url}")

    monkeypatch.setattr(httpx, "post", fake_post)

    jina_fallback = RemoteReranker(
        base_url="https://api.jina.ai/v1",
        api_key="jina_test",
        model="jina-reranker-v3",
        provider_name="jina",
    )
    openrouter_reranker = RemoteReranker(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-test",
        model="cohere/rerank-v3.5",
        fallback=jina_fallback,
        provider_name="openrouter",
    )

    scores = openrouter_reranker.rerank(
        query="test query", documents=["Doc A", "Doc B"]
    )
    assert scores == [0.88, 0.15]
    assert len(called_endpoints) == 2
    assert "openrouter.ai" in called_endpoints[0]
    assert "api.jina.ai" in called_endpoints[1]


def test_unit_reranker_both_primary_and_fallback_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When both OpenRouter and Jina fail, a RuntimeError is raised."""
    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        request = httpx.Request("POST", url)
        return httpx.Response(500, text="Internal Server Error", request=request)

    monkeypatch.setattr(httpx, "post", fake_post)

    jina_fallback = RemoteReranker(
        base_url="https://api.jina.ai/v1",
        api_key="jina_test",
        model="jina-reranker-v3",
        provider_name="jina",
    )
    openrouter_reranker = RemoteReranker(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-test",
        model="cohere/rerank-v3.5",
        fallback=jina_fallback,
        provider_name="openrouter",
    )

    with pytest.raises(RuntimeError, match="Both primary reranker.*and fallback reranker"):
        openrouter_reranker.rerank(query="test", documents=["Doc A", "Doc B"])


def test_unit_reranker_empty_documents_returns_empty_list() -> None:
    """Empty document lists return empty results without network calls."""
    reranker = RemoteReranker(
        base_url="https://openrouter.ai/api/v1",
        api_key="test",
        model="cohere/rerank-v3.5",
    )
    assert reranker.rerank(query="test", documents=[]) == []


def test_unit_get_reranker_creates_openrouter_with_jina_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_reranker configures OpenRouter with Jina fallback when credentials exist."""
    monkeypatch.setattr(
        "src.clients.reranker.get_settings",
        lambda: SimpleNamespace(
            RERANKER_PROVIDER="openrouter",
            RERANKER_MODEL="cohere/rerank-v3.5",
            RERANKER_BASE_URL="https://openrouter.ai/api/v1",
            RERANKER_API_KEY=None,
            OPENAI_API_KEY="sk-or-test-key",
            OPENAI_BASE_URL="https://openrouter.ai/api/v1",
            RERANKER_FALLBACK_PROVIDER="jina",
            RERANKER_FALLBACK_MODEL="jina-reranker-v3",
            RERANKER_FALLBACK_BASE_URL="https://api.jina.ai/v1",
            RERANKER_FALLBACK_API_KEY=None,
            JINA_API_KEY="jina_test_key",
        ),
    )
    monkeypatch.setattr("src.clients.reranker._reranker", None)

    reranker = get_reranker()
    assert isinstance(reranker, RemoteReranker)
    assert reranker.provider_name == "openrouter"
    assert reranker.model == "cohere/rerank-v3.5"
    assert reranker.fallback is not None
    assert reranker.fallback.provider_name == "jina"
    assert reranker.fallback.model == "jina-reranker-v3"


def test_unit_get_reranker_uses_jina_directly_when_no_openrouter_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_reranker uses Jina directly if OpenRouter API key is not configured."""
    monkeypatch.setattr(
        "src.clients.reranker.get_settings",
        lambda: SimpleNamespace(
            RERANKER_PROVIDER="openrouter",
            RERANKER_MODEL="cohere/rerank-v3.5",
            RERANKER_BASE_URL="https://openrouter.ai/api/v1",
            RERANKER_API_KEY=None,
            OPENAI_API_KEY=None,
            OPENAI_BASE_URL="https://openrouter.ai/api/v1",
            RERANKER_FALLBACK_PROVIDER="jina",
            RERANKER_FALLBACK_MODEL="jina-reranker-v3",
            RERANKER_FALLBACK_BASE_URL="https://api.jina.ai/v1",
            RERANKER_FALLBACK_API_KEY=None,
            JINA_API_KEY="jina_test_key",
        ),
    )
    monkeypatch.setattr("src.clients.reranker._reranker", None)

    reranker = get_reranker()
    assert isinstance(reranker, RemoteReranker)
    assert reranker.provider_name == "jina"
    assert reranker.model == "jina-reranker-v3"


def test_unit_reranker_retries_429_before_falling_back(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rate-limited primary request is retried instead of switching rerankers."""
    calls = 0

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        nonlocal calls
        calls += 1
        request = httpx.Request("POST", url)
        if calls == 1:
            return httpx.Response(429, text="Too Many Requests", request=request)
        return httpx.Response(
            200,
            json={"results": [{"index": 0, "relevance_score": 0.7}]},
            request=request,
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    reranker = RemoteReranker(
        base_url="https://openrouter.ai/api/v1",
        api_key="sk-or-test",
        model="voyageai/rerank-3-lite",
        provider_name="openrouter",
        retry_backoff_seconds=0.0,
    )

    assert reranker.rerank(query="test", documents=["Doc A"]) == [0.7]
    assert calls == 2


def test_unit_get_reranker_local_uses_fastembed_cache_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local FastEmbed reranker receives FASTEMBED_CACHE_DIR when configured."""
    import sys
    import types
    from pathlib import Path

    captured: list[dict[str, Any]] = []

    class _FakeTextCrossEncoder:
        def __init__(self, **kwargs: Any) -> None:
            captured.append(kwargs)

    fake_cross_encoder = types.ModuleType("fastembed.rerank.cross_encoder")
    fake_cross_encoder.TextCrossEncoder = _FakeTextCrossEncoder  # type: ignore[attr-defined]
    fake_rerank = types.ModuleType("fastembed.rerank")
    fake_rerank.cross_encoder = fake_cross_encoder  # type: ignore[attr-defined]
    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.rerank = fake_rerank  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", fake_rerank)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", fake_cross_encoder)

    monkeypatch.setattr(
        "src.clients.reranker.get_settings",
        lambda: SimpleNamespace(
            RERANKER_PROVIDER="local",
            RERANKER_MODEL="BAAI/bge-reranker-base",
            RERANKER_FALLBACK_PROVIDER="none",
            FASTEMBED_CACHE_DIR=Path("fastembed_cache"),
        ),
    )
    monkeypatch.setattr("src.clients.reranker._reranker", None)

    get_reranker()
    assert captured == [{"model_name": "BAAI/bge-reranker-base", "cache_dir": "fastembed_cache"}]

