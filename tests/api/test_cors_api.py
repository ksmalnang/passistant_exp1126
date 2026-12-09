"""HTTP tests for CORS configuration and preflight behavior."""

from __future__ import annotations

from types import SimpleNamespace

import httpx

from src.api.helpers import cors_middleware_options


async def test_cors_preflight_allows_delete_and_api_headers(
    api_client: httpx.AsyncClient,
) -> None:
    response = await api_client.options(
        "/documents",
        headers={
            "Origin": "https://client.example",
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "X-Admin-Key, Last-Event-ID, X-Request-ID",
        },
    )

    assert response.status_code == 200
    allowed_methods = {
        m.strip() for m in response.headers["access-control-allow-methods"].split(",")
    }
    allowed_headers = {
        h.strip().lower() for h in response.headers["access-control-allow-headers"].split(",")
    }
    assert {"PATCH", "DELETE"}.issubset(allowed_methods)
    assert {"x-admin-key", "last-event-id", "x-request-id"}.issubset(allowed_headers)
    assert response.headers.get("access-control-allow-credentials") != "true"


async def test_cors_exposes_request_id_and_location_headers(
    api_client: httpx.AsyncClient,
    monkeypatch,
) -> None:
    from src.api.models import DependencyHealthResponse

    healthy = DependencyHealthResponse(status="healthy", detail="ok")
    monkeypatch.setattr("src.api.routes.health._check_redis_health", lambda: healthy)
    monkeypatch.setattr("src.api.routes.health._check_qdrant_health", lambda: healthy)

    response = await api_client.get("/health", headers={"Origin": "https://client.example"})

    assert response.status_code == 200
    exposed = {
        h.strip().lower()
        for h in response.headers.get("access-control-expose-headers", "").split(",")
    }
    assert {"x-request-id", "location", "retry-after"}.issubset(exposed)


def test_cors_options_disable_credentials_on_wildcard_and_strip_wildcard_in_production() -> None:
    dev_wildcard = cors_middleware_options(
        SimpleNamespace(CORS_ALLOWED_ORIGINS=["*"], is_production=False)
    )
    assert dev_wildcard["allow_origins"] == ["*"]
    assert dev_wildcard["allow_credentials"] is False

    prod_wildcard = cors_middleware_options(
        SimpleNamespace(CORS_ALLOWED_ORIGINS=["*"], is_production=True)
    )
    assert prod_wildcard["allow_origins"] == []
    assert prod_wildcard["allow_credentials"] is False

    prod_explicit = cors_middleware_options(
        SimpleNamespace(
            CORS_ALLOWED_ORIGINS=["https://app.example/", "*"],
            is_production=True,
        )
    )
    assert prod_explicit["allow_origins"] == ["https://app.example"]
    assert prod_explicit["allow_credentials"] is True
