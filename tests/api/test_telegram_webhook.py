"""HTTP-layer and lifecycle tests for ``POST /telegram/webhook``."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from telegram import Bot
from telegram.request import HTTPXRequest

from src.api import lifespan
from src.api.routes import telegram as telegram_route
from src.config import get_settings
from src.utils.vector_store import VectorStoreTools

VALID_SECRET = "test-webhook-secret_123"
SAMPLE_UPDATE: dict[str, Any] = {
    "update_id": 1001,
    "message": {
        "message_id": 10,
        "date": 1700000000,
        "chat": {"id": 999, "type": "private"},
        "from": {"id": 999, "is_bot": False, "first_name": "Tester"},
        "text": "What are the graduation requirements?",
    },
}


def _make_mock_bot(
    recorded: list[tuple[str, str]],
) -> Bot:
    def handler(request: httpx.Request) -> httpx.Response:
        recorded.append((request.url.path, request.read().decode()))
        if request.url.path.endswith("/getMe"):
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": {
                        "id": 123456,
                        "is_bot": True,
                        "first_name": "PASsistant",
                        "username": "passistant_test_bot",
                    },
                },
            )
        if request.url.path.endswith(("/setWebhook", "/sendChatAction")):
            return httpx.Response(200, json={"ok": True, "result": True})
        return httpx.Response(
            200,
            json={
                "ok": True,
                "result": {
                    "message_id": 11,
                    "date": 1700000001,
                    "chat": {"id": 999, "type": "private"},
                    "text": "ok",
                },
            },
        )

    transport = httpx.MockTransport(handler)
    return Bot(
        token="123456:TEST-TOKEN",
        request=HTTPXRequest(httpx_kwargs={"transport": transport}),
        get_updates_request=HTTPXRequest(httpx_kwargs={"transport": transport}),
    )


@pytest.fixture(autouse=True)
def _clear_telegram_caches() -> Any:
    telegram_route.get_telegram_adapter.cache_clear()
    telegram_route.get_telegram_bot.cache_clear()
    yield
    telegram_route.get_telegram_adapter.cache_clear()
    telegram_route.get_telegram_bot.cache_clear()


async def test_telegram_webhook_auth_and_payload_guards(
    api_client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Webhook enforces enabled flag, configured secret, header match, and valid payload."""
    settings = get_settings()

    monkeypatch.setattr(settings, "TELEGRAM_ENABLED", False)
    disabled = await api_client.post("/telegram/webhook", json=SAMPLE_UPDATE)
    assert disabled.status_code == 404

    monkeypatch.setattr(settings, "TELEGRAM_ENABLED", True)
    monkeypatch.setattr(settings, "TELEGRAM_WEBHOOK_SECRET_TOKEN", None)
    unconfigured = await api_client.post("/telegram/webhook", json=SAMPLE_UPDATE)
    assert unconfigured.status_code == 503

    monkeypatch.setattr(settings, "TELEGRAM_WEBHOOK_SECRET_TOKEN", VALID_SECRET)
    missing_header = await api_client.post("/telegram/webhook", json=SAMPLE_UPDATE)
    assert missing_header.status_code == 403

    wrong_header = await api_client.post(
        "/telegram/webhook",
        json=SAMPLE_UPDATE,
        headers={"X-Telegram-Bot-Api-Secret-Token": "wrong-secret"},
    )
    assert wrong_header.status_code == 403

    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "123456:TEST-TOKEN")
    recorded: list[tuple[str, str]] = []
    bot = _make_mock_bot(recorded)
    monkeypatch.setattr(telegram_route, "Bot", lambda token: bot)
    malformed = await api_client.post(
        "/telegram/webhook",
        json={"not_an_update": True},
        headers={"X-Telegram-Bot-Api-Secret-Token": VALID_SECRET},
    )
    assert malformed.status_code == 400
    await telegram_route.aclose_telegram_bot()


async def test_telegram_webhook_acknowledges_and_replies_via_chat_service(
    api_client: httpx.AsyncClient,
    chat_backend: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A valid webhook request returns 200 and dispatches the chat reply in the background."""
    settings = get_settings()
    monkeypatch.setattr(settings, "TELEGRAM_ENABLED", True)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "123456:TEST-TOKEN")
    monkeypatch.setattr(settings, "TELEGRAM_WEBHOOK_SECRET_TOKEN", VALID_SECRET)

    recorded: list[tuple[str, str]] = []
    bot = _make_mock_bot(recorded)
    monkeypatch.setattr(telegram_route, "Bot", lambda token: bot)

    response = await api_client.post(
        "/telegram/webhook",
        json=SAMPLE_UPDATE,
        headers={"X-Telegram-Bot-Api-Secret-Token": VALID_SECRET},
    )

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert any(path.endswith("/sendChatAction") for path, _ in recorded)
    assert any(path.endswith("/sendMessage") for path, _ in recorded)
    await telegram_route.aclose_telegram_bot()


async def test_initialize_telegram_webhook_registers_with_secret_and_shuts_down(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lifespan initializes the bot, registers setWebhook with secret_token, and closes httpx clients."""
    settings = get_settings()
    webhook_url = "https://demo.ngrok-free.app/telegram/webhook"
    monkeypatch.setattr(settings, "TELEGRAM_ENABLED", True)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "123456:TEST-TOKEN")
    monkeypatch.setattr(settings, "TELEGRAM_WEBHOOK_URL", webhook_url)
    monkeypatch.setattr(settings, "TELEGRAM_WEBHOOK_SECRET_TOKEN", VALID_SECRET)
    monkeypatch.setattr(VectorStoreTools, "warm_up", lambda self: None)

    recorded: list[tuple[str, str]] = []
    bot = _make_mock_bot(recorded)
    monkeypatch.setattr(telegram_route, "Bot", lambda token: bot)

    async with lifespan(app):
        assert bot._requests_initialized is True

    assert bot._requests_initialized is False
    assert bot._request[0]._client.is_closed
    assert bot._request[1]._client.is_closed

    set_webhook_calls = [body for path, body in recorded if path.endswith("/setWebhook")]
    assert len(set_webhook_calls) == 1
    params = httpx.QueryParams(set_webhook_calls[0])
    assert params["url"] == webhook_url
    assert params["secret_token"] == VALID_SECRET
    assert json.loads(params["allowed_updates"]) == ["message"]


async def test_initialize_telegram_webhook_skips_registration_without_secret(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Startup initializes the bot but refuses to register a webhook when secret_token is unset."""
    settings = get_settings()
    monkeypatch.setattr(settings, "TELEGRAM_ENABLED", True)
    monkeypatch.setattr(settings, "TELEGRAM_BOT_TOKEN", "123456:TEST-TOKEN")
    monkeypatch.setattr(
        settings, "TELEGRAM_WEBHOOK_URL", "https://demo.ngrok-free.app/telegram/webhook"
    )
    monkeypatch.setattr(settings, "TELEGRAM_WEBHOOK_SECRET_TOKEN", None)

    recorded: list[tuple[str, str]] = []
    bot = _make_mock_bot(recorded)
    monkeypatch.setattr(telegram_route, "Bot", lambda token: bot)

    with caplog.at_level(logging.ERROR):
        await telegram_route.initialize_telegram_webhook()

    assert bot._requests_initialized is True
    assert not any(path.endswith("/setWebhook") for path, _ in recorded)
    assert any(
        getattr(record, "event", None) == "telegram_webhook_secret_missing"
        for record in caplog.records
    )
    await telegram_route.aclose_telegram_bot()


async def test_lifespan_continues_when_telegram_webhook_startup_fails(
    app: FastAPI,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Telegram webhook startup errors are logged without blocking the rest of the API."""
    monkeypatch.setattr(VectorStoreTools, "warm_up", lambda self: None)

    async def fail_init() -> None:
        raise RuntimeError("Telegram unreachable")

    monkeypatch.setattr("src.api.initialize_telegram_webhook", fail_init)

    with caplog.at_level(logging.ERROR):
        async with lifespan(app):
            pass

    assert any(
        getattr(record, "event", None) == "telegram_webhook_init_failed"
        for record in caplog.records
    )
