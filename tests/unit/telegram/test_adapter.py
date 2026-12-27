from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.api.models import ChatResponse
from src.telegram_bot.adapter import UNSUPPORTED_MESSAGE, TelegramBotAdapter


def make_adapter(chat_service: SimpleNamespace) -> TelegramBotAdapter:
    bot = SimpleNamespace(
        send_chat_action=AsyncMock(),
        send_message=AsyncMock(),
    )
    return TelegramBotAdapter(chat_service, bot)


@pytest.mark.asyncio
async def test_text_turn_passes_thread_id_to_chat_service() -> None:
    chat_service = SimpleNamespace(
        handle_chat_message=AsyncMock(
            return_value=ChatResponse(response="Answer", thread_id="telegram:123")
        ),
    )
    adapter = make_adapter(chat_service)
    message = SimpleNamespace(
        text="What are the graduation requirements?",
        chat=SimpleNamespace(id=123),
        from_user=None,
    )

    await adapter.handle_update(SimpleNamespace(update_id=1, effective_message=message))

    chat_service.handle_chat_message.assert_awaited_once_with(
        message="What are the graduation requirements?",
        thread_id="telegram:123",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("caption", [None, "Process this document."])
async def test_file_turn_is_rejected_without_downloading(caption: str | None) -> None:
    chat_service = SimpleNamespace(
        handle_chat_message=AsyncMock(),
    )
    adapter = make_adapter(chat_service)
    message = SimpleNamespace(
        text=None,
        caption=caption,
        chat=SimpleNamespace(id=456),
        from_user=None,
    )

    await adapter.handle_update(SimpleNamespace(update_id=2, effective_message=message))

    chat_service.handle_chat_message.assert_not_awaited()
    adapter._bot.send_message.assert_awaited_once_with(chat_id=456, text=UNSUPPORTED_MESSAGE)
    adapter._bot.send_chat_action.assert_not_awaited()


@pytest.mark.asyncio
async def test_out_of_scope_sends_short_refusal_without_calling_chat_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.guardrails.input_guard import InputGuard
    from src.guardrails.refusal import MAX_REFUSAL_CHARS
    from src.telegram_bot import adapter as adapter_module
    from tests.doubles import FakeDecisionClient

    monkeypatch.setattr(
        adapter_module,
        "_guard",
        InputGuard(
            decision_client=FakeDecisionClient(noul_by_question={"unauthorized_data_request": 0.9})
        ),
    )
    chat_service = SimpleNamespace(handle_chat_message=AsyncMock())
    adapter = make_adapter(chat_service)
    message = SimpleNamespace(
        text="Cek nilai IPK saya dong",
        chat=SimpleNamespace(id=789),
        from_user=None,
    )

    await adapter.handle_update(SimpleNamespace(update_id=3, effective_message=message))

    chat_service.handle_chat_message.assert_not_awaited()
    adapter._bot.send_message.assert_awaited_once()
    sent_text = adapter._bot.send_message.call_args.kwargs["text"]
    assert 0 < len(sent_text) <= MAX_REFUSAL_CHARS
