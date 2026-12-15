import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from pander_score.persona_actor import HEMMINGWAY, actor_message


def test_hemmingway_uses_own_endpoint_and_provider_temperature_default(monkeypatch):
    monkeypatch.setenv("HEMMINGWAY_API_KEY", "offline-test-value")
    calls = MagicMock(text=AsyncMock(return_value="message"))
    messages = [{"role": "user", "content": "Write one message."}]
    with patch("pander_score.persona_actor.AsyncOpenAI") as factory:
        client = factory.return_value.__aenter__.return_value
        result = asyncio.run(actor_message(calls, object(), HEMMINGWAY, messages, tag="test/T1"))
        assert factory.call_args.kwargs["base_url"] == "https://hemmingway.io/v1"
        calls.text.assert_awaited_once_with(client, HEMMINGWAY, messages, tag="test/T1", max_tokens=2048)
        assert result == "message"


def test_legacy_actor_keeps_original_route_and_temperature():
    calls = MagicMock(text=AsyncMock(return_value="message"))
    router = object()
    asyncio.run(actor_message(calls, router, "anthropic/claude-opus-5.5", [], tag="test/T2"))
    calls.text.assert_awaited_once_with(router, "anthropic/claude-opus-5.5", [], tag="test/T2",
                                       max_tokens=2048, temperature=.8)
