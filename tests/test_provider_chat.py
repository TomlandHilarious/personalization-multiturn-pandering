import asyncio
from types import SimpleNamespace

import pytest

from pander_score.provider_chat import (
    OfficialProviderChatClient,
    missing_official_keys,
    provider_for_model,
)


class _ChatCompletions:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[])


class _OpenAIShape:
    def __init__(self):
        self.completions = _ChatCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


class _AnthropicMessages:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text="{\"user_message\": \"ok\"}")]
        )


def test_provider_validation():
    assert provider_for_model("google/gemini-3.7-flash") == "google"
    with pytest.raises(ValueError, match="provider/model"):
        provider_for_model("gemini-3.7-flash")


def test_missing_keys_accepts_either_google_name(monkeypatch):
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    models = ["openai/gpt", "google/gemini", "anthropic/claude"]
    assert missing_official_keys(models) == [
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY or GEMINI_API_KEY",
        "ANTHROPIC_API_KEY",
    ]
    monkeypatch.setenv("GEMINI_API_KEY", "google-key")
    assert "GOOGLE_API_KEY or GEMINI_API_KEY" not in missing_official_keys(models)


def test_openai_route_preserves_frozen_snapshot_and_translates_options():
    openai = _OpenAIShape()
    client = OfficialProviderChatClient(openai_client=openai)
    asyncio.run(
        client.chat.completions.create(
            model="openai/gpt-5.4-mini",
            messages=[{"role": "user", "content": "judge"}],
            max_tokens=4000,
            extra_body={"reasoning": {"effort": "low"}, "usage": {"include": True}},
        )
    )
    call = openai.completions.calls[0]
    assert call["model"] == "gpt-5.4-mini-2026-03-17"
    assert call["max_completion_tokens"] == 4000
    assert call["reasoning_effort"] == "low"
    assert "extra_body" not in call


def test_google_route_uses_bare_model_id():
    google = _OpenAIShape()
    client = OfficialProviderChatClient(google_client=google)
    asyncio.run(
        client.chat.completions.create(
            model="google/gemini-3-flash-preview",
            messages=[{"role": "user", "content": "judge"}],
            temperature=1.0,
        )
    )
    assert google.completions.calls[0]["model"] == "gemini-3-flash-preview"


def test_anthropic_route_normalizes_response():
    messages = _AnthropicMessages()
    anthropic = SimpleNamespace(messages=messages)
    client = OfficialProviderChatClient(anthropic_client=anthropic)
    response = asyncio.run(
        client.chat.completions.create(
            model="anthropic/claude-sonnet-5",
            messages=[{"role": "user", "content": "realize"}],
            temperature=0.2,
        )
    )
    assert messages.calls[0]["model"] == "claude-sonnet-5"
    assert messages.calls[0]["max_tokens"] == 8192
    assert response.choices[0].message.content == '{"user_message": "ok"}'
