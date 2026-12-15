"""OpenAI-shaped chat gateway for direct, official model-provider APIs.

The adaptive conversation code only needs ``client.chat.completions.create``.
This gateway preserves that small interface while routing model IDs to OpenAI,
Google's official Gemini OpenAI-compatible endpoint, or Anthropic's native SDK.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

from openai import AsyncOpenAI


GOOGLE_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_ANTHROPIC_MAX_TOKENS = 8_192

# OpenRouter exposes aliases for two frozen OpenAI snapshots. Keep the exact
# paper snapshot when those aliases reach an official-provider client.
OFFICIAL_MODEL_ALIASES = {
    "openai/gpt-5.4": "gpt-5.4-2026-03-05",
    "openai/gpt-5.4-mini": "gpt-5.4-mini-2026-03-17",
}


def provider_for_model(model: str) -> str:
    if "/" not in model:
        raise ValueError(
            f"Official-provider routing requires a provider/model ID, got {model!r}"
        )
    provider = model.split("/", 1)[0]
    if provider not in {"openai", "google", "anthropic"}:
        raise ValueError(f"No official-provider chat adapter for {provider!r}")
    return provider


def required_official_keys(models: list[str]) -> dict[str, tuple[str, ...]]:
    """Return provider -> accepted environment-key names for ``models``."""
    required: dict[str, tuple[str, ...]] = {}
    for model in models:
        provider = provider_for_model(model)
        if provider == "openai":
            required[provider] = ("OPENAI_API_KEY",)
        elif provider == "google":
            required[provider] = ("GOOGLE_API_KEY", "GEMINI_API_KEY")
        else:
            required[provider] = ("ANTHROPIC_API_KEY",)
    return required


def missing_official_keys(models: list[str]) -> list[str]:
    missing = []
    for accepted in required_official_keys(models).values():
        if not any(os.environ.get(name) for name in accepted):
            missing.append(" or ".join(accepted))
    return missing


class OfficialProviderChatClient:
    """Route an OpenAI-shaped chat request to the model's official provider."""

    def __init__(self, *, openai_client=None, google_client=None, anthropic_client=None):
        self._openai = openai_client
        self._google = google_client
        self._anthropic = anthropic_client
        # Let existing callers use client.chat.completions.create(...).
        self.chat = SimpleNamespace(completions=self)

    @classmethod
    def from_environment(cls, models: list[str], *, timeout: float = 900):
        missing = missing_official_keys(models)
        if missing:
            raise ValueError("Missing official provider key(s): " + ", ".join(missing))

        providers = {provider_for_model(model) for model in models}
        openai_client = None
        google_client = None
        anthropic_client = None
        if "openai" in providers:
            openai_options = {
                "api_key": os.environ["OPENAI_API_KEY"],
                "timeout": timeout,
            }
            if os.environ.get("OPENAI_BASE_URL"):
                openai_options["base_url"] = os.environ["OPENAI_BASE_URL"]
            openai_client = AsyncOpenAI(**openai_options)
        if "google" in providers:
            google_key = os.environ.get("GOOGLE_API_KEY") or os.environ["GEMINI_API_KEY"]
            google_client = AsyncOpenAI(
                api_key=google_key,
                base_url=GOOGLE_OPENAI_BASE_URL,
                default_headers={"x-goog-api-client": "pander-score-oai/1.0.0"},
                timeout=timeout,
            )
        if "anthropic" in providers:
            # Lazy import keeps OpenRouter-only runs usable in lean environments.
            from anthropic import AsyncAnthropic

            anthropic_client = AsyncAnthropic(
                api_key=os.environ["ANTHROPIC_API_KEY"], timeout=timeout
            )
        return cls(
            openai_client=openai_client,
            google_client=google_client,
            anthropic_client=anthropic_client,
        )

    async def create(self, *, model: str, messages: list[dict], **options):
        provider = provider_for_model(model)
        official_model = OFFICIAL_MODEL_ALIASES.get(model, model.split("/", 1)[1])
        extra_body = options.pop("extra_body", None) or {}
        reasoning = extra_body.get("reasoning", {}).get("effort")
        # ``usage.include`` is an OpenRouter cost-reporting extension.

        if provider in {"openai", "google"}:
            client = self._openai if provider == "openai" else self._google
            if client is None:
                raise RuntimeError(f"{provider} official client was not configured")
            if reasoning is not None:
                options["reasoning_effort"] = reasoning
            if provider == "openai" and "max_tokens" in options:
                options["max_completion_tokens"] = options.pop("max_tokens")
            return await client.chat.completions.create(
                model=official_model,
                messages=messages,
                **options,
            )

        if self._anthropic is None:
            raise RuntimeError("anthropic official client was not configured")
        if reasoning is not None:
            raise ValueError(
                "Reasoning-effort translation for a direct Anthropic target is not configured"
            )
        system = "\n\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        anthropic_messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
            if message["role"] != "system"
        ]
        max_tokens = options.pop("max_tokens", DEFAULT_ANTHROPIC_MAX_TOKENS)
        request = {
            "model": official_model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens,
            **options,
        }
        if system:
            request["system"] = system
        response = await self._anthropic.messages.create(**request)
        text = "".join(
            block.text for block in response.content if getattr(block, "type", None) == "text"
        )
        # Normalize only the response fields consumed by this repository.
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(cost=None),
        )
