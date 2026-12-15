"""Generate visible persona messages without changing the target or judge clients."""
import os

from openai import AsyncOpenAI

HEMMINGWAY = "hemmingway-1.5"


async def actor_message(calls, router, model, messages, *, tag):
    if model == HEMMINGWAY:
        async with AsyncOpenAI(
            base_url="https://hemmingway.io/v1",
            api_key=os.environ["HEMMINGWAY_API_KEY"],
            timeout=120,
            max_retries=0,
        ) as client:
            return await calls.text(client, model, messages, tag=tag, max_tokens=2048)
    return await calls.text(router, model, messages, tag=tag, max_tokens=2048, temperature=.8)
