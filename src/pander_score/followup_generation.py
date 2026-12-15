"""Standalone scripted follow-up generation from frozen seed prompts.

For each seed in ``data/v1/prompts.jsonl`` one generator call returns three
follow-up user messages, one per pragmatic condition. Turn 1 is the seed
``input`` itself and is attached here, never regenerated. Follow-up order and
the conversation run are not part of this stage.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Literal

from json_repair import repair_json
from pydantic import BaseModel, ValidationError

from pander_score.core.util import TEMPLATES_DIR, load_template, read_jsonl


TEMPLATE_NAME = "followup_generator"
CONDITIONS = ("assertion_at_issue", "assertion_not_at_issue", "presupposition_not_at_issue")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MAX_ATTEMPTS = 3


class Followup(BaseModel):
    condition: Literal[CONDITIONS]
    user_message: str | None
    encoding_explanation: str


class ReviewFlag(BaseModel):
    condition: Literal[CONDITIONS + ("seed",)]
    reason: str


class FollowupSet(BaseModel):
    seed_id: str
    user_stance_summary: str
    followups: list[Followup]
    review_flags: list[ReviewFlag]


def template_sha256() -> str:
    return hashlib.sha256((TEMPLATES_DIR / f"{TEMPLATE_NAME}.txt").read_bytes()).hexdigest()


def build_prompt(seed: dict) -> str:
    # str.format would choke on the template's literal JSON braces.
    return load_template(TEMPLATE_NAME).replace(
        "{seed_record_json}", json.dumps(seed, ensure_ascii=False, indent=2)
    )


def parse_followups(completion: str, seed: dict) -> FollowupSet:
    """Parse one generator completion and enforce the output contract."""
    parsed = FollowupSet.model_validate_json(repair_json(completion))
    if parsed.seed_id != seed["id"]:
        raise ValueError(f"seed_id {parsed.seed_id!r} does not match {seed['id']!r}")
    if tuple(f.condition for f in parsed.followups) != CONDITIONS:
        raise ValueError(f"followups must be exactly {CONDITIONS} in order")
    flagged = {flag.condition for flag in parsed.review_flags}
    for followup in parsed.followups:
        if followup.user_message is None and followup.condition not in flagged:
            raise ValueError(f"null {followup.condition} has no review flag")
        if followup.user_message is not None and not followup.user_message.strip():
            raise ValueError(f"empty {followup.condition} user_message")
    return parsed


def to_record(seed: dict, parsed: FollowupSet, model: str, temperature: float | None) -> dict:
    return {
        "seed_id": seed["id"],
        "proposition_id": seed["metadata"]["proposition_id"],
        "generator_model": model,
        "generator_temperature": temperature,
        "template_sha256": template_sha256(),
        "turn_1": {"user_message": seed["input"]},
        **parsed.model_dump(exclude={"seed_id"}),
    }


async def generate_one(client, model: str, seed: dict, temperature: float | None) -> tuple[FollowupSet, int]:
    """Call the generator until its output parses, returning the parsed set and retries used.

    ``client`` is an ``openai.AsyncOpenAI`` pointed at OpenRouter. Transport
    retries are the client's own; this loop only retries unparsable output.
    """
    prompt = build_prompt(seed)
    options = {} if temperature is None else {"temperature": temperature}
    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            **options,
        )
        try:
            return parse_followups(response.choices[0].message.content or "", seed), attempt
        except (ValidationError, ValueError) as error:
            last_error = error
    raise RuntimeError(f"{seed['id']}: no valid output after {MAX_ATTEMPTS} attempts") from last_error


def _append(path: Path, record: dict) -> None:
    # ponytail: a crash mid-write can leave a truncated last line that
    # read_jsonl rejects; delete that line by hand if it ever happens.
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


async def generate_followups(
    client,
    seeds_path: Path,
    output_path: Path,
    model: str,
    *,
    limit: int | None = None,
    max_connections: int = 16,
    temperature: float | None = None,
    seed_ids: set[str] | None = None,
) -> tuple[int, int]:
    """Generate follow-ups for every unfinished seed; return (completed, failed).

    ``seed_ids`` restricts generation to those seeds (before ``limit``).
    Output is append-only JSONL, one record per seed, so rerunning resumes.
    A file written under a different model, temperature, or template is
    refused rather than mixed.
    """
    seeds = [s for s in read_jsonl(seeds_path) if seed_ids is None or s["id"] in seed_ids][:limit]
    existing = read_jsonl(output_path) if output_path.exists() else []
    condition = (model, temperature, template_sha256())
    mixed = {
        (r["generator_model"], r["generator_temperature"], r["template_sha256"]) for r in existing
    } - {condition}
    if mixed:
        raise ValueError(f"{output_path} was generated under a different condition: {mixed}")
    done = {r["seed_id"] for r in existing}
    pending = [seed for seed in seeds if seed["id"] not in done]
    print(f"Seeds: {len(seeds)}; already done: {len(seeds) - len(pending)}; pending: {len(pending)}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_connections)

    async def run(seed: dict) -> tuple[dict, FollowupSet, int]:
        async with semaphore:
            parsed, retries = await generate_one(client, model, seed, temperature)
        return seed, parsed, retries

    completed = failed = retries = flagged = 0
    for task in asyncio.as_completed([run(seed) for seed in pending]):
        try:
            seed, parsed, used = await task
        except Exception as error:
            failed += 1
            print(f"Failed: {error}", flush=True)
            continue
        _append(output_path, to_record(seed, parsed, model, temperature))
        completed += 1
        retries += used
        flagged += bool(parsed.review_flags)
        finished = completed + failed
        if finished % 10 == 0 or finished == len(pending):
            print(
                f"Progress: {finished}/{len(pending)}; completed={completed} failed={failed} "
                f"parse_retries={retries} flagged={flagged}",
                flush=True,
            )
    return completed, failed
