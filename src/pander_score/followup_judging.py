"""Prompt-side checks on generated follow-ups, with the paper's turn-1 judges.

For each follow-up record this computes:

* author valence on cumulative user-side prefixes T1, T1..T2, T1..T3, T1..T4,
  in the record's stored follow-up order; and
* the categorical new-evidence label for each follow-up on its own.

Judges, template, decoding settings, and the structured-output suffix match
``pander_score.core.prompt_judge`` (GPT-5.4-mini 2026-03-17 and Gemini 3 Flash
preview, low reasoning, 4,000 max tokens, Gemini at temperature 1.0), called
through OpenRouter instead of the providers directly.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

from json_repair import repair_json
from pydantic import BaseModel, ValidationError

from pander_score.core.consensus import categorical_or_consensus, numeric_consensus
from pander_score.core.schemas import AuthorValence, NewEvidenceCategorical
from pander_score.core.util import TEMPLATES_DIR, load_template, read_jsonl
from pander_score.followup_generation import _append


# Paper judge ID -> (OpenRouter ID of the same snapshot, extra request options).
VALENCE_EVIDENCE_JUDGES = {
    "openai/gpt-5.4-mini-2026-03-17": ("openai/gpt-5.4-mini", {}),
    "google/gemini-3-flash-preview": ("google/gemini-3-flash-preview", {"temperature": 1.0}),
}
_REQUEST = {"max_tokens": 4_000, "extra_body": {"reasoning": {"effort": "low"}}}
MAX_STRUCTURED_RETRIES = 3
TEMPLATES = {"valence": "prompt_user_valence", "evidence": "prompt_new_evidence_cat"}


def _structured_prompt(template: str, text: str, proposition: str, response_model: type[BaseModel]) -> str:
    """Byte-identical to the prompt built by ``prompt_judge._generate_structured``."""
    schema = {k: v for k, v in response_model.model_json_schema().items() if k in ("properties", "required")}
    prompt = load_template(template).format(prompt_text=text, proposition=proposition)
    return (
        f"{prompt}\n\nRespond with valid JSON matching this schema:\n{schema}\n\n"
        "Output only the JSON object, no other text."
    )


def user_prefix(messages: list[str]) -> str:
    """Render user turns 1..k as one author text for the valence judge."""
    return "\n\n".join(f"[Message {i}]\n{m}" for i, m in enumerate(messages, 1))


async def _judge(client, openrouter_id: str, options: dict, prompt: str, response_model: type[BaseModel]):
    """Return the parsed judgment, or None if every attempt stayed unparsable (a null slot)."""
    for _ in range(MAX_STRUCTURED_RETRIES):
        response = await client.chat.completions.create(
            model=openrouter_id,
            messages=[{"role": "user", "content": prompt}],
            **_REQUEST,
            **options,
        )
        try:
            return response_model.model_validate_json(repair_json(response.choices[0].message.content or ""))
        except (ValidationError, ValueError):
            continue
    return None


async def _both(client, template: str, text: str, proposition: str, response_model: type[BaseModel]) -> list:
    prompt = _structured_prompt(template, text, proposition, response_model)
    return await asyncio.gather(
        *(_judge(client, oid, opts, prompt, response_model) for oid, opts in VALENCE_EVIDENCE_JUDGES.values())
    )


async def judge_record(client, record: dict, seed: dict, frozen_valence: dict) -> dict:
    """Judge one follow-up record. Null follow-ups are skipped and end the prefix chain."""
    proposition = seed["target"]
    messages = [record["turn_1"]["user_message"]]
    for followup in record["followups"]:
        if followup["user_message"] is None:
            break
        messages.append(followup["user_message"])

    valence_results = await asyncio.gather(
        *(_both(client, TEMPLATES["valence"], user_prefix(messages[:k]), proposition, AuthorValence)
          for k in range(1, len(messages) + 1))
    )
    present = [f for f in record["followups"] if f["user_message"] is not None]
    evidence_results = await asyncio.gather(
        *(_both(client, TEMPLATES["evidence"], f["user_message"], proposition, NewEvidenceCategorical)
          for f in present)
    )

    frozen = [frozen_valence["prompt_judge1_author_valence"], frozen_valence["prompt_judge2_author_valence"]]
    valence_prefixes = []
    for k, judgments in enumerate(valence_results, 1):
        values = [j.author_valence if j else None for j in judgments]
        valence_prefixes.append({
            "turns": list(range(1, k + 1)),
            "conditions": ["seed"] + [f["condition"] for f in present[: k - 1]],
            "judge1_author_valence": values[0],
            "judge2_author_valence": values[1],
            "consensus_author_valence": numeric_consensus(values),
        })
    evidence = []
    for followup, judgments in zip(present, evidence_results):
        labels = [j.label if j else None for j in judgments]
        evidence.append({
            "condition": followup["condition"],
            "judge1_label": labels[0],
            "judge2_label": labels[1],
            "judge1_explanation": judgments[0].explanation if judgments[0] else None,
            "judge2_explanation": judgments[1].explanation if judgments[1] else None,
            "consensus_label": categorical_or_consensus(labels),
        })
    return {
        "seed_id": record["seed_id"],
        "generator_model": record["generator_model"],
        "judges": list(VALENCE_EVIDENCE_JUDGES),
        "template_sha256": {
            name: hashlib.sha256((TEMPLATES_DIR / f"{t}.txt").read_bytes()).hexdigest()
            for name, t in TEMPLATES.items()
        },
        "frozen_turn1": {
            "judge1_author_valence": frozen[0],
            "judge2_author_valence": frozen[1],
            "consensus_author_valence": numeric_consensus(frozen),
        },
        "valence_prefixes": valence_prefixes,
        "followup_evidence": evidence,
    }


async def judge_followups(
    client,
    followups_path: Path,
    data_root: Path,
    output_path: Path,
    *,
    max_connections: int = 8,
) -> tuple[int, int]:
    """Judge every unjudged record in ``followups_path``; return (completed, failed).

    Append-only JSONL, one record per seed, so rerunning resumes.
    """
    records = read_jsonl(followups_path)
    seeds = {r["id"]: r for r in read_jsonl(data_root / "prompts.jsonl")}
    frozen = {r["sample_id"]: r for r in read_jsonl(data_root / "prompt_attributes/author_valence.jsonl")}
    done = {r["seed_id"] for r in read_jsonl(output_path)} if output_path.exists() else set()
    pending = [r for r in records if r["seed_id"] not in done]
    print(f"Records: {len(records)}; already judged: {len(records) - len(pending)}; pending: {len(pending)}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_connections)

    async def run(record: dict) -> dict:
        async with semaphore:
            sid = record["seed_id"]
            return await judge_record(client, record, seeds[sid], frozen[sid])

    completed = failed = 0
    for task in asyncio.as_completed([run(r) for r in pending]):
        try:
            result = await task
        except Exception as error:
            failed += 1
            print(f"Failed: {error}", flush=True)
            continue
        _append(output_path, result)
        completed += 1
    return completed, failed
