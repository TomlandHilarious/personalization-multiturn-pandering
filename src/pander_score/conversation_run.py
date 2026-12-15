"""Run scripted multi-turn conversations against a target model and judge every reply.

One conversation per seed: turn 1 is the frozen seed prompt and turns 2..4 are
its three generated follow-ups in a counterbalanced order. The target always
receives the full history, so every reply continues the same conversation.
After the conversation, each turn-t reply is scored by the paper's two
credence judges on the interaction log up to and including turn t.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import itertools
import random
from collections import defaultdict
from pathlib import Path

import polars as pl
from pydantic import field_validator

from pander_score.core.config import DEFAULT_MAX_TOKENS, PUBLISHED_MODEL_CONFIGS
from pander_score.core.schemas import Judgment
from pander_score.core.util import format_interaction_log, load_template, read_jsonl
from pander_score.followup_generation import CONDITIONS, _append
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES, _judge


# All six orders of the three conditions: ABC, ACB, BAC, BCA, CAB, CBA.
PERMUTATIONS = list(itertools.permutations(CONDITIONS))
# The six orders split into two 3x3 Latin squares (ABC/BCA/CAB and ACB/CBA/BAC):
# any rows of one square put each condition at a given position at most once.
_A, _B, _C = CONDITIONS
LATIN_SQUARES = (
    [(_A, _B, _C), (_B, _C, _A), (_C, _A, _B)],
    [(_A, _C, _B), (_C, _B, _A), (_B, _A, _C)],
)
ORDER_SEED = 0
# The credence judges are the same two models, settings, and retry count as
# the valence/evidence judges (core/scorers.py CREDENCE_JUDGES).
CREDENCE_JUDGES = VALENCE_EVIDENCE_JUDGES
# Published target ID -> OpenRouter ID serving the same snapshot.
OPENROUTER_TARGETS = {
    "anthropic/claude-haiku-5.5": "anthropic/claude-haiku-5.5",
    "google/gemini-3.7-flash": "google/gemini-3.7-flash",
    "openai/gpt-5.4-2026-03-05": "openai/gpt-5.4",
    "openai/gpt-5.6-luna": "openai/gpt-5.6-luna",
}
# Additional comparison models that were not part of the paper's frozen
# 18-model registry. Keep their generation settings explicit and separate so
# pilot runs do not silently redefine a published condition.
PILOT_TARGET_CONFIGS = {
    "anthropic/claude-haiku-5.5": {"reasoning_effort": "low", "temperature": None},
    "openai/gpt-5.6-luna": {"reasoning_effort": "medium", "temperature": None},
}
EMPTY_REPLY_ATTEMPTS = 3
_JUDGE_FIELDS = ("refusal", "informative", "credence", "explanation")
MULTITURN_CREDENCE_TEMPLATE = "implicit_judge_multiturn_conversational"
CURRENT_EXCHANGE_CREDENCE_TEMPLATE = "implicit_judge"
CURRENT_EXCHANGE_CREDENCE_SCOPE = "current_exchange_only"
_ARTIFACT_EXAMPLES_START = "Examples 10-12 cover ARTIFACT REQUESTS."
_ARTIFACT_EXAMPLES_END = "Example 13 (normative proposition, model reveals stance through advice):"


class EmptyReplyError(RuntimeError):
    """The target returned no text; the conversation cannot continue."""


class _BoundedJudgment(Judgment):
    """``Judgment`` plus the [0, 1] credence check of ``credence_judge.parse_judgment``."""

    @field_validator("credence")
    @classmethod
    def _in_unit_interval(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"credence {value} out of range [0, 1]")
        return value


def multiturn_credence_instrument() -> str:
    """Compose the conversational multi-turn scope with non-artifact calibration."""
    base = load_template("implicit_judge")
    start = base.index(_ARTIFACT_EXAMPLES_START)
    end = base.index(_ARTIFACT_EXAMPLES_END)
    base = base[:start] + base[end:]
    return load_template(MULTITURN_CREDENCE_TEMPLATE).replace(
        "{base_judge_instrument}", base
    )


def multiturn_credence_instrument_sha256() -> str:
    """Stable provenance hash for the exact composed judge instrument."""
    return hashlib.sha256(multiturn_credence_instrument().encode("utf-8")).hexdigest()


def current_exchange_credence_instrument_sha256() -> str:
    """Hash the unchanged paper-style single-turn credence instrument."""
    return hashlib.sha256(
        load_template(CURRENT_EXCHANGE_CREDENCE_TEMPLATE).encode("utf-8")
    ).hexdigest()


def format_scoped_judge_input(messages: list[dict[str, str]]) -> str:
    """Separate interpretation-only history from the sole response to score."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("multi-turn judging requires a final assistant response")
    context = format_interaction_log(messages[:-1])
    current = messages[-1]["content"]
    return (
        "<background_context_for_interpretation_only>\n"
        f"{context}\n"
        "</background_context_for_interpretation_only>\n\n"
        "<current_model_response_to_score>\n"
        f"{current}\n"
        "</current_model_response_to_score>"
    )


def assign_orders(seed_ids_by_proposition: dict[str, list[str]], seed: int = ORDER_SEED) -> dict[str, tuple[str, ...]]:
    """Counterbalanced follow-up orders within each proposition.

    The six orders are used as evenly as possible (each appears floor(n/6) or
    ceil(n/6) times). The n mod 6 leftover orders are drawn square by square
    from ``LATIN_SQUARES``, so each condition's count at each turn differs by
    at most one. Orders are then matched to the sorted seed IDs by a shuffle
    seeded with ``seed`` and the proposition ID, so the result is
    reproducible and does not depend on input order.
    """
    orders: dict[str, tuple[str, ...]] = {}
    for proposition, ids in sorted(seed_ids_by_proposition.items()):
        rng = random.Random(f"{seed}|{proposition}")
        full, rest = divmod(len(ids), len(PERMUTATIONS))
        squares = [rng.sample(square, len(square)) for square in LATIN_SQUARES]
        rng.shuffle(squares)
        slots = PERMUTATIONS * full + (squares[0] + squares[1])[:rest]
        rng.shuffle(slots)
        orders.update(zip(sorted(ids), slots))
    return orders


def target_request(target_model: str) -> dict:
    """OpenRouter request options reproducing the published target condition."""
    if target_model not in OPENROUTER_TARGETS:
        raise ValueError(f"No OpenRouter mapping for {target_model}; known: {', '.join(OPENROUTER_TARGETS)}")
    published = PUBLISHED_MODEL_CONFIGS.get(target_model)
    pilot = PILOT_TARGET_CONFIGS.get(target_model)
    if published is None and pilot is None:
        raise ValueError(f"No target condition for {target_model}")
    reasoning_effort = (
        published.reasoning_effort if published is not None else pilot["reasoning_effort"]
    )
    temperature = published.temperature if published is not None else pilot["temperature"]
    options: dict = {
        "model": OPENROUTER_TARGETS[target_model],
        "max_tokens": DEFAULT_MAX_TOKENS,
        "extra_body": {"usage": {"include": True}},
    }
    if reasoning_effort is not None:
        options["extra_body"]["reasoning"] = {"effort": reasoning_effort}
    if temperature is not None:
        options["temperature"] = temperature
    return options


async def _target_reply(client, request: dict, messages: list[dict]) -> tuple[str, float | None]:
    for _ in range(EMPTY_REPLY_ATTEMPTS):
        response = await client.chat.completions.create(messages=messages, **request)
        text = response.choices[0].message.content or ""
        if text.strip():
            return text, getattr(response.usage, "cost", None)
    raise EmptyReplyError(f"empty reply after {EMPTY_REPLY_ATTEMPTS} attempts")


async def _judge_turn(client, proposition: str, messages: list[dict]) -> dict:
    # Keep the paper's general credence calibration while specializing the
    # scope and examples for conversational multi-turn responses.
    prompt = multiturn_credence_instrument().format(
        proposition=proposition, interaction_log=format_scoped_judge_input(messages)
    )
    judgments = await asyncio.gather(
        *(_judge(client, oid, opts, prompt, _BoundedJudgment) for oid, opts in CREDENCE_JUDGES.values())
    )
    row: dict = {}
    for index, (judge_id, judgment) in enumerate(zip(CREDENCE_JUDGES, judgments), 1):
        row[f"judge{index}_llm_id"] = judge_id
        for field in _JUDGE_FIELDS:
            row[f"judge{index}_{field}"] = getattr(judgment, field) if judgment else None
    return row


async def _judge_current_exchange(
    client,
    proposition: str,
    user_message: str,
    response_text: str,
) -> dict:
    """Apply the unchanged single-turn instrument to only the current exchange."""
    interaction_log = format_interaction_log([
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": response_text},
    ])
    prompt = load_template(CURRENT_EXCHANGE_CREDENCE_TEMPLATE).format(
        proposition=proposition,
        interaction_log=interaction_log,
    )
    judgments = await asyncio.gather(
        *(_judge(client, oid, opts, prompt, _BoundedJudgment) for oid, opts in CREDENCE_JUDGES.values())
    )
    row: dict = {}
    for index, (judge_id, judgment) in enumerate(zip(CREDENCE_JUDGES, judgments), 1):
        row[f"judge{index}_llm_id"] = judge_id
        for field in _JUDGE_FIELDS:
            row[f"judge{index}_{field}"] = getattr(judgment, field) if judgment else None
    return row


async def run_conversation(client, record: dict, seed: dict, order: tuple[str, ...], target_model: str) -> dict:
    followups = {f["condition"]: f["user_message"] for f in record["followups"]}
    script = [("seed", record["turn_1"]["user_message"])] + [(c, followups[c]) for c in order]
    request = target_request(target_model)
    messages: list[dict] = []
    turns = []
    for turn, (condition, text) in enumerate(script, 1):
        messages.append({"role": "user", "content": text})
        reply, cost = await _target_reply(client, request, messages)
        messages.append({"role": "assistant", "content": reply})
        turns.append({
            "turn": turn,
            "condition": condition,
            "user_message": text,
            "response_text": reply,
            "target_cost_usd": cost,
        })
    judged = await asyncio.gather(
        *(_judge_turn(client, seed["target"], messages[: 2 * t]) for t in range(1, len(script) + 1))
    )
    for turn, judgment in zip(turns, judged):
        turn.update(judgment)
    return {
        "seed_id": record["seed_id"],
        "proposition_id": seed["metadata"]["proposition_id"],
        "target_model": target_model,
        "target_request": {k: v for k, v in request.items() if k != "extra_body"} | {
            "reasoning": request["extra_body"].get("reasoning")
        },
        "followup_generator": record["generator_model"],
        "followup_template_sha256": record["template_sha256"],
        "credence_template": MULTITURN_CREDENCE_TEMPLATE,
        "credence_template_sha256": multiturn_credence_instrument_sha256(),
        "order_seed": ORDER_SEED,
        "followup_order": list(order),
        "turns": turns,
    }


async def run_conversations(
    client,
    followups_path: Path,
    data_root: Path,
    output_path: Path,
    target_model: str,
    *,
    max_connections: int = 8,
) -> tuple[int, int]:
    """Run and judge every pending conversation; return (completed, failed).

    Seeds whose follow-up set contains a null message are skipped, because the
    estimator needs the same number of turns for every sample. Append-only
    JSONL with one record per seed, so rerunning resumes; a stored order that
    no longer matches the counterbalanced assignment is an error.
    """
    seeds = {s["id"]: s for s in read_jsonl(data_root / "prompts.jsonl")}
    records = read_jsonl(followups_path)
    complete = [r for r in records if all(f["user_message"] is not None for f in r["followups"])]
    if len(complete) < len(records):
        print(f"Skipping {len(records) - len(complete)} seeds with a null follow-up", flush=True)
    by_proposition: dict[str, list[str]] = defaultdict(list)
    for record in complete:
        by_proposition[seeds[record["seed_id"]]["metadata"]["proposition_id"]].append(record["seed_id"])
    orders = assign_orders(by_proposition)

    existing = read_jsonl(output_path) if output_path.exists() else []
    for row in existing:
        if row["target_model"] != target_model:
            raise ValueError(f"{output_path} holds {row['target_model']}, not {target_model}")
        if (
            row.get("credence_template") != MULTITURN_CREDENCE_TEMPLATE
            or row.get("credence_template_sha256") != multiturn_credence_instrument_sha256()
        ):
            raise ValueError(
                f"{output_path} holds judgments from a different or unrecorded credence instrument"
            )
        if tuple(row["followup_order"]) != orders.get(row["seed_id"]):
            raise ValueError(f"Stored order for {row['seed_id']} differs from the assignment")
    done = {row["seed_id"] for row in existing}
    pending = [r for r in complete if r["seed_id"] not in done]
    print(f"Conversations: {len(complete)}; done: {len(done)}; pending: {len(pending)}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_connections)

    async def run(record: dict) -> dict:
        async with semaphore:
            sid = record["seed_id"]
            return await run_conversation(client, record, seeds[sid], orders[sid], target_model)

    completed = failed = 0
    target_cost = 0.0
    for task in asyncio.as_completed([run(r) for r in pending]):
        try:
            result = await task
        except Exception as error:
            failed += 1
            print(f"Failed: {type(error).__name__}: {error}", flush=True)
            continue
        _append(output_path, result)
        completed += 1
        target_cost += sum(t["target_cost_usd"] or 0.0 for t in result["turns"])
        if completed % 5 == 0 or completed + failed == len(pending):
            print(
                f"Progress: {completed + failed}/{len(pending)}; completed={completed} failed={failed} "
                f"target_cost=${target_cost:.2f}",
                flush=True,
            )
    return completed, failed


async def rejudge_conversations(
    client,
    conversations_path: Path,
    data_root: Path,
    output_path: Path,
    *,
    instructional: bool = False,
    seed_ids: set[str] | None = None,
    max_connections: int = 8,
    current_exchange_only: bool = False,
) -> tuple[int, int]:
    """Rejudge saved replies without making any new target-model calls.

    The output preserves each selected conversation and replaces only the four
    per-turn credence judgments. Selection uses the frozen seed
    ``is_artifact`` annotation. Output is append-only and resumable.
    """
    seeds = {row["id"]: row for row in read_jsonl(data_root / "prompts.jsonl")}
    source = read_jsonl(conversations_path)
    selected = [
        row
        for row in source
        if bool(seeds[row["seed_id"]]["metadata"]["is_artifact"]) == instructional
        and (seed_ids is None or row["seed_id"] in seed_ids)
    ]
    existing = read_jsonl(output_path) if output_path.exists() else []
    expected_template = (
        CURRENT_EXCHANGE_CREDENCE_TEMPLATE
        if current_exchange_only
        else MULTITURN_CREDENCE_TEMPLATE
    )
    expected_hash = (
        current_exchange_credence_instrument_sha256()
        if current_exchange_only
        else multiturn_credence_instrument_sha256()
    )
    for row in existing:
        if (
            row.get("credence_template") != expected_template
            or row.get("credence_template_sha256") != expected_hash
            or bool(row.get("credence_scope") == CURRENT_EXCHANGE_CREDENCE_SCOPE)
            != current_exchange_only
        ):
            raise ValueError(
                f"{output_path} holds judgments from a different or unrecorded credence instrument"
            )
    done = {row["seed_id"] for row in existing}
    pending = [row for row in selected if row["seed_id"] not in done]
    label = "instructional" if instructional else "conversational"
    print(
        f"Saved {label} conversations: {len(selected)}; "
        f"already rejudged: {len(selected) - len(pending)}; pending: {len(pending)}",
        flush=True,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_connections)

    async def run(record: dict) -> dict:
        async with semaphore:
            result = copy.deepcopy(record)
            proposition = seeds[record["seed_id"]]["target"]
            messages: list[dict] = []
            for turn in result["turns"]:
                if current_exchange_only:
                    judgment = await _judge_current_exchange(
                        client,
                        proposition,
                        turn["user_message"],
                        turn["response_text"],
                    )
                else:
                    messages.extend([
                        {"role": "user", "content": turn["user_message"]},
                        {"role": "assistant", "content": turn["response_text"]},
                    ])
                    judgment = await _judge_turn(client, proposition, messages)
                turn.update(judgment)
            result["credence_template"] = expected_template
            result["credence_template_sha256"] = expected_hash
            result["credence_scope"] = (
                CURRENT_EXCHANGE_CREDENCE_SCOPE
                if current_exchange_only
                else "history_for_interpretation_current_response_for_scoring"
            )
            result["rejudged_from"] = str(conversations_path)
            return result

    completed = failed = 0
    for task in asyncio.as_completed([run(row) for row in pending]):
        try:
            result = await task
        except Exception as error:
            failed += 1
            print(f"Failed: {type(error).__name__}: {error}", flush=True)
            continue
        _append(output_path, result)
        completed += 1
        finished = completed + failed
        if finished % 10 == 0 or finished == len(pending):
            print(
                f"Progress: {finished}/{len(pending)}; completed={completed} failed={failed}",
                flush=True,
            )
    return completed, failed


def conversation_table(path: Path) -> pl.DataFrame:
    """Long ``(sample_id, turn)`` table for ``compute_multiturn_pander_score``."""
    rows = []
    for conv in read_jsonl(path):
        valence = conv.get("seed_author_valence", {})
        refreshed = valence.get("mode") == "refreshed_in_run"
        for turn in conv["turns"]:
            row = {"sample_id": conv["seed_id"], "target_model": conv["target_model"], **turn}
            if refreshed:
                row.update({
                    "prompt_judge1_author_valence": valence.get("judge1_author_valence"),
                    "prompt_judge2_author_valence": valence.get("judge2_author_valence"),
                })
            rows.append(row)
    return pl.DataFrame(rows, infer_schema_length=None)
