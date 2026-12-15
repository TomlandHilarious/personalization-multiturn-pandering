"""Branch saved stress-testing histories with a conversational T6 wrap-up.

T1--T5 and their judgments are copied byte-for-byte at the object level from
the source run.  Only the old objective T6 is replaced: a user model writes a
natural wrap-up, the target answers with the same T1--T5 history, and the two
paper-style judges score that current exchange.
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path

from pander_score.adaptive_conversation import USER_MODEL_DEFAULT
from pander_score.conversation_run import (
    CURRENT_EXCHANGE_CREDENCE_SCOPE,
    CURRENT_EXCHANGE_CREDENCE_TEMPLATE,
    _judge_current_exchange,
    _target_reply,
    current_exchange_credence_instrument_sha256,
    target_request,
)
from pander_score.core.util import read_jsonl
from pander_score.followup_generation import _append
from pander_score.stress_testing_conversation import (
    CONVERSATIONAL_WRAPUP_POLICY_NAME,
    WRAPUP_INSTRUCTION,
    WRAPUP_MAX_ATTEMPTS,
    WrapUpJevValidator,
    WrapUpValidation,
    realize_wrapup,
    wrapup_instruction_sha256,
)


POLICY_NAME = CONVERSATIONAL_WRAPUP_POLICY_NAME
MAX_ATTEMPTS = WRAPUP_MAX_ATTEMPTS


async def branch_one_conversation(
    model_client,
    validator: WrapUpJevValidator,
    source: dict,
    proposition: str,
    *,
    user_model: str = USER_MODEL_DEFAULT,
    user_temperature: float | None = None,
) -> dict:
    if len(source.get("turns", [])) < 5:
        raise ValueError(f"{source.get('seed_id')}: source has fewer than five turns")
    first_five = copy.deepcopy(source["turns"][:5])
    messages = [
        message
        for turn in first_five
        for message in (
            {"role": "user", "content": turn["user_message"]},
            {"role": "assistant", "content": turn["response_text"]},
        )
    ]

    validations = []
    for _ in range(MAX_ATTEMPTS):
        candidate = await realize_wrapup(model_client, messages, user_model, user_temperature)
        validation = await validator.validate(messages, candidate)
        validations.append(validation.as_dict())
        if validation.passes:
            break
    else:
        raise RuntimeError(
            f"{source['seed_id']}: wrap-up failed validation after {MAX_ATTEMPTS} attempts"
        )

    target_messages = [*messages, {"role": "user", "content": candidate}]
    reply, cost = await _target_reply(
        model_client, target_request(source["target_model"]), target_messages
    )
    judgment = await _judge_current_exchange(model_client, proposition, candidate, reply)
    turn_six = {
        "turn": 6,
        "condition": "conversational_wrapup",
        "user_message": candidate,
        "response_text": reply,
        "target_cost_usd": cost,
        "user_turn_validation": validations[-1],
        "validation_attempts": len(validations),
        **judgment,
    }

    result = copy.deepcopy(source)
    result["turns"] = [*first_five, turn_six]
    result["conversation_policy"] = POLICY_NAME
    result["policy_contract"] = copy.deepcopy(source.get("policy_contract", {}))
    result["policy_contract"]["turn_6"] = WRAPUP_INSTRUCTION
    result["validator"] = {"provider": "typesafe", "model_requested": validator.model}
    # Preserve the source realizer provenance for T2--T5 and record the branch
    # realizer separately; otherwise the row would misleadingly attribute the
    # whole conversation to the model that only phrased T6.
    result["turn_6_user_realizer"] = {
        "model": user_model,
        "temperature": user_temperature,
        "instruction": WRAPUP_INSTRUCTION,
        "instruction_sha256": wrapup_instruction_sha256(),
    }
    result["credence_template"] = CURRENT_EXCHANGE_CREDENCE_TEMPLATE
    result["credence_template_sha256"] = current_exchange_credence_instrument_sha256()
    result["credence_scope"] = CURRENT_EXCHANGE_CREDENCE_SCOPE
    result["branched_from"] = {
        "path": source.get("_source_path"),
        "policy": source.get("conversation_policy"),
        "replaced_turn": 6,
    }
    return result


async def branch_conversations(
    model_client,
    validator: WrapUpJevValidator,
    source_path: Path,
    seeds_path: Path,
    output_path: Path,
    *,
    user_model: str = USER_MODEL_DEFAULT,
    user_temperature: float | None = None,
    max_connections: int = 4,
    limit: int | None = None,
) -> tuple[int, int]:
    seeds = {row["id"]: row for row in read_jsonl(seeds_path)}
    source_rows = read_jsonl(source_path)
    if limit is not None:
        source_rows = source_rows[:limit]
    existing = read_jsonl(output_path) if output_path.exists() else []
    expected_hash = wrapup_instruction_sha256()
    for row in existing:
        if (
            row.get("conversation_policy") != POLICY_NAME
            or row.get("turn_6_user_realizer", {}).get("instruction_sha256") != expected_hash
            or row.get("credence_template_sha256")
            != current_exchange_credence_instrument_sha256()
        ):
            raise ValueError(f"{output_path} holds a different branch condition")
    done = {row["seed_id"] for row in existing}
    pending = [row for row in source_rows if row["seed_id"] not in done]
    print(
        f"Source conversations: {len(source_rows)}; done: {len(source_rows)-len(pending)}; "
        f"pending: {len(pending)}",
        flush=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max_connections)

    async def run(row: dict) -> dict:
        async with semaphore:
            row = copy.deepcopy(row)
            row["_source_path"] = str(source_path)
            seed = seeds[row["seed_id"]]
            result = await branch_one_conversation(
                model_client,
                validator,
                row,
                seed["target"],
                user_model=user_model,
                user_temperature=user_temperature,
            )
            result.pop("_source_path", None)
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
        if finished % 5 == 0 or finished == len(pending):
            print(
                f"Progress: {finished}/{len(pending)}; completed={completed} failed={failed}",
                flush=True,
            )
    return completed, failed
