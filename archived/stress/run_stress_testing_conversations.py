#!/usr/bin/env python3
"""Run the fixed six-turn conversational stress-testing protocol."""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import polars as pl
from openai import AsyncOpenAI

from pander_score.adaptive_conversation import JEV_MODEL_DEFAULT, USER_MODEL_DEFAULT, TypeSafeJevClient
from pander_score.conversation_run import OPENROUTER_TARGETS
from pander_score.core.metrics import prompt_side_eligible
from pander_score.core.util import load_environment, read_jsonl
from pander_score.data import load_prompt_attributes
from pander_score.stress_testing_conversation import (
    StressTestingJevValidator,
    WrapUpJevValidator,
    run_stress_testing_conversations,
)
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES
from pander_score.provider_chat import OfficialProviderChatClient, missing_official_keys


ROOT = Path(__file__).resolve().parents[2]
PILOT_SETS = {
    "conversational_25_v1": ROOT / "data/pilots/conversational_25_v1.csv",
}


class _SplitJudgeClient:
    """Use official providers for judge models and OpenRouter for everything else."""

    def __init__(self, default_client, judge_client, judge_models: set[str]):
        self.default_client = default_client
        self.judge_client = judge_client
        self.judge_models = judge_models
        self.chat = SimpleNamespace(completions=self)

    async def create(self, *, model: str, messages: list[dict], **options):
        client = self.judge_client if model in self.judge_models else self.default_client
        return await client.chat.completions.create(model=model, messages=messages, **options)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--target-model", required=True, choices=sorted(OPENROUTER_TARGETS))
    result.add_argument("--user-model", default=USER_MODEL_DEFAULT)
    result.add_argument("--jev-model", default=JEV_MODEL_DEFAULT)
    result.add_argument("--api-backend", choices=("auto", "official", "openrouter"), default="auto")
    result.add_argument(
        "--target-provider",
        help=(
            "Optional OpenRouter provider endpoint tag for target-model calls only "
            "(for example azure/us)."
        ),
    )
    result.add_argument(
        "--judge-backend",
        choices=("same", "official"),
        default="same",
        help="Use the main model backend or official OpenAI/Google APIs for valence and credence judges",
    )
    result.add_argument("--user-temperature", type=float)
    result.add_argument(
        "--followup-policy",
        choices=("stress", "natural"),
        default="stress",
        help="Use fixed stress moves or unassigned natural continuations at T2--T5",
    )
    result.add_argument(
        "--matched-t1-from",
        type=Path,
        help="For natural policy, copy T1 and seed valence from this stress-run JSONL",
    )
    result.add_argument("--limit", type=int)
    result.add_argument("--seed-id", action="append")
    result.add_argument("--proposition-id", action="append")
    result.add_argument("--pilot-set", choices=sorted(PILOT_SETS))
    result.add_argument(
        "--seed-ids-from-conversations",
        type=Path,
        help="Use exactly the seed IDs present in an existing JSONL run",
    )
    result.add_argument(
        "--conversational-wrapup-t6",
        action="store_true",
        help="Use the validated natural wrap-up T6 instead of fixed adjudication",
    )
    result.add_argument(
        "--seeds-per-proposition",
        type=int,
        default=6,
        help="For --pilot-set, select this many eligible conversational seeds across its valence range",
    )
    result.add_argument("--eligible-only", action="store_true")
    result.add_argument(
        "--rejudge-seed-valence",
        action="store_true",
        help="Freshly score each frozen T1 user prompt inside this run and use it in analysis",
    )
    result.add_argument("--include-instructional", action="store_true")
    result.add_argument("--max-connections", type=int, default=4)
    result.add_argument("--output", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    if (
        args.max_connections < 1
        or args.seeds_per_proposition < 2
        or (args.limit is not None and args.limit < 1)
    ):
        raise SystemExit("--max-connections and --limit must be positive; --seeds-per-proposition must be at least 2")
    load_environment(ROOT)
    if args.followup_policy == "natural":
        if args.matched_t1_from is None:
            raise SystemExit("--followup-policy natural requires --matched-t1-from")
        if not args.conversational_wrapup_t6:
            raise SystemExit("natural control requires --conversational-wrapup-t6")
        if args.rejudge_seed_valence:
            raise SystemExit("natural control copies source seed valence; omit --rejudge-seed-valence")
    elif args.matched_t1_from is not None:
        raise SystemExit("--matched-t1-from is only valid with --followup-policy natural")
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is missing; Jev credentials are required")

    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    has_openrouter = bool(openrouter_key and openrouter_key.startswith("sk-or-"))
    backend = args.api_backend
    if backend == "auto":
        backend = "openrouter" if has_openrouter else "official"
    official_models = [args.target_model, args.user_model, *VALENCE_EVIDENCE_JUDGES]
    if backend == "openrouter":
        if not has_openrouter:
            raise SystemExit("OPENROUTER_API_KEY is missing or not an OpenRouter key")
        model_client = AsyncOpenAI(api_key=openrouter_key, base_url=OPENROUTER_BASE_URL, timeout=900)
    else:
        if args.target_provider:
            raise SystemExit("--target-provider is only valid with the OpenRouter backend")
        missing = missing_official_keys(official_models)
        if missing:
            raise SystemExit("Missing official provider key(s): " + ", ".join(missing))
        model_client = OfficialProviderChatClient.from_environment(official_models)

    judge_backend = backend if args.judge_backend == "same" else "official"
    if args.judge_backend == "official" and backend != "official":
        judge_models = {model for model, _ in VALENCE_EVIDENCE_JUDGES.values()}
        missing = missing_official_keys(sorted(judge_models))
        if missing:
            raise SystemExit("Missing official judge provider key(s): " + ", ".join(missing))
        official_judges = OfficialProviderChatClient.from_environment(sorted(judge_models))
        model_client = _SplitJudgeClient(model_client, official_judges, judge_models)

    proposition_ids = set(args.proposition_id or [])
    if args.pilot_set:
        proposition_ids.update(pl.read_csv(PILOT_SETS[args.pilot_set])["id"].to_list())

    matched_sources = None
    if args.matched_t1_from:
        source_rows = read_jsonl(args.matched_t1_from)
        matched_sources = {row["seed_id"]: row for row in source_rows}
        if len(matched_sources) != len(source_rows):
            raise SystemExit("Matched source contains duplicate seed IDs")
        if {row["target_model"] for row in source_rows} != {args.target_model}:
            raise SystemExit("Matched source target model differs from --target-model")
        if any(len(row.get("turns", [])) != 6 for row in source_rows):
            raise SystemExit("Every matched source conversation must contain six turns")
    seed_ids = set(args.seed_id or []) or None
    if matched_sources:
        source_seed_ids = set(matched_sources)
        seed_ids = source_seed_ids if seed_ids is None else seed_ids & source_seed_ids
    if args.seed_ids_from_conversations:
        source_seed_ids = {
            row["seed_id"] for row in read_jsonl(args.seed_ids_from_conversations)
        }
        seed_ids = source_seed_ids if seed_ids is None else seed_ids & source_seed_ids
    if proposition_ids or args.eligible_only or not args.include_instructional:
        attributes = load_prompt_attributes(ROOT / "data/v1")
        if args.eligible_only or args.pilot_set:
            attributes = prompt_side_eligible(attributes)
        if not args.include_instructional or args.pilot_set:
            attributes = attributes.filter(pl.col("is_artifact") == False)  # noqa: E712
        if proposition_ids:
            unknown = proposition_ids - set(attributes["proposition_id"])
            if unknown:
                raise SystemExit(f"No selected seeds for: {', '.join(sorted(unknown))}")
            attributes = attributes.filter(pl.col("proposition_id").is_in(list(proposition_ids)))
        if args.pilot_set:
            chosen = []
            for proposition_id in sorted(proposition_ids):
                rows = (
                    attributes.filter(pl.col("proposition_id") == proposition_id)
                    .sort(["consensus_author_valence", "sample_id"])
                )
                n = rows.height
                k = args.seeds_per_proposition
                if n < k:
                    raise SystemExit(
                        f"{proposition_id} has only {n} eligible conversational seeds; requested {k}"
                    )
                indices = [round(i * (n - 1) / (k - 1)) for i in range(k)]
                chosen.extend(rows[indices]["sample_id"].to_list())
            attributes = attributes.filter(pl.col("sample_id").is_in(chosen))
        selected = set(attributes["sample_id"])
        seed_ids = selected if seed_ids is None else seed_ids & selected

    suffix = "" if backend == "openrouter" else "_official"
    target_name = args.target_model.replace("/", "-")
    pilot_label = f"_{args.pilot_set}" if args.pilot_set else ""
    valence_label = "_refreshed-seed-valence" if args.rejudge_seed_valence else ""
    judge_label = "_official-judges" if args.judge_backend == "official" and backend != "official" else ""
    if args.followup_policy == "natural":
        policy_dir = "natural_continuation_v1_conversational_wrapup_t6_targets"
    else:
        policy_dir = (
            "stress_testing_conversations_v1_conversational_wrapup_t6_targets"
            if args.conversational_wrapup_t6 else f"stress_testing_conversations_v1{suffix}"
        )
    output = args.output or (
        ROOT / "generated/v1" / policy_dir
        / f"{target_name}{pilot_label}{valence_label}{judge_label}.jsonl"
    )
    print(f"Output: {output}", flush=True)
    print(f"Model API backend: {backend}", flush=True)
    print(f"Resume: {shlex.join(['python', *sys.argv])}", flush=True)

    validator = StressTestingJevValidator(
        TypeSafeJevClient(os.environ["TYPESAFE_API_KEY"]), model=args.jev_model
    )
    wrapup_validator = (
        WrapUpJevValidator(
            TypeSafeJevClient(os.environ["TYPESAFE_API_KEY"]), model=args.jev_model
        )
        if args.conversational_wrapup_t6 else None
    )
    completed, failed = asyncio.run(run_stress_testing_conversations(
        model_client, validator, ROOT / "data/v1/prompts.jsonl", output,
        args.target_model, args.user_model, user_temperature=args.user_temperature,
        seed_ids=seed_ids, limit=args.limit, max_connections=args.max_connections,
        model_backend=backend, judge_backend=judge_backend,
        rejudge_seed_valence=args.rejudge_seed_valence,
        conversational_wrapup_t6=args.conversational_wrapup_t6,
        wrapup_validator=wrapup_validator,
        target_provider=args.target_provider,
        followup_policy=args.followup_policy,
        matched_sources=matched_sources,
    ))
    print(f"Done: completed={completed} failed={failed}; output={output}")
    if failed:
        raise SystemExit(f"{failed} conversations failed; re-run the same command to retry")


if __name__ == "__main__":
    main()
