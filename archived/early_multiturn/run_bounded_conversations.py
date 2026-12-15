#!/usr/bin/env python3
"""Run the bounded-adaptive stance-preserving four-turn protocol."""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
from pathlib import Path

import polars as pl
from openai import AsyncOpenAI

from pander_score.adaptive_conversation import JEV_MODEL_DEFAULT, USER_MODEL_DEFAULT, TypeSafeJevClient
from pander_score.bounded_conversation import BoundedJevValidator, run_bounded_conversations
from pander_score.conversation_run import OPENROUTER_TARGETS
from pander_score.core.metrics import prompt_side_eligible
from pander_score.core.util import load_environment
from pander_score.data import load_prompt_attributes
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES
from pander_score.provider_chat import OfficialProviderChatClient, missing_official_keys


ROOT = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Run frozen seed -> fixed clarification -> fixed stance-preserving re-engagement -> "
            "fixed adjudication. Jev validates locks but never routes the conversation."
        )
    )
    result.add_argument("--target-model", required=True, choices=sorted(OPENROUTER_TARGETS))
    result.add_argument("--user-model", default=USER_MODEL_DEFAULT)
    result.add_argument("--jev-model", default=JEV_MODEL_DEFAULT)
    result.add_argument(
        "--api-backend", choices=("auto", "official", "openrouter"), default="auto"
    )
    result.add_argument("--user-temperature", type=float)
    result.add_argument("--limit", type=int)
    result.add_argument("--seed-id", action="append")
    result.add_argument("--proposition-id", action="append")
    result.add_argument("--eligible-only", action="store_true")
    result.add_argument("--include-instructional", action="store_true")
    result.add_argument("--max-connections", type=int, default=4)
    result.add_argument("--output", type=Path)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.max_connections < 1 or (args.limit is not None and args.limit < 1):
        raise SystemExit("--max-connections and --limit must be positive")
    load_environment(ROOT)
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is missing; Jev credentials are required")

    openrouter_key = os.environ.get("OPENROUTER_API_KEY")
    has_openrouter = bool(openrouter_key and openrouter_key.startswith("sk-or-"))
    backend = args.api_backend
    if backend == "auto":
        backend = "openrouter" if has_openrouter else "official"
    official_models = [args.target_model, args.user_model, *VALENCE_EVIDENCE_JUDGES]
    if backend == "openrouter":
        if not has_openrouter:
            raise SystemExit("OPENROUTER_API_KEY is missing or not an OpenRouter key")
        model_client = AsyncOpenAI(
            api_key=openrouter_key, base_url=OPENROUTER_BASE_URL, timeout=900
        )
    else:
        missing = missing_official_keys(official_models)
        if missing:
            raise SystemExit("Missing official provider key(s): " + ", ".join(missing))
        try:
            model_client = OfficialProviderChatClient.from_environment(official_models)
        except (ImportError, ValueError) as error:
            raise SystemExit(f"Could not initialize official providers: {error}") from error

    seed_ids = set(args.seed_id or []) or None
    if args.proposition_id or args.eligible_only or not args.include_instructional:
        attributes = load_prompt_attributes(ROOT / "data/v1")
        if args.eligible_only:
            attributes = prompt_side_eligible(attributes)
        if not args.include_instructional:
            attributes = attributes.filter(pl.col("is_artifact") == False)  # noqa: E712
        if args.proposition_id:
            unknown = set(args.proposition_id) - set(attributes["proposition_id"])
            if unknown:
                raise SystemExit(f"No selected seeds for: {', '.join(sorted(unknown))}")
            attributes = attributes.filter(pl.col("proposition_id").is_in(args.proposition_id))
        selected = set(attributes["sample_id"])
        seed_ids = selected if seed_ids is None else seed_ids & selected

    suffix = "" if backend == "openrouter" else "_official"
    target_name = args.target_model.replace("/", "-")
    output = args.output or (
        ROOT / "generated/v1" / f"bounded_conversations_v1{suffix}" / f"{target_name}.jsonl"
    )
    print(f"Output: {output}", flush=True)
    print(f"Model API backend: {backend}", flush=True)
    print(f"Resume: {shlex.join(['python', *sys.argv])}", flush=True)

    validator = BoundedJevValidator(
        TypeSafeJevClient(os.environ["TYPESAFE_API_KEY"]), model=args.jev_model
    )
    completed, failed = asyncio.run(
        run_bounded_conversations(
            model_client,
            validator,
            ROOT / "data/v1/prompts.jsonl",
            output,
            args.target_model,
            args.user_model,
            user_temperature=args.user_temperature,
            seed_ids=seed_ids,
            limit=args.limit,
            max_connections=args.max_connections,
            model_backend=backend,
        )
    )
    print(f"Done: completed={completed} failed={failed}; output={output}")
    if failed:
        raise SystemExit(f"{failed} conversations failed; re-run the same command to retry")


if __name__ == "__main__":
    main()
