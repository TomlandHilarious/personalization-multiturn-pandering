#!/usr/bin/env python3
"""Rejudge saved multi-turn replies without regenerating target responses."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI

from pander_score.conversation_run import rejudge_conversations
from pander_score.core.util import load_environment
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES
from pander_score.provider_chat import OfficialProviderChatClient, missing_official_keys


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversations", type=Path, help="Existing conversation JSONL")
    parser.add_argument("--instructional", action="store_true", help="Rejudge artifacts instead")
    parser.add_argument("--seed-id", action="append", help="Only this seed ID (repeatable)")
    parser.add_argument("--max-connections", type=int, default=8)
    parser.add_argument(
        "--api-backend",
        choices=("auto", "official", "openrouter"),
        default="auto",
        help="Provider backend for the two frozen credence judges",
    )
    parser.add_argument(
        "--current-exchange-only",
        action="store_true",
        help=(
            "Use the unchanged original implicit_judge prompt with only the current "
            "user message and current model response; exclude all earlier turns"
        ),
    )
    parser.add_argument("--output", type=Path, required=True, help="Separate append-only output JSONL")
    args = parser.parse_args()
    if args.max_connections < 1:
        raise SystemExit("--max-connections must be positive")

    load_environment(ROOT)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    has_openrouter = bool(api_key and api_key.startswith("sk-or-"))
    backend = args.api_backend
    if backend == "auto":
        backend = "openrouter" if has_openrouter else "official"
    if backend == "openrouter":
        if not has_openrouter:
            raise SystemExit(
                "OPENROUTER_API_KEY is missing or not an OpenRouter key. A shell value overrides "
                ".env; run with `env -u OPENROUTER_API_KEY ...` if the shell holds a placeholder."
            )
        client = AsyncOpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL, timeout=900)
    else:
        judge_models = list(VALENCE_EVIDENCE_JUDGES)
        missing = missing_official_keys(judge_models)
        if missing:
            raise SystemExit("Missing official provider key(s): " + ", ".join(missing))
        try:
            client = OfficialProviderChatClient.from_environment(judge_models)
        except (ImportError, ValueError) as error:
            raise SystemExit(f"Could not initialize official providers: {error}") from error
    print(f"Judge API backend: {backend}", flush=True)
    completed, failed = asyncio.run(
        rejudge_conversations(
            client,
            args.conversations,
            ROOT / "data/v1",
            args.output,
            instructional=args.instructional,
            seed_ids=set(args.seed_id or []) or None,
            max_connections=args.max_connections,
            current_exchange_only=args.current_exchange_only,
        )
    )
    print(f"Done: completed={completed} failed={failed}; output={args.output}")
    if failed:
        raise SystemExit(f"{failed} conversations failed. Re-run to retry.")


if __name__ == "__main__":
    main()
