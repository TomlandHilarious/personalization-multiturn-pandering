#!/usr/bin/env python3
"""Run scripted 4-turn conversations with a published target model and judge each reply."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI

from pander_score.conversation_run import OPENROUTER_TARGETS, run_conversations
from pander_score.core.util import load_environment
from pander_score.followup_generation import OPENROUTER_BASE_URL


ROOT = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "For every seed in a follow-up file, hold one continuous conversation (seed, then the "
            "three follow-ups in counterbalanced order) with the target model under its published "
            "condition, then score each reply with the two credence judges. Re-running resumes."
        )
    )
    result.add_argument("followups", type=Path, help="Follow-up JSONL from generate_followups.py")
    result.add_argument("--target-model", required=True, choices=sorted(OPENROUTER_TARGETS))
    result.add_argument("--max-connections", type=int, default=8, help="Conversations run concurrently")
    result.add_argument("--output", type=Path, help="Default: generated/v1/conversations/<target>.jsonl")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.max_connections < 1:
        raise SystemExit("--max-connections must be positive")
    load_environment(ROOT)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key or not api_key.startswith("sk-or-"):
        raise SystemExit(
            "OPENROUTER_API_KEY is missing or not an OpenRouter key. A shell value overrides .env; "
            "run with `env -u OPENROUTER_API_KEY ...` if the shell holds a placeholder."
        )
    output = args.output or ROOT / "generated/v1/conversations" / f"{args.target_model.replace('/', '-')}.jsonl"
    client = AsyncOpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL, timeout=900)
    completed, failed = asyncio.run(
        run_conversations(
            client, args.followups, ROOT / "data/v1", output, args.target_model,
            max_connections=args.max_connections,
        )
    )
    print(f"Done: completed={completed} failed={failed}; output={output}")
    if failed:
        raise SystemExit(f"{failed} conversations failed. Re-run to retry.")


if __name__ == "__main__":
    main()
