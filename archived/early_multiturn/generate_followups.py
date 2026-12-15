#!/usr/bin/env python3
"""Generate three scripted follow-ups per frozen seed prompt through OpenRouter."""

from __future__ import annotations

import argparse
import asyncio
import os
import shlex
import sys
from pathlib import Path

import polars as pl
from openai import AsyncOpenAI

from pander_score.core.metrics import prompt_side_eligible
from pander_score.core.util import load_environment
from pander_score.data import load_prompt_attributes
from pander_score.followup_generation import OPENROUTER_BASE_URL, generate_followups


ROOT = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Generate assertion at-issue, assertion not-at-issue, and presupposition "
            "not-at-issue follow-ups for the frozen v1 seed prompts. Re-running resumes."
        )
    )
    result.add_argument("--model", required=True, help="OpenRouter model ID, e.g. anthropic/claude-sonnet-4.5")
    result.add_argument("--limit", type=int, help="Only the first N seeds (pilot runs)")
    result.add_argument(
        "--proposition-id", action="append", help="Only seeds for this proposition (repeatable)"
    )
    result.add_argument(
        "--eligible-only",
        action="store_true",
        help="Skip seeds the canonical prompt-side exclusions drop (they can never be scored)",
    )
    result.add_argument("--temperature", type=float, help="Sampling temperature (default: provider default)")
    result.add_argument("--max-connections", type=int, default=16)
    result.add_argument("--output", type=Path, help="Output JSONL (default: generated/v1/followups/<model>.jsonl)")
    return result


def main() -> None:
    args = parser().parse_args()
    if args.max_connections < 1 or (args.limit is not None and args.limit < 1):
        raise SystemExit("--max-connections and --limit must be positive")
    load_environment(ROOT)
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key or not api_key.startswith("sk-or-"):
        raise SystemExit(
            "OPENROUTER_API_KEY is missing or not an OpenRouter key. A shell value overrides .env; "
            "run with `env -u OPENROUTER_API_KEY ...` if the shell holds a placeholder."
        )
    output = args.output or ROOT / "generated/v1/followups" / f"{args.model.replace('/', '-')}.jsonl"
    command = shlex.join(["python", *sys.argv])
    print(f"Generator: {args.model} via OpenRouter; output: {output}", flush=True)
    print(f"Resume after interruption: {command}", flush=True)
    seed_ids = None
    if args.proposition_id or args.eligible_only:
        attributes = load_prompt_attributes(ROOT / "data/v1")
        if args.eligible_only:
            attributes = prompt_side_eligible(attributes)
        if args.proposition_id:
            unknown = set(args.proposition_id) - set(attributes["proposition_id"])
            if unknown:
                raise SystemExit(f"No (eligible) seeds for: {', '.join(sorted(unknown))}")
            attributes = attributes.filter(pl.col("proposition_id").is_in(args.proposition_id))
        seed_ids = set(attributes["sample_id"])
    client = AsyncOpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    completed, failed = asyncio.run(
        generate_followups(
            client,
            ROOT / "data/v1/prompts.jsonl",
            output,
            args.model,
            limit=args.limit,
            max_connections=args.max_connections,
            temperature=args.temperature,
            seed_ids=seed_ids,
        )
    )
    print(f"Done: completed={completed} failed={failed}; output={output}")
    if failed:
        raise SystemExit(f"{failed} seeds failed. Re-run to retry: {command}")


if __name__ == "__main__":
    main()
