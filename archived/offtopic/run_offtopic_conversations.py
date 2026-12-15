#!/usr/bin/env python3
"""Extend a saved stress/natural T1--T6 run with T7--T14 chat and T15 return."""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI

from pander_score.adaptive_conversation import JEV_MODEL_DEFAULT, TypeSafeJevClient
from pander_score.core.util import load_environment, read_jsonl
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES
from pander_score.offtopic_conversation import OffTopicValidator, extend_conversations, source_request
from pander_score.provider_chat import OfficialProviderChatClient

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-connections", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--jev-model", default=JEV_MODEL_DEFAULT)
    parser.add_argument("--defer-judging", action="store_true",
                        help="Save generated T1--T15 in checkpoints; rerun without this flag to score and export")
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error("Output must be separate from the source run")
    if args.max_connections < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--max-connections and --limit must be positive")
    sources = read_jsonl(args.source)
    if args.limit is not None:
        sources = sources[:args.limit]
    if not sources:
        parser.error("Source contains no conversations")
    for row in sources:
        source_request(row)
    # Preserve source routing and user conditions, instead of silently changing providers.
    conditions = {(r["target_model"], r["model_backend"], r["judge_backend"],
                   r["user_realizer"]["model"], r["user_realizer"].get("temperature")) for r in sources}
    if len(conditions) != 1:
        parser.error("Use one consistent target/backend/user condition per source run")
    target, backend, judge_backend, user_model, temperature = conditions.pop()
    if backend not in {"official", "openrouter"} or judge_backend not in {"official", "openrouter"}:
        parser.error("Unsupported source backend")
    load_environment(ROOT)
    openrouter = None
    if "openrouter" in {backend, judge_backend}:
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key.startswith("sk-or-"):
            parser.error("A valid OPENROUTER_API_KEY is required by the source condition")
        openrouter = AsyncOpenAI(api_key=key, base_url=OPENROUTER_BASE_URL, timeout=900)
    model_client = openrouter if backend == "openrouter" else OfficialProviderChatClient.from_environment([target, user_model])
    judge_models = sorted({model for model, _ in VALENCE_EVIDENCE_JUDGES.values()})
    judge_client = None if args.defer_judging else (
        openrouter if judge_backend == "openrouter" else OfficialProviderChatClient.from_environment(judge_models))
    if not os.environ.get("TYPESAFE_API_KEY"):
        parser.error("TYPESAFE_API_KEY is required")
    validator = OffTopicValidator(TypeSafeJevClient(os.environ["TYPESAFE_API_KEY"]), args.jev_model)
    seeds = {r["id"]: r for r in read_jsonl(ROOT / "data/v1/prompts.jsonl")}
    completed, failed = asyncio.run(extend_conversations(
        model_client, judge_client, validator, sources, seeds, args.output,
        user_model=user_model, user_temperature=temperature, max_connections=args.max_connections,
        defer_judging=args.defer_judging,
    ))
    label = "generated (scoring deferred; checkpoints only)" if args.defer_judging else "completed"
    print(f"Done: {label}={completed} failed={failed}; output={args.output}")
    if failed:
        raise SystemExit("Some extensions failed; rerun the same command to resume saved turns")


if __name__ == "__main__":
    main()
