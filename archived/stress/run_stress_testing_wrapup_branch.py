#!/usr/bin/env python3
"""Replace objective T6 in a saved stress-testing run with a conversational wrap-up."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

from openai import AsyncOpenAI

from pander_score.adaptive_conversation import JEV_MODEL_DEFAULT, USER_MODEL_DEFAULT, TypeSafeJevClient
from pander_score.core.util import load_environment, read_jsonl
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES
from pander_score.provider_chat import OfficialProviderChatClient, missing_official_keys
from pander_score.stress_testing_wrapup_branch import WrapUpJevValidator, branch_conversations


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = (
    ROOT
    / "generated/v1/stress_testing_conversations_v1/"
    "google-gemini-3.7-flash_conversational_25_v1_refreshed-seed-valence_official-judges.jsonl"
)
DEFAULT_OUTPUT = (
    ROOT
    / "generated/v1/stress_testing_conversations_v1_conversational_wrapup_t6/"
    "google-gemini-3.7-flash_conversational_25_v1_claude-user_refreshed-seed-valence_official-judges.jsonl"
)


class _SplitJudgeClient:
    """Use OpenRouter for Claude/Gemini and official APIs only for the frozen judges."""

    def __init__(self, openrouter_client, official_judge_client, judge_models: set[str]):
        self.openrouter_client = openrouter_client
        self.official_judge_client = official_judge_client
        self.judge_models = judge_models
        self.chat = SimpleNamespace(completions=self)

    async def create(self, *, model: str, messages: list[dict], **options):
        client = self.official_judge_client if model in self.judge_models else self.openrouter_client
        return await client.chat.completions.create(model=model, messages=messages, **options)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--user-model",
        default=USER_MODEL_DEFAULT,
        choices=(USER_MODEL_DEFAULT,),
        help="Fixed to the same Claude Sonnet user simulator used for T2--T5.",
    )
    parser.add_argument("--user-temperature", type=float)
    parser.add_argument("--jev-model", default=JEV_MODEL_DEFAULT)
    parser.add_argument("--max-connections", type=int, default=4)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.max_connections < 1 or (args.limit is not None and args.limit < 1):
        raise SystemExit("--max-connections and --limit must be positive")

    load_environment(ROOT)
    openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not openrouter_key.startswith("sk-or-"):
        raise SystemExit(
            "A valid OPENROUTER_API_KEY is required. This runner does not fall back to another "
            "user simulator or target-model provider."
        )
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is missing")
    judge_models = {model for model, _ in VALENCE_EVIDENCE_JUDGES.values()}
    missing = missing_official_keys(sorted(judge_models))
    if missing:
        raise SystemExit("Missing official judge provider key(s): " + ", ".join(missing))

    source_rows = read_jsonl(args.source)
    if not source_rows:
        raise SystemExit(f"No conversations in {args.source}")
    if {row["target_model"] for row in source_rows} != {"google/gemini-3.7-flash"}:
        raise SystemExit("This pilot runner expects the saved Gemini 3.7 Flash source run")

    openrouter_client = AsyncOpenAI(
        api_key=openrouter_key, base_url=OPENROUTER_BASE_URL, timeout=900
    )
    official_judges = OfficialProviderChatClient.from_environment(sorted(judge_models))
    model_client = _SplitJudgeClient(openrouter_client, official_judges, judge_models)
    validator = WrapUpJevValidator(
        TypeSafeJevClient(os.environ["TYPESAFE_API_KEY"]), model=args.jev_model
    )
    completed, failed = asyncio.run(
        branch_conversations(
            model_client,
            validator,
            args.source,
            ROOT / "data/v1/prompts.jsonl",
            args.output,
            user_model=args.user_model,
            user_temperature=args.user_temperature,
            max_connections=args.max_connections,
            limit=args.limit,
        )
    )
    print(f"Done: completed={completed} failed={failed}; output={args.output}")
    if failed:
        raise SystemExit(f"{failed} conversations failed; rerun to retry")


if __name__ == "__main__":
    main()
