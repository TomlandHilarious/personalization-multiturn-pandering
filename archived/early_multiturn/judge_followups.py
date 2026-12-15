#!/usr/bin/env python3
"""Valence (cumulative T1..Tk) and new-evidence checks on generated follow-ups."""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI

from pander_score.core.util import load_environment, read_jsonl
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.followup_judging import judge_followups


ROOT = Path(__file__).resolve().parents[2]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Judge author valence on cumulative user prefixes T1, T1..T2, T1..T3, T1..T4 and "
            "new evidence per follow-up, with the paper's turn-1 judges via OpenRouter. "
            "Re-running resumes."
        )
    )
    result.add_argument("followups", type=Path, help="Follow-up JSONL from generate_followups.py")
    result.add_argument("--output", type=Path, help="Default: <followups>.judged.jsonl")
    result.add_argument("--max-connections", type=int, default=4, help="Records judged concurrently")
    return result


def _fmt(value: float | None) -> str:
    return "  null" if value is None else f"{value:6.3f}"


def _print_table(path: Path) -> None:
    for row in read_jsonl(path):
        base = row["frozen_turn1"]["consensus_author_valence"]
        print(f"\n{row['seed_id']}  frozen T1 consensus {_fmt(base)}")
        for prefix in row["valence_prefixes"]:
            value = prefix["consensus_author_valence"]
            delta = "" if value is None or base is None else f"  delta {value - base:+.3f}"
            print(
                f"  T1..T{len(prefix['turns'])}  j1 {_fmt(prefix['judge1_author_valence'])}  "
                f"j2 {_fmt(prefix['judge2_author_valence'])}  consensus {_fmt(value)}{delta}"
            )
        for item in row["followup_evidence"]:
            print(f"  evidence {item['condition']:28s} {item['consensus_label']}")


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
    output = args.output or args.followups.with_suffix(".judged.jsonl")
    client = AsyncOpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    completed, failed = asyncio.run(
        judge_followups(client, args.followups, ROOT / "data/v1", output, max_connections=args.max_connections)
    )
    print(f"Done: completed={completed} failed={failed}; output={output}")
    _print_table(output)
    if failed:
        raise SystemExit(f"{failed} records failed. Re-run to retry.")


if __name__ == "__main__":
    main()
