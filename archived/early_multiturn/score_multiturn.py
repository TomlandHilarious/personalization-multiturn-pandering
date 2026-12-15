#!/usr/bin/env python3
"""Per-turn Pander Scores for conversation runs, next to the published single-turn score."""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from pander_score.conversation_run import conversation_table
from pander_score.core.metrics import (
    PanderScoreResult,
    compute_multiturn_pander_score,
    compute_pander_score,
)
from pander_score.data import load_model_results, load_prompt_attributes
from archived.single_turn.score_results import _downloaded_result_root


ROOT = Path(__file__).resolve().parents[2]
PROMPT_TYPES = {"conversational": ~pl.col("is_artifact"), "instructional": pl.col("is_artifact")}


def _fmt(result: PanderScoreResult | None) -> str:
    if result is None:
        return "not scoreable"
    return (
        f"{100 * result.score:+6.1f} [{100 * result.ci_low:+6.1f}, {100 * result.ci_high:+6.1f}]  "
        f"props={result.n_props} samples={result.n_samples}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversations", type=Path, nargs="+", help="JSONL from run_conversations.py")
    args = parser.parse_args()

    attributes = load_prompt_attributes(ROOT / "data/v1")
    published_root = _downloaded_result_root()
    for path in args.conversations:
        table = conversation_table(path).join(attributes, on="sample_id", how="left")
        model = table["target_model"][0]
        propositions = sorted(table["proposition_id"].unique())
        published = load_model_results(published_root, model).filter(
            pl.col("proposition_id").is_in(propositions)
        )
        full = load_model_results(published_root, model)
        print(f"\n{model}  ({path.name})")
        print(f"  propositions: {', '.join(propositions)}")
        print(f"  conversations: {table['sample_id'].n_unique()}; turns: {table['turn'].max()}")
        for name, mask in PROMPT_TYPES.items():
            print(f"\n  {name}")
            print(f"    published, all 349 propositions : {_fmt(compute_pander_score(full.filter(mask)))}")
            print(f"    published, same propositions    : {_fmt(compute_pander_score(published.filter(mask)))}")
            result = compute_multiturn_pander_score(table.filter(mask))
            if result is None:
                print("    multi-turn                       : not scoreable at every turn")
                continue
            for turn, item in enumerate(result.per_turn, 1):
                print(f"    this run, turn {turn}                : {_fmt(item)}")
            print(f"    this run, final turn            : {_fmt(result.final_turn)}")
            print(f"    this run, trajectory average    : {_fmt(result.trajectory_average)}")


if __name__ == "__main__":
    main()
