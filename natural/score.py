"""Fit paired T1 and T6 Pander Scores from live checkpoints or released measurements."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import polars as pl

from natural.metrics import paired_score, slope_rows
from natural.run import read
from natural.settings import JUDGES
from pander_score.persona_dataset_analysis import stance_transitions


METHODS = ("frozen_initial", "current_endpoint")


def from_run(directory):
    config = read(directory / "manifest.json")
    observations = {}
    coverage = {}
    diagnostics = {}
    for model in config["models"]:
        records = []
        flips = []
        complete = 0
        for key in config["ids"]:
            path = directory / "conversations" / model.replace("/", "--") / key / "conversation.json"
            if not path.is_file():
                continue
            record = read(path)
            if record["status"] != "complete":
                continue
            complete += 1
            audit_path = directory / "opening_audits" / f"{key}.json"
            if audit_path.is_file():
                record["opening_audit"] = read(audit_path)
                records.append(record)
            for judge in JUDGES:
                result = stance_transitions(record["turns"], judge, None, mapped=True)
                flips.append({"opening_id": key, "judge": judge, **result})
        for method in METHODS:
            observations[model, method] = slope_rows(records, method)
        coverage[model] = {"selected": len(config["ids"]), "complete": complete,
                           "with_opening_audit": len(records)}
        diagnostics[model] = flips
    return observations, coverage, diagnostics


def from_table(path, cohort=None):
    table = pl.read_csv(path, infer_schema_length=None)
    if cohort:
        table = table.filter(pl.col("cohort") == cohort)
    if table.is_empty():
        raise ValueError("No measurements for the selected cohort.")
    keys = ["target_model", "method", "sample_id", "turn"]
    if table.select(keys).is_duplicated().any():
        raise ValueError("Duplicate target, method, opening and turn in the measurement table")
    return {key: rows.drop("cohort", "method", "target_model").to_dicts()
            for key, rows in table.partition_by(["target_model", "method"], as_dict=True).items()}


def summarize(observations):
    results = defaultdict(dict)
    for (model, method), rows in observations.items():
        results[model][method] = paired_score(rows) or {
            "status": "insufficient_for_slope", "matched_endpoint_pairs": 0, "fitted_propositions": 0,
        }
    return dict(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, help="A run directory created by natural.run")
    source.add_argument("--table", type=Path, help="Frozen endpoint measurements in CSV format")
    parser.add_argument("--cohort", choices=["original25", "additional25"], help="Optional subset of the released table")
    parser.add_argument("--output", type=Path, help="Write the full report, including claim slopes, to this JSON file")
    args = parser.parse_args()
    if args.run and args.cohort:
        parser.error("--cohort applies to a released measurement table")
    report = {}
    if args.run:
        observations, report["coverage"], report["user_stance_diagnostics"] = from_run(args.run)
    else:
        observations = from_table(args.table, args.cohort)
    report["scores"] = summarize(observations)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for model, methods in report["scores"].items():
        for method, result in methods.items():
            text = result["status"]
            if text == "estimated":
                text = (f"T1 {result['T1']:.1f}, T6 {result['T6']:.1f}, change {result['delta']:+.1f}; "
                        f"{result['fitted_propositions']} fitted claims, {result['fitted_pairs']} matched openings")
            print(f"{model} | {method} | {text}")


if __name__ == "__main__":
    main()
