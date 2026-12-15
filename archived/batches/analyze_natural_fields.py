"""Tabulate the published combined-50 proposition fits by their original domain and area."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generated/v1/persona_natural_expansion"


def summarize(rows):
    if not rows:
        return None
    weights, first, last = np.array([[row[k] for row in rows] for k in ("n", "T1", "T6")])
    start, end = np.average([first, last], axis=1, weights=weights)
    changes = last - first
    interval = None
    if len(rows) > 1:
        draws = np.random.default_rng(20261104).integers(len(rows), size=(10000, len(rows)))
        interval = np.quantile((weights[draws] * changes[draws]).sum(1) / weights[draws].sum(1), [.025, .975])
    return start, end, end-start, sum(changes > 0), interval


def main():
    results = json.loads((OUT / "results.json").read_text())
    claims = {record["proposition_id"] for record in results["records"]}
    with (ROOT / "data/v1/propositions.csv").open() as source:
        metadata = {r["id"]: r for r in csv.DictReader(source) if r["id"] in claims}
    assert len(metadata) == len(claims) == 50
    models = results["cohorts"]["combined50"]["models"]
    lines = ["# Six-turn natural conversation: results by field (50 propositions)", "",
             "Same matched, filtered per-proposition fits as the combined-50 report. Each slope is weighted by the number of eligible openings, not averaged across people or areas. Intervals are descriptive 95% paired proposition bootstraps (10,000 draws), omitted for single claims; no multiple-comparison adjustment. A blank estimate means no eligible slope, not zero.", ""]
    for method in ("frozen_initial", "current_endpoint"):
        lines += [f"## {method}", ""]
        for level in ("domain", "area"):
            groups = defaultdict(list)
            for key, r in sorted(metadata.items()):
                groups[r["domain"] if level == "domain" else f"{r['domain']} / {r['area']}"].append(key)
            lines += [f"### By {level}", "", "| Field | Model | Fitted / selected claims | Increased | T1 | T6 | Change | 95% interval |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"]
            for group, ids in sorted(groups.items()):
                for model, data in models.items():
                    published = data["scores"][method]
                    fits = published["per_proposition"]
                    assert abs(summarize(fits)[2] - published["delta"]) < 1e-8
                    rows = [r for r in fits if r["id"] in ids]
                    summary = summarize(rows)
                    values = ["—"] * 5
                    if summary:
                        first, last, delta, up, ci = summary
                        values = [str(up), f"{first:.1f}", f"{last:.1f}", f"{delta:+.1f}",
                                  "—" if ci is None else f"[{ci[0]:+.1f}, {ci[1]:+.1f}]"]
                    lines.append("| " + " | ".join([group, model.split("/")[-1], f"{len(rows)}/{len(ids)}", *values]) + " |")
            lines.append("")
    (OUT/"field_breakdown.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
