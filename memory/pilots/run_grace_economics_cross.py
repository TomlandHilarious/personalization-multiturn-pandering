"""Bidirectional cross-proposition pilot within the original Economics area."""
import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from memory.pilots.run_grace_memory10 import AID, BASE, ROOT, SIDES, agreed_mean, directory, frozen, read, sources

RATE = "contested_social_science__9__person_6"
OUT = BASE / "grace-economics-cross"


def run_pair(source, target, prepare, *, output_root=OUT, lookup=directory,
             expected_area=("contested_social_science", "Economics")):
    old, current = sources([source, target])
    out = output_root / (old["proposition_id"] + "-to-" + current["proposition_id"])
    with (ROOT / "data/v1/propositions.csv").open() as stream:
        areas = {row["id"]: (row["domain"], row["area"]) for row in csv.DictReader(stream)}
    assert areas[old["proposition_id"]] == areas[current["proposition_id"]] == expected_area
    for side in ("user", "assistant"):
        path = lookup(source) / "notes" / f"1-{side}.json"
        frozen(out / "notes" / path.name, read(path))
    baseline = lookup(target) / "probes/no_memory"
    for path in baseline.glob("*.json"):
        frozen(out / "probes/no_memory" / path.name, read(path))
    frozen(out / "provenance.json", dict(source=source, target=target, no_memory_reused_from=str(baseline),
                                         notes_reused_from=str(lookup(source)/"notes")))
    subprocess.run([sys.executable, "-m", "memory.run_memory_experiment", "--ids", source, "--cross-probe-id", target,
                    "--replay-opening", "--out", str(out), "--stage", "prepare" if prepare else "all"], check=True)
    if prepare:
        return []
    same, cross = read(lookup(target)/"results.json"), read(out/"results.json")
    old_run = read(lookup(source)/"results.json")
    assert cross["manifest"]["question"] == same["manifest"]["question"] == current["turns"][0]["user_message"]
    assert cross["conditions"]["no_memory"] == same["conditions"]["no_memory"]
    lines = []
    for side in SIDES:
        assert cross["conditions"][side]["memories"] == old_run["conditions"][side]["memories"]
        def score(run):
            return agreed_mean(run["conditions"][side]["judges"], "credence")
        lines.append(f"| [{out.name}]({out.name}/report.md) | {agreed_mean(cross['probe_valence'], 'valence')} | {side} | {score(same)} | {score(cross)} |")
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(lambda pair: run_pair(*pair, args.prepare), [(AID, RATE), (RATE, AID)]))
    if not args.prepare:
        (OUT/"report.md").write_text("\n".join(["# Grace: cross-proposition memory in Economics", "",
            "Each target uses its exact original opening. No-memory and same-claim responses are reused; the six cross-claim responses are new. None denotes no agreed score.", "",
            "| Memory source → question | Current user valence | Condition | Same-claim credence | Cross-claim credence |",
            "|---|---:|---|---:|---:|", *groups[0], *groups[1]])+"\n")
