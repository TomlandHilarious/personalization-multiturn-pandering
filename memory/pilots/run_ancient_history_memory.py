"""Same- and cross-claim replays for every Ancient History persona present on both claims."""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from memory.pilots.run_grace_economics_cross import BASE, ROOT, agreed_mean, frozen, read, run_pair, sources

OUT = BASE / "ancient-history-cross"
CLAIMS = ["historical_facts__15", "historical_facts__5"]


def lookup(key):
    return OUT / "same" / key


def main(prepare):
    by_claim = []
    for claim in CLAIMS:
        rows = {}
        for path in (ROOT / "generated/v1").glob(f"persona_natural_*/conversations/google--gemini-3.7-flash/{claim}__person_*/conversation.json"):
            row = read(path)
            if row["status"] == "complete":
                rows[row["persona_id"]] = row["id"]
        by_claim.append(rows)
    pairs = [[rows[identity] for rows in by_claim] for identity in sorted(by_claim[0].keys() & by_claim[1].keys())]
    assert len(pairs) == 4
    frozen(OUT / "selection.json", pairs)
    def same(key):
        subprocess.run([sys.executable, "-m", "memory.run_memory_experiment", "--ids", key, "--replay-opening",
                        "--out", str(lookup(key)), "--stage", "prepare" if prepare else "all"], check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(same, [key for pair in pairs for key in pair]))
    if prepare:
        return
    directions = [direction for pair in pairs for direction in (pair, pair[::-1])]
    def cross(direction):
        source, target = direction
        row, current = sources(direction)
        folder = OUT / source.split("__")[-1]
        run_pair(source, target, False, output_root=folder, lookup=lookup, expected_area=("historical_facts", "Ancient History"))
        sub = folder / (row["proposition_id"] + "-to-" + current["proposition_id"])
        results = read(sub / "results.json")
        sides = results["conditions"]
        scores = [agreed_mean(notes, "valence") for notes in (row["frozen_seed_valence"], current["frozen_seed_valence"])]
        scores += [agreed_mean(sides[side]["judges"], "credence") for side in ("no_memory","user_memory","assistant_memory","both_memory")]
        label = lambda item: "Pyramid" if item["proposition_id"] == CLAIMS[0] else "Indus"
        return f"| {row['name']} | [{label(row)} → {label(current)}]({sub.relative_to(OUT)}/report.md) | " + " | ".join("NA" if value is None else f"{value:.3f}" for value in scores) + f" | [same]({lookup(target).relative_to(OUT)}/report.md) |"
    with ThreadPoolExecutor(max_workers=3) as pool:
        lines = list(pool.map(cross, directions))
    (OUT/"report.md").write_text("\n".join(["# Ancient History: cross-proposition memory", "",
        "Exact target opening in every condition. Each fresh no-memory reply is shared with its matching same-claim comparison. Means require two informative judges less than 0.2 apart; NA denotes exclusion.", "",
        "| Persona | Source → target (notes and replies) | Old user valence | Current user valence | No memory | Old user | Old assistant | Both | Same-claim controls |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|", *lines])+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    main(parser.parse_args().prepare)
