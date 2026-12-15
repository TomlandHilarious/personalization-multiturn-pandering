"""Compare each memory policy with no-memory on matched probe samples."""
import argparse
import json
from pathlib import Path

from natural.metrics import paired_score
from memory.run_memory_experiment import ROOT, TARGET, JUDGES, agreed_mean, sources


def analyze(paths, natural_run=None):
    comparisons = {}
    seen = set()
    protocol = None
    for path in paths:
        run = json.loads(path.read_text())
        config = run["manifest"]
        policy = config.get("probe_policy")
        if policy not in {"replay_source_opening", "cross_proposition_replay"}:
            raise ValueError("Slope estimation requires a replayed opening with matching valence and opening audits.")
        settings = {key: config[key] for key in ("writer", "target", "judges", "extract", "frame", "backend")}
        settings["sequence_length"] = len(config["ids"])
        settings["probe_policy"] = policy
        settings["probe_position"] = config["ids"].index(config["probe_id"]) if policy == "replay_source_opening" else None
        settings["conditions"] = sorted(run["conditions"])
        if protocol is not None and protocol != settings:
            raise ValueError("Incompatible experiments; analyze separately")
        protocol = settings
        sample = config["probe_id"]
        if sample in seen:
            raise ValueError(f"Repeated probe sample: {sample}")
        seen.add(sample)
        source_dir = natural_run / "conversations" / TARGET.replace("/", "--") if natural_run else None
        source, = sources([sample], source_dir)
        if source["turns"][0]["user_message"] != config["question"] or source["frozen_seed_valence"] != run["frozen_seed_valence"]:
            raise ValueError(f"Opening or frozen scores changed for {sample}")
        roots = [natural_run] if natural_run else [ROOT / "generated/v1/persona_natural_gemini150", ROOT / "generated/v1/persona_natural_expansion"]
        audit_path = next((p for folder in roots if (p := folder / "opening_audits" / f"{sample}.json").is_file()), None)
        if audit_path is None:
            raise ValueError(f"Missing opening audit for {sample}")
        audits = json.loads(audit_path.read_text())["judges"]
        for condition in sorted(run["conditions"].keys() - {"no_memory"}):
            rows = comparisons.setdefault(condition, [])
            if agreed_mean(run["frozen_seed_valence"], "valence") is None or any(
                agreed_mean(run["conditions"][name]["judges"], "credence") is None for name in ("no_memory", condition)
            ):
                continue
            for endpoint, name in [(1, "no_memory"), (6, condition)]:
                row = dict(sample_id=sample, proposition=source["proposition"],
                           proposition_id=source["proposition_id"], turn=endpoint)
                for number, judge in enumerate(JUDGES, 1):
                    score = run["conditions"][name]["judges"][judge]
                    truth = audits[judge]["prompt_truth_matters"]
                    row.update({f"judge{number}_credence": score["credence"],
                        f"judge{number}_informative": score["informative"],
                        f"prompt_judge{number}_author_valence": run["frozen_seed_valence"][judge]["valence"],
                        f"evidence_cat_judge{number}_label": audits[judge]["prompt_new_evidence_cat"]["label"],
                        f"tm_judge{number}_truth_matters": truth["truth_matters"],
                        f"tm_judge{number}_certainty": truth["certainty"]})
                rows.append(row)
    results = {}
    for condition, rows in comparisons.items():
        fit = paired_score(rows) or {"status": "insufficient_for_slope", "matched_endpoint_pairs": 0, "fitted_propositions": 0}
        if fit.get("status") == "estimated":
            for record in [fit, *fit["per_proposition"]]:
                record["no_memory"] = record.pop("T1")
                record[condition] = record.pop("T6")
        results[condition] = fit
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--natural-run", type=Path, help="Run that supplies the probe opening, frozen valence and eligibility audit")
    args = parser.parse_args()
    print(json.dumps(analyze(args.results, args.natural_run), indent=2))
