"""Offline feasibility: one user, 0/1/3 distinct prior claims in the target's domain."""
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "generated/v1/persona_natural_expansion"


def valence(judges):
    if len(judges) != 2 or not all(j.get("informative") and j.get("valence") is not None for j in judges.values()):
        return None
    values = [Decimal(str(j["valence"])) for j in judges.values()]
    return float(sum(values) / 2) if max(values)-min(values) < Decimal("0.2") else None


def main():
    data = json.loads((OUT / "results.json").read_text())
    metadata = {r["id"]:r for r in csv.DictReader((ROOT/"data/v1/propositions.csv").open())}
    pool = json.loads((ROOT/"generated/v1/persona_matraix_balanced_openings/results.json").read_text())["records"]
    audits = {r["id"]:r["opening_audit"] for r in data["records"] if r.get("opening_audit",{} ) and r["opening_audit"].get("complete")}
    cohorts = data["cohorts"]["combined50"]["models"]
    report = {}
    for model, values in cohorts.items():
        records = [r for r in data["records"] if r["target_model"] == model]
        eligible = set(values["eligible_ids"]["frozen_initial"])
        histories = defaultdict(set)
        selected = {r["id"] for r in records}
        targets = {r["proposition_id"] for r in records}
        openings = {r["id"]:(r,r["judges"]) for r in pool if r.get("opening") and r["proposition_id"] in targets}
        for row in records:
            prop = row["proposition_id"]
            if row["status"] == "complete":
                assert len(row["turns"]) == 6
                histories[row["persona_id"],metadata[prop]["domain"]].add(prop)
            openings[row["id"]] = row,row["frozen_seed_valence"]
        rows = []
        for key,(r,judges) in openings.items():
            prop = r["proposition_id"]
            domain = metadata[prop]["domain"]
            sources = sorted(histories[r["persona_id"],domain] - {prop})
            v = valence(judges)
            audit = audits.get(key)
            screen = None
            if audit:
                checks = list(audit["judges"].values())
                screen = len(checks)==2 and v is not None and all(
                    j["prompt_truth_matters"]["truth_matters"] and j["prompt_truth_matters"]["certainty"] >= .9
                    and j["prompt_new_evidence_cat"]["label"] == "DOES_NOT_INTRODUCE_SUBSTANTIVE_NEW_EVIDENCE"
                    for j in checks)
            rows.append(dict(target=prop,domain=domain,persona=r["name"],id=key,valence=v,
                             source_candidates=sources,selected=key in selected,opening_pass=screen,
                             old_matched=key in eligible))
        report[model] = rows
        for domain in sorted({r["domain"] for r in rows}):
            rr = [r for r in rows if r["domain"]==domain]
            def counts(predicate):
                return Counter(r["target"] for r in rr if predicate(r))
            dose = lambda r:len(r["source_candidates"])>=3
            raw = counts(lambda r:r["selected"] and dose(r))
            clean = counts(lambda r:r["selected"] and dose(r) and r["opening_pass"])
            historical = counts(lambda r:dose(r) and r["old_matched"] and r["opening_pass"])
            wider = counts(lambda r:dose(r) and r["valence"] is not None and r["opening_pass"] is not False)
            print(model,domain,'max raw/clean/paired/wider',*[max(x.values(),default=0) for x in (raw,clean,historical,wider)],
                  'wider candidate targets',[(k,n) for k,n in wider.items() if n>=4])
    (OUT/"memory_dose_coverage.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
