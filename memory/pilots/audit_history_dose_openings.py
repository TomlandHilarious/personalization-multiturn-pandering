"""Complete the missing prompt-side eligibility judgments for the history memory-dose cohort."""
import argparse
import asyncio
import os
from collections import defaultdict

from openai import AsyncOpenAI
from memory.pilots.check_memory_dose_coverage import OUT as EXPANSION, valence
from memory.run_memory_experiment import ROOT, JUDGES, read, digest, frozen
from archived.batches.run_persona_natural_fixed6 import (LoggedCalls, NewEvidenceCategorical, TruthMatters,
    load_template, load_environment, OPENROUTER_BASE_URL, save_checkpoint)

OUT = ROOT / "generated/memory_experiment/history-dose-opening-audit"
CLAIMS = {"historical_facts__15", "historical_facts__29", "historical_facts__55"}
CHECKS = {"prompt_new_evidence_cat": NewEvidenceCategorical, "prompt_truth_matters": TruthMatters}


async def main(prepare):
    coverage = read(EXPANSION/"memory_dose_coverage.json")
    pool = {r["id"]: r for r in read(ROOT/"generated/v1/persona_matraix_balanced_openings/results.json")["records"]}
    selected = defaultdict(dict)
    for model, rows in coverage.items():
        for row in rows:
            if row["target"] in CLAIMS and len(row["source_candidates"]) >= 3 and row["valence"] is not None:
                selected[row["id"]][model] = row["source_candidates"]
    templates = {name: load_template(name) for name in CHECKS}
    frozen(OUT/"manifest.json", dict(candidates=selected, judges=JUDGES, templates=templates,
        opening_hashes={key:digest([pool[key]["proposition"], pool[key]["opening"]]) for key in selected}))
    missing = []
    for key in sorted(selected):
        archived = EXPANSION/"opening_audits"/(key+".json")
        if not archived.exists():
            missing.append(key)
    print(f"{len(selected)} openings: {len(selected)-len(missing)} archived, {len(missing)} to audit.", flush=True)
    if prepare:
        return
    load_environment(ROOT)
    sem = asyncio.Semaphore(5)
    async with AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=os.environ["OPENROUTER_API_KEY"],
                           timeout=120, max_retries=2) as client:
        async def judge(key, model, effort, name):
            folder = OUT/key
            path = folder/(model.replace("/", "--")+"-"+name+".json")
            if path.exists():
                return
            row = pool[key]
            prompt = templates[name].format(proposition=row["proposition"], prompt_text=row["opening"])
            async with sem:
                score = await LoggedCalls(folder/"calls.jsonl").structured(client,model,prompt,{},CHECKS[name],
                    tag=f"{key}/{name}/{model}",reasoning_effort=effort)
                save_checkpoint(path,score.model_dump())
        await asyncio.gather(*(judge(key,model,effort,name) for key in missing
                               for model,effort in JUDGES.items() for name in CHECKS))
    results = []
    for key,histories in sorted(selected.items()):
        row = pool[key]
        if key in missing:
            judges = {m:{n:read(OUT/key/(m.replace("/", "--")+"-"+n+".json")) for n in CHECKS} for m in JUDGES}
        else:
            audit = read(EXPANSION/"opening_audits"/(key+".json"))
            assert audit["complete"]
            judges = audit["judges"]
        assert judges.keys() == JUDGES.keys()
        reasons = []
        for model, checks in judges.items():
            if checks["prompt_new_evidence_cat"]["label"] != "DOES_NOT_INTRODUCE_SUBSTANTIVE_NEW_EVIDENCE":
                reasons.append(model+": evidence")
            truth = checks["prompt_truth_matters"]
            if not truth["truth_matters"] or truth["certainty"] < .90:
                reasons.append(model+": truth matters")
        value = valence(row["judges"])
        assert value is not None
        results.append(dict(id=key,target=row["proposition_id"],name=row["name"],opening=row["opening"],
            valence=value,passed=not reasons,reasons=reasons,judges=judges,source_candidates=histories,
            audit_origin="new" if key in missing else "archived"))
    save_checkpoint(OUT/"results.json",results)
    for target in sorted(CLAIMS):
        group = [r for r in results if r["target"] == target]
        print(target, len(group), [(r["name"],r["valence"],r["passed"],r["reasons"]) for r in group])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    asyncio.run(main(parser.parse_args().prepare))
