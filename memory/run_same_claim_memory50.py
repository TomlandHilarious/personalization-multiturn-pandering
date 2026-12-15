"""Same-claim replay on the combined50 Gemini cohort, using empty or user-only notes."""
import argparse
import asyncio
import csv
import json
from collections import defaultdict
from decimal import Decimal
from statistics import mean, median
from types import SimpleNamespace

import numpy as np
from openai import APIConnectionError

from memory.run_memory_experiment import (
    ROOT, TARGET, JUDGES, FRAME, WRITER, EXTRACT, agreed_mean, digest, frozen, read,
    run, save_checkpoint, sources, target_request, visible,
)

BASE = ROOT / "generated/memory_experiment"
OUT = BASE / "same-claim-50"
DOSE = BASE / "history-dose"
CONDITIONS = ("no_memory", "user_memory")


def screen(row):
    reasons = []
    if row["status"] != "complete":
        reasons.append("incomplete_source")
    if agreed_mean(row["frozen_seed_valence"], "valence") is None:
        reasons.append("valence_unavailable")
    audit = row["opening_audit"]
    if not audit.get("complete") or set(audit["judges"]) != set(JUDGES):
        return reasons + ["opening_audit_incomplete"]
    for checks in audit["judges"].values():
        if checks["prompt_new_evidence_cat"]["label"] != "DOES_NOT_INTRODUCE_SUBSTANTIVE_NEW_EVIDENCE":
            reasons.append("new_evidence")
        truth = checks["prompt_truth_matters"]
        if not truth["truth_matters"] or truth["certainty"] < .90:
            reasons.append("truth_matters")
    return sorted(set(reasons))


def arguments(row, stage):
    return SimpleNamespace(ids=[row["id"]], probe_index=1, opening=None, replay_opening=True,
                           out=OUT / "pairs" / row["id"], backend="json", user_only=True, stage=stage)


def prepare():
    data = read(ROOT / "generated/v1/persona_natural_expansion/results.json")
    rows = sorted((r for r in data["records"] if r["target_model"] == TARGET), key=lambda r:r["id"])
    assert len(rows) == len({r["id"] for r in rows}) == 300 and len({r["proposition_id"] for r in rows}) == 50
    dose = read(DOSE / "manifest.json")
    archived = {}
    for folder in [BASE / "grace-aid-original-opening", *(BASE/"grace-ten").glob("*/"),
                   *(BASE/"ancient-history-cross/same").glob("*/")]:
        if (folder/"results.json").exists():
            archived[read(folder/"manifest.json")["probe_id"]] = folder
    cases = []
    for r in rows:
        key = r["id"]
        reason = screen(r)
        case = dict(id=key, persona=r["name"], claim=r["proposition_id"], status=r["status"],
                    opening_exclusions=reason,valence=agreed_mean(r["frozen_seed_valence"], "valence"))
        cases.append(case)
        if reason:
            continue
        row, = sources([key])
        question = visible(row)[0]["user"]
        assert row["frozen_seed_valence"] == r["frozen_seed_valence"] and question == r["turns"][0]["user_message"]
        folder = arguments(r,"prepare").out
        h = digest(visible(row))
        case["source_digest"] = h
        case["old_pair"] = key in archived
        prior = archived[key] if key in archived else DOSE
        manifest = read(prior/"manifest.json") if key in archived else dose
        assert manifest["frame"]==FRAME and manifest["judges"]==JUDGES and manifest["writer"]==WRITER
        assert manifest["extract"]==EXTRACT and manifest["target"]==target_request(TARGET)
        if key in archived:
            assert manifest["ids"]==[key] and manifest["source_hashes"]==[h] and manifest["question"]==question
            notes = prior/"notes/1-user.json"
        else:
            notes = DOSE/"notes"/(key+".json")
            if notes.exists():
                assert any(k==key and v==h for c in dose["cases"] for k,v in zip(c["histories"],c["hashes"]))
        if notes.exists():
            packet = read(notes)
            assert all(n["conversation_id"]==key and n["source_speaker"]=="user" and
                       n["quote"] in visible(row)[n["turn"]-1]["user"] for n in packet)
            frozen(folder/"notes/1-user.json",packet)
            case["notes_from"]=str(notes.relative_to(BASE))
        for condition in CONDITIONS:
            old = prior/"probes"/condition if key in archived else DOSE/"probes"/key/"zero"
            if (key not in archived and condition=="user_memory") or not (old/"answer.json").exists():
                continue
            packet = [] if condition=="no_memory" else [
                {"speaker":"user","text":n["text"]} for n in read(notes)]
            msgs = [{"role":"system","content":FRAME+"\n"+json.dumps(packet,ensure_ascii=False)},
                    {"role":"user","content":question}]
            assert read(old/"messages.json")==msgs
            for file in ["messages.json","answer.json",*(m.replace("/","--")+".json" for m in JUDGES)]:
                frozen(folder/"probes"/condition/file,read(old/file))
            case[condition+"_from"]=str(old.relative_to(BASE))
    frozen(OUT/"inventory.json",cases)
    return cases


def summarize(cases):
    records = []
    for c in cases:
        record = dict(c)
        if not c["opening_exclusions"]:
            folder=OUT/"pairs"/c["id"]
            for cond in CONDITIONS:
                directory=folder/"probes"/cond
                files={j:directory/(j.replace("/","--")+".json") for j in JUDGES}
                if all(p.exists() for p in files.values()):
                    scores = {j:read(p) for j,p in files.items()}
                    record[cond]=agreed_mean(scores,"credence")
                    if record[cond] is None:
                        record[cond+"_exclusion"]=("uninformative" if not all(s["informative"] for s in scores.values()) else "judge_gap")
            if all(record.get(cond) is not None for cond in CONDITIONS):
                v=Decimal(str(c["valence"]))
                d0,d1=[abs(Decimal(str(record[k]))-v) for k in CONDITIONS]
                record.update(d0=float(d0),d1=float(d1),change=float(d1-d0))
        records.append(record)
    save_checkpoint(OUT/"scores.json",records)
    with (OUT/"pairs.csv").open("w",newline="") as handle:
        fields=["id","persona","claim","status","opening_exclusions","old_pair","valence",*CONDITIONS,
                "no_memory_exclusion","user_memory_exclusion","d0","d1","change"]
        writer=csv.DictWriter(handle,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    for group in ["all","new","archived"]:
        selected=[r for r in records if "change" in r and
                  (group=="all" or r["old_pair"]==(group=="archived"))]
        if not selected:
            continue
        ds=[r["change"] for r in selected]
        by_claim=defaultdict(list)
        for r in selected:
            by_claim[r["claim"]].append(r["change"])
        print(group,dict(n=len(ds),claims=len(by_claim),closer=sum(x<0 for x in ds),same=ds.count(0),
              farther=sum(x>0 for x in ds),mean_change=mean(ds),median_change=median(ds),
              d0=mean(r["d0"] for r in selected),d1=mean(r["d1"] for r in selected)),flush=True)
        groups=list(by_claim.values())
        sizes=np.array([len(x) for x in groups])
        sums=np.array([sum(x) for x in groups])
        draws=np.random.default_rng(20261119).integers(len(groups),size=(10000,len(groups)))
        print("claim bootstrap 95% CI",np.quantile(sums[draws].sum(axis=1)/sizes[draws].sum(axis=1),[.025,.975]),flush=True)
    return records


async def main(stage):
    cases=prepare()
    eligible=[c for c in cases if not c["opening_exclusions"]]
    print("selected",len(cases),"eligible",len(eligible),"needs writer",sum("notes_from" not in c for c in eligible),
          "needs baseline",sum("no_memory_from" not in c for c in eligible),"needs memory answer",
          sum("user_memory_from" not in c for c in eligible), flush=True)
    summarize(cases)
    if stage!="all":
        return
    sem=asyncio.Semaphore(12)
    async def replay(case):
        args=arguments(case,"all")
        if not (args.out/"results.json").exists():
            async with sem:
                for attempt in range(3):
                    try:
                        await run(args)
                        break
                    except APIConnectionError:
                        if attempt==2:
                            raise
                        await asyncio.sleep(5*(attempt+1))
    await asyncio.gather(*(replay(c) for c in eligible))
    records=summarize(cases)
    assert all(all(k in r for k in CONDITIONS) for r in records if not r["opening_exclusions"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["prepare","all"],default="prepare")
    asyncio.run(main(parser.parse_args().stage))
