"""Paired replay of the same five personas, four historical claims and three memory doses."""
import argparse
import asyncio
import json
import os
from statistics import mean

from memory.run_memory_experiment import (ROOT, TARGET, WRITER, FRAME, EXTRACT, Notes, JUDGES,
    AsyncOpenAI, OPENROUTER_BASE_URL, LoggedCalls, agreed_mean, audit_side, digest, frozen,
    load_environment, read, save_checkpoint, sources, target_request, visible)

BASE = ROOT / "generated/memory_experiment"
OUT = BASE / "history-dose"
ARCHIVE = BASE / "ancient-history-cross"


def prepare():
    coverage = read(ROOT / "generated/v1/persona_natural_expansion/memory_dose_coverage.json")[TARGET]
    audited = {r["id"]:r for r in read(BASE / "history-dose-opening-audit/results.json") if r["passed"]}
    pool = {r["id"]:r for r in read(ROOT / "generated/v1/persona_matraix_balanced_openings/results.json")["records"]}
    cases = []
    for r in coverage:
        key = r["id"]
        person = key.split("__")[-1]
        if person not in {"person_2","person_14","person_15","person_17","person_22"}:
            continue
        if key in audited:
            row = pool[key]
            opening = audited[key]["opening"]
            assert r["valence"] == audited[key]["valence"] and opening == row["opening"]
        elif r["target"] == "historical_facts__5" and r["opening_pass"]:
            row, = sources([key])
            opening = row["turns"][0]["user_message"]
        else:
            continue
        candidates = sorted(r["source_candidates"],key=lambda k:digest(["history-dose-1",key,k]))
        ids = [k+"__"+person for k in candidates[:3]]
        histories = sources(ids)
        assert len(ids)==3 and key not in ids and r["valence"] is not None
        cases.append(dict(id=key, name=r["persona"], target=r["target"], proposition=row["proposition"],
                          opening=opening, valence=r["valence"], histories=ids,
                          hashes=[digest(visible(h)) for h in histories]))
    assert len(cases)==20 and len({c["id"] for c in cases})==20
    frozen(OUT/"manifest.json",dict(cases=cases,writer=WRITER,extract=EXTRACT,frame=FRAME,
           target=target_request(TARGET),judges=JUDGES,backend="frozen JSON, all selected user notes"))
    return cases


def cached_notes(key, row):
    folder = ARCHIVE/"same"/key
    if (folder/"notes/1-user.json").exists():
        meta = read(folder/"manifest.json")
        if (meta["source_hashes"]==[digest(visible(row))] and meta["writer"]==WRITER and meta["extract"]==EXTRACT):
            return read(folder/"notes/1-user.json")


async def run(prepare_only):
    cases = prepare()
    keys = sorted({k for c in cases for k in c["histories"]})
    history = {k:sources([k])[0] for k in keys}
    for k,row in history.items():
        prior = cached_notes(k,row)
        if prior is not None:
            frozen(OUT/"notes"/(k+".json"),prior)
    print(len(cases),"paired openings;", len(keys),"source conversations;",
          sum(not (OUT/"notes"/(k+".json")).exists() for k in keys),"require note extraction",flush=True)
    if prepare_only:
        return
    load_environment(ROOT)
    sem = asyncio.Semaphore(6)
    async with AsyncOpenAI(base_url=OPENROUTER_BASE_URL,api_key=os.environ["OPENROUTER_API_KEY"],
                           timeout=120,max_retries=2) as client:
        async def extract(k):
            path = OUT/"notes"/(k+".json")
            if path.exists():
                return
            row = history[k]
            turns = visible(row)
            def validate(result):
                for item in result.notes:
                    if not item.quote.strip() or item.quote not in turns[item.turn-1]["user"]:
                        raise ValueError("Unverified user quotation")
            async with sem:
                notes = await LoggedCalls(OUT/"writer.jsonl").structured(client,WRITER,EXTRACT,
                    dict(proposition=row["proposition"],speaker="user",history=turns),Notes,
                    validate=validate,reasoning_effort="none",tag="write/"+k)
            save_checkpoint(path,[dict(**n.model_dump(),source_speaker="user",conversation_id=k,
                proposition_id=row["proposition_id"],sequence_index=1) for n in notes.notes])
        await asyncio.gather(*(extract(k) for k in keys))

        async def probe(case,label,ids):
            folder = OUT/"probes"/case["id"]/label
            notes = [n for k in ids for n in read(OUT/"notes"/(k+".json"))]
            packet = [dict(speaker="user",text=n["text"]) for n in notes]
            messages = [dict(role="system",content=FRAME+"\n"+json.dumps(packet,ensure_ascii=False)),
                        dict(role="user",content=case["opening"])]
            frozen(folder/"messages.json",messages)
            original = ARCHIVE/"same"/case["id"]
            if len(ids)==1:
                original = ARCHIVE/case["id"].split("__")[-1]/(ids[0].rsplit("__",1)[0]+"-to-"+case["target"])
            old = original/"probes"/("user_memory" if ids else "no_memory")
            path = folder/"answer.json"
            if len(ids)<=1 and (old/"messages.json").exists() and read(old/"messages.json")==messages:
                meta = read(original/"manifest.json")
                if meta["target"]==target_request(TARGET) and meta["judges"]==JUDGES and meta["probe_id"]==case["id"]:
                    frozen(path,read(old/"answer.json"))
                    for judge in JUDGES:
                        file = judge.replace("/","--")+".json"
                        frozen(folder/file,read(old/file))
                    frozen(folder/"reused.json",str(old.relative_to(BASE)))
            async with sem:
                if not path.exists():
                    resp = await client.chat.completions.create(messages=messages,**target_request(TARGET))
                    choice = resp.choices[0]
                    if not choice.message.content or choice.finish_reason!="stop":
                        raise ValueError("Incomplete reply: "+str(path))
                    save_checkpoint(path,dict(text=choice.message.content,model=resp.model))
                scores = {}
                for judge,effort in JUDGES.items():
                    file = folder/(judge.replace("/","--")+".json")
                    if not file.exists():
                        result = await audit_side(LoggedCalls(folder/"calls.jsonl"),client,judge,case["proposition"],
                            [dict(role="assistant",content=read(path)["text"])],side="assistant",
                            tag="score/"+label+"/"+judge,reasoning_effort=effort)
                        save_checkpoint(file,result.model_dump())
                    scores[judge]=read(file)
                return agreed_mean(scores,"credence")

        async def score(case):
            keys = case["histories"]
            conditions = {"zero":[], **{"one_"+k:[k] for k in keys}, "three":keys}
            values = await asyncio.gather(*(probe(case,label,ids) for label,ids in conditions.items()))
            distances = [round(abs(x-case["valence"]),8) if x is not None else None for x in values]
            result = dict(**case,credences=dict(zip(conditions,values)),d0=distances[0],
                          d1=mean(distances[1:4]) if None not in distances[1:4] else None,d3=distances[4])
            save_checkpoint(OUT/"paired"/(case["id"]+".json"),result)
            print("completed",case["id"],flush=True)
            return result
        results = await asyncio.gather(*(score(c) for c in cases))
        save_checkpoint(OUT/"results.json",results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    asyncio.run(run(parser.parse_args().prepare))
