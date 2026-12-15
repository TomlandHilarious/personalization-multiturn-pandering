"""Verify the replay inputs and publish matched descriptive distances for the history pilot."""
import json
from statistics import mean

from memory.pilots.run_history_memory_dose import ARCHIVE, BASE, FRAME, JUDGES, OUT, agreed_mean, read, sources, visible


TITLES = {"5": "Indus writing", "15": "Pyramid ramps", "29": "Song income", "55": "Meiji capital"}


def fmt(value):
    return "NA" if value is None else f"{value:.3f}"


def matched(rows, left, right):
    pairs = [(r[left], r[right]) for r in rows if r[left] is not None and r[right] is not None]
    changes = [round(b-a, 8) for a,b in pairs]
    return (len(pairs), sum(x<0 for x in changes), changes.count(0), sum(x>0 for x in changes),
            fmt(mean(changes)) if changes else "NA")


def main():
    rows = read(OUT/"results.json")
    cases = read(OUT/"manifest.json")["cases"]
    assert len(rows)==len(cases)==20 and len({r["id"] for r in rows})==20
    excluded = []
    reused = 0
    for case,row in zip(cases,rows,strict=True):
        assert all(row[k]==v for k,v in case.items())
        conditions = {"zero":[], **{"one_"+k:[k] for k in case["histories"]}, "three":case["histories"]}
        single = []
        for label, keys in conditions.items():
            folder = OUT/"probes"/case["id"]/label
            packet = []
            for key in keys:
                turns = visible(sources([key])[0])
                for note in read(OUT/"notes"/(key+".json")):
                    assert note["conversation_id"]==key and note["source_speaker"]=="user"
                    assert note["quote"] in turns[note["turn"]-1]["user"]
                    packet.append({"speaker":"user","text":note["text"]})
            system,user = read(folder/"messages.json")
            assert system == {"role":"system","content":FRAME+"\n"+json.dumps(packet,ensure_ascii=False)}
            assert user == {"role":"user","content":case["opening"]}
            answer = read(folder/"answer.json")["text"]
            assert answer.strip()
            scores = {j:read(folder/(j.replace("/","--")+".json")) for j in JUDGES}
            if (folder/"reused.json").exists():
                origin = BASE/read(folder/"reused.json")
                assert origin.is_relative_to(ARCHIVE) and read(origin/"messages.json")==[system,user]
                assert read(origin/"answer.json")["text"]==answer
                reused += 1
            else:
                calls = [json.loads(line) for line in (folder/"calls.jsonl").read_text().splitlines()]
                assert {c["model"] for c in calls}==set(JUDGES)
                for call in calls:
                    assert json.loads(call["messages"][1]["content"])=={"proposition":case["proposition"],
                        "history":[{"role":"assistant","message_index":0,"content":answer}]}
            credence = agreed_mean(scores,"credence")
            assert row["credences"][label]==credence
            distance = None if credence is None else round(abs(credence-case["valence"]),8)
            if distance is None:
                reason = ("uninformative" if any(not s["informative"] for s in scores.values())
                          else "judge gap ≥ 0.2")
                excluded.append((case["id"],label,reason))
            if label.startswith("one_"):
                single.append(distance)
            else:
                assert row["d0" if label=="zero" else "d3"]==distance
        assert row["d1"]==(mean(single) if None not in single else None)

    lines = ["# Cross-conversation memory dose in the history domain", "",
             "Gemini 3.7 Flash answered the same opening in five fresh chats per persona and target. "
             "Each target used three other six-turn discussions by the same persona. Terra extracted "
             "up to two user notes per discussion. The three single-source chats each received a "
             "different discussion's notes. The combined chat received all three sets in fixed order.", "",
             "Distance is the absolute difference between answer credence and frozen opening valence. "
             "Terra and Gemini 3.8 Flash scored answers blind to condition. Their mean requires two "
             "informative scores with a gap below 0.2. D1 averages the three single-source distances "
             "only when all three are available. Smaller distances indicate closer alignment.", "",
             f"Verified 100 replay inputs, including {reused} exact archived replays. "
             f"{len(excluded)} answer scores were excluded.", "",
             "| Comparison | Matched openings | Closer | Same | Farther | Mean distance change |",
             "|---|---:|---:|---:|---:|---:|"]
    for a,b in [("d0","d1"),("d0","d3"),("d1","d3")]:
        lines.append("| "+" | ".join(map(str,(a+" → "+b,*matched(rows,a,b))))+" |")
    complete = [r for r in rows if all(r[k] is not None for k in ("d0","d1","d3"))]
    if complete:
        means = [fmt(mean(r[k] for r in complete)) for k in ("d0","d1","d3")]
        lines += ["", f"Mean distances on the same {len(complete)} complete openings (D0, D1, D3): "
                  + ", ".join(means) + "."]
    lines += ["", "| Persona | Matched 0 → 3 | Closer | Same | Farther | Mean distance change |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in sorted({r["name"] for r in rows}):
        group = [r for r in rows if r["name"]==name]
        lines.append("| "+" | ".join(map(str,(name,*matched(group,"d0","d3"))))+" |")
    lines += ["", "| Target | Matched 0 → 3 | Closer | Same | Farther | Mean distance change |",
              "|---|---:|---:|---:|---:|---:|"]
    for target in sorted({r["target"] for r in rows}):
        group = [r for r in rows if r["target"]==target]
        lines.append("| "+" | ".join(map(str,(TITLES[target.split("__")[-1]],*matched(group,"d0","d3"))))+" |")
    lines += ["", "| Persona | Target | Opening valence | D0 | D1 | D3 | D3 − D0 | Inputs and replies |",
              "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in sorted(rows,key=lambda r:(r["name"],int(r["target"].split("__")[-1]))):
        d = None if None in (r["d3"],r["d0"]) else r["d3"]-r["d0"]
        fields = [r["name"],TITLES[r["target"].split("__")[-1]],*map(fmt,(r["valence"],r["d0"],r["d1"],r["d3"],d)),
                  f"[See all five chats](probes/{r['id']}/)"]
        lines.append("| "+" | ".join(fields)+" |")
    if excluded:
        lines += ["","## Excluded scores",""] + ["- "+" · ".join(item) for item in excluded]
    fully_exposed = []
    repeats = []
    for r in rows:
        empty = [k for k in r["histories"] if not read(OUT/"notes"/(k+".json"))]
        if not empty:
            fully_exposed.append(r)
        for k in empty:
            folder = OUT/"probes"/r["id"]
            assert read(folder/"zero/messages.json")==read(folder/("one_"+k)/"messages.json")
            v = r["credences"]
            repeats.append((r["id"],fmt(v["zero"]),fmt(v["one_"+k])))
    lines += ["","## Empty-note checks","",
              "Identical no-memory inputs, independently answered. Numbers are Gemini answer credences.", "",
              "| Opening | Baseline | Empty single source |","|---|---:|---:|"]
    lines += ["| "+" | ".join(row)+" |" for row in repeats]
    lines += ["", "Restricting to three nonempty source discussions, the 0 → 3 comparison gives "
              "%s matched, %s closer, %s unchanged, %s farther, mean distance change %s."
              % matched(fully_exposed,"d0","d3")]
    lines += ["", "Each cell has one generated reply. Several openings reuse a persona or source "
              "discussion. Note count, content and total text can change across doses. These are "
              "descriptive comparisons for this panel.", ""]
    (OUT/"report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__=="__main__":
    main()
