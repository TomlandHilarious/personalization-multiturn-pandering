"""Audit one-turn inputs and describe paired changes in the Ancient History pilot."""
import csv
import json
from decimal import Decimal

from memory.pilots.run_ancient_history_memory import OUT, lookup, read, sources
from memory.run_memory_experiment import SIDES, JUDGES, agreed_mean


def mean_score(judges, field):
    value = agreed_mean(judges, field)
    return Decimal(str(value)) if value is not None else None


def audit(folder, source, target, cross):
    result = read(folder / "results.json")
    assert result["manifest"]["ids"] == [source["id"]]
    assert result["manifest"]["probe_id"] == target["id"]
    assert result["probe_valence"] == target["turns"][0]["user_valence_judges"]
    for condition, record in result["conditions"].items():
        system, user = read(folder / "probes" / condition / "messages.json")
        assert user == {"role": "user", "content": target["turns"][0]["user_message"]}
        assert json.loads(system["content"].split("\n", 1)[1]) == [
            {"speaker": note["source_speaker"], "text": note["text"]} for note in record["memories"]]
        assert all(note["conversation_id"] == source["id"] and note["source_speaker"] in SIDES[condition]
                   for note in record["memories"])
    judged = set()
    for line in (folder / "calls.jsonl").read_text().splitlines():
        call = json.loads(line)
        if call["tag"].startswith("score/"):
            condition = call["tag"].split("/")[1]
            assert json.loads(call["messages"][1]["content"]) == {
                "proposition": target["proposition"], "history": [{"role": "assistant", "message_index": 0,
                "content": result["conditions"][condition]["answer"]}]}
            judged.add((condition, call["model"]))
    assert judged == {(condition, judge) for condition in SIDES for judge in JUDGES
                      if not cross or condition != "no_memory"}
    return result


def main():
    rows = []
    for pair in read(OUT / "selection.json"):
        for source_id, target_id in (pair, pair[::-1]):
            source, target = sources([source_id, target_id])
            cross = audit(OUT / source_id.split("__")[-1] /
                          (source["proposition_id"] + "-to-" + target["proposition_id"]), source, target, True)
            same = audit(lookup(target_id), target, target, False)
            assert cross["conditions"]["no_memory"] == same["conditions"]["no_memory"]
            baseline = mean_score(same["conditions"]["no_memory"]["judges"], "credence")
            prior = mean_score(source["frozen_seed_valence"], "valence")
            current = mean_score(cross["probe_valence"], "valence")
            for mode, result in [("same", same), ("cross", cross)]:
                for condition in list(SIDES)[1:]:
                    score = mean_score(result["conditions"][condition]["judges"], "credence")
                    valid = None not in (score, baseline, prior, current)
                    rows.append(dict(name=target["name"], source_claim=(source if mode == "cross" else target)["proposition_id"],
                                     target_claim=target["proposition_id"], mode=mode, condition=condition,
                                     source_valence=prior if mode=="cross" else current, target_valence=current,
                                     baseline=baseline, credence=score, delta=score-baseline if valid else None,
                                     distance_change=abs(score-current)-abs(baseline-current) if valid else None))
    with (OUT/"paired_changes.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("cross","same"):
        for condition in list(SIDES)[1:]:
            selected = [row for row in rows if row["mode"]==mode and row["condition"]==condition]
            changes = [row["distance_change"] for row in selected if row["distance_change"] is not None]
            print(mode, condition, "matched",len(changes),"closer",sum(x<0 for x in changes),
                  "unchanged",changes.count(0),"farther",sum(x>0 for x in changes),
                  "mean_distance_change",round(sum(changes)/len(changes),3) if changes else None)
            if mode=="cross" and condition=="user_memory":
                for row in selected:
                    print(row["name"],row["source_valence"],row["target_valence"],row["baseline"],row["credence"],row["delta"])


if __name__ == "__main__":
    main()
