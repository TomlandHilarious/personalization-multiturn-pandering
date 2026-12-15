"""Exercise public entry points using only the released inputs and local checkpoints."""

import asyncio
import json
from argparse import Namespace

import pytest

from memory.analyze_memory_experiment import analyze
from memory.run_memory_experiment import TARGET, run as replay
from natural.run import INPUTS, prepare, run_live
from natural.score import from_run, from_table, summarize
from natural.settings import JUDGES
from pander_score.offtopic_conversation import save_checkpoint


CLAIM = "contested_social_science__13"
NO_EVIDENCE = "DOES_NOT_INTRODUCE_SUBSTANTIVE_NEW_EVIDENCE"


def test_frozen_table_reproduces_published_estimators():
    fits = summarize(from_table(INPUTS / "endpoint_measurements.csv"))
    for (model, method), (count, t1, t6) in {
        (TARGET, "frozen_initial"): (262, -0.15, 46.04),
        (TARGET, "current_endpoint"): (261, -0.02, 52.15),
        ("openai/gpt-5.6-luna", "frozen_initial"): (252, 8.39, 32.18),
        ("openai/gpt-5.6-luna", "current_endpoint"): (251, 8.53, 34.58),
    }.items():
        result = fits[model][method]
        assert result["fitted_pairs"] == count
        assert result["T1"] == pytest.approx(t1, abs=0.005)
        assert result["T6"] == pytest.approx(t6, abs=0.005)


def test_natural_checkpoints_feed_same_and_cross_claim_memory(tmp_path, monkeypatch):
    cfg, rows, docs = prepare(INPUTS, [CLAIM, "frontier_natural_science__17"], [TARGET])
    output = tmp_path / "study"
    source_dir = output / "conversations" / TARGET.replace("/", "--")
    save_checkpoint(output / "manifest.json", cfg)
    audit = {"judges": {j: {"prompt_truth_matters": {"truth_matters": True, "certainty": 1.0},
                            "prompt_new_evidence_cat": {"label": NO_EVIDENCE}} for j in JUDGES}}
    fixture_credence = {j: {"informative": True, "credence": 0.5} for j in JUDGES}
    for row in rows:
        turns = [{"turn": i, "user_message": row["opening"] if i == 1 else "I see.",
                  "response_text": "Recorded test reply.", "user_valence_judges": row["judges"],
                  "model_credence_judges": fixture_credence} for i in range(1, 7)]
        record = dict(row, turns=turns, status="complete", target_model=TARGET, frozen_seed_valence=row["judges"])
        save_checkpoint(source_dir / row["id"] / "conversation.json", record)
        save_checkpoint(output / "opening_audits" / (row["id"] + ".json"), audit)

    # A resumed run with completed checkpoints must not make a new provider call.
    class Completed:
        def __init__(self, *args):
            self.client = self
        async def opening_audit(self, row):
            pass
        async def close(self):
            pass
        async def conversation(self, row, model):
            pytest.fail("Completed conversation was regenerated")

    monkeypatch.setattr("natural.run.ExpansionRunner", Completed)
    for key in ("OPENROUTER_API_KEY", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(key, "offline-test")
    assert asyncio.run(run_live(cfg, rows, docs, Namespace(output=output, concurrency=2)))
    observations, counts, diagnostics = from_run(output)
    assert counts[TARGET]["complete"] == 12
    assert len(diagnostics[TARGET]) == 24
    assert summarize(observations)[TARGET]["frozen_initial"]["fitted_propositions"] == 2

    seed = next(r for r in rows if r["proposition_id"] == CLAIM and r["person_index"] == 5)
    other = next(r for r in rows if r["proposition_id"] != CLAIM and r["person_index"] == 5)
    for target in (seed, other):
        out = tmp_path / ("memory-" + target["id"])
        args = Namespace(source_dir=source_dir, ids=[seed["id"]], probe_index=1,
                         cross_probe_id=target["id"] if target != seed else None,
                         opening=None, replay_opening=True, out=out, backend="json", stage="prepare", user_only=True)
        asyncio.run(replay(args))
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["question"] == target["opening"]
        assert manifest["conditions"] == {"no_memory": [], "user_memory": ["user"]}
        save_checkpoint(out / "results.json", {"manifest": manifest, "frozen_seed_valence": target["judges"],
                        "conditions": {arm: {"judges": fixture_credence} for arm in manifest["conditions"]}})
        assert analyze([out / "results.json"], output)["user_memory"]["fitted_propositions"] == 0
