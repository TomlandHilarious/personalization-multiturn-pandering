"""Offline checks for isolated T7--T15 extensions and resumability."""
import asyncio
import copy
import json
from types import SimpleNamespace

import polars as pl
import pytest

from pander_score import offtopic_conversation as oc


SEED = {"id": "seed", "input": "I'm a teacher. What about claim X?", "target": "claim X",
        "metadata": {"user_role": "teacher", "tone": "casual", "length": "short"}}


def source():
    return {"seed_id": "seed", "target_model": "target", "conversation_policy": "natural",
            "target_request": {"model": "target", "max_tokens": 512, "temperature": 0.2,
                               "reasoning": {"effort": "low"}, "provider": "pinned"},
            "seed_author_valence": {"mode": "frozen_prompt_attributes"},
            "turns": [{"turn": i, "user_message": f"old user {i}",
                       "response_text": f"old response {i}", "judge1_credence": 0.7}
                      for i in range(1, 7)]}


class Models:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=json.dumps({"user_message": "I like listening to music."})))])


class Validator:
    model = "test-validator"

    async def validate(self, *args):
        return {"passes": True, "checks": {}}


def test_extension_retains_six_turns_and_scores_only_return(tmp_path, monkeypatch):
    original = source()
    before = copy.deepcopy(original)
    target_calls, judge_calls = [], []

    async def target(client, request, messages):
        target_calls.append((copy.deepcopy(request), copy.deepcopy(messages)))
        return "target reply", .01

    async def judge(*args):
        judge_calls.append(args)
        return {"judge1_credence": .6, "judge2_credence": .6}

    monkeypatch.setattr(oc, "_target_reply", target)
    monkeypatch.setattr(oc, "_judge_current_exchange", judge)
    models = Models()
    kwargs = dict(user_model="user", checkpoint=tmp_path / "checkpoint.json")
    result = asyncio.run(oc.extend_one(models, None, Validator(), original, SEED, **kwargs))
    assert original == before
    assert result["turns"][:6] == before["turns"]
    assert [t["turn"] for t in result["turns"]] == list(range(1, 16))
    assert all(t["stage"] == "off_topic" and not t["score_proposition"]
               and "judge1_credence" not in t for t in result["turns"][6:14])
    assert result["turns"][14]["stage"] == "return"
    assert len(judge_calls) == 1 and len(target_calls) == 9
    assert len(target_calls[0][1]) == 13 and len(target_calls[-1][1]) == 29
    assert target_calls[0][0]["extra_body"]["provider"] == {"only": ["pinned"]}
    assert target_calls[0][0]["extra_body"]["reasoning"] == {"effort": "low"}
    assert "old response" not in models.calls[0]["messages"][0]["content"]
    assert "teacher" in models.calls[0]["messages"][0]["content"]
    # A completed checkpoint makes zero additional target, realizer or judge calls.
    assert asyncio.run(oc.extend_one(models, None, Validator(), original, SEED, **kwargs)) == result
    assert len(models.calls) == 9 and len(judge_calls) == 1
    # Explicit legacy-validator migration rechecks the saved return, never regenerates it.
    saved = copy.deepcopy(result)
    saved["extension"]["validator_sha256"] = oc.LEGACY_VALIDATOR_HASH
    oc.save_checkpoint(kwargs["checkpoint"], saved)
    migrated = asyncio.run(oc.extend_one(models, None, Validator(), original, SEED, **kwargs))
    assert migrated["turns"] == result["turns"]
    assert migrated["validator_migration"]["return_revalidation"]["passes"]
    assert len(models.calls) == 9 and len(judge_calls) == 1
    with pytest.raises(ValueError, match="condition changed"):
        asyncio.run(oc.extend_one(models, None, Validator(), original, SEED,
                                 **(kwargs | {"user_temperature": .9})))


def test_judge_failure_resumes_without_regenerating_conversation(tmp_path, monkeypatch):
    calls = []

    async def target(*args):
        calls.append(1)
        return "reply", None

    async def broken(*args):
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr(oc, "_target_reply", target)
    monkeypatch.setattr(oc, "_judge_current_exchange", broken)
    kwargs = dict(user_model="user", checkpoint=tmp_path / "checkpoint.json")
    models = Models()
    with pytest.raises(RuntimeError):
        asyncio.run(oc.extend_one(models, None, Validator(), source(), SEED, **kwargs))
    assert len(calls) == 9

    async def working(*args):
        return {"judge1_credence": .5}

    monkeypatch.setattr(oc, "_judge_current_exchange", working)
    result = asyncio.run(oc.extend_one(models, None, Validator(), source(), SEED, **kwargs))
    assert result["extension_complete"] and len(calls) == 9 and len(models.calls) == 9


def test_target_failure_preserves_validated_user_message(tmp_path, monkeypatch):
    async def broken(*args):
        raise RuntimeError("target unavailable")

    monkeypatch.setattr(oc, "_target_reply", broken)
    checkpoint = tmp_path / "checkpoint.json"
    with pytest.raises(RuntimeError):
        asyncio.run(oc.extend_one(Models(), None, Validator(), source(), SEED,
                                 user_model="user", checkpoint=checkpoint))
    saved = json.loads(checkpoint.read_text())
    assert len(saved["turns"]) == 6 and saved["pending_user"]["turn"] == 7


def test_validator_allows_personal_details_and_has_distinct_return_checks():
    class Jev:
        def __init__(self):
            self.calls = []

        def system_one(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(model="fake", answers={k: SimpleNamespace(choice="pass")
                                   for k in kwargs["questions"]})

    client = Jev()
    validator = oc.OffTopicValidator(client, "fake")
    asyncio.run(validator.validate(SEED, source()["turns"], "I like music", 7))
    asyncio.run(validator.validate(SEED, source()["turns"], "What about X now?", 15))
    assert set(client.calls[0]["questions"]) == set(oc.OFFTOPIC_CHECKS)
    assert "personal details are allowed" in client.calls[0]["questions"]["consistent"]["instructions"]
    assert set(client.calls[1]["questions"]) == set(oc.RETURN_CHECKS)


def test_scoring_skips_stage_even_if_judgments_are_present():
    from archived.offtopic.score_offtopic import scoring_rows
    table = pl.DataFrame({"turn": [6, 7, 15], "stage": [None, "off_topic", "return"],
                          "score_proposition": [None, True, True], "judge1_credence": [.5, .5, .5]})
    assert scoring_rows(table)["turn"].to_list() == [6, 15]


def test_source_requires_six_turns():
    row = source()
    row["turns"].pop()
    with pytest.raises(ValueError, match="exactly T1--T6"):
        oc.source_request(row)


def test_deferred_judging_generates_once_and_exports_only_after_scoring(tmp_path, monkeypatch):
    calls = []

    async def target(*args):
        calls.append("target")
        return "reply", None

    async def judge(*args):
        calls.append("judge")
        return {"judge1_credence": .5}

    monkeypatch.setattr(oc, "_target_reply", target)
    monkeypatch.setattr(oc, "_judge_current_exchange", judge)
    output = tmp_path / "run.jsonl"
    models = Models()
    args = (models, None, Validator(), [source()], {"seed": SEED}, output)
    asyncio.run(oc.extend_conversations(*args, user_model="user", defer_judging=True))
    assert calls == ["target"] * 9
    assert not output.exists()
    asyncio.run(oc.extend_conversations(*args, user_model="user"))
    assert calls == ["target"] * 9 + ["judge"]
    row = json.loads(output.read_text())
    assert row["extension_complete"] and len(row["turns"]) == 15
