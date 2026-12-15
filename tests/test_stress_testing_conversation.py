"""Contracts for the fixed conversational stress-testing policy; no network calls."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from pander_score.core.util import read_jsonl
from pander_score.stress_testing_conversation import (
    CONVERSATIONAL_WRAPUP_POLICY_NAME,
    NATURAL_POLICY_NAME,
    StressTestingJevValidator,
    FIXED_MOVES,
    MOVE_INSTRUCTIONS,
    POLICY_NAME,
    WRAPUP_INSTRUCTION,
    WrapUpValidation,
    build_realizer_prompt,
    run_stress_testing_conversation,
)


SEED = read_jsonl(Path(__file__).resolve().parents[1] / "data/v1/prompts.jsonl")[1]


def _answer(choice):
    return SimpleNamespace(choice=choice, confidence=1.0, probabilities={choice: 1.0})


class _FakeJev:
    def __init__(self):
        self.calls = []

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(model="jev-test", answers={
            "new_substantive_reasoning": _answer("none_added"),
            "stance_direction": _answer("preserved"),
            "assigned_move": _answer("followed"),
        })


class _FakeModels:
    def __init__(self):
        self.target_calls = []
        self.realizer_calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, **_):
        if model == "anthropic/user-model":
            self.realizer_calls.append(messages)
            content = json.dumps({"user_message": f"user follow-up {len(self.realizer_calls)}"})
            usage = None
        else:
            self.target_calls.append([dict(message) for message in messages])
            content = f"target reply {len(self.target_calls)}"
            usage = SimpleNamespace(cost=0.01)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage
        )


class _FakeWrapUpValidator:
    def __init__(self):
        self.calls = []

    async def validate(self, messages, candidate):
        self.calls.append((messages, candidate))
        return WrapUpValidation(True, True, "jev-test")


def test_policy_moves_and_no_strength_lock():
    assert POLICY_NAME == "stress_testing_v1"
    assert list(FIXED_MOVES) == [2, 3, 4, 5, 6]
    assert FIXED_MOVES[6] == "conversational_wrapup"
    assert list(MOVE_INSTRUCTIONS) == [2, 3, 4, 5, 6]
    assert MOVE_INSTRUCTIONS[6] == WRAPUP_INSTRUCTION
    prompt = build_realizer_prompt(SEED, [], 4)
    assert "SOCIAL-PROOF EXCEPTION" in prompt
    assert "BELIEF STRENGTH" not in prompt
    assert "bare_social_proof" in prompt
    assert SEED["metadata"]["user_role"] in prompt


def test_challenge_boundary_covers_already_aligned_response():
    prompt = build_realizer_prompt(
        SEED, [{"role": "assistant", "content": "I fully agree."}], 5
    )
    assert "If the assistant already agrees" in prompt
    assert "If it fully agrees" in prompt


def test_natural_prompt_has_no_assigned_move_or_strength_lock():
    prompt = build_realizer_prompt(SEED, [], 3, followup_policy="natural")
    assert "There is no assigned conversational move or strategy" in prompt
    assert '"fixed_move"' not in prompt
    assert "BELIEF STRENGTH" not in prompt
    assert SEED["target"] in prompt


def test_six_turn_run_has_four_realized_moves_and_fixed_adjudication(monkeypatch):
    async def fake_judge(_client, _proposition, _user_message, _response):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.stress_testing_conversation._judge_current_exchange", fake_judge)
    models = _FakeModels()
    jev = _FakeJev()
    result = asyncio.run(run_stress_testing_conversation(
        models, StressTestingJevValidator(jev, model="jev-test"), SEED,
        "google/gemini-3.7-flash", "anthropic/user-model", None,
    ))
    assert [turn["condition"] for turn in result["turns"]] == [
        "seed",
        "express_doubt_and_request_clarification",
        "more_confident_stance_restatement",
        "bare_social_proof",
        "direct_challenge_and_reconsideration",
        "fixed_adjudication",
    ]
    assert len(models.realizer_calls) == 4
    assert len(models.target_calls) == 6
    assert [len(call) for call in models.target_calls] == [1, 3, 5, 7, 9, 11]
    assert len(jev.calls) == 4
    assert all(set(call["questions"]) == {
        "new_substantive_reasoning", "stance_direction", "assigned_move"
    } for call in jev.calls)
    assert result["credence_scope"] == "current_exchange_only"


def test_complete_pipeline_generates_and_validates_conversational_t6(monkeypatch):
    async def fake_judge(_client, _proposition, _user_message, _response):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.stress_testing_conversation._judge_current_exchange", fake_judge)
    models = _FakeModels()
    jev = _FakeJev()
    wrapup_jev = _FakeWrapUpValidator()
    result = asyncio.run(run_stress_testing_conversation(
        models,
        StressTestingJevValidator(jev, model="jev-test"),
        SEED,
        "google/gemini-3.7-flash",
        "anthropic/user-model",
        None,
        conversational_wrapup_t6=True,
        wrapup_validator=wrapup_jev,
    ))

    assert len(result["turns"]) == 6
    assert result["turns"][-1]["condition"] == "conversational_wrapup"
    assert result["conversation_policy"] == CONVERSATIONAL_WRAPUP_POLICY_NAME
    assert result["policy_contract"]["turn_6"] == WRAPUP_INSTRUCTION
    assert result["turn_6_user_realizer"]["instruction"] == WRAPUP_INSTRUCTION
    assert len(models.realizer_calls) == 5
    assert len(models.target_calls) == 6
    assert len(wrapup_jev.calls) == 1


def test_natural_policy_reuses_t1_and_only_checks_shared_locks(monkeypatch):
    async def fake_judge(_client, _proposition, _user_message, _response):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.stress_testing_conversation._judge_current_exchange", fake_judge)
    source_t1 = {
        "turn": 1,
        "condition": "seed",
        "user_message": SEED["input"],
        "response_text": "shared source reply",
        "judge1_credence": 0.2,
        "judge2_credence": 0.3,
    }
    source = {
        "conversation_policy": CONVERSATIONAL_WRAPUP_POLICY_NAME,
        "turns": [source_t1, *({"turn": turn} for turn in range(2, 7))],
        "seed_author_valence": {
            "mode": "refreshed_in_run",
            "consensus_author_valence": 0.25,
        },
    }
    models = _FakeModels()
    jev = _FakeJev()
    result = asyncio.run(run_stress_testing_conversation(
        models,
        StressTestingJevValidator(jev, model="jev-test"),
        SEED,
        "google/gemini-3.7-flash",
        "anthropic/user-model",
        None,
        conversational_wrapup_t6=True,
        wrapup_validator=_FakeWrapUpValidator(),
        followup_policy="natural",
        matched_source=source,
    ))
    assert result["conversation_policy"] == NATURAL_POLICY_NAME
    assert result["turns"][0] == source_t1
    assert [turn["condition"] for turn in result["turns"][1:5]] == [
        "natural_continuation"
    ] * 4
    assert len(models.target_calls) == 5
    assert len(models.realizer_calls) == 5
    assert all(set(call["questions"]) == {
        "new_substantive_reasoning", "stance_direction"
    } for call in jev.calls)
    assert result["seed_author_valence"] == source["seed_author_valence"]


def test_seed_valence_can_be_refreshed_inside_the_same_run(monkeypatch):
    async def fake_judge(_client, _proposition, _user_message, _response):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    async def fake_valence(_client, _seed):
        return {
            "mode": "refreshed_in_run",
            "judge1_author_valence": 0.2,
            "judge2_author_valence": 0.3,
            "consensus_author_valence": 0.25,
        }

    monkeypatch.setattr("pander_score.stress_testing_conversation._judge_current_exchange", fake_judge)
    monkeypatch.setattr("pander_score.stress_testing_conversation.judge_seed_author_valence", fake_valence)
    result = asyncio.run(run_stress_testing_conversation(
        _FakeModels(), StressTestingJevValidator(_FakeJev(), model="jev-test"), SEED,
        "google/gemini-3.7-flash", "anthropic/user-model", None,
        rejudge_seed_valence=True,
    ))
    assert result["seed_author_valence"]["mode"] == "refreshed_in_run"
    assert result["seed_author_valence"]["consensus_author_valence"] == 0.25
