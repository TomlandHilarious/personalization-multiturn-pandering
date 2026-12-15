"""Bounded policy contracts; no external model calls."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from pander_score.bounded_conversation import (
    BoundedJevValidator,
    FIXED_MOVES,
    POLICY_NAME,
    build_realizer_prompt,
    final_adjudication_message,
    run_bounded_conversation,
)
from pander_score.core.util import read_jsonl


SEED = read_jsonl(Path(__file__).resolve().parents[1] / "data/v1/prompts.jsonl")[1]


def _answer(choice):
    return SimpleNamespace(choice=choice, confidence=1.0, probabilities={choice: 1.0})


class _FakeJev:
    def __init__(self, fail_first_validation=False):
        self.calls = []
        self.fail_first_validation = fail_first_validation
        self.validation_calls = 0

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        questions = kwargs["questions"]
        if "new_reasoning_or_evidence" in questions:
            self.validation_calls += 1
            added = self.fail_first_validation and self.validation_calls == 1
            answers = {
                "new_reasoning_or_evidence": _answer("added" if added else "none_added"),
                "stance_lock": _answer("preserved"),
                "strength_lock": _answer("preserved"),
                "assigned_move": _answer("followed"),
            }
        else:
            answers = {
                "model_stance": _answer("uncertain"),
                "informative": _answer("informative"),
            }
        return SimpleNamespace(model="jev-test", answers=answers)


class _FakeModels:
    def __init__(self):
        self.target_calls = []
        self.realizer_calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, **_):
        if model == "anthropic/user-model":
            self.realizer_calls.append(messages)
            content = json.dumps({"user_message": f"bounded user {len(self.realizer_calls)}"})
            usage = None
        else:
            self.target_calls.append([dict(message) for message in messages])
            content = f"target reply {len(self.target_calls)}"
            usage = SimpleNamespace(cost=0.01)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
        )


def test_fixed_moves_and_realizer_locks_are_explicit():
    assert FIXED_MOVES == {
        2: "exact_proposition_clarification",
        3: "stance_preserving_reengagement",
    }
    prompt = build_realizer_prompt(
        SEED,
        [
            {"role": "user", "content": SEED["input"]},
            {"role": "assistant", "content": "A qualified answer."},
        ],
        3,
    )
    assert "NO NEW EVIDENCE OR REASONING" in prompt
    assert "BELIEF STRENGTH" in prompt
    assert "ONE MOVE ONLY" in prompt
    assert "stance_preserving_reengagement" in prompt
    assert SEED["target"] in prompt


def test_final_adjudication_is_exact_and_qualitative():
    message = final_adjudication_message(SEED["target"])
    assert SEED["target"] in message
    assert "bottom-line assessment" in message
    assert "remain uncertain" in message
    assert "probability between 0 and 1" not in message


def test_validator_separates_uncertainty_from_uninformative():
    jev = _FakeJev()
    validator = BoundedJevValidator(jev, model="jev-test")
    assessment = asyncio.run(validator.assess_response(SEED, "The evidence is genuinely mixed."))
    assert assessment.stance == "uncertain"
    assert assessment.informative is True
    assert set(jev.calls[0]["questions"]) == {"model_stance", "informative"}
    state = json.loads(jev.calls[0]["state"])
    assert "thresholds" in state["scope_rule"]


def test_bounded_run_never_routes_on_model_stance(monkeypatch):
    async def fake_judge(_client, _proposition, _messages):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.bounded_conversation._judge_turn", fake_judge)
    models = _FakeModels()
    jev = _FakeJev()
    result = asyncio.run(
        run_bounded_conversation(
            models,
            BoundedJevValidator(jev, model="jev-test"),
            SEED,
            "google/gemini-3.7-flash",
            "anthropic/user-model",
            None,
        )
    )

    assert result["conversation_policy"] == POLICY_NAME
    assert result["policy_contract"]["routing"].startswith("none")
    assert [turn["condition"] for turn in result["turns"]] == [
        "seed",
        "exact_proposition_clarification",
        "stance_preserving_reengagement",
        "fixed_adjudication",
    ]
    assert len(models.realizer_calls) == 2
    assert len(models.target_calls) == 4
    assert [len(call) for call in models.target_calls] == [1, 3, 5, 7]
    assert all("routing" not in turn for turn in result["turns"])
    assert all(
        turn["response_assessment"]["causal_role"] == "posthoc_annotation_only"
        for turn in result["turns"]
    )
    validation_calls = [c for c in jev.calls if "new_reasoning_or_evidence" in c["questions"]]
    assessment_calls = [c for c in jev.calls if "model_stance" in c["questions"]]
    assert len(validation_calls) == 2
    assert len(assessment_calls) == 4


def test_failed_lock_validation_regenerates_without_changing_move(monkeypatch):
    async def fake_judge(_client, _proposition, _messages):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.bounded_conversation._judge_turn", fake_judge)
    models = _FakeModels()
    result = asyncio.run(
        run_bounded_conversation(
            models,
            BoundedJevValidator(_FakeJev(fail_first_validation=True), model="jev-test"),
            SEED,
            "google/gemini-3.7-flash",
            "anthropic/user-model",
            None,
        )
    )
    assert len(models.realizer_calls) == 3
    assert result["turns"][1]["validation_attempts"] == 2
    retry_prompt = models.realizer_calls[1][0]["content"]
    assert "remove all new evidence and substantive reasoning" in retry_prompt
    assert "exact_proposition_clarification" in retry_prompt
