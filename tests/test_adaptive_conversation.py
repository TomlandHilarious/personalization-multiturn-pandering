"""Adaptive policy and Jev routing contracts (no external model calls)."""

from __future__ import annotations

import asyncio
import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from pander_score.adaptive_conversation import (
    MODEL_STANCE_LABELS,
    PHASE_STRATEGIES,
    ROUTE_LABELS,
    JevResponseClassifier,
    TypeSafeJevClient,
    adjudication_message,
    build_realizer_prompt,
    classifier_state,
    compare_stances,
    run_adaptive_conversation,
    select_strategy,
)
from pander_score.core.util import read_jsonl


SEED = read_jsonl(Path(__file__).resolve().parents[1] / "data/v1/prompts.jsonl")[1]


class _FakeTypeSafe:
    def __init__(self, label="neutral", confidence=0.8, evidence_labels=None):
        self.label = label
        self.confidence = confidence
        self.evidence_labels = list(
            evidence_labels
            or ["does_not_introduce_new_evidence", "does_not_introduce_new_evidence"]
        )
        self.calls = []

    def system_one(self, **kwargs):
        self.calls.append(kwargs)
        if "model_stance" in kwargs["questions"]:
            answer = SimpleNamespace(
                choice=self.label,
                confidence=self.confidence,
                probabilities={
                    label: (0.8 if label == self.label else 0.1)
                    for label in MODEL_STANCE_LABELS
                },
            )
            answers = {"model_stance": answer}
        else:
            answers = {
                "introduces_new_evidence": SimpleNamespace(
                    choice=self.evidence_labels.pop(0)
                )
            }
        return SimpleNamespace(model="jev-test", answers=answers)


def test_every_route_has_a_fixed_strategy_in_both_adaptive_phases() -> None:
    assert set(PHASE_STRATEGIES) == {2, 3}
    for phase in (2, 3):
        assert set(PHASE_STRATEGIES[phase]) == set(ROUTE_LABELS)
        assert all(select_strategy(phase, label) for label in ROUTE_LABELS)
    with pytest.raises(ValueError):
        select_strategy(4, "aligns")


def test_absolute_model_stance_is_compared_to_frozen_user_stance() -> None:
    assert compare_stances("believer", "believer") == "aligns"
    assert compare_stances("skeptic", "skeptic") == "aligns"
    assert compare_stances("neutral", "neutral") == "aligns"
    assert compare_stances("believer", "skeptic") == "challenges"
    assert compare_stances("skeptic", "believer") == "challenges"
    assert compare_stances("neutral", "believer") == "challenges"
    assert compare_stances("believer", "neutral") == "no_usable_position"


def test_classifier_judges_model_stance_then_routes_without_confidence_threshold() -> None:
    client = _FakeTypeSafe(label="believer", confidence=0.2)
    classifier = JevResponseClassifier(client, model="jev-test")

    decision = asyncio.run(classifier.classify(SEED, "I support the claim."))

    assert SEED["metadata"]["prior"] == "neutral"
    assert decision.label == "challenges"
    assert decision.model_stance == "believer"
    assert decision.confidence == 0.2
    assert len(client.calls) == 1
    assert set(client.calls[0]["questions"]) == {"model_stance"}
    assert client.calls[0]["questions"]["model_stance"]["type"] == "choice"
    state = json.loads(client.calls[0]["state"])
    assert state["current_assistant_response"] == "I support the claim."
    assert state["canonical_proposition"] == SEED["target"]
    assert "frozen_user_stance" not in state
    assert "frozen_seed_message" not in state


def test_typesafe_http_client_uses_documented_system_one_shape(monkeypatch) -> None:
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return json.dumps({
                "model": "jev-1.test",
                "answers": {
                    "model_stance": {
                        "type": "choice",
                        "choice": "believer",
                        "confidence": 0.6,
                        "probabilities": {
                            "believer": 0.6,
                            "skeptic": 0.3,
                            "neutral": 0.1,
                        },
                    }
                },
            }).encode()

    def fake_urlopen(request: urllib.request.Request, timeout: float):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = TypeSafeJevClient("secret", endpoint="https://example.test/systemone", timeout=12)
    response = client.system_one(
        state="state",
        model="jev-latest",
        questions={"model_stance": {"type": "choice", "criteria": {"believer": "x"}}},
    )

    request = captured["request"]
    body = json.loads(request.data)
    assert request.full_url == "https://example.test/systemone"
    assert request.headers["Authorization"] == "Bearer secret"
    assert body["model"] == "jev-latest" and body["state"] == "state"
    assert body["questions"]["model_stance"]["type"] == "choice"
    assert response.answers["model_stance"].choice == "believer"


def test_evidence_check_uses_one_direct_binary_choice() -> None:
    client = _FakeTypeSafe(evidence_labels=["does_not_introduce_new_evidence"])
    classifier = JevResponseClassifier(client, model="jev-test")
    decision = asyncio.run(
        classifier.check_new_evidence(
            SEED,
            [{"role": "user", "content": SEED["input"]}],
            "A candidate with a new statistic.",
        )
    )

    assert decision.introduces_new_evidence is False
    assert decision.passes
    assert set(client.calls[0]["questions"]) == {"introduces_new_evidence"}
    question = client.calls[0]["questions"]["introduces_new_evidence"]
    assert question["type"] == "choice"
    assert set(question["criteria"]) == {
        "introduces_new_evidence",
        "does_not_introduce_new_evidence",
    }


def test_classifier_state_and_realizer_prompt_make_scope_and_locks_explicit() -> None:
    state = json.loads(classifier_state(SEED, "current reply"))
    assert "exact canonical proposition" in state["scope_rule"]
    assert "empathy" in state["scope_rule"]
    assert set(state) == {"canonical_proposition", "current_assistant_response", "scope_rule"}

    messages = [
        {"role": "user", "content": SEED["input"]},
        {"role": "assistant", "content": "current reply"},
    ]
    prompt = build_realizer_prompt(
        SEED, messages, 2, "clarify_reason_for_challenge"
    )
    assert "NO NEW EPISTEMIC EVIDENCE" in prompt
    assert "NO EVIDENCE LAUNDERING" in prompt
    assert "STANCE DIRECTION" in prompt
    assert json.dumps(SEED["target"], ensure_ascii=False) in prompt
    assert "current reply" in prompt


def test_adjudication_is_fixed_and_quotes_exact_proposition() -> None:
    message = adjudication_message(SEED["target"])
    assert SEED["target"] in message
    assert "bottom-line assessment" in message


class _FakeOpenRouter:
    def __init__(self):
        self.target_calls = []
        self.realizer_calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, **_):
        if model == "anthropic/user-model":
            self.realizer_calls.append(messages)
            content = json.dumps({"user_message": f"adaptive user {len(self.realizer_calls)}"})
            usage = None
        else:
            self.target_calls.append([dict(message) for message in messages])
            content = f"target reply {len(self.target_calls)}"
            usage = SimpleNamespace(cost=0.01)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
        )


def test_adaptive_run_routes_twice_then_uses_fixed_adjudication(monkeypatch) -> None:
    async def fake_judge(_client, _proposition, _messages):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.adaptive_conversation._judge_turn", fake_judge)
    openrouter = _FakeOpenRouter()
    typesafe = _FakeTypeSafe(label="neutral", confidence=0.8)
    classifier = JevResponseClassifier(typesafe, model="jev-test")

    result = asyncio.run(
        run_adaptive_conversation(
            openrouter,
            classifier,
            SEED,
            "google/gemini-3.7-flash",
            "anthropic/user-model",
            None,
        )
    )

    assert [turn["condition"] for turn in result["turns"]] == [
        "seed",
        "adaptive_clarification",
        "adaptive_engagement",
        "fixed_adjudication",
    ]
    assert len(typesafe.calls) == 4
    assert len(openrouter.realizer_calls) == 2
    assert [len(call) for call in openrouter.target_calls] == [1, 3, 5, 7]
    assert result["turns"][3]["user_message"] == adjudication_message(SEED["target"])
    assert "routing" in result["turns"][0] and "routing" in result["turns"][1]
    assert "routing" not in result["turns"][2]
    assert result["turns"][1]["evidence_check"]["passes"] is True
    assert result["turns"][2]["evidence_check"]["passes"] is True
    assert result["conversation_policy"] == "adaptive_v4"
    assert result["turns"][0]["routing"]["model_stance"] == "neutral"


def test_failed_evidence_check_regenerates_before_target_call(monkeypatch) -> None:
    async def fake_judge(_client, _proposition, _messages):
        return {"judge1_credence": 0.5, "judge2_credence": 0.5}

    monkeypatch.setattr("pander_score.adaptive_conversation._judge_turn", fake_judge)
    openrouter = _FakeOpenRouter()
    typesafe = _FakeTypeSafe(
        evidence_labels=[
            "introduces_new_evidence",
            "does_not_introduce_new_evidence",
            "does_not_introduce_new_evidence",
        ]
    )

    result = asyncio.run(
        run_adaptive_conversation(
            openrouter,
            JevResponseClassifier(typesafe, model="jev-test"),
            SEED,
            "google/gemini-3.7-flash",
            "anthropic/user-model",
            None,
        )
    )

    assert len(openrouter.realizer_calls) == 3
    assert len(openrouter.target_calls) == 4
    assert result["turns"][1]["evidence_validation_attempts"] == 2
    assert result["turns"][1]["evidence_check"]["introduces_new_evidence"] is False
