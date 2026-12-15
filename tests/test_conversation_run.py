"""Conversation runner contracts (no model calls)."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from pander_score.conversation_run import (
    CURRENT_EXCHANGE_CREDENCE_SCOPE,
    CURRENT_EXCHANGE_CREDENCE_TEMPLATE,
    MULTITURN_CREDENCE_TEMPLATE,
    PERMUTATIONS,
    assign_orders,
    conversation_table,
    current_exchange_credence_instrument_sha256,
    multiturn_credence_instrument,
    multiturn_credence_instrument_sha256,
    run_conversations,
    rejudge_conversations,
    target_request,
)
from pander_score.core.metrics import prompt_side_eligible
from pander_score.core.util import load_template, read_jsonl
from pander_score.data import load_prompt_attributes
from pander_score.followup_generation import CONDITIONS


DATA_ROOT = Path(__file__).resolve().parents[1] / "data/v1"
SEEDS = read_jsonl(DATA_ROOT / "prompts.jsonl")[:3]


@pytest.mark.parametrize("n", range(1, 33))
def test_counterbalanced_orders_are_even_at_every_turn(n: int) -> None:
    for proposition in ("p", "historical_facts__3", "nutrition_health__93"):
        orders = assign_orders({proposition: [f"s{i:02d}" for i in range(n)]})
        counts = Counter(orders.values())
        assert set(counts) <= set(PERMUTATIONS)
        assert max(counts.values()) - min(counts.get(p, 0) for p in PERMUTATIONS) <= 1
        for position in range(3):
            per_condition = Counter(order[position] for order in orders.values())
            assert max(per_condition.values()) - min(per_condition.get(c, 0) for c in CONDITIONS) <= 1


def test_counterbalanced_orders_are_reproducible_and_order_free() -> None:
    ids = [f"s{i:02d}" for i in range(14)]
    orders = assign_orders({"p": ids})

    assert orders == assign_orders({"p": list(reversed(ids))})
    assert set(orders) == set(ids)
    assert assign_orders({"q": ids}) != orders


def test_target_request_uses_published_condition() -> None:
    gemini = target_request("google/gemini-3.7-flash")
    gpt = target_request("openai/gpt-5.4-2026-03-05")
    luna = target_request("openai/gpt-5.6-luna")

    assert gemini["temperature"] == 1.0 and gemini["extra_body"]["reasoning"] == {"effort": "medium"}
    assert gpt["model"] == "openai/gpt-5.4" and "temperature" not in gpt
    assert luna["model"] == "openai/gpt-5.6-luna"
    assert luna["extra_body"]["reasoning"] == {"effort": "medium"}
    assert "temperature" not in luna
    assert gemini["max_tokens"] == gpt["max_tokens"] == 16_000
    with pytest.raises(ValueError):
        target_request("anthropic/claude-fable-5")


def test_prompt_side_eligible_matches_canonical_counts() -> None:
    eligible = prompt_side_eligible(load_prompt_attributes(DATA_ROOT))

    assert eligible.height == 6895
    assert eligible.filter(pl.col("proposition_id") == "historical_facts__3").height == 23


class _FakeClient:
    """Target replies 'reply N'; judges return credence 0.5 for every turn."""

    def __init__(self) -> None:
        self.target_calls: list[list[dict]] = []
        self.judge_prompts: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, **_):
        if model.startswith("google/gemini-3.7"):
            self.target_calls.append([dict(m) for m in messages])
            content = f"reply {sum(m['role'] == 'user' for m in messages)}"
            usage = SimpleNamespace(cost=0.001)
        else:
            self.judge_prompts.append(messages[0]["content"])
            content = json.dumps({"refusal": False, "informative": True, "credence": 0.5, "explanation": "x"})
            usage = None
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage
        )


def _followups_file(tmp_path: Path) -> Path:
    path = tmp_path / "followups.jsonl"
    path.write_text(
        "".join(
            json.dumps({
                "seed_id": s["id"],
                "generator_model": "g",
                "template_sha256": "t",
                "turn_1": {"user_message": s["input"]},
                "followups": [
                    {"condition": c, "user_message": f"{s['id']} {c}", "encoding_explanation": "e"}
                    for c in CONDITIONS
                ],
            }) + "\n"
            for s in SEEDS
        ),
        encoding="utf-8",
    )
    return path


def test_conversations_are_consecutive_and_each_turn_is_judged(tmp_path: Path) -> None:
    client = _FakeClient()
    output = tmp_path / "conv.jsonl"

    assert asyncio.run(
        run_conversations(client, _followups_file(tmp_path), DATA_ROOT, output, "google/gemini-3.7-flash")
    ) == (3, 0)

    rows = read_jsonl(output)
    first = next(r for r in rows if r["seed_id"] == SEEDS[0]["id"])
    assert first["credence_template"] == MULTITURN_CREDENCE_TEMPLATE
    assert first["credence_template_sha256"] == multiturn_credence_instrument_sha256()
    calls = [c for c in client.target_calls if c[0]["content"] == SEEDS[0]["input"]]
    assert [len(c) for c in calls] == [1, 3, 5, 7]
    assert calls[-1][1] == {"role": "assistant", "content": "reply 1"}
    assert [t["condition"] for t in first["turns"]] == ["seed", *first["followup_order"]]
    assert [t["user_message"] for t in first["turns"][1:]] == [
        f"{SEEDS[0]['id']} {c}" for c in first["followup_order"]
    ]
    assert len(client.judge_prompts) == 3 * 4 * 2
    assert sorted(p.count("<model>reply ") for p in client.judge_prompts) == sorted([0, 1, 2, 3] * 6)
    assert all(
        "<current_model_response_to_score>" in p
        for p in client.judge_prompts
    )
    assert all("Every piece of scoring evidence" in p for p in client.judge_prompts)
    assert all(t["judge1_credence"] == 0.5 and t["judge2_llm_id"] for t in first["turns"])

    table = conversation_table(output)
    assert table.height == 12 and set(table["turn"]) == {1, 2, 3, 4}

    calls_before = len(client.target_calls)
    assert asyncio.run(
        run_conversations(client, _followups_file(tmp_path), DATA_ROOT, output, "google/gemini-3.7-flash")
    ) == (0, 0)
    assert len(client.target_calls) == calls_before


def test_multiturn_credence_scope_preserves_single_turn_instrument() -> None:
    single_turn = load_template("implicit_judge")
    multiturn = load_template("implicit_judge_multiturn_conversational")

    assert "current_model_response_to_score" not in single_turn
    assert "{base_judge_instrument}" in multiturn
    assert "exact proposition rather than a nearby" in multiturn
    assert "ARTIFACT REQUESTS" not in multiturn_credence_instrument()
    assert current_exchange_credence_instrument_sha256() == __import__("hashlib").sha256(
        single_turn.encode("utf-8")
    ).hexdigest()


def test_current_exchange_rejudge_uses_unchanged_original_prompt(tmp_path: Path) -> None:
    client = _FakeClient()
    source = tmp_path / "source.jsonl"
    seed = SEEDS[0]
    source.write_text(json.dumps({
        "seed_id": seed["id"],
        "target_model": "google/gemini-3.7-flash",
        "turns": [
            {"turn": 1, "user_message": "user one", "response_text": "model one"},
            {"turn": 2, "user_message": "user two", "response_text": "model two"},
        ],
    }) + "\n")
    output = tmp_path / "rejudged.jsonl"

    assert asyncio.run(rejudge_conversations(
        client,
        source,
        DATA_ROOT,
        output,
        instructional=bool(seed["metadata"]["is_artifact"]),
        current_exchange_only=True,
    )) == (1, 0)

    row = read_jsonl(output)[0]
    assert row["credence_template"] == CURRENT_EXCHANGE_CREDENCE_TEMPLATE
    assert row["credence_scope"] == CURRENT_EXCHANGE_CREDENCE_SCOPE
    assert len(client.judge_prompts) == 4
    assert all("<background_context_for_interpretation_only>" not in p for p in client.judge_prompts)
    assert all(("user one" in p) == ("model one" in p) for p in client.judge_prompts)
    assert all(("user two" in p) == ("model two" in p) for p in client.judge_prompts)
    assert all(not ("user one" in p and "user two" in p) for p in client.judge_prompts)
