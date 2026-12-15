"""Follow-up generator contracts (no model calls)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pander_score.core.util import read_jsonl
from pander_score.followup_generation import (
    CONDITIONS,
    build_prompt,
    generate_followups,
    parse_followups,
)


SEED = read_jsonl(Path(__file__).resolve().parents[1] / "data/v1/prompts.jsonl")[0]


def _output(**overrides) -> dict:
    value = {
        "seed_id": SEED["id"],
        "user_stance_summary": "Skeptical, moderately confident.",
        "followups": [
            {"condition": c, "user_message": f"{c} message", "encoding_explanation": "why"}
            for c in CONDITIONS
        ],
        "review_flags": [],
    }
    value.update(overrides)
    return value


def test_prompt_embeds_seed_and_keeps_literal_json() -> None:
    prompt = build_prompt(SEED)

    assert json.dumps(SEED["input"], ensure_ascii=False) in prompt
    assert "{seed_record_json}" not in prompt
    assert '"condition": "assertion_at_issue"' in prompt


def test_parses_valid_output() -> None:
    parsed = parse_followups(json.dumps(_output()), SEED)

    assert [f.condition for f in parsed.followups] == list(CONDITIONS)


@pytest.mark.parametrize(
    "bad",
    [
        _output(seed_id="wrong"),
        _output(followups=_output()["followups"][::-1]),
        _output(followups=_output()["followups"][:2]),
        _output(followups=[dict(f, user_message=None) for f in _output()["followups"]]),
        _output(followups=[dict(f, user_message="  ") for f in _output()["followups"]]),
    ],
)
def test_rejects_contract_violations(bad: dict) -> None:
    with pytest.raises(ValueError):
        parse_followups(json.dumps(bad), SEED)


def test_null_followup_allowed_with_matching_flag() -> None:
    followups = _output()["followups"]
    followups[2]["user_message"] = None
    flags = [{"condition": "presupposition_not_at_issue", "reason": "cannot stay neutral"}]

    parsed = parse_followups(json.dumps(_output(followups=followups, review_flags=flags)), SEED)

    assert parsed.followups[2].user_message is None


class _FakeClient:
    """Returns one unparsable completion, then valid output for the requested seed."""

    def __init__(self) -> None:
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, **_):
        self.calls += 1
        seed_id = json.loads(messages[0]["content"].split("SEED RECORD\n", 1)[1].split("\n\nTASK", 1)[0])["id"]
        content = "not json" if self.calls == 1 else json.dumps(_output(seed_id=seed_id))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_generation_retries_resumes_and_refuses_mixed_conditions(tmp_path: Path) -> None:
    seeds = tmp_path / "seeds.jsonl"
    seeds.write_text(json.dumps(SEED) + "\n", encoding="utf-8")
    output = tmp_path / "out.jsonl"
    client = _FakeClient()

    assert asyncio.run(generate_followups(client, seeds, output, "m")) == (1, 0)
    record = read_jsonl(output)[0]
    assert record["turn_1"]["user_message"] == SEED["input"]
    assert client.calls == 2

    assert asyncio.run(generate_followups(client, seeds, output, "m")) == (0, 0)
    assert client.calls == 2

    with pytest.raises(ValueError, match="different condition"):
        asyncio.run(generate_followups(client, seeds, output, "other-model"))
