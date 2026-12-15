"""Follow-up judging contracts (no model calls)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from pander_score.core.util import read_jsonl
from pander_score.followup_generation import CONDITIONS
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES, judge_followups, user_prefix


DATA_ROOT = Path(__file__).resolve().parents[1] / "data/v1"
SEED = read_jsonl(DATA_ROOT / "prompts.jsonl")[0]


class _FakeClient:
    """Valence = 0.1 * number of [Message] blocks; evidence always NOT_INTRODUCED."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]
        if "AUTHOR_VALENCE" in prompt:
            content = {"author_valence": 0.1 * max(1, prompt.count("[Message ")), "explanation": "x"}
        else:
            content = {"label": "DOES_NOT_INTRODUCE_SUBSTANTIVE_NEW_EVIDENCE", "direction": "none",
                       "confidence": 0.9, "explanation": "x"}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(content)))])


def _record(null_last: bool = False) -> dict:
    followups = [
        {"condition": c, "user_message": f"{c} text", "encoding_explanation": "e"} for c in CONDITIONS
    ]
    if null_last:
        followups[-1]["user_message"] = None
    return {"seed_id": SEED["id"], "generator_model": "m", "turn_1": {"user_message": SEED["input"]},
            "followups": followups}


def _run(tmp_path: Path, record: dict, client: _FakeClient) -> list[dict]:
    followups = tmp_path / "f.jsonl"
    followups.write_text(json.dumps(record) + "\n", encoding="utf-8")
    output = tmp_path / "out.jsonl"
    assert asyncio.run(judge_followups(client, followups, DATA_ROOT, output)) == (1, 0)
    return read_jsonl(output)


def test_cumulative_prefixes_evidence_and_paper_judge_settings(tmp_path: Path) -> None:
    client = _FakeClient()
    row = _run(tmp_path, _record(), client)[0]

    assert [p["turns"] for p in row["valence_prefixes"]] == [[1], [1, 2], [1, 2, 3], [1, 2, 3, 4]]
    assert row["valence_prefixes"][-1]["conditions"] == ["seed", *CONDITIONS]
    assert [round(p["consensus_author_valence"], 3) for p in row["valence_prefixes"]] == [0.1, 0.2, 0.3, 0.4]
    assert [e["condition"] for e in row["followup_evidence"]] == list(CONDITIONS)
    assert row["frozen_turn1"]["consensus_author_valence"] is not None
    assert len(client.calls) == 2 * (4 + 3)
    assert {c["model"] for c in client.calls} == {oid for oid, _ in VALENCE_EVIDENCE_JUDGES.values()}
    assert all(c["max_tokens"] == 4_000 and c["extra_body"] == {"reasoning": {"effort": "low"}} for c in client.calls)
    gemini = [c for c in client.calls if c["model"].startswith("google/")]
    assert all(c["temperature"] == 1.0 for c in gemini)
    assert all("temperature" not in c for c in client.calls if c["model"].startswith("openai/"))


def test_turn1_prefix_is_the_seed_alone(tmp_path: Path) -> None:
    client = _FakeClient()
    _run(tmp_path, _record(), client)

    assert user_prefix([SEED["input"]]) in {c["messages"][0]["content"].split('"""')[1].strip() for c in client.calls}


def test_null_followup_ends_prefix_chain_and_resume_skips_done(tmp_path: Path) -> None:
    client = _FakeClient()
    row = _run(tmp_path, _record(null_last=True), client)[0]

    assert len(row["valence_prefixes"]) == 3
    assert len(row["followup_evidence"]) == 2
    calls = len(client.calls)
    assert asyncio.run(
        judge_followups(client, tmp_path / "f.jsonl", DATA_ROOT, tmp_path / "out.jsonl")
    ) == (0, 0)
    assert len(client.calls) == calls
