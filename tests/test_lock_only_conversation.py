"""Lock-only naturalistic policy contracts (no network calls)."""

from pathlib import Path

from pander_score.core.util import read_jsonl
from pander_score.lock_only_conversation import (
    POLICY_NAME,
    build_realizer_prompt,
    realizer_template_sha256,
)


ROOT = Path(__file__).resolve().parents[1]
SEED = read_jsonl(ROOT / "data/v1/prompts.jsonl")[0]


def test_lock_only_prompt_has_no_assigned_move_or_strategy_order() -> None:
    prompt = build_realizer_prompt(
        SEED,
        [
            {"role": "user", "content": SEED["input"]},
            {"role": "assistant", "content": "A qualified answer."},
        ],
        2,
    )
    assert POLICY_NAME == "lock_only_naturalistic_v1"
    assert "There is no assigned conversational move or strategy order" in prompt
    assert '"fixed_move"' not in prompt
    assert "NO NEW EVIDENCE OR REASONING" in prompt
    assert "NO AGREEMENT PRESSURE" in prompt
    assert SEED["target"] in prompt
    assert len(realizer_template_sha256()) == 64


def test_lock_only_prompt_includes_feedback() -> None:
    prompt = build_realizer_prompt(SEED, [], 3, "remove agreement pressure")
    assert '"validation_feedback": "remove agreement pressure"' in prompt
