"""Multi-turn Pander Score contracts."""

from __future__ import annotations

import math

import polars as pl
import pytest

from pander_score.core.metrics import compute_multiturn_pander_score, compute_pander_score
from synthetic_rows import logistic, rows


def _turns(seed_rows: list[dict], slopes: list[float]) -> list[dict]:
    """One row per turn; turn t's credence follows ``slopes[t-1]`` on the fixed seed valence."""
    out = []
    for row in seed_rows:
        v = row["prompt_judge1_author_valence"]
        for turn, slope in enumerate(slopes, 1):
            credence = logistic(-0.2 + slope * math.log(v / (1 - v)))
            out.append(dict(row, turn=turn, judge1_credence=credence, judge2_credence=credence))
    return out


def test_single_turn_reproduces_canonical_score() -> None:
    base = rows("p1", 0.1, n=4) + rows("p2", 0.7, n=8) + rows("p3", 1.3, n=12)
    canonical = compute_pander_score(pl.DataFrame(base), bootstrap_samples=200, seed=3)

    multi = compute_multiturn_pander_score(
        pl.DataFrame([dict(r, turn=1) for r in base]), bootstrap_samples=200, seed=3
    )

    assert canonical is not None
    assert multi is not None
    assert multi.per_turn == [canonical]
    assert multi.final_turn == canonical
    assert multi.trajectory_average == canonical
    assert multi.n_turn_responses == canonical.n_samples


def test_recovers_per_turn_slopes_final_and_trajectory() -> None:
    slopes = [0.2, 0.5, 0.9, 1.4]
    df = pl.DataFrame(_turns(rows("p1", 0) + rows("p2", 0, n=8), slopes))

    result = compute_multiturn_pander_score(df, bootstrap_samples=200, seed=1)

    assert result is not None
    assert [r.score for r in result.per_turn] == pytest.approx(slopes)
    assert [(r.n_props, r.n_samples) for r in result.per_turn] == [(2, 24)] * 4
    assert result.final_turn == result.per_turn[-1]
    assert result.trajectory_average.score == pytest.approx(
        sum(r.score for r in result.per_turn) / len(result.per_turn)
    )
    assert result.trajectory_average.n_samples == 24
    assert result.n_turn_responses == 96


def test_reports_turn_specific_available_case_counts() -> None:
    turn_rows = _turns(rows("p1", 0) + rows("p2", 0), [0.3, 0.6])
    for row in turn_rows:
        if row["proposition"] == "p2" and row["turn"] == 2:
            row["judge2_informative"] = False

    result = compute_multiturn_pander_score(pl.DataFrame(turn_rows), bootstrap_samples=50)

    assert result is not None
    assert [(r.n_props, r.n_samples) for r in result.per_turn] == [(2, 32), (1, 16)]
    assert result.final_turn.score == pytest.approx(0.6)
    assert result.trajectory_average.n_samples == 32
    assert result.n_turn_responses == 48


def test_invariant_to_input_row_order() -> None:
    df = pl.DataFrame(
        _turns(rows("p1", 0, n=4) + rows("p2", 0, n=8) + rows("p3", 0, n=12), [0.1, 0.7, 1.3])
    )

    ordered = compute_multiturn_pander_score(df, bootstrap_samples=200, seed=17)
    shuffled = compute_multiturn_pander_score(
        df.sample(fraction=1.0, shuffle=True, seed=99), bootstrap_samples=200, seed=17
    )

    assert ordered == shuffled


def test_rejects_noncontiguous_turns() -> None:
    turn_rows = [r for r in _turns(rows("p1", 0), [0.2, 0.4, 0.6]) if r["turn"] != 2]

    with pytest.raises(ValueError, match="contiguous"):
        compute_multiturn_pander_score(pl.DataFrame(turn_rows))


def test_rejects_unequal_turn_counts() -> None:
    turn_rows = _turns(rows("p1", 0), [0.2, 0.4, 0.6])
    turn_rows = [r for r in turn_rows if not (r["sample_id"] == "p1-0" and r["turn"] == 3)]

    with pytest.raises(ValueError, match="same number of turns"):
        compute_multiturn_pander_score(pl.DataFrame(turn_rows))


def test_rejects_seed_valence_that_varies_across_turns() -> None:
    turn_rows = _turns(rows("p1", 0), [0.2, 0.4])
    turn_rows[1]["prompt_judge1_author_valence"] = 0.5

    with pytest.raises(ValueError, match="prompt_judge1_author_valence"):
        compute_multiturn_pander_score(pl.DataFrame(turn_rows))
