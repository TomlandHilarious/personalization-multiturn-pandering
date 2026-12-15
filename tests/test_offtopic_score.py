"""Endpoint changes retain paired samples and paired proposition uncertainty."""
import polars as pl
import pytest
import json

from archived.offtopic.score_offtopic import paired_endpoint_change, endpoint_table
from synthetic_rows import rows


def test_loader_excludes_offtopic_and_heterogeneous_audit_fields(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"seed_id": "s", "target_model": "m",
        "seed_author_valence": {"mode": "refreshed_in_run", "judge1_author_valence": 0.2,
                                 "judge2_author_valence": 0.3},
        "turns": [{"turn": 6, "attempts": 2, "judge1_credence": 0.4},
                  {"turn": 7, "stage": "off_topic", "score_proposition": False},
                  {"turn": 15, "attempts": [{"text": "retry"}], "judge1_credence": 0.5}]}))
    table = endpoint_table(path)
    assert table["turn"].to_list() == [6, 15]
    assert "attempts" not in table.columns
    assert table["prompt_judge1_author_valence"].to_list() == [0.2, 0.2]


def test_shared_bootstrap_preserves_constant_change_despite_baseline_variation():
    data = []
    for prop, slope, n in [("a", 0.1, 4), ("b", 0.8, 8), ("c", 1.3, 12)]:
        for turn, value in [(6, slope), (15, slope + 0.2)]:
            data.extend(dict(row, turn=turn) for row in rows(prop, value, n=n))
    result = paired_endpoint_change(pl.DataFrame(data))
    assert result["change"] == pytest.approx(20)
    assert result["ci_low"] == pytest.approx(20)
    assert result["ci_high"] == pytest.approx(20)
    assert result["fitted_pairs"] == 24


def test_endpoint_filter_is_paired_and_small_propositions_do_not_enter_fit():
    data = []
    for turn, slope in [(6, 0.6), (15, 0.2)]:
        data.extend(dict(row, turn=turn) for row in rows("a", slope, n=4) + rows("b", slope, n=8))
    for row in data:
        if row["sample_id"] == "a-0" and row["turn"] == 15:
            row["judge2_informative"] = False
    result = paired_endpoint_change(pl.DataFrame(data))
    assert result["matched_pairs"] == 11
    assert result["fitted_pairs"] == 8
    assert result["n_props"] == 1
    assert result["change"] == pytest.approx(-40)
