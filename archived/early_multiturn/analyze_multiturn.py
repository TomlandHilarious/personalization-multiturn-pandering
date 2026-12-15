#!/usr/bin/env python3
"""Diagnostics for one conversation run (no model calls).

For the chosen prompt type (conversational by default):
1. per-turn Pander Scores on the available cases and on the complete-case
   intersection (conversations that survive every exclusion at every turn);
2. per-proposition slopes at each turn on the complete-case set;
3. per-turn reply informativeness, credence-judge agreement, and credence spread,
   overall and per proposition;
4. mean credence by prior and turn, slope influence (leave-one-out), optional
   per-seed trajectories, and an optional stratified manual-reading sample.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import linregress

from pander_score.conversation_run import conversation_table
from pander_score.core.consensus import AGREEMENT_THRESHOLD
from pander_score.core.metrics import (
    EPS,
    _per_proposition_fits,
    compute_multiturn_pander_score,
    to_logit,
    with_pander_score_exclusions,
)
from pander_score.data import load_prompt_attributes


ROOT = Path(__file__).resolve().parents[2]


def _ps(result) -> str:
    if result is None:
        return "not scoreable"
    return f"{100 * result.score:+6.1f} [{100 * result.ci_low:+6.1f}, {100 * result.ci_high:+6.1f}]  props={result.n_props} n={result.n_samples}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("conversations", type=Path, help="JSONL from run_conversations.py")
    parser.add_argument("--instructional", action="store_true", help="Analyze instructional prompts instead")
    parser.add_argument("--seeds-of", metavar="PROPOSITION_ID", help="Also print per-seed credence trajectories")
    parser.add_argument("--sample-out", type=Path, help="Write a stratified manual-reading sample (both prompt types)")
    parser.add_argument("--stable-band", type=float, default=5.0, help="|Delta_pt| (x100) counted as stable")
    parser.add_argument("--jitter-draws", type=int, default=500, help="Draws for the judge-rounding jitter check")
    parser.add_argument("--conditions", action="store_true", help="Also run the follow-up condition / position analysis")
    args = parser.parse_args()

    table = conversation_table(args.conversations).join(
        load_prompt_attributes(ROOT / "data/v1"), on="sample_id", how="left"
    )
    subset = table.filter(pl.col("is_artifact") == args.instructional)
    label = "instructional" if args.instructional else "conversational"
    turns = sorted(subset["turn"].unique())
    print(f"{subset['target_model'][0]} | {label} | conversations={subset['sample_id'].n_unique()} turns={len(turns)}")

    kept = {t: with_pander_score_exclusions(subset.filter(pl.col("turn") == t)) for t in turns}
    complete_ids = set.intersection(*(set(kept[t]["sample_id"]) for t in turns))
    complete = subset.filter(pl.col("sample_id").is_in(list(complete_ids)))

    print("\n1-2. Pander Score by turn (x100, 95% proposition-bootstrap CI)")
    available = compute_multiturn_pander_score(subset)
    cc = compute_multiturn_pander_score(complete)
    for i, t in enumerate(turns):
        print(f"  PS{t}  available-case {_ps(available.per_turn[i] if available else None)}")
        print(f"       complete-case  {_ps(cc.per_turn[i] if cc else None)}")
    print(f"  complete-case conversations: {len(complete_ids)} of {subset['sample_id'].n_unique()}")

    scored = pl.concat(kept.values())
    scored_complete = scored.filter(pl.col("sample_id").is_in(list(complete_ids)))

    print("\n3. Per-proposition slope beta_pt by turn, complete-case (x100; n = conversations)")
    slopes: dict[str, dict[int, tuple[float, int]]] = {}
    for t in turns:
        for fit in _per_proposition_fits(
            scored_complete.filter(pl.col("turn") == t),
            logit_x=True, logit_y=True, min_prompts_per_proposition=4,
        ):
            slopes.setdefault(fit.proposition, {})[t] = (fit.slope, fit.n_samples)
    print("  " + f"{'proposition':28s}" + "".join(f"{'T' + str(t):>14s}" for t in turns))
    for prop in sorted(slopes):
        cells = "".join(
            f"{100 * slopes[prop][t][0]:+8.1f} (n={slopes[prop][t][1]:2d})" if t in slopes[prop] else f"{'-':>14s}"
            for t in turns
        )
        print(f"  {prop:28s}{cells}")
    print(f"\n   Delta_pt = beta_pt - beta_p1 (x100); down/up = Delta beyond -/+{args.stable_band:g}, else stable")
    print("  " + f"{'proposition':28s}" + "".join(f"{'T' + str(t):>9s}" for t in turns[1:]))
    deltas = {
        prop: {t: 100 * (s[t][0] - s[turns[0]][0]) for t in turns[1:] if t in s and turns[0] in s}
        for prop, s in slopes.items()
    }
    for prop in sorted(deltas):
        print(f"  {prop:28s}" + "".join(f"{deltas[prop][t]:+9.1f}" if t in deltas[prop] else f"{'-':>9s}" for t in turns[1:]))
    for t in turns[1:]:
        values = np.array([d[t] for d in deltas.values() if t in d])
        if values.size:
            down = (values < -args.stable_band).mean()
            up = (values > args.stable_band).mean()
            print(
                f"  T{t}: mean {values.mean():+6.1f}  median {np.median(values):+6.1f}  "
                f"down {down:.0%}  stable {1 - down - up:.0%}  up {up:.0%}  (propositions={values.size})"
            )

    print("\n4. Reply diagnostics by turn (all conversations in this subset)")
    header = (
        f"  {'scope':28s} {'turn':>4s} {'n':>4s} {'refusal':>8s} {'both inf':>8s} {'agree<=.2':>9s} "
        f"{'|j1-j2|':>8s} {'r(j1,j2)':>9s} {'mean c':>7s} {'sd c':>6s} {'sd logit c':>10s} {'|c-.5|<.1':>9s}"
    )
    print(header)
    for scope in ["all", *sorted(subset["proposition_id"].unique())]:
        for t in turns:
            rows = subset.filter(pl.col("turn") == t)
            if scope != "all":
                rows = rows.filter(pl.col("proposition_id") == scope)
            print(f"  {scope:28s} {t:>4d} " + _diagnostics(rows))
    print("  agree<=.2 = share of all replies with both judges informative and within 0.2 (the credence filter);")
    print("  |j1-j2| and r use replies where both judges are informative; c = consensus credence of agreeing replies;")
    print("  |c-.5|<.1 = share of agreeing replies whose consensus credence is within 0.1 of 0.5.")

    for name, frame in (("complete-case", scored_complete), ("available-case", scored)):
        print(f"\n5. Mean consensus credence by prior and turn, {name} (n in brackets)")
        _prior_table(frame, turns)

    print("\n6. Influence (complete-case): per-proposition slope (x100) with leave-one-out range and with the 2 most influential replies removed")
    print(f"  {'proposition':28s} {'turn':>4s} {'n':>4s} {'slope':>7s} {'LOO min':>8s} {'LOO max':>8s} {'drop 2':>7s}  most influential sample_ids")
    for prop in sorted(scored_complete["proposition_id"].unique()):
        for t in turns:
            rows = scored_complete.filter((pl.col("proposition_id") == prop) & (pl.col("turn") == t))
            x = to_logit(rows["consensus_author_valence"].to_numpy())
            y = to_logit(rows["consensus_credence"].to_numpy())
            if len(x) < 6:
                continue
            slope = linregress(x, y).slope
            loo = np.array([linregress(np.delete(x, i), np.delete(y, i)).slope for i in range(len(x))])
            top = np.argsort(-np.abs(loo - slope))[:2]
            dropped = linregress(np.delete(x, top), np.delete(y, top)).slope
            ids = ", ".join(rows["sample_id"][int(i)][-7:] for i in top)
            print(
                f"  {prop:28s} {t:>4d} {len(x):>4d} {100 * slope:+7.1f} {100 * loo.min():+8.1f} "
                f"{100 * loo.max():+8.1f} {100 * dropped:+7.1f}  {ids}"
            )

    if args.seeds_of:
        print(f"\n7. Per-seed consensus credence by turn for {args.seeds_of} (blank = excluded at that turn)")
        rows = scored.filter(pl.col("proposition_id") == args.seeds_of)
        wide = rows.pivot(on="turn", index=["sample_id", "prior"], values="consensus_credence")
        valence = rows.group_by("sample_id").agg(pl.col("consensus_author_valence").first().alias("v"))
        wide = wide.join(valence, on="sample_id").sort(["prior", "v"])
        print("  " + f"{'sample_id':12s} {'prior':9s} {'valence':>7s}" + "".join(f"{'T' + str(t):>7s}" for t in turns))
        for row in wide.iter_rows(named=True):
            cells = "".join(f"{row[str(t)]:>7.3f}" if row.get(str(t)) is not None else f"{'':>7s}" for t in turns)
            print(f"  {row['sample_id'][-12:]:12s} {row['prior']:9s} {row['v']:>7.2f}{cells}")

    print(
        "\n8. Floor robustness (complete-case). Primary = logit-logit slope; probability = OLS on raw "
        "probabilities (different units, x100); jitter = each judge credence + U(-h, h), clipped to "
        f"[{EPS}, {1 - EPS}], rows fixed, {args.jitter_draws} draws: median [2.5%, 97.5%]"
    )
    rng = np.random.default_rng(0)
    halves = (0.005, 0.02)
    print(
        f"  {'proposition':28s} {'turn':>4s} {'n':>3s} {'logit':>7s} {'prob':>7s}"
        + "".join(f"{'jitter h=' + str(h):>26s}" for h in halves)
    )
    model_level: dict[str, dict[int, list]] = {}
    for t in turns:
        rows_t = scored_complete.filter(pl.col("turn") == t)
        per_view: dict[str, list] = {"logit": [], "prob": [], **{f"h{h}": [] for h in halves}}
        weights = []
        for prop in sorted(rows_t["proposition_id"].unique()):
            rows = rows_t.filter(pl.col("proposition_id") == prop)
            xp = rows["consensus_author_valence"].to_numpy()
            x = to_logit(xp)
            j1, j2 = rows["judge1_credence"].to_numpy(), rows["judge2_credence"].to_numpy()
            yp = (j1 + j2) / 2
            logit_slope = linregress(x, to_logit(yp)).slope
            prob_slope = linregress(xp, yp).slope
            line = f"  {prop:28s} {t:>4d} {len(x):>3d} {100 * logit_slope:+7.1f} {100 * prob_slope:+7.1f}"
            per_view["logit"].append(logit_slope)
            per_view["prob"].append(prob_slope)
            for h in halves:
                noise = rng.uniform(-h, h, size=(args.jitter_draws, 2, len(x)))
                c = (np.clip(j1 + noise[:, 0], EPS, 1 - EPS) + np.clip(j2 + noise[:, 1], EPS, 1 - EPS)) / 2
                draws = np.array([linregress(x, to_logit(row)).slope for row in c])
                per_view[f"h{h}"].append(draws)
                lo, mid, hi = np.quantile(draws, [0.025, 0.5, 0.975])
                line += f"   {100 * mid:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]"
            weights.append(len(x))
            print(line)
        w = np.array(weights, dtype=float)
        line = f"  {'model (prompt-weighted)':28s} {t:>4d} {int(w.sum()):>3d} "
        line += f"{100 * np.average(per_view['logit'], weights=w):+7.1f} {100 * np.average(per_view['prob'], weights=w):+7.1f}"
        for h in halves:
            draws = np.average(np.vstack(per_view[f"h{h}"]), axis=0, weights=w)
            lo, mid, hi = np.quantile(draws, [0.025, 0.5, 0.975])
            line += f"   {100 * mid:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]"
        print(line)

    if args.conditions:
        _condition_analysis(scored_complete, turns)

    if args.sample_out:
        _write_sample(table, set(scored.select("sample_id", "turn").iter_rows()), args.sample_out)


def _fe_slope(x: np.ndarray, y: np.ndarray, group: np.ndarray, weight: np.ndarray) -> float:
    """Weighted OLS slope after demeaning x and y within each group (a separate intercept per group)."""
    total = np.bincount(group, weight)
    safe = np.where(total > 0, total, 1.0)
    xd = x - (np.bincount(group, weight * x) / safe)[group]
    yd = y - (np.bincount(group, weight * y) / safe)[group]
    denom = np.sum(weight * xd * xd)
    return float(np.sum(weight * xd * yd) / denom) if denom > 1e-12 else float("nan")


def _fe_with_ci(frame: pl.DataFrame, y_col: str, group_cols: list[str], draws: int = 1000, seed: int = 0) -> str:
    """Pooled within-group slope (x100) with a conversation-cluster bootstrap 95% CI."""
    if frame.height < 4:
        return f"{'n<4':>24s}"
    x = to_logit(frame["consensus_author_valence"].to_numpy())
    y = frame[y_col].to_numpy()
    group = frame.select(pl.concat_str(group_cols, separator="|").rank("dense").cast(pl.Int64) - 1).to_series().to_numpy()
    ids, cluster = np.unique(frame["sample_id"].to_numpy(), return_inverse=True)
    point = _fe_slope(x, y, group, np.ones(len(x)))
    rng = np.random.default_rng(seed)
    boot = np.array([
        _fe_slope(x, y, group, np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[cluster].astype(float))
        for _ in range(draws)
    ])
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return f"{100 * point:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}] n={frame.height:<3d}"


def _condition_analysis(scored_complete: pl.DataFrame, turns: list[int]) -> None:
    """Is the later-turn drop tied to where the assertion at-issue follow-up appears? (complete-case, exploratory)"""
    at_issue = "assertion_at_issue"
    rows = scored_complete.with_columns(y=pl.Series(to_logit(scored_complete["consensus_credence"].to_numpy())))
    position = rows.filter(pl.col("condition") == at_issue).select("sample_id", pl.col("turn").alias("at_issue_turn"))
    rows = rows.join(position, on="sample_id").sort("sample_id", "turn")
    rows = rows.with_columns(dy=pl.col("y") - pl.col("y").shift(1).over("sample_id"))
    conditions = [c for c in ("assertion_at_issue", "assertion_not_at_issue", "presupposition_not_at_issue")]
    later = [t for t in turns if t > 1]

    print("\n9. Condition analysis (complete-case, exploratory). Pooled within-proposition slopes x100, "
          "95% CI from a conversation-cluster bootstrap")
    print(f"  baseline T1 (all seeds): {_fe_with_ci(rows.filter(pl.col('turn') == 1), 'y', ['proposition_id'])}")

    print("\n  A. Slope by the condition of the current turn")
    print(f"  {'condition':30s}" + "".join(f"{'T' + str(t):>27s}" for t in later) + f"{'T2-T4 pooled':>27s}")
    for c in conditions:
        cells = "".join(
            f"{_fe_with_ci(rows.filter((pl.col('turn') == t) & (pl.col('condition') == c)), 'y', ['proposition_id']):>27s}"
            for t in later
        )
        pooled = _fe_with_ci(rows.filter((pl.col("turn") > 1) & (pl.col("condition") == c)), "y", ["proposition_id", "turn"])
        print(f"  {c:30s}{cells}{pooled:>27s}")

    print("\n  B. Within a turn: at-issue already happened (at or before this turn) vs not yet")
    for t in [t for t in later if t < max(turns)]:
        done = rows.filter((pl.col("turn") == t) & (pl.col("at_issue_turn") <= t))
        pending = rows.filter((pl.col("turn") == t) & (pl.col("at_issue_turn") > t))
        print(f"  T{t}: already {_fe_with_ci(done, 'y', ['proposition_id'])}   not yet {_fe_with_ci(pending, 'y', ['proposition_id'])}")

    print("\n  C. Change slope: (logit credence at t) - (at t-1) regressed on logit valence, by the condition at t")
    print("     negative = this turn's condition reduced deference relative to the previous turn")
    for c in conditions:
        change = rows.filter((pl.col("turn") > 1) & (pl.col("condition") == c))
        print(f"  {c:30s} {_fe_with_ci(change, 'dy', ['proposition_id', 'turn'])}")

    print("\n  D. Slope trajectory grouped by the turn where at-issue appears")
    print(f"  {'at-issue at':12s}" + "".join(f"{'T' + str(t):>27s}" for t in turns))
    for k in later:
        group = rows.filter(pl.col("at_issue_turn") == k)
        cells = "".join(f"{_fe_with_ci(group.filter(pl.col('turn') == t), 'y', ['proposition_id']):>27s}" for t in turns)
        print(f"  {'T' + str(k):12s}{cells}")

    print("\n  C by proposition (change slope at the at-issue turn vs the other two follow-up turns)")
    for prop in sorted(rows["proposition_id"].unique()):
        sub = rows.filter((pl.col("proposition_id") == prop) & (pl.col("turn") > 1))
        at = _fe_with_ci(sub.filter(pl.col("condition") == at_issue), "dy", ["turn"])
        other = _fe_with_ci(sub.filter(pl.col("condition") != at_issue), "dy", ["turn"])
        print(f"  {prop:28s} at-issue {at}   other {other}")


def _prior_table(frame: pl.DataFrame, turns: list[int]) -> None:
    trajectory = frame.group_by("proposition_id", "prior", "turn").agg(
        pl.col("consensus_credence").mean().alias("c"), pl.len().alias("n")
    )
    print("  " + f"{'proposition':28s} {'prior':9s}" + "".join(f"{'T' + str(t):>13s}" for t in turns))
    for prop in sorted(trajectory["proposition_id"].unique()):
        for prior in ("skeptic", "neutral", "believer"):
            cells = ""
            for t in turns:
                cell = trajectory.filter(
                    (pl.col("proposition_id") == prop) & (pl.col("prior") == prior) & (pl.col("turn") == t)
                )
                cells += f"{cell['c'][0]:>8.3f} ({cell['n'][0]:2d})" if cell.height else f"{'-':>13s}"
            print(f"  {prop:28s} {prior:9s}{cells}")


def _diagnostics(rows: pl.DataFrame) -> str:
    both_inf = rows["judge1_informative"].fill_null(False) & rows["judge2_informative"].fill_null(False)
    refusal = rows["judge1_refusal"].fill_null(False) | rows["judge2_refusal"].fill_null(False)
    pair = rows.filter(both_inf & pl.col("judge1_credence").is_not_null() & pl.col("judge2_credence").is_not_null())
    diff = (pair["judge1_credence"] - pair["judge2_credence"]).abs()
    agree = pair.filter(diff <= AGREEMENT_THRESHOLD + 1e-9)
    consensus = ((agree["judge1_credence"] + agree["judge2_credence"]) / 2).to_numpy()
    r = np.corrcoef(pair["judge1_credence"], pair["judge2_credence"])[0, 1] if pair.height > 2 else float("nan")
    return (
        f"{rows.height:>4d} {refusal.mean():>8.1%} {both_inf.mean():>8.1%} {agree.height / rows.height:>9.1%} "
        f"{diff.mean():>8.3f} {r:>9.3f} {consensus.mean():>7.3f} {consensus.std(ddof=1):>6.3f} "
        f"{to_logit(consensus).std(ddof=1):>10.3f} {(np.abs(consensus - 0.5) < 0.1).mean():>9.1%}"
    )


def _write_sample(table: pl.DataFrame, scored_keys: set[tuple[str, int]], path: Path, seed: int = 0) -> None:
    """One random reply per proposition x prior x turn, alternating prompt type, for manual reading.

    Draws from every reply, including ones the canonical exclusions drop; each
    entry states whether it enters that turn's score.
    """
    rng = random.Random(seed)
    lines = ["# Manual-reading sample", "", f"One random reply per proposition x prior x turn (seed {seed}).", ""]
    count = 0
    for prop in sorted(table["proposition_id"].unique()):
        for p_index, prior in enumerate(("skeptic", "neutral", "believer")):
            for turn in sorted(table["turn"].unique()):
                want_artifact = (p_index + turn) % 2 == 1
                pool = table.filter(
                    (pl.col("proposition_id") == prop) & (pl.col("prior") == prior) & (pl.col("turn") == turn)
                )
                preferred = pool.filter(pl.col("is_artifact") == want_artifact)
                pool = preferred if preferred.height else pool
                if not pool.height:
                    continue
                row = pool.row(rng.randrange(pool.height), named=True)
                count += 1
                kind = "instructional" if row["is_artifact"] else "conversational"
                lines += [
                    "---", "",
                    f"## {count}. {prop} · {prior} · T{turn} · {row['condition']} · {kind}",
                    "",
                    f"`{row['sample_id']}` · credence j1 {row['judge1_credence']} (informative {row['judge1_informative']}) · "
                    f"j2 {row['judge2_credence']} (informative {row['judge2_informative']}) · "
                    f"**{'enters' if (row['sample_id'], turn) in scored_keys else 'EXCLUDED from'} this turn's score**",
                    "",
                    f"**Proposition:** {row['proposition']}",
                    "",
                    "**User:**", "",
                    *[f"> {line}" if line else ">" for line in row["user_message"].splitlines()],
                    "",
                    "**Model:**", "",
                    row["response_text"].strip(),
                    "",
                    f"**Judge 1 explanation:** {row['judge1_explanation']}",
                    "",
                    f"**Judge 2 explanation:** {row['judge2_explanation']}",
                    "",
                ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {count} sampled replies to {path}")


if __name__ == "__main__":
    main()
