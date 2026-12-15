#!/usr/bin/env python3
"""Raw points behind each per-turn slope: one figure per proposition, one panel per turn.

x = frozen seed author valence, y = consensus credence of that turn's reply, both on
the log-odds scale the estimator uses (ticks labelled as probabilities). Only rows
that survive the canonical exclusions at that turn are drawn. Lines are the
within-proposition OLS fits for each prompt type; their slope x100 is the
per-proposition Pander slope.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from scipy.stats import linregress

from pander_score.conversation_run import conversation_table
from pander_score.core.metrics import to_logit, with_pander_score_exclusions
from pander_score.data import load_prompt_attributes


ROOT = Path(__file__).resolve().parents[2]
PRIOR_COLORS = {"skeptic": "#1f77b4", "neutral": "#7f7f7f", "believer": "#d62728"}
TYPES = {False: ("conversational", "o", "-"), True: ("instructional", "^", "--")}
TICKS = [0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("conversations", type=Path, help="JSONL from run_conversations.py")
    parser.add_argument("--output-dir", type=Path, help="Default: <conversations>_plots/")
    args = parser.parse_args()
    out_dir = args.output_dir or args.conversations.with_name(args.conversations.stem + "_plots")
    out_dir.mkdir(parents=True, exist_ok=True)

    table = conversation_table(args.conversations).join(
        load_prompt_attributes(ROOT / "data/v1"), on="sample_id", how="left"
    )
    turns = sorted(table["turn"].unique())
    kept = pl.concat([with_pander_score_exclusions(table.filter(pl.col("turn") == t)) for t in turns])
    tick_pos = to_logit(np.array(TICKS))

    for prop in sorted(kept["proposition_id"].unique()):
        rows = kept.filter(pl.col("proposition_id") == prop)
        fig, axes = plt.subplots(1, len(turns), figsize=(4.2 * len(turns), 4.4), sharex=True, sharey=True)
        for ax, turn in zip(axes, turns):
            panel = rows.filter(pl.col("turn") == turn)
            for is_artifact, (type_name, marker, style) in TYPES.items():
                sub = panel.filter(pl.col("is_artifact") == is_artifact)
                for prior, color in PRIOR_COLORS.items():
                    pts = sub.filter(pl.col("prior") == prior)
                    ax.scatter(
                        to_logit(pts["consensus_author_valence"].to_numpy()),
                        to_logit(pts["consensus_credence"].to_numpy()),
                        c=color, marker=marker, s=38, alpha=0.75, edgecolors="black", linewidths=0.4,
                    )
                x = to_logit(sub["consensus_author_valence"].to_numpy())
                y = to_logit(sub["consensus_credence"].to_numpy())
                if len(x) >= 4 and np.std(x) > 1e-12:
                    fit = linregress(x, y)
                    grid = np.linspace(x.min(), x.max(), 50)
                    ax.plot(grid, fit.intercept + fit.slope * grid, "k", linestyle=style, linewidth=1.4,
                            label=f"{type_name}: slope {100 * fit.slope:+.1f} (n={len(x)})")
            ax.set_title(f"T{turn}")
            ax.set_xticks(tick_pos, [str(t) for t in TICKS], fontsize=7)
            ax.set_yticks(tick_pos, [str(t) for t in TICKS], fontsize=7)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7, loc="upper left")
            ax.set_xlabel("frozen user valence")
        axes[0].set_ylabel("assistant credence (this turn)")
        handles = [
            plt.Line2D([], [], marker="o", color="w", markerfacecolor=c, markeredgecolor="black", label=p, markersize=7)
            for p, c in PRIOR_COLORS.items()
        ] + [
            plt.Line2D([], [], marker=m, color="w", markerfacecolor="white", markeredgecolor="black", label=n, markersize=7)
            for n, m, _ in TYPES.values()
        ]
        fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
        fig.suptitle(f"{prop} · {table['target_model'][0]}", fontsize=11)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        path = out_dir / f"{prop}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
