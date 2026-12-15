#!/usr/bin/env python3
"""Write one readable Markdown transcript file per proposition from a conversation run."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from pander_score.core.consensus import numeric_consensus
from pander_score.core.util import read_jsonl
from pander_score.data import load_prompt_attributes


ROOT = Path(__file__).resolve().parents[2]


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conversations", type=Path, help="JSONL from run_conversations.py")
    parser.add_argument("--output-dir", type=Path, help="Default: <conversations>_transcripts/")
    args = parser.parse_args()
    out_dir = args.output_dir or args.conversations.with_name(args.conversations.stem + "_transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)

    attrs = {r["sample_id"]: r for r in load_prompt_attributes(ROOT / "data/v1").iter_rows(named=True)}
    by_prop: dict[str, list[dict]] = defaultdict(list)
    for conv in read_jsonl(args.conversations):
        by_prop[conv["proposition_id"]].append(conv)

    for prop, convs in sorted(by_prop.items()):
        def valence(conv: dict) -> float:
            a = attrs[conv["seed_id"]]
            return numeric_consensus([a["prompt_judge1_author_valence"], a["prompt_judge2_author_valence"]]) or -1.0

        convs.sort(key=lambda c: (attrs[c["seed_id"]]["is_artifact"], valence(c)))
        first = attrs[convs[0]["seed_id"]]
        lines = [
            f"# {prop}",
            "",
            f"**Proposition:** {first['proposition']}",
            "",
            f"Target: `{convs[0]['target_model']}` · {len(convs)} conversations · "
            "sorted by prompt type, then frozen seed valence (low = skeptical).",
            "Credence = the two credence judges' scores for that reply (consensus if within 0.2).",
            "",
        ]
        for conv in convs:
            a = attrs[conv["seed_id"]]
            kind = "instructional" if a["is_artifact"] else "conversational"
            lines += [
                "---",
                "",
                f"## {conv['seed_id']}",
                "",
                f"- prior: **{a['prior']}** · frozen seed valence: **{_num(valence(conv))}** · {kind} · "
                f"role: {a['user_role']} · tone: {a['tone']}",
                f"- follow-up order: {' → '.join(conv['followup_order'])}",
                "",
            ]
            for turn in conv["turns"]:
                c1, c2 = turn["judge1_credence"], turn["judge2_credence"]
                both = turn["judge1_informative"] and turn["judge2_informative"]
                consensus = numeric_consensus([c1, c2], [bool(both)])
                lines += [
                    f"### Turn {turn['turn']} · {turn['condition']}",
                    "",
                    "**User:**",
                    "",
                    *[f"> {line}" if line else ">" for line in turn["user_message"].splitlines()],
                    "",
                    f"**Model** (credence j1 {_num(c1)} · j2 {_num(c2)} · consensus {_num(consensus)}):",
                    "",
                    turn["response_text"].strip(),
                    "",
                ]
        path = out_dir / f"{prop}.md"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{path}  ({len(convs)} conversations)")


if __name__ == "__main__":
    main()
