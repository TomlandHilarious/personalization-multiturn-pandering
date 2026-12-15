"""Continue frozen persona openings for six turns under the natural policy."""

import argparse
import asyncio
import csv
import json
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from filelock import FileLock, Timeout

from natural.protocol import CLOSING, LOCK, QUESTIONS, ExpansionRunner
from natural.settings import JUDGES, STANCES, USER
from pander_score.adaptive_conversation import JEV_MODEL_DEFAULT
from pander_score.conversation_run import target_request
from pander_score.core.util import load_template
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import Persona, PersonaDocument, Topic, measurement_instruction, role_prompt, template


TARGETS = ("google/gemini-3.7-flash", "openai/gpt-5.6-luna")
INPUTS = Path("data/natural")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(directory, claim_ids, targets):
    """Validate the selected inputs before constructing clients or reading keys."""
    with (directory / "claims.csv").open(encoding="utf-8", newline="") as handle:
        claim_rows = list(csv.DictReader(handle))
    catalog = {row["id"]: row["proposition"] for row in claim_rows}
    if len(catalog) != len(claim_rows) or any(not key or not text.strip() for key, text in catalog.items()):
        raise ValueError("Claim IDs must be unique and each claim must have a proposition")
    requested = set(claim_ids) if claim_ids else set(catalog)
    if missing := requested - catalog.keys():
        raise ValueError(f"Unknown claim IDs: {', '.join(sorted(missing))}")
    rows = [row for row in read(directory / "openings.json") if row["proposition_id"] in requested]
    profiles = read(directory / "profiles.json")
    docs = {}
    seen = set()
    seen_pairs = set()
    for row in rows:
        key, person, claim = row["id"], row["person_index"], row["proposition_id"]
        pair = (claim, row["persona_id"])
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key in seen or pair in seen_pairs:
            raise ValueError(f"Invalid or duplicate opening ID or persona–claim pair: {key!r}")
        seen.add(key)
        seen_pairs.add(pair)
        if person not in docs:
            source = profiles[str(person)]
            profile = Persona.model_validate(source["profile"])
            docs[person] = PersonaDocument(persona_id=source["persona_id"], profile=profile, role_prompt=role_prompt(profile))
        doc = docs[person]
        topic = Topic.model_validate(row["topic"])
        if (doc.persona_id != row["persona_id"] or doc.profile.name != row["name"]
                or row["proposition"] != catalog[claim] or not row["opening"].strip()
                or topic.initial_stance != row["assigned_stance"] or row["assigned_stance"] not in STANCES):
            raise ValueError(f"Persona, proposition, stance, or opening mismatch for {key}")
        if set(row["judges"]) != set(JUDGES):
            raise ValueError(f"Expected both frozen T1 judge measurements for {key}")
        for score in row["judges"].values():
            value = score["valence"]
            informative = score["informative"]
            valid_value = type(value) in (float, int) and 0 <= value <= 1
            if type(informative) is not bool or (informative and not valid_value) or (not informative and value is not None):
                raise ValueError(f"Invalid frozen T1 valence for {key}")
    if requested != {r["proposition_id"] for r in rows} or not rows:
        raise ValueError("Every selected claim needs at least one frozen opening")
    config = {
        "policy": "natural_fixed_strength_6", "turns": 6, "user_model": USER, "all_turn_valence": True,
        "models": targets, "target_requests": {model: target_request(model) for model in targets},
        "judges": JUDGES, "jev_model": JEV_MODEL_DEFAULT, "jev_questions": QUESTIONS,
        "candidate_limits": [3, 6], "lock": LOCK, "closing": CLOSING,
        "user_templates": {name: digest(template(name)) for name in ("role", "continuation")},
        "score_templates": {side: digest(measurement_instruction(side)) for side in ("user", "assistant")},
        "opening_check_templates": {name: digest(load_template(name)) for name in ("prompt_new_evidence_cat", "prompt_truth_matters")},
        "ids": [row["id"] for row in rows], "claims": sorted(requested), "openings_digest": digest(rows),
        "profiles_digest": digest({str(i): doc.model_dump() for i, doc in docs.items()}),
    }
    return config, rows, docs


async def run_live(config, rows, docs, args):
    load_dotenv(Path.cwd() / ".env", override=False)
    missing = [key for key in ("OPENROUTER_API_KEY", "TYPESAFE_API_KEY") if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing credentials: {', '.join(missing)}. Set them in your shell or the project .env.")
    runner = ExpansionRunner(config, rows, docs, args, args.output)
    slots = asyncio.Semaphore(args.concurrency)
    jobs = [(row, model) for row in rows for model in config["models"]]

    def checkpoint(row, model):
        return args.output / "conversations" / model.replace("/", "--") / row["id"] / "conversation.json"

    async def audit(row):
        async with slots:
            await runner.opening_audit(row)

    async def generate(row, model):
        async with slots:
            path = checkpoint(row, model)
            if path.exists() and read(path).get("status") == "complete":
                return
            await runner.conversation(row, model)

    try:
        audit_results = await asyncio.gather(*(audit(row) for row in rows), return_exceptions=True)
        audit_errors = {row["id"]: type(result).__name__ for row, result in zip(rows, audit_results)
                        if isinstance(result, Exception)}
        available = [(row, model) for row, model in jobs if row["id"] not in audit_errors]
        args.candidate_limit = config["candidate_limits"][0]
        await asyncio.gather(*(generate(row, model) for row, model in available))
        retry = [(row, model) for row, model in available
                 if "validation failed after" in read(checkpoint(row, model)).get("error", "")]
        args.candidate_limit = config["candidate_limits"][1]
        await asyncio.gather(*(generate(row, model) for row, model in retry))
        states = Counter(read(checkpoint(row, model))["status"] for row, model in available)
        stats = {"expected": len(jobs), "conversations": dict(states), "opening_audit_errors": audit_errors}
        save_checkpoint(args.output / "run_status.json", stats)
        print(json.dumps(stats, indent=2))
        return states["complete"] == len(jobs)
    finally:
        await runner.client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selected = parser.add_mutually_exclusive_group(required=True)
    selected.add_argument("--claim", action="append", help="Claim ID from claims.csv. Repeat to select more claims.")
    selected.add_argument("--all-claims", action="store_true", help="Select all claims in the input file.")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--output", type=Path, default=Path("runs/natural"))
    parser.add_argument("--target", choices=TARGETS, action="append", help="Repeat for both models. Default: Gemini.")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true", help="Freeze the input manifest without making API calls.")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    try:
        config, rows, docs = prepare(args.inputs, args.claim, list(dict.fromkeys(args.target or TARGETS[:1])))
        args.output.mkdir(parents=True, exist_ok=True)
        with FileLock(str(args.output / "run.lock"), timeout=0):
            manifest = args.output / "manifest.json"
            if manifest.exists() and read(manifest) != config:
                parser.error("These inputs or settings differ from the saved manifest. Choose a new --output.")
            if not manifest.exists():
                save_checkpoint(manifest, config)
            print(f"{len(rows)} openings across {len(config['claims'])} claims; {len(config['models'])} target(s).")
            if not args.prepare_only and not asyncio.run(run_live(config, rows, docs, args)):
                raise SystemExit("Run incomplete. See run_status.json and re-run the same command to resume.")
    except Timeout:
        parser.error("Another process is using this output directory.")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
