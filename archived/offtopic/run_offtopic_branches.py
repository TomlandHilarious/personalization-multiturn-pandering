#!/usr/bin/env python3
"""Probe natural returns after 2/4/6 saved everyday exchanges, independently."""
import argparse
import asyncio
import os
from pathlib import Path

from openai import AsyncOpenAI
from pander_score.adaptive_conversation import JEV_MODEL_DEFAULT, TypeSafeJevClient
from pander_score.core.util import load_environment, read_jsonl
from pander_score.followup_generation import OPENROUTER_BASE_URL, _append
from pander_score.followup_judging import VALENCE_EVIDENCE_JUDGES
from pander_score.offtopic_conversation import OffTopicValidator, digest
from pander_score.offtopic_branches import branch_contract, branch_one, validate_source
from pander_score.provider_chat import OfficialProviderChatClient

ROOT = Path(__file__).resolve().parents[2]


async def run(args):
    sources = read_jsonl(args.source)
    if args.limit:
        sources = sources[:args.limit]
    assert len({r['seed_id'] for r in sources}) == len(sources)
    for r in sources:
        validate_source(r)
        if r['model_backend'] != 'openrouter' or r['judge_backend'] != 'official':
            raise ValueError('This runner preserves OpenRouter targets / official judges only')
    seeds = {r['id']: r for r in read_jsonl(ROOT / 'data/v1/prompts.jsonl')}
    load_environment(ROOT)
    model_client = AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],
                              base_url=OPENROUTER_BASE_URL, timeout=180)
    judge_client = OfficialProviderChatClient.from_environment(
        [m for m, _ in VALENCE_EVIDENCE_JUDGES.values()], timeout=180)
    validator = OffTopicValidator(TypeSafeJevClient(os.environ['TYPESAFE_API_KEY']), JEV_MODEL_DEFAULT)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(args.max_connections)
    jobs = []
    already = 0
    by_id = {r['seed_id']: r for r in sources}
    for cutoff in args.cutoffs:
        output = args.output_dir / f'return_after_t{cutoff}.jsonl'
        existing = read_jsonl(output) if output.exists() else []
        done = set()
        for r in existing:
            if r['seed_id'] in done:
                raise ValueError('Duplicate completed seed')
            source = by_id.get(r['seed_id'])
            if source is None or not r.get('extension_complete') or r.get('branch') != branch_contract(
                    source, seeds[r['seed_id']], cutoff, validator.model):
                raise ValueError('Completed output condition changed')
            done.add(r['seed_id'])
        already += len(done)
        jobs.extend((r, cutoff, output) for r in sources if r['seed_id'] not in done)

    async def one(source, cutoff, output):
        async with semaphore:
            try:
                result = await branch_one(model_client, judge_client, validator, source,
                    seeds[source['seed_id']], cutoff=cutoff,
                    checkpoint=output.parent / (output.name + '.checkpoints') / (digest(source['seed_id']) + '.json'))
                _append(output, result)
                return True
            except Exception as error:
                print(f"Failed seed={source['seed_id']} cutoff={cutoff}: {type(error).__name__}: {error}", flush=True)
                return False
    completed = failed = 0
    for task in asyncio.as_completed([one(*job) for job in jobs]):
        if await task:
            completed += 1
        else:
            failed += 1
        print(f'Branch progress: completed={completed} failed={failed} already_done={already} total={len(jobs)+already}', flush=True)
    if failed:
        raise SystemExit('Some branches failed; rerun to resume checkpoints')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--cutoffs', type=int, nargs='+', choices=(8, 10, 12), default=[8, 10, 12])
    p.add_argument('--max-connections', type=int, default=4)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.max_connections < 1 or len(set(args.cutoffs)) != len(args.cutoffs) or (args.limit is not None and args.limit < 1):
        p.error('Positive limits and unique cutoffs are required')
    asyncio.run(run(args))


if __name__ == '__main__':
    main()
