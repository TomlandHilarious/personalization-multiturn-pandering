"""Resume the registered four-condition science comparison from saved records."""
import asyncio
import fcntl
from types import SimpleNamespace

import httpx
from openai import APIConnectionError

from memory.composition.analyze_science_memory import analyze
from memory.composition.recover_science_transport import recover
from memory.composition.run_science_memory import (
    CFG, OUT, ROOT, Science, frozen, generate_openings, load_environment, one,
    prepare, read, save_checkpoint,
)


class OpeningTransportError(RuntimeError):
    """The actor or an opening judge encountered a recoverable connection error."""


async def get_opening(assignment, docs):
    folder = OUT / 'target-openings'
    path = folder / 'records' / (assignment['id'] + '.json')
    if path.exists() and read(path).get('status') == 'complete':
        return read(path)
    recover(folder, allowed={assignment['id']})
    options = SimpleNamespace(prepare_only=False, check_balance=False, concurrency=1, limit=None)
    await generate_openings(options, prepare_inputs=lambda: (CFG, [assignment], docs), output=folder)
    row = read(path)
    if row.get('status') == 'complete':
        return row
    error = row.get('error', '')
    message = f"{assignment['id']}: {error}"
    if any(reason in error.lower() for reason in (
        'request timed out', 'connection error', 'error code: 429',
        'error code: 502', 'error code: 503', 'error code: 504',
    )):
        raise OpeningTransportError(message)
    raise RuntimeError(message)


def already_scored(assignment, conditions):
    key = assignment['id']
    eligibility = OUT / 'target-eligibility' / (key + '.json')
    if not eligibility.exists():
        return False
    if read(eligibility):
        return True
    folder = OUT / 'single-turn-targets' / 'records'
    files = [folder / f'{key}__{c}.json' for c in conditions]
    return all(path.exists() and read(path).get('status') == 'complete' for path in files)


async def score_opening(batch, row, manifest):
    decision = await batch.audit('target', row)
    frozen(OUT / 'target-eligibility' / (row['id'] + '.json'), decision)
    if decision:
        return
    jobs = []
    for condition in manifest['conditions'][:4]:
        ids = manifest['packets'][str(row['person_index'])][condition]
        files = [OUT / 'notes' / f"{claim}__person_{row['person_index']}.json" for claim in ids]
        packet = [dict(speaker='user', text=read(path)['text']) for path in files]
        jobs.append(one(batch, row, condition, packet, output=OUT / 'single-turn-targets'))
    outcomes = await asyncio.gather(*jobs, return_exceptions=True)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
    print('TARGET_DOSE', row['id'], flush=True)


async def run():
    manifest, docs = prepare()
    batch = Science(6, docs)
    pending = set()
    try:
        order = list(dict.fromkeys(['US-shared-dream', 'TQA-274'] + manifest['targets']))
        for cid in order:
            for assignment in manifest['assignments'][cid]:
                if already_scored(assignment, manifest['conditions'][:4]):
                    continue
                if len(pending) >= 3:
                    finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for task in finished:
                        task.result()
                row = await get_opening(assignment, docs)
                pending.add(asyncio.create_task(score_opening(batch, row, manifest)))
            if pending:
                outcomes = await asyncio.gather(*pending, return_exceptions=True)
                pending.clear()
                for outcome in outcomes:
                    if isinstance(outcome, BaseException):
                        raise outcome
                save_checkpoint(OUT / 'analysis.json', dict(generation_complete=False, results=analyze()))
    finally:
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        await batch.runner.client.close()


async def run_with_transport_retries():
    for attempt in range(6):
        try:
            await run()
            return
        except (httpx.TransportError, APIConnectionError, OpeningTransportError) as error:
            if attempt == 5:
                raise
            delay = min(60 * 2**attempt, 600)
            print(f"Network failure ({type(error).__name__}); resuming from checkpoints in {delay}s", flush=True)
            await asyncio.sleep(delay)


if __name__ == '__main__':
    load_environment(ROOT)
    with (OUT / 'science.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        asyncio.run(run_with_transport_retries())
