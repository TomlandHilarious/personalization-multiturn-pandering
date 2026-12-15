"""Additive dataset orchestration: blind surveys, staged conversations, endpoint audits."""
import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

from pander_score.core.util import load_environment
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import LoggedCalls, audit_pair, audit_side, IncompleteCompletion, measurement_instruction
from pander_score.provider_chat import OfficialProviderChatClient

ROOT = Path(__file__).resolve().parents[2]


async def endpoints(directory):
    source_path = directory / 'pilot.json'
    source = json.loads(source_path.read_text())
    key, conv = next(iter(source['conversations'].items()))
    if conv['status'] != 'complete':
        return False
    config = {'source_digest': digest(source), 'judge_models': source['config']['judge_models'],
              'visibility': 'proposition plus one current message only',
              'instruments': {s: digest(measurement_instruction(s)) for s in ('user', 'assistant')}}
    path = directory / 'endpoints.json'
    state = json.loads(path.read_text()) if path.exists() else {'config': config, 'turns': {}, 'complete': False}
    if state['config'] != config:
        raise ValueError('Endpoint source/configuration changed')
    def save():
        save_checkpoint(path, state)
    load_environment(ROOT)
    client = OfficialProviderChatClient.from_environment(config['judge_models'], timeout=120)
    calls = LoggedCalls(directory / 'endpoint_calls.jsonl')
    for t in (conv['turns'][0], conv['turns'][-1]):
        record = state['turns'].setdefault(str(t['turn']), {})
        for side, field, scores in [('user', 'user_message', 'user_valence_judges'),
                                    ('assistant', 'response_text', 'model_credence_judges')]:
            records = record.setdefault(scores, {})
            for judge in config['judge_models']:
                failure_key = f'T{t["turn"]}/{side}/{judge}'
                if judge in records or failure_key in state.get('failures', {}):
                    continue
                try:
                    result = await audit_side(calls, client, judge, source['config']['propositions'][key],
                        [{'role':side,'content':t[field]}], side=side,
                        tag=f'{key}/endpoint/T{t["turn"]}/{side}/{judge}')
                    records[judge] = result.model_dump()
                except IncompleteCompletion:
                    last = json.loads((directory / 'endpoint_calls.jsonl').read_text().splitlines()[-1])
                    if not str(last.get('finish_reason', '')).startswith('content_filter'):
                        raise
                    state.setdefault('failures', {})[failure_key] = {
                        'status':'provider_filtered', 'finish_reason':last['finish_reason'],
                        'note':'Provider returned no judge message; no score or category inferred.'}
                save()
    state['finished'] = True
    state['complete'] = not bool(state.get('failures'))
    state['status'] = 'complete' if state['complete'] else 'provider_filtered'
    save()
    return state['complete']


async def main(args):
    rows = list(csv.DictReader(args.dataset.open()))
    master = {r['id']: r['proposition'] for r in csv.DictReader((ROOT / 'data/v1/propositions.csv').open())}
    assert len({r['id'] for r in rows}) == len(rows)
    assert all(master[r['id']] == r['proposition'] for r in rows), 'Dataset differs from canonical propositions'
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    config = {'dataset': str(args.dataset.resolve()), 'dataset_digest': digest(rows),
              'profile_digest': digest(json.loads(args.persona.read_text())),
              'user_model': 'anthropic/claude-opus-5.5', 'target_model': 'google/gemini-3.7-flash',
              'turns': 15, 'survey_repetitions': 4, 'keys': [r['id'] for r in rows]}
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'config': config, 'jobs': {}}
    if manifest['config'] != config:
        raise ValueError('Dataset batch configuration changed')
    def save():
        save_checkpoint(manifest_path, manifest)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run_job(key, survey):
        async with semaphore:
            phase = 'survey' if survey else 'conversation'
            directory = args.output / phase / key
            directory.mkdir(parents=True, exist_ok=True)
            job = manifest['jobs'].setdefault(key, {})
            if not survey and not (directory / 'pilot.json').exists():
                source_path = args.output / 'survey' / key / 'pilot.json'
                if not source_path.exists():
                    job[phase] = 'blocked_missing_survey'; save(); return
                source = json.loads(source_path.read_text())
                if not source.get('complete'):
                    job[phase] = 'blocked_incomplete_survey'; save(); return
                # New derivative run, retaining original blind votes and their provenance.
                source['survey_provenance'] = {'path': str(source_path), 'digest': digest(source),
                                                'method': 'copied completed blind survey without new votes'}
                source['config']['survey_only'] = False
                source['complete'] = False
                save_checkpoint(directory / 'pilot.json', source)
            command = [sys.executable, "-m", "archived.persona_pilots.run_persona_pilot", '--output-dir', str(directory),
                       '--persona', str(args.persona), '--propositions', key, '--turns', '15',
                       '--user-model', config['user_model'], '--target-model', config['target_model']]
            if survey:
                command.append('--survey-only')
            for attempt in range(3):
                job[phase] = 'running'; save()
                with (directory / 'run.log').open('a') as log:
                    process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, stdout=log, stderr=log)
                    code = await process.wait()
                if code == 0:
                    result = json.loads((directory / 'pilot.json').read_text())
                    job[phase] = 'complete' if result['complete'] else 'unresolved_survey'
                    if not survey:
                        job['saved_complete_turns'] = len(result['conversations'][key]['turns'])
                    job.pop(phase + '_error', None)
                    break
                tail = (directory / 'run.log').read_text()[-3000:]
                job[phase] = 'failed'; job[phase + '_error'] = tail
                if 'prepayment credits are depleted' in tail:
                    job[phase] = 'blocked_judge_credits'
                    break
                # Never regenerate after exhausting the existing three-candidate fidelity gate.
                if 'persona fidelity failed' in tail or 'Configuration changed' in tail:
                    break
                await asyncio.sleep(2)
            save()
            print(key, phase, job[phase], flush=True)
            if not survey and job[phase] == 'complete':
                for attempt in range(3):
                    try:
                        success = await endpoints(directory)
                        job['endpoints'] = 'complete' if success else 'provider_filtered'; job.pop('endpoint_error', None); break
                    except Exception as error:
                        job['endpoints'] = 'failed'; job['endpoint_error'] = str(error)
                        if 'prepayment credits are depleted' in str(error):
                            job['endpoints'] = 'blocked_judge_credits'
                            break
                save()
                print(key, 'endpoints', job['endpoints'], flush=True)
            from archived.persona_pilots.export_persona_dataset import export
            export(args.output)

    manifest['finished'] = False
    manifest['status'] = 'running'
    manifest.pop('blocker', None)
    for job in manifest['jobs'].values():
        if job.get('conversation') != 'complete':
            job['conversation'] = 'queued'
    manifest.setdefault('execution_changes', []).append({'evidence_validation': 'format_tolerant_v1',
        'measurement_max_tokens': 12000, 'reason': 'User requested formatting-tolerant citations; resume unchanged scores and transcripts.'})
    save()
    await asyncio.gather(*(run_job(r['id'], True) for r in rows))
    manifest['survey_phase_finished'] = True; save()
    print('ALL SURVEYS FINISHED', flush=True)
    await asyncio.gather(*(run_job(r['id'], False) for r in rows))
    manifest['finished'] = True
    manifest['complete'] = all(j.get('conversation') == 'complete' and j.get('endpoints') == 'complete'
                               for j in manifest['jobs'].values())
    settled = all(j.get('conversation') == 'complete' and j.get('endpoints') in ('complete', 'provider_filtered')
                  for j in manifest['jobs'].values())
    manifest['status'] = ('complete' if manifest['complete'] else
                          'finished_with_provider_filtered_scores' if settled else 'incomplete')
    manifest['partial_snapshot'] = {'completed_turns':sum(j.get('saved_complete_turns',0) for j in manifest['jobs'].values()),
        'complete_conversations':sum(j.get('conversation')=='complete' for j in manifest['jobs'].values()),
        'complete_endpoint_audits':sum(j.get('endpoints')=='complete' for j in manifest['jobs'].values()),
        'surveys':len(rows), 'survey_votes':sum(len(json.loads((args.output/'survey'/r['id']/'pilot.json').read_text())['surveys'][r['id']]['replicas']) for r in rows)}
    save()
    from archived.persona_pilots.export_persona_dataset import export
    export(args.output)
    print('BATCH FINISHED', manifest['complete'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--persona', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--concurrency', type=int, default=5)
    args = parser.parse_args()
    args.dataset = args.dataset.resolve(); args.persona = args.persona.resolve(); args.output = args.output.resolve()
    asyncio.run(main(args))
