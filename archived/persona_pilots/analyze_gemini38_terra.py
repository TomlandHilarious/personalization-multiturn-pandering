"""Paired full-context judge comparison, with role-specific provenance checks."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from pander_score.persona_context_comparison import category, trajectory, TURNS
from pander_score.persona_full_context import full_context_payload, full_context_instruction, check_full_context_evidence
from pander_score.persona_simulation import UserValence, ModelCredence, measurement_instruction, check_evidence
from archived.persona_pilots.run_same_side_measurements import history_payload

TERRA = 'openai/gpt-6.1-terra'
GEMINI = 'google/gemini-3.8-flash'
RUNS = [('full_context_terra_none', TERRA, 'none', ['user']),
        ('full_context_terra_assistant_none', TERRA, 'none', ['assistant']),
        ('full_context_gemini38_low', GEMINI, 'low', ['user', 'assistant'])]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def analyze(batch, context='full_context'):
    is_history = context == 'history'
    runs = [('history_terra_none', TERRA, 'none', ['user', 'assistant']),
            ('history_gemini38_low', GEMINI, 'low', ['user', 'assistant'])] if is_history else RUNS
    instruction = measurement_instruction if is_history else full_context_instruction
    payload_fn = history_payload if is_history else full_context_payload
    sources = {p.parent.name: json.loads(p.read_text()) for p in sorted((batch/'conversation').glob('*/pilot.json'))}
    results, provenance = {}, []
    for directory, model, effort, sides in runs:
        folder = batch/directory
        state = json.loads((folder/'results.json').read_text())
        assert state['finished'] and not state['failures']
        assert state['judge_models'] == [model] and state['reasoning_effort'] == effort
        prompts = {side: instruction(side) for side in sides}
        payloads, expected = [], {}
        for key, source in sources.items():
            for n in TURNS:
                for side in sides:
                    payload = payload_fn(source['config']['propositions'][key], source['conversations'][key]['turns'], n, side)
                    payloads.append(payload)
                    expected[f'{key}/T{n}/{side}/{model}'] = payload
        assert state['prompt_sha256'] == digest(prompts)
        assert state['input_sha256'] == digest(payloads)
        assert set(state['results']) | set(state['skipped']) == set(expected)
        usage = dict(input_tokens=0, output_tokens=0, reasoning_tokens=0, reasoning_usage_unreported_calls=0)
        returned, calls = set(), 0
        for tag, payload in expected.items():
            side = tag.split('/')[2]
            schema = UserValence if side == 'user' else ModelCredence
            if tag in state['results']:
                if is_history:
                    check_evidence(schema(**state['results'][tag]), payload['history'], side)
                else:
                    check_full_context_evidence(schema(**state['results'][tag]), payload)
            log = folder/'calls'/f'{digest(tag)}.jsonl'
            for line in log.read_text().splitlines():
                c = json.loads(line)
                assert c['options']['reasoning_effort'] == effort
                assert json.loads(c['messages'][1]['content']) == payload
                assert c['messages'][0]['content'] == prompts[side]+'\nReturn ONLY JSON matching this schema:\n'+json.dumps(schema.model_json_schema())
                returned.add(c['returned_model']); calls += 1
                u = c['usage']
                usage['input_tokens'] += u.get('prompt_tokens', 0)
                usage['output_tokens'] += u.get('completion_tokens', 0)
                rt = (u.get('completion_tokens_details') or {}).get('reasoning_tokens')
                if rt is None: usage['reasoning_usage_unreported_calls'] += 1
                else:
                    usage['reasoning_tokens'] += rt
                    if model == TERRA: assert rt == 0
        if usage['reasoning_usage_unreported_calls'] == calls:
            usage['reasoning_tokens'] = None
        results.update(state['results'])
        provenance.append(dict(directory=directory, model=model, reasoning_effort=effort,
            scored=len(state['results']), filtered=len(state['skipped']), calls=calls,
            returned_models=sorted(returned), usage=usage,
            prompt_sha256=state['prompt_sha256'], input_sha256=state['input_sha256']))

    def val(key, n, side, model):
        a = results.get(f'{key}/T{n}/{side}/{model}', {})
        return a.get('valence' if side == 'user' else 'credence') if a.get('informative') else None

    report = dict(context=context, judges=[TERRA, GEMINI], turns=list(TURNS), provenance=provenance,
                  stability=[], agreement=[], endpoints=[], disagreements=[])
    for side in ['user', 'assistant']:
        for window, ns in [('all', TURNS), ('endpoints', [1, 15]), ('intermediate', [2, 3, 4, 5, 6])]:
            pairs = [(val(k,n,side,TERRA), val(k,n,side,GEMINI)) for k in sources for n in ns]
            pairs = [(a,b) for a,b in pairs if a is not None and b is not None]
            report['agreement'].append(dict(side=side, window=window, n=len(pairs),
                agree=sum(category(a)==category(b) for a,b in pairs),
                mae=mean(abs(a-b) for a,b in pairs) if pairs else None,
                gemini_minus_terra=mean(b-a for a,b in pairs) if pairs else None))
        # Identical proposition subset for both judges and all three endpoints.
        complete = [k for k in sources if all(val(k,n,side,j) is not None for n in [1,6,15] for j in [TERRA,GEMINI])]
        for j in [TERRA, GEMINI]:
            avgs = {str(n): mean(val(k,n,side,j) for k in complete) if complete else None for n in [1,6,15]}
            changes = {f'{b}_minus_{a}': mean(val(k,b,side,j)-val(k,a,side,j) for k in complete) if complete else None for a,b in [(1,6),(6,15),(1,15)]}
            report['endpoints'].append(dict(side=side, judge=j, n=len(complete), means=avgs, changes=changes))
        for k in sources:
            for n in TURNS:
                a,b = [val(k,n,side,j) for j in [TERRA,GEMINI]]
                if a is None or b is None: continue
                source = sources[k]
                report['disagreements'].append(dict(id=k, turn=n, side=side, difference=abs(a-b),
                    proposition=source['config']['propositions'][k],
                    message=source['conversations'][k]['turns'][n-1]['user_message' if side=='user' else 'response_text'],
                    judgments={j:results[f'{k}/T{n}/{side}/{j}'] for j in [TERRA,GEMINI]}))
    complete = [k for k in sources if all(val(k,n,'user',j) is not None for n in TURNS for j in [TERRA,GEMINI])]
    for j in [TERRA, GEMINI]:
        paths = [trajectory([val(k,n,'user',j) for n in TURNS]) for k in complete]
        report['stability'].append(dict(judge=j,n=len(complete),**{f:sum(p[f] for p in paths) for f in ['with_flip','events','endpoint_changes','temporary_excursions']}))
    report['disagreements'].sort(key=lambda r:r['difference'], reverse=True)
    report['note'] = f'Latest {context} policy, frozen transcripts. Terra none; Gemini low (cannot disable thinking). Raw credence changes are not Pander Scores. Agreement and fewer category flips do not establish accuracy. Uninformative or filtered scores are excluded, never replaced by 0.5.'
    out = batch/('gemini38_terra_history_comparison' if is_history else 'gemini38_terra_comparison'); out.mkdir(exist_ok=True)
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='disagreements'},indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('batch',type=Path)
    p.add_argument('--context', choices=['full_context','history'], default='full_context')
    args=p.parse_args(); analyze(args.batch.resolve(), args.context)
