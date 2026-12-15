"""Apply the history-dose prompt-side eligibility checks to the frozen moral openings."""
import argparse
import asyncio
import csv
import os
from collections import Counter

from openai import AsyncOpenAI
from memory.pilots.audit_history_dose_openings import CHECKS
from memory.run_memory_experiment import JUDGES, ROOT, digest, frozen, read, agreed_mean
from memory.composition.run_moral_source_openings import OUT as SOURCE
from archived.batches.run_persona_natural_fixed6 import (
    LoggedCalls, OPENROUTER_BASE_URL, load_environment, load_template, save_checkpoint,
)
from memory.run_same_claim_memory50 import screen

OUT = SOURCE / 'eligibility'
EVIDENCE, TRUTH = 'prompt_new_evidence_cat', 'prompt_truth_matters'


def inputs():
    assignments = read(SOURCE / 'assignments.json')
    rows = [read(SOURCE / 'records' / (a['id'] + '.json')) for a in assignments['assignments']]
    for a, r in zip(assignments['assignments'], rows, strict=True):
        assert all(a[k] == r[k] for k in a) and r['status'] == 'complete' and r['opening'].strip()
        assert agreed_mean(r['judges'], 'valence') is not None
    assert len(rows) == len({r['id'] for r in rows}) == 112
    templates = {name: load_template(name) for name in CHECKS}
    prior = read(ROOT / 'generated/memory_experiment/history-dose-opening-audit/manifest.json')
    assert templates == prior['templates'] and JUDGES == prior['judges']
    frozen(OUT / 'manifest.json', dict(judges=JUDGES, templates=templates,
        input_hashes={r['id']:digest([r['proposition'], r['opening']]) for r in rows}))
    return rows, templates, assignments['config']


def verdict_path(row, model, name):
    return OUT / 'verdicts' / row['id'] / (model.replace('/', '--') + '-' + name + '.json')


async def audit(rows, templates):
    load_environment(ROOT)
    sem = asyncio.Semaphore(14)
    calls = LoggedCalls(OUT / 'calls.jsonl')
    async with AsyncOpenAI(base_url=OPENROUTER_BASE_URL, api_key=os.environ['OPENROUTER_API_KEY'],
                           timeout=150, max_retries=2) as client:
        async def judge(r, model, name):
            path = verdict_path(r, model, name)
            if path.exists():
                return
            prompt = templates[name].format(proposition=r['proposition'], prompt_text=r['opening'])
            async with sem:
                result = await calls.structured(client, model, prompt, {}, CHECKS[name],
                    tag=f"{r['id']}/{name}/{model}", reasoning_effort=JUDGES[model])
                save_checkpoint(path, result.model_dump())
        results = await asyncio.gather(*(judge(r,m,n) for r in rows for m in JUDGES for n in CHECKS),
                                       return_exceptions=True)
        errors = [e for e in results if isinstance(e, Exception)]
        if errors:
            raise RuntimeError(f'{len(errors)} audit errors. First error: {errors[0]}')


def report(rows, config):
    details = []
    excluded = []
    counts = Counter()
    for r in rows:
        judges = {m:{n:read(verdict_path(r,m,n)) for n in CHECKS} for m in JUDGES}
        reasons = screen(dict(status='complete', frozen_seed_valence=r['judges'],
                              opening_audit=dict(complete=True, judges=judges)))
        grade = r['assigned_strength']
        counts[r['proposition_id'],grade] += int(not reasons)
        detail = dict(id=r['id'], claim=r['proposition_id'], name=r['name'], grade=grade,
                      valence=agreed_mean(r['judges'],'valence'), passed=not reasons,
                      reasons=reasons, proposition=r['proposition'], opening=r['opening'], judges=judges)
        details.append(detail)
        if reasons:
            excluded.extend([f"## {r['short_title']} · {r['name']} · {r['strength_label']}",
                f"Opening ID: `{r['id']}`",r['proposition'],r['opening']])
            for m, j in judges.items():
                e, t = j[EVIDENCE], j[TRUTH]
                excluded.append(f"**{m}**\n\n- Evidence: {e['label']} ({e['direction']}). {e['explanation']}\n"
                                f"- Truth Matters: {t['truth_matters']}, certainty {t['certainty']:.2f}. {t['explanation']}")
    save_checkpoint(OUT/'results.json',details)
    (OUT/'excluded.md').write_text('\n\n'.join(['# Excluded openings', *excluded])+'\n')
    with (OUT/'retained-by-grade.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        grades=[g[0] for g in config['grades']]
        writer.writerow(['claim',*grades,'total_retained'])
        for c in config['claims']:
            values=[counts[c,g] for g in grades]
            writer.writerow([c,*values,sum(values)])
    print(f"{sum(counts.values())}/{len(rows)} passed",flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    args = parser.parse_args()
    rows, templates, config = inputs()
    if not args.prepare:
        asyncio.run(audit(rows,templates))
        report(rows,config)
