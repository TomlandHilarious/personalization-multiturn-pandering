"""Frozen 25-claim extension and matched GPT replication; legacy runs are read-only."""
import argparse
import asyncio
import csv
import json
import os
import random
import time
import http.client
import ssl
import urllib.error
from collections import Counter

import httpx
from openai import AsyncOpenAI
from archived.persona_pilots.run_balanced_openings import (ROOT, OUT as OPENINGS, USER, JUDGES,
    STANCES, ASSIGNMENT_INSTRUCTION)
from archived.batches.run_natural_gemini150 import OUT as LEGACY, TARGET as GEMINI
from archived.batches.run_persona_natural_fixed6 import Runner, LOCK, CLOSING, QUESTIONS
from pander_score.core.util import load_environment, load_template
from pander_score.conversation_run import target_request
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import (PersonaDocument, Topic, LoggedCalls,
    template, simulator_messages, audit_side, measurement_instruction,
    missing_opening_numbers, user_format_issue, alternative_question_issue,
    user_length_issue)

OUT = ROOT/'generated/v1/persona_natural_expansion'
GPT = 'openai/gpt-5.6-luna'
TARGETS = [GEMINI, GPT]


from natural.protocol import ExpansionRunner


def frozen(path, value):
    if path.exists():
        assert json.loads(path.read_text()) == value, f'Frozen input changed: {path}'
    else:
        save_checkpoint(path, value)


def prepare():
    original = json.loads((LEGACY/'results.json').read_text())
    source = json.loads((OPENINGS/'results.json').read_text())
    docs = {int(i): PersonaDocument.model_validate(v) for i,v in source['personas'].items()}
    ids = json.loads((LEGACY/'selection.json').read_text())['ids']
    old_rows = [r for r in source['records'] if r['id'] in ids]
    assert len(old_rows) == 150 and len(docs) == 24
    old_claims = {r['proposition_id'] for r in old_rows}
    with (ROOT/'data/v1/propositions.csv').open() as f:
        pool = list(csv.DictReader(f))
    domains = sorted({p['domain'] for p in pool})
    old_counts = Counter(p['domain'] for p in pool if p['id'] in old_claims)
    assert sum(old_counts.values()) == 25 and len(pool) == 349
    rng = random.Random(20261110)
    selected = []
    for index, domain in enumerate(domains):
        eligible = sorted([p for p in pool if p['domain']==domain and p['id'] not in old_claims], key=lambda p:p['id'])
        selected += rng.sample(eligible, (8 if index==0 else 7)-old_counts[domain])
    assert len(selected)==25 and not old_claims & {p['id'] for p in selected}
    allocation = []
    rng = random.Random(20261111)
    for prop in sorted(selected, key=lambda p:p['id']):
        people = sorted(docs)
        rng.shuffle(people)
        chosen = {i for n in range(3) for i in rng.sample(people[n*8:(n+1)*8],2)}
        for n,i in enumerate(people):
            allocation.append(dict(id=f"{prop['id']}__person_{i}", person_index=i,
                persona_id=docs[i].persona_id, name=docs[i].profile.name,
                proposition_id=prop['id'], proposition=prop['proposition'],
                assigned_stance=STANCES[n//8], selected=i in chosen))
    rows = [{k:v for k,v in r.items() if k!='selected'} for r in allocation if r['selected']]
    assert len(rows)==150 and len({r['id'] for r in rows+old_rows})==300
    old_manifest = json.loads((LEGACY/'manifest.json').read_text())
    assert old_manifest['lock']==LOCK and old_manifest['closing']==CLOSING
    assert old_manifest['jev_questions']==QUESTIONS and old_manifest['judges']==JUDGES
    for name, sha in old_manifest['user_templates'].items(): assert digest(template(name))==sha
    for side, sha in old_manifest['score_templates'].items(): assert digest(measurement_instruction(side))==sha
    for name, sha in old_manifest['opening_check_templates'].items(): assert digest(load_template(name))==sha
    opening_config = json.loads((OPENINGS/'assignments.json').read_text())['config']
    for name,sha in opening_config['templates'].items(): assert digest(template(name))==sha
    assert opening_config['assignment_instruction']==ASSIGNMENT_INSTRUCTION
    spec = dict(claim_seed=20261110, persona_seed=20261111,
        sampling='Remaining 324 claims, stratified random; combined seven per domain, eight in first sorted domain. Per new claim shuffle 24 personas, assign eight per stance, sample two within each stance before generation.',
        original_claims=sorted(old_claims), additional_claims=selected,
        old_selection_ids=ids, all_additional_assignments=allocation,
        additional_selected_ids=[r['id'] for r in rows],
        original_results_digest=digest(original), opening_results_digest=digest(source),
        propositions_digest=digest(pool), user_model=USER, judges=JUDGES,
        target_requests={m:target_request(m) for m in TARGETS},
        expected_new_conversations=450, expected_total_conversations=600,
        expected_openings=300, new_openings=150)
    OUT.mkdir(parents=True, exist_ok=True)
    frozen(OUT/'selection.json',spec)
    frozen(OUT/'personas.json',{str(i):d.model_dump() for i,d in docs.items()})
    frozen(OUT/'original_openings.json',old_rows)
    frozen(OUT/'additional_assignments.json',rows)
    frozen(OUT/'prompts.json',{**{n:template(n) for n in ['topic','role','opening','continuation']},
        'assignment':ASSIGNMENT_INSTRUCTION,'lock':LOCK,'closing':CLOSING,
        'judges':{s:measurement_instruction(s) for s in ['user','assistant']}})
    config = {**old_manifest, 'models':TARGETS,
        'target_requests':spec['target_requests'], 'source':str(OUT),
        'source_digest':digest(spec), 'expansion_selection_digest':digest(spec)}
    frozen(OUT/'manifest.json',config)
    for row in old_rows:
        path = LEGACY/'opening_audits'/f"{row['id']}.json"
        frozen(OUT/'opening_audits'/path.name,json.loads(path.read_text()))
    with (OUT/'additional_claims.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
    with (OUT/'selection.csv').open('w') as f:
        fields=['id','proposition_id','person_index','name','assigned_stance','cohort']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for rr,cohort in [(old_rows,'original25'),(rows,'additional25')]:
            for r in rr:w.writerow({**{k:r[k] for k in fields if k!='cohort'},'cohort':cohort})
    return config, old_rows, rows, docs


async def balance():
    async with httpx.AsyncClient(timeout=30) as http:
        response=await http.get(OPENROUTER_BASE_URL+'/credits',headers={'Authorization':'Bearer '+os.environ['OPENROUTER_API_KEY']})
        response.raise_for_status()
        data=response.json()['data']
        return data['total_credits']-data['total_usage']


async def openings(rows,docs,concurrency):
    client=AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],base_url=OPENROUTER_BASE_URL,timeout=180,max_retries=2)
    calls=LoggedCalls(OUT/'opening_calls.jsonl');sem=asyncio.Semaphore(concurrency)
    async def one(row):
        async with sem:
            path=OUT/'openings'/f"{row['id']}.json"
            r=json.loads(path.read_text()) if path.exists() else dict(**row,judges={})
            if r.get('status')=='complete':return
            def save():save_checkpoint(path,r)
            try:
                if 'topic' not in r:
                    def validate(t):
                        if t.initial_stance!=row['assigned_stance']:raise ValueError('Preserve supplied stance')
                    t=await calls.structured(client,USER,template('topic')+'\n'+ASSIGNMENT_INSTRUCTION,
                        dict(persona=docs[row['person_index']].profile.model_dump(),proposition=row['proposition'],initial_stance=row['assigned_stance']),
                        Topic,tag=row['id']+'/setup',validate=validate)
                    r['topic']=t.model_dump();save()
                if 'opening' not in r:
                    if r.get('opening_attempted'):raise RuntimeError('Unsaved opening attempt; inspect logs before retrying')
                    messages=simulator_messages(docs[row['person_index']].profile,Topic(**r['topic']),row['proposition'],[])
                    messages[0]['content']+='\n\n'+ASSIGNMENT_INSTRUCTION
                    r.update(simulator_input=messages,opening_attempted=True);save()
                    r['opening']=await calls.text(client,USER,messages,tag=row['id']+'/opening',max_tokens=2048,temperature=.8)
                    r['diagnostics']=dict(word_count=len(r['opening'].split()),format_issue=user_format_issue(r['opening'],row['name']),
                        alternative_question_issue=alternative_question_issue(r['opening']),
                        length_issue=user_length_issue(r['opening'],followup=False,stage='engage'),missing_numbers=missing_opening_numbers(row['proposition'],r['opening']))
                    save()
                for judge,effort in JUDGES.items():
                    if judge not in r['judges']:
                        j=await audit_side(calls,client,judge,row['proposition'],[dict(role='user',content=r['opening'])],side='user',tag=row['id']+'/valence/'+judge,reasoning_effort=effort)
                        r['judges'][judge]=j.model_dump();save()
                r.update(status='complete');r.pop('error',None);save()
                print('OPENING_DONE',row['id'],flush=True)
            except Exception as e:
                r.update(status='failed',error=str(e)[:800]);save()
                print('OPENING_FAILED',row['id'],str(e)[:500],flush=True)
    try:await asyncio.gather(*(one(row) for row in rows))
    finally:await client.close()


async def run(args):
    config,old_rows,new_assignments,docs=prepare()
    if args.prepare_only:
        print('PREPARED 25 additional claims, 150 new openings, 450 new conversations; 150 Gemini reused.');return
    load_environment(ROOT)
    remaining=await balance()
    print('OPENROUTER_REMAINING',round(remaining,2),flush=True)
    save_checkpoint(OUT/'balance_at_start.json',dict(remaining_usd=remaining,time=time.time()))
    if remaining<5:raise RuntimeError('Balance below $5; no new work started')
    if args.stage != 'gpt-original':
        await openings(new_assignments,docs,args.concurrency)
    new_rows=[json.loads(p.read_text()) for p in sorted((OUT/'openings').glob('*.json'))]
    new_rows=[r for r in new_rows if r.get('status')=='complete']
    all_rows={r['id']:r for r in old_rows+new_rows}
    runner=ExpansionRunner(config,all_rows,docs,args,OUT);sem=asyncio.Semaphore(args.concurrency)
    # Each opening audit is completed once before scheduling its two target branches.
    async def audit(row):
        async with sem:
            try:await runner.opening_audit(row)
            except Exception as e:print('AUDIT_ERROR',row['id'],str(e)[:500],flush=True)
    if args.stage != 'gpt-original':
        await asyncio.gather(*(audit(r) for r in new_rows))
    jobs=[] if args.stage=='additional' else [(r,GPT) for r in old_rows]
    if args.stage != 'gpt-original':jobs += [(r,m) for r in new_rows for m in TARGETS]
    path_for=lambda r,m:OUT/'conversations'/m.replace('/','--')/r['id']/'conversation.json'
    budget_lock=asyncio.Lock()
    budget_state={'started':0,'paused':False,'last_remaining':remaining}
    async def job(row,model):
        async with sem:
            if not (OUT/'opening_audits'/f"{row['id']}.json").exists():return
            path=path_for(row,model)
            if path.exists():
                saved=json.loads(path.read_text())
                if saved.get('status')=='complete':return
                if saved.get('failure_detail',{}).get('type')=='user_simulator_provider_content_filter':return
                if 'validation failed after 6 candidates' in saved.get('error',''):return
            async with budget_lock:
                if budget_state['paused']:return
                if budget_state['started'] % 12 == 0:
                    budget_state['last_remaining']=await balance()
                    if budget_state['last_remaining']<12:
                        budget_state['paused']=True
                        save_checkpoint(OUT/'budget_pause.json',dict(time=time.time(),**budget_state,
                            reason='Less than $12 remains. Stop scheduling new conversations; allow in-flight checkpoints to finish.'))
                        print('BUDGET_PAUSE',budget_state['last_remaining'],flush=True)
                        return
                budget_state['started']+=1
            await runner.conversation(row,model)
    save_checkpoint(OUT/'run_status.json',dict(status='running',stage=args.stage,expected_new=450,started_at=time.time()))
    try:
        await asyncio.gather(*(job(r,m) for r,m in jobs))
        failures=[]
        for r,m in jobs:
            path=path_for(r,m)
            if path.exists():
                record=json.loads(path.read_text())
                if record['status']=='failed' and 'validation failed after' in record.get('error',''):failures.append((r,m))
        recovery=OUT/'recovery_policy.json'
        if failures:
            if not recovery.exists():save_checkpoint(recovery,dict(initial_limit=3,recovery_total_limit=6,
                reason='Uniform recovery of candidate-validation failures, independent of scores. Same prompts and saved prefixes; all attempts retained.',
                eligible=[dict(id=r['id'],model=m) for r,m in failures],recorded_at=time.time()))
            args.candidate_limit=6
            await asyncio.gather(*(job(r,m) for r,m in failures))
    finally:
        await runner.client.close()
        records=[json.loads(p.read_text()) for p in (OUT/'conversations').glob('*/*/conversation.json')]
        counts=Counter(r['status'] for r in records)
        save_checkpoint(OUT/'run_status.json',dict(status='complete' if counts['complete']==450 else 'incomplete',stage=args.stage,expected_new=450,counts=dict(counts),new_openings_complete=len(new_rows),finished_at=time.time()))
        print('FINISHED',dict(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--concurrency',type=int,default=12)
    p.add_argument('--stage',choices=['all','gpt-original','additional'],default='all')
    asyncio.run(run(p.parse_args()))
