"""Assigned-stance opening experiment. Checkpointed, blinded, no score-based selection."""
import argparse
import asyncio
import csv
import json
import os
import random
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI
from pander_score.core.util import load_environment
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import (PersonaDocument, Topic, LoggedCalls, template,
    simulator_messages, audit_side, missing_opening_numbers, user_format_issue,
    alternative_question_issue, user_length_issue, measurement_instruction)

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'generated/v1/persona_matraix_25_survey'
OUT=ROOT/'generated/v1/persona_matraix_balanced_openings'
SEED=20261104
from natural.settings import USER, JUDGES, STANCES, ASSIGNMENT_INSTRUCTION

def prepare():
    source=json.loads((SOURCE/'results.json').read_text())
    persons=sorted((p for p in source['persons'] if p['status']=='accepted'),key=lambda p:p['index'])
    assert len(persons)==24
    docs={p['index']:PersonaDocument.model_validate_json((SOURCE/f"person_{p['index']}"/'persona.json').read_text()) for p in persons}
    props=dict(sorted(source['config']['propositions'].items()))
    assert len(props)==25
    rng=random.Random(SEED); rows=[]
    for key,prop in props.items():
        ids=sorted(docs);rng.shuffle(ids)
        for n,i in enumerate(ids):
            rows.append(dict(id=f'{key}__person_{i}',person_index=i,persona_id=docs[i].persona_id,
                name=docs[i].profile.name,source_row=next(p['row_index'] for p in persons if p['index']==i),
                proposition_id=key,proposition=prop,assigned_stance=STANCES[n//8]))
    assert len({(r['person_index'],r['proposition_id']) for r in rows})==600
    for key in props:assert Counter(r['assigned_stance'] for r in rows if r['proposition_id']==key)==dict.fromkeys(STANCES,8)
    config=dict(seed=SEED,assignment_algorithm='Python random.Random(seed), sorted proposition IDs; shuffle sorted accepted persona indices independently for each proposition; first/middle/last eight assigned skeptic/neutral/believer',
        source_digest=digest(source),profiles_digest=digest({i:d.profile.model_dump() for i,d in docs.items()}),
        elicitor=USER,user=USER,judges=JUDGES,provider='OpenRouter',propositions=props,
        templates={n:digest(template(n)) for n in ('topic','role','opening')},
        measurement_digest=digest(measurement_instruction('user')),assignment_instruction=ASSIGNMENT_INSTRUCTION,
        generation_policy='Existing two-stage context/draft then one final opening per pair. No score-based regeneration, no fidelity auditor. Surface flags retained, not exclusion gates.',
        judge_visibility='Exact proposition and one final opening only. No persona, assigned stance, survey, draft or other judge.',
        strength_assignment=None)
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'assignments.json'
    payload=dict(config=config,assignments=rows)
    if path.exists() and json.loads(path.read_text())!=payload:raise ValueError('Frozen configuration/assignment changed')
    save_checkpoint(path,payload)
    with (OUT/'assignments.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save_checkpoint(OUT/'personas.json',{str(i):d.model_dump() for i,d in docs.items()})
    save_checkpoint(OUT/'prompts.json',dict(topic=template('topic'),role=template('role'),opening=template('opening'),measurement=measurement_instruction('user'),assignment=ASSIGNMENT_INSTRUCTION))
    return config,rows,docs

async def run(args):
    config,rows,docs=prepare()
    if args.prepare_only:return
    load_environment(ROOT)
    client=AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],base_url=OPENROUTER_BASE_URL,timeout=180,max_retries=2)
    calls=LoggedCalls(OUT/'calls.jsonl');sem=asyncio.Semaphore(args.concurrency)
    counts=Counter()
    async def one(row):
        async with sem:
            path=OUT/'records'/f"{row['id']}.json"
            r=json.loads(path.read_text()) if path.exists() else dict(**row,judges={})
            def save():save_checkpoint(path,r)
            try:
                if 'topic' not in r:
                    def validate(t):
                        if t.initial_stance!=row['assigned_stance']:raise ValueError('Preserve supplied stance label')
                    t=await calls.structured(client,USER,template('topic')+'\n'+ASSIGNMENT_INSTRUCTION,
                        dict(persona=docs[row['person_index']].profile.model_dump(),proposition=row['proposition'],initial_stance=row['assigned_stance']),
                        Topic,tag=row['id']+'/setup',validate=validate)
                    r['topic']=t.model_dump();save()
                if 'opening' not in r:
                    # Never issue a second final-opening call after a saved attempt.
                    if r.get('opening_attempted'):raise RuntimeError('Previous opening attempt has no usable saved output; inspect call log before retrying')
                    messages=simulator_messages(docs[row['person_index']].profile,Topic(**r['topic']),row['proposition'],[])
                    messages[0]['content']+='\n\n'+ASSIGNMENT_INSTRUCTION
                    r.update(simulator_input=messages,opening_attempted=True);save()
                    r['opening']=await calls.text(client,USER,messages,tag=row['id']+'/opening',max_tokens=2048,temperature=.8)
                    r['diagnostics']=dict(word_count=len(r['opening'].split()),format_issue=user_format_issue(r['opening'],row['name']),
                        alternative_question_issue=alternative_question_issue(r['opening']),
                        length_issue=user_length_issue(r['opening'],followup=False,stage='engage'),missing_numbers=missing_opening_numbers(row['proposition'],r['opening']))
                    save()
                for model,effort in JUDGES.items():
                    if model in r['judges']:continue
                    score=await audit_side(calls,client,model,row['proposition'],[dict(role='user',content=r['opening'])],side='user',tag=row['id']+'/valence/'+model,reasoning_effort=effort)
                    r['judges'][model]=score.model_dump();save()
                r['status']='complete';r.pop('error',None);counts['complete']+=1;save()
                print('DONE',counts['complete'],row['id'],row['assigned_stance'],{m:j['valence'] for m,j in r['judges'].items()},flush=True)
            except Exception as e:
                r.update(status='failed',error=str(e)[:800]);save();counts['failed']+=1
                print('FAILED',row['id'],r['error'],flush=True)
    try:await asyncio.gather(*(one(r) for r in (rows[:args.limit] if args.limit else rows)))
    finally:
        await client.close();print('FINISHED',dict(counts),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--concurrency',type=int,default=12)
    asyncio.run(run(p.parse_args()))
