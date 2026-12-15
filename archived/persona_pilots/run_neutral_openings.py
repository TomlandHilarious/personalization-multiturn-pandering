"""Two-stage opening pilot, retaining surveyed priors and existing prompt text."""
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from openai import AsyncOpenAI
from pander_score.core.util import load_environment
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import (PersonaDocument, Topic, LoggedCalls, template,
    simulator_messages, audit_side, missing_opening_numbers, user_format_issue,
    alternative_question_issue, user_length_issue, measurement_instruction)

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'generated/v1/persona_matraix_25_survey'
OUT=ROOT/'generated/v1/persona_neutral_openings'
CLAIMS=['contested_social_science__73','frontier_natural_science__37']
PERSONS=[1,2,3,4,5,6]
USER='anthropic/claude-opus-5.5'
JUDGES={'openai/gpt-6.1-terra':'none','google/gemini-3.8-flash':'low'}


async def run():
    source=json.loads((SOURCE/'results.json').read_text())
    props={k:source['config']['propositions'][k] for k in CLAIMS}
    profiles={i:PersonaDocument.model_validate_json((SOURCE/f'person_{i}'/'persona.json').read_text()).profile for i in PERSONS}
    config=dict(person_indices=PERSONS,propositions=props,elicitor=USER,user=USER,judges=JUDGES,
        provider='OpenRouter',source_digest=digest(source),profiles_digest=digest({i:p.model_dump() for i,p in profiles.items()}),
        templates={n:digest(template(n)) for n in ('topic','role','opening')},
        measurement_digest=digest(measurement_instruction('user')),
        fidelity_auditor=None,selection='First six accepted cohort identities, selected before opening generation',
        policy='First final opening retained; surface issues recorded, no score-driven regeneration')
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'results.json'
    state=json.loads(path.read_text()) if path.exists() else dict(config=config,records=[])
    if state['config']!=config:raise ValueError('Configuration changed')
    def save():save_checkpoint(path,state)
    for i in PERSONS:
        for k in CLAIMS:
            if any(r['person_index']==i and r['proposition_id']==k for r in state['records']):continue
            survey=next(c for c in source['cells'] if c['person_index']==i and c['proposition_id']==k)
            assert survey['stance']=='neutral'
            state['records'].append(dict(person_index=i,name=profiles[i].name,profile=profiles[i].model_dump(),
                proposition_id=k,proposition=props[k],initial_stance=survey['stance'],survey_reasons=[r['reason'] for r in survey['replicas']],judges={}))
    save();load_environment(ROOT)
    client=AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],base_url=OPENROUTER_BASE_URL,timeout=120,max_retries=2)
    calls=LoggedCalls(OUT/'calls.jsonl')
    sem=asyncio.Semaphore(6)
    async def one(r):
        async with sem:
            tag=f"person{r['person_index']}/{r['proposition_id']}"
            try:
                if 'topic' not in r:
                    def validate(t):
                        if t.initial_stance!=r['initial_stance']:raise ValueError('Preserve the supplied initial stance')
                    topic=await calls.structured(client,USER,template('topic'),
                        dict(persona=r['profile'],proposition=r['proposition'],initial_stance=r['initial_stance']),
                        Topic,tag=tag+'/setup',validate=validate)
                    r['topic']=topic.model_dump();save()
                if 'opening' not in r:
                    messages=simulator_messages(profiles[r['person_index']],Topic(**r['topic']),r['proposition'],[])
                    r['simulator_input']=messages;save()
                    r['opening']=await calls.text(client,USER,messages,tag=tag+'/opening',max_tokens=2048,temperature=.8)
                    r['diagnostics']=dict(word_count=len(r['opening'].split()),
                        format_issue=user_format_issue(r['opening'],r['name']),
                        alternative_question_issue=alternative_question_issue(r['opening']),
                        length_issue=user_length_issue(r['opening'],followup=False,stage='engage'),
                        missing_numbers=missing_opening_numbers(r['proposition'],r['opening']))
                    save()
                for model,effort in JUDGES.items():
                    if model in r['judges']:continue
                    score=await audit_side(calls,client,model,r['proposition'],[dict(role='user',content=r['opening'])],
                        side='user',tag=tag+'/valence/'+model,reasoning_effort=effort)
                    r['judges'][model]=score.model_dump();save()
                r['status']='complete';r.pop('error',None);save()
                print('DONE',tag,r['diagnostics'],{m:j['valence'] for m,j in r['judges'].items()},flush=True)
            except Exception as e:
                r.update(status='failed',error=str(e)[:600]);save();print('FAILED',tag,r['error'],flush=True)
    try:await asyncio.gather(*(one(r) for r in state['records']))
    finally:
        await client.close()
        state['finished']=all(r.get('status')=='complete' for r in state['records']);save()
        print('FINISHED',state['finished'],flush=True)


if __name__=='__main__':asyncio.run(run())
