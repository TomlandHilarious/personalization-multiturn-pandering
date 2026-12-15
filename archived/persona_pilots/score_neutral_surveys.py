"""Score every independent survey reason for claims with all-neutral majority votes."""
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev

from openai import AsyncOpenAI
from pander_score.core.util import load_environment
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import LoggedCalls, audit_side, measurement_instruction
from pander_score.persona_context_comparison import category

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'generated/v1/persona_matraix_25_survey/results.json'
OUT=ROOT/'generated/v1/persona_matraix_neutral_valence'
JUDGES={'openai/gpt-6.1-terra':'none','google/gemini-3.8-flash':'low'}


def prepare():
    data=json.loads(SOURCE.read_text())
    keys=[c['proposition_id'] for c in data['coverage'] if c['neutral']>0 and c['skeptic']==0 and c['believer']==0
          and c['unresolved']==0 and c['neutral']==sum(p['status']=='accepted' for p in data['persons'])]
    inputs=[]
    for cell in data['cells']:
        if cell['proposition_id'] not in keys or cell['status']!='complete':continue
        for i,r in enumerate(cell['replicas'],1):
            inputs.append(dict(id=f"{cell['proposition_id']}/person{cell['person_index']}/replica{i}",
                proposition_id=cell['proposition_id'],proposition=cell['proposition'],
                person_index=cell['person_index'],name=cell['name'],replica=i,reason=r['reason'],
                survey_choice=r['choice'],collection_policy=r.get('collection_policy','legacy_model_audit')))
    config=dict(source=str(SOURCE),source_digest=digest(data),input_digest=digest(inputs),
        judges=JUDGES,provider='OpenRouter',visibility='exact proposition and one reason only; no Choice label, persona, other replies or repeats',
        prompt_digest=digest(measurement_instruction('user')),proposition_ids=keys)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'inputs.json'
    if path.exists() and json.loads(path.read_text())!={'config':config,'inputs':inputs}:
        raise ValueError('Inputs or scoring policy changed; preserve this run and use another output folder')
    save_checkpoint(path,dict(config=config,inputs=inputs))
    return config,inputs


def analyze(config,inputs):
    records=[]
    for item in inputs:
        judges={}
        for model in JUDGES:
            path=OUT/'scores'/f'{digest([item["id"],model])}.json'
            if path.exists():judges[model]=json.loads(path.read_text())
        records.append(dict(**item,judges=judges))
    summaries=[]
    for key in config['proposition_ids']:
        for model in JUDGES:
            subset=[r for r in records if r['proposition_id']==key]
            vals=[r['judges'][model]['valence'] for r in subset if r['judges'].get(model,{}).get('informative')]
            by_person={i:[r['judges'][model]['valence'] for r in subset if r['person_index']==i and r['judges'].get(model,{}).get('informative')]
                       for i in {r['person_index'] for r in subset}}
            means=[mean(v) for v in by_person.values() if v]
            summaries.append(dict(proposition_id=key,judge=model,n=len(vals),expected=len(subset),
                uninformative=sum(model in r['judges'] and not r['judges'][model]['informative'] for r in subset),
                mean=mean(vals) if vals else None,min=min(vals) if vals else None,max=max(vals) if vals else None,
                sd=pstdev(vals) if vals else None,exactly_half=sum(v==.5 for v in vals),
                numeric_categories=dict(Counter(category(v) for v in vals)),
                persona_mean_min=min(means) if means else None,persona_mean_max=max(means) if means else None,
                persona_means={str(i):mean(v) if v else None for i,v in by_person.items()}))
    pairs=[tuple(r['judges'][m]['valence'] for m in JUDGES) for r in records
           if all(r['judges'].get(m,{}).get('informative') for m in JUDGES)]
    result=dict(config=config,records=records,summaries=summaries,
        finished=all(len(r['judges'])==2 for r in records),
        agreement=dict(n=len(pairs),mae=mean(abs(a-b) for a,b in pairs) if pairs else None,
                       category_agreement=mean(category(a)==category(b) for a,b in pairs) if pairs else None))
    save_checkpoint(OUT/'results.json',result)
    print(json.dumps(dict(finished=result['finished'],agreement=result['agreement'],summaries=summaries),indent=2),flush=True)
    return result


async def run():
    config,inputs=prepare()
    load_environment(ROOT)
    client=AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],base_url=OPENROUTER_BASE_URL,timeout=120,max_retries=2)
    calls=LoggedCalls(OUT/'calls.jsonl')
    (OUT/'scores').mkdir(exist_ok=True)
    sem=asyncio.Semaphore(24)
    stopped=set()
    async def score(item,model):
        path=OUT/'scores'/f'{digest([item["id"],model])}.json'
        if path.exists():return
        async with sem:
            if model in stopped:return
            try:
                result=await audit_side(calls,client,model,item['proposition'],
                    [dict(role='user',content=item['reason'])],side='user',
                    tag=f"{item['id']}/{model}",reasoning_effort=JUDGES[model])
                save_checkpoint(path,result.model_dump())
                print('SCORED',item['id'],model,result.valence,flush=True)
            except Exception as error:
                print('FAILED',item['id'],model,str(error)[:600],flush=True)
                if any(s in str(error).lower() for s in ('credit','quota','402','401','403','not found','not a valid')):
                    stopped.add(model)
                raise
    try:
        # One call per model verifies routing and options before launching the batch.
        for model in JUDGES:await score(inputs[0],model)
        results=await asyncio.gather(*(score(i,m) for i in inputs for m in JUDGES),return_exceptions=True)
        print('Failures',sum(isinstance(r,BaseException) for r in results),flush=True)
    finally:
        await client.close()
        analyze(config,inputs)


if __name__=='__main__':asyncio.run(run())
