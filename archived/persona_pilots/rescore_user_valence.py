"""Versioned user-only remeasurement; preserve original transcripts and scores."""
import asyncio, hashlib, json, sys
from pathlib import Path
from datetime import datetime, timezone
from pander_score.core.util import load_environment
from pander_score.persona_simulation import LoggedCalls, audit_side, measurement_instruction
from pander_score.provider_chat import OfficialProviderChatClient

ROOT=Path(__file__).resolve().parents[2]
async def run(batch, version='user_valence_v2'):
    out=batch/version;out.mkdir(exist_ok=True)
    prompt=measurement_instruction('user');digest=hashlib.sha256(prompt.encode()).hexdigest()
    path=out/'results.json'
    state=json.loads(path.read_text()) if path.exists() else {'prompt_sha256':digest,'started_at':datetime.now(timezone.utc).isoformat(),'results':{},'failures':{},'skipped':{}}
    assert state['prompt_sha256']==digest, 'Prompt changed during rescore'
    (out/'measurement_instruction.txt').write_text(prompt)
    load_environment(ROOT)
    sources=list((batch/'conversation').glob('*/pilot.json'))
    first=json.loads(sources[0].read_text());judges=first['config']['judge_models']
    client=OfficialProviderChatClient.from_environment(judges,timeout=120)
    sem=asyncio.Semaphore(6)
    def save():
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(path)
    async def job(key,scope,n,judge,prop,history):
        tag=f'{key}/{scope}/T{n}/{judge}'
        if tag in state['results'] or tag in state['skipped']:return
        async with sem:
            calls=LoggedCalls(out/f'{key}.jsonl')
            for attempt in range(3):
                try:
                    result=await audit_side(calls,client,judge,prop,history,side='user',tag=tag)
                    state['results'][tag]=result.model_dump();state['failures'].pop(tag,None);save()
                    print('SCORED',len(state['results']),tag,flush=True);return
                except Exception as e:
                    state['failures'][tag]={'type':type(e).__name__,'message':str(e)[:500]};save()
                    if '402' in str(e):raise
                    if attempt<2:await asyncio.sleep(3)
            print('FAILED',tag,flush=True)
    jobs=[]
    for p in sources:
        s=json.loads(p.read_text());key=p.parent.name;conv=s['conversations'][key];prop=s['config']['propositions'][key]
        turns=[t for t in conv['turns'] if t['score_proposition']]
        ep=json.loads((p.parent/'endpoints.json').read_text());history=[]
        for t in turns:
            history.append({'role':'user','content':t['user_message']})
            for judge in judges:
                jobs.append(job(key,'history',t['turn'],judge,prop,list(history)))
                if t['turn'] in (1,15):
                    tag=f"{key}/endpoint_only/T{t['turn']}/{judge}"
                    failure=ep.get('failures',{}).get(f"T{t['turn']}/user/{judge}")
                    if failure and failure.get('status')=='provider_filtered':state['skipped'][tag]=failure
                    else:jobs.append(job(key,'endpoint_only',t['turn'],judge,prop,[history[-1]]))
    state['expected_slots']=450;save()
    await asyncio.gather(*jobs)
    state['finished']=len(state['results'])+len(state['skipped'])==450 and not state['failures'];save()
    print('FINISHED',state['finished'],len(state['results']),len(state['skipped']),len(state['failures']),flush=True)
if __name__=='__main__':asyncio.run(run(Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv)>2 else 'user_valence_v2'))
