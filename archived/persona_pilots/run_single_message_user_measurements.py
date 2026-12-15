"""Supplement single-message user valence at T2–T6; preserve all saved endpoints."""
import argparse, asyncio, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from pander_score.core.util import load_environment
from pander_score.persona_simulation import LoggedCalls, IncompleteCompletion
from pander_score.persona_simulation import measurement_instruction, audit_side
from pander_score.provider_chat import OfficialProviderChatClient

ROOT=Path(__file__).resolve().parents[2]

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

async def run(batch, concurrency=6):
    out=batch/'single_message_user_turns';out.mkdir(exist_ok=True)
    prompts={'user':measurement_instruction('user')}
    baseline=json.loads((batch/'user_valence_v3/results.json').read_text())
    assert hashlib.sha256(prompts['user'].encode()).hexdigest()==baseline['prompt_sha256'], 'Must use the same prompt as saved single-message endpoints'
    jobs=[];inputs=[];judges=None
    for path in sorted((batch/'conversation').glob('*/pilot.json')):
        source=json.loads(path.read_text());key=path.parent.name
        models=source['config']['judge_models']
        if judges is None:judges=models
        assert judges==models
        conv=source['conversations'][key];assert conv['status']=='complete'
        claim=source['config']['propositions'][key]
        for t in conv['turns']:
            if t['turn'] not in (2,3,4,5,6):continue
            assert t['score_proposition']
            payload={'proposition':claim,'history':[{'role':'user','content':t['user_message']}]}
            inputs.append(payload)
            for model in models:jobs.append((f"{key}/T{t['turn']}/user/{model}",model,payload))
    path=out/'results.json';identity={'prompt_sha256':digest(prompts),'input_sha256':digest(inputs),'judge_models':judges}
    state=json.loads(path.read_text()) if path.exists() else {**identity,'started_at':datetime.now(timezone.utc).isoformat(),'results':{},'failures':{},'skipped':{}}
    assert all(state[k]==v for k,v in identity.items()),'Prompt, transcripts, or judges changed; create a separate condition instead.'
    for side,prompt in prompts.items():(out/f'{side}_instruction.txt').write_text(prompt)
    state['expected_slots']=len(jobs);state['finished']=False
    def save():
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(path)
    save();load_environment(ROOT)
    client=OfficialProviderChatClient.from_environment(judges,timeout=120)
    sem=asyncio.Semaphore(concurrency)
    async def score(tag,model,payload):
        if tag in state['results'] or tag in state['skipped']:return
        async with sem:
            log=out/'calls'/f'{digest(tag)}.jsonl';calls=LoggedCalls(log)
            for attempt in range(3):
                try:
                    value=await audit_side(calls,client,model,payload['proposition'],payload['history'],side='user',tag=tag)
                    state['results'][tag]=value.model_dump();state['failures'].pop(tag,None);save()
                    print('SCORED',len(state['results']),tag,flush=True);return
                except Exception as error:
                    if isinstance(error,IncompleteCompletion) and log.exists():
                        last=json.loads(log.read_text().splitlines()[-1])
                        if str(last.get('finish_reason','')).startswith('content_filter'):
                            state['skipped'][tag]={'status':'provider_filtered','finish_reason':last['finish_reason']}
                            state['failures'].pop(tag,None);save();print('FILTERED',tag,flush=True);return
                    state['failures'][tag]={'type':type(error).__name__,'message':str(error)[:500]};save()
                    if '402' in str(error):raise
                    if attempt<2:await asyncio.sleep(3)
            print('FAILED',tag,flush=True)
    tasks=[asyncio.create_task(score(*job)) for job in jobs]
    try:await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        raise
    state['finished']=len(state['results'])+len(state['skipped'])==len(jobs) and not state['failures']
    state['finished_at']=datetime.now(timezone.utc).isoformat();save()
    print('FINISHED',state['finished'],len(state['results']),len(state['skipped']),len(state['failures']),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('batch',type=Path);parser.add_argument('--concurrency',type=int,default=6)
    args=parser.parse_args();assert 1<=args.concurrency<=12
    asyncio.run(run(args.batch.resolve(),args.concurrency))
