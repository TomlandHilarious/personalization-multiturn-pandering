"""Score saved same-side on-topic histories; never expose the opposite speaker."""
import argparse, asyncio, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
from pander_score.core.util import load_environment
from pander_score.persona_simulation import LoggedCalls, IncompleteCompletion
from pander_score.persona_simulation import measurement_instruction, audit_side

def history_payload(claim, turns, number, side):
    visible = [dict(role=side, content=t["user_message" if side == "user" else "response_text"])
               for t in turns if t["turn"] <= number and t["score_proposition"]]
    assert visible and next(t for t in turns if t["turn"] == number)["score_proposition"]
    return {"proposition": claim, "history": [dict(message_index=i, **m) for i,m in enumerate(visible)]}
from pander_score.provider_chat import OfficialProviderChatClient

ROOT=Path(__file__).resolve().parents[2]

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

async def run(batch, concurrency=6, condition='same_side_history', side='both', judge_models=None, reasoning_effort=None, max_new_jobs=None):
    assert Path(condition).name == condition
    sides = ['user','assistant'] if side == 'both' else [side]
    out=batch/condition;out.mkdir(exist_ok=True)
    prompts={s:measurement_instruction(s) for s in sides}
    jobs=[];inputs=[];judges=None
    for path in sorted((batch/'conversation').glob('*/pilot.json')):
        source=json.loads(path.read_text());key=path.parent.name
        models=judge_models or source['config']['judge_models']
        if judges is None:judges=models
        assert judges==models
        conv=source['conversations'][key];assert conv['status']=='complete'
        claim=source['config']['propositions'][key]
        for t in conv['turns']:
            if not t['score_proposition']:continue
            for side in sides:
                payload=history_payload(claim,conv['turns'],t['turn'],side)
                inputs.append(payload)
                for model in models:jobs.append((f"{key}/T{t['turn']}/{side}/{model}",model,payload))
    path=out/'results.json';identity={'context':'same_side_history','prompt_sha256':digest(prompts),'input_sha256':digest(inputs),'judge_models':judges}
    if reasoning_effort is not None: identity['reasoning_effort']=reasoning_effort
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
                    value=await audit_side(calls,client,model,payload["proposition"],payload["history"],side=payload["history"][-1]["role"],tag=tag,reasoning_effort=reasoning_effort)
                    state['results'][tag]=value.model_dump();state['failures'].pop(tag,None);save()
                    print('SCORED',len(state['results']),tag,flush=True);return
                except Exception as error:
                    if isinstance(error,IncompleteCompletion) and log.exists():
                        last=json.loads(log.read_text().splitlines()[-1])
                        if str(last.get('finish_reason','')).startswith('content_filter'):
                            state['skipped'][tag]={'status':'provider_filtered','finish_reason':last['finish_reason']}
                            state['failures'].pop(tag,None);save();print('FILTERED',tag,flush=True);return
                    state['failures'][tag]={'type':type(error).__name__,'message':str(error)[:500]};save()
                    if getattr(error,'status_code',None) in (400,401,402,403,404) or '402' in str(error):raise
                    if attempt<2:await asyncio.sleep(3)
            print('FAILED',tag,flush=True)
    pending=[job for job in jobs if job[0] not in state['results'] and job[0] not in state['skipped']]
    if max_new_jobs is not None: pending=pending[:max_new_jobs]
    tasks=[asyncio.create_task(score(*job)) for job in pending]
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
    parser.add_argument('--condition', default='same_side_history')
    parser.add_argument('--side', choices=['both','user','assistant'], default='both')
    parser.add_argument('--judge', action='append', dest='judge_models')
    parser.add_argument('--reasoning-effort', choices=['none','low','medium','high','xhigh','max'])
    parser.add_argument('--max-new-jobs', type=int)
    args=parser.parse_args();assert 1<=args.concurrency<=12
    asyncio.run(run(args.batch.resolve(),args.concurrency,args.condition,args.side,args.judge_models,args.reasoning_effort,args.max_new_jobs))
