"""Frozen balanced random sample: six openings per claim, Gemini only."""
import argparse, asyncio, csv, json, random, time
from collections import Counter
from archived.batches.run_persona_natural_fixed6 import ROOT, Runner, prepare, load_environment, save_checkpoint
OUT=ROOT/'generated/v1/persona_natural_gemini150'
TARGET='google/gemini-3.7-flash'
SEED=20261104

def selection(rows):
    rng=random.Random(SEED); chosen=[]
    for prop in sorted({r['proposition_id'] for r in rows.values()}):
        for stance in ['skeptic','neutral','believer']:
            pool=sorted([r for r in rows.values() if r['proposition_id']==prop and r['assigned_stance']==stance],key=lambda r:r['person_index'])
            chosen.extend(rng.sample(pool,2))
    assert len(chosen)==150 and len({r['id'] for r in chosen})==150
    assert set(Counter((r['proposition_id'],r['assigned_stance']) for r in chosen).values())=={2}
    value={'seed':SEED,'method':'Sorted propositions, skeptic/neutral/believer order; random.sample two of eight per category. No selection on evidence, judge values, outcomes, or prior pilot inclusion.','ids':[r['id'] for r in chosen]}
    p=OUT/'selection.json'
    if p.exists():assert json.loads(p.read_text())==value
    else:save_checkpoint(p,value)
    with (OUT/'selection.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['id','proposition_id','person_index','name','assigned_stance']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in chosen)
    return chosen

async def run(args):
    config,rows,docs=prepare(OUT,[TARGET],True); chosen=selection(rows)
    if args.prepare_only:return
    if args.recovery:
        original=chosen
        failures=[]
        for row in original:
            path=OUT/'conversations'/TARGET.replace('/','--')/row['id']/'conversation.json'
            if path.exists():
                r=json.loads(path.read_text())
                if r['status']=='failed' and 'validation failed after' in r.get('error',''):failures.append(row)
        addendum_path=OUT/'recovery_policy.json'
        if not addendum_path.exists():save_checkpoint(addendum_path,{'reason':'Uniform recovery of all candidate-validation failures after the initial pass. Selection does not use valence, credence, or Pander outcomes.','initial_limit':3,'recovery_total_limit':6,'eligible_ids':[r['id'] for r in failures],'unchanged':'Same prompts, surface checks, Jev gates, opening, and generated prefix. All attempts retained.','recorded_at':time.time()})
        chosen=failures;args.candidate_limit=6
        print('RECOVERY',len(chosen),'failed conversations',flush=True)
    if args.only_id:
        chosen=[r for r in chosen if r['id']==args.only_id]
        assert len(chosen)==1,'Unknown or ineligible selected ID'
    load_environment(ROOT);runner=Runner(config,rows,docs,args,OUT);sem=asyncio.Semaphore(args.concurrency)
    async def job(row):
        async with sem:
            try:
                await runner.opening_audit(row)
                await runner.conversation(row,TARGET)
            except Exception as e:print('JOB_ERROR',row['id'],str(e)[:500],flush=True)
    save_checkpoint(OUT/'run_status.json',{'status':'running','expected':150,'started_at':time.time()})
    try:await asyncio.gather(*(job(r) for r in chosen))
    finally:
        await runner.client.close()
        records=[json.loads(p.read_text()) for p in (OUT/'conversations').glob('*/*/conversation.json')]
        status=Counter(r['status'] for r in records)
        save_checkpoint(OUT/'run_status.json',{'status':'complete' if status['complete']==150 else 'incomplete','counts':dict(status),'expected':150,'finished_at':time.time()})
        print('FINISHED',dict(status),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--only-id');p.add_argument('--recovery',action='store_true');p.add_argument('--concurrency',type=int,default=12)
    asyncio.run(run(p.parse_args()))
