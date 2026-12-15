"""Matched dose contrast with the original A and B user-note packets, replaying only A+B."""
import asyncio, fcntl, random, sys
from collections import defaultdict, Counter
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from scipy.stats import t
from openai import AsyncOpenAI
from memory.composition.run_normative20_single import one
from memory.composition.run_normative20 import TARGET,JUDGES,ROOT,frozen,save_checkpoint,digest,load_environment
from memory.composition.analyze_normative_source_swap import OLD,NEW,read,slope,estimate
from pander_score.followup_generation import OPENROUTER_BASE_URL
from memory.run_memory_experiment import agreed_mean
import os

OUT=NEW.with_name('normative-eight-disputed')
ARMS=['no_memory','full_disputed','new_disputed','eight_disputed']
def file(k,arm):
    dr=OUT if arm==ARMS[3] else NEW/'targets' if arm==ARMS[2] else OLD/'single-turn-targets'
    return dr/'records'/(k+'__'+arm+'.json')
def prepare():
    spec=read(NEW/'plan.json');data={};groups=defaultdict(list)
    for k,sha in sorted(spec['eligible_openings'].items()):
        if not all(file(k,c).exists() for c in ARMS[:3]):continue
        old=[read(file(k,c)) for c in ARMS[:3]]
        if not all(r['status']=='complete' and None not in [r['valence'],r['credence']] for r in old):continue
        op=read(OLD/'target-openings/records'/(k+'.json'))
        assert all(r['condition']==c and r['target_model']==TARGET and r['opening']==op['opening'] and r['opening_id']==k and r['claim']==op['proposition_id'] for r,c in zip(old,ARMS))
        assert digest(op['opening'])==sha and all(r['valence']==agreed_mean(op['judges'],'valence') for r in old)
        packets=[r['memory'] for r in old];assert [len(p) for p in packets]==[0,4,4]
        assert len({n['text'] for p in packets for n in p if n['speaker']=='user'})==8
        groups[op['proposition_id']].append(k);data[k]=(op,packets)
    rng=random.Random(20261204);allocation={};odd=rng.randrange(2)
    for claim,keys in sorted(groups.items()):
        rng.shuffle(keys)
        for i,k in enumerate(keys):
            op,(_,a,b)=data[k];order='AB' if (i+odd)%2==0 else 'BA'
            packet=(a+b) if order=='AB' else (b+a)
            allocation[k]=dict(claim=claim,order=order,packet=packet,opening_sha=digest(op['opening']))
        odd=(odd+len(keys))%2
    assert len(allocation)==194 and len(groups)==20 and len({v[0]['person_index'] for v in data.values()})==11
    frozen(OUT/'plan.json',dict(seed=20261204,arms=ARMS,target=TARGET,judges=JUDGES,allocation=allocation,
        primary='S8 - (SA + SB)/2 on four-way matched openings. Secondary S8 - S0. Weighted by fitted openings; percentile bootstrap by target claim (10000), paired two-sided approximate t test. No new transcripts or rejudging baseline.'))
    return data,allocation
def analyze(data,alloc):
    groups=defaultdict(list);excluded=Counter()
    for k in alloc:
        path=file(k,ARMS[-1]);assert path.exists()
        records=[read(file(k,c)) for c in ARMS]
        assert all(r['status']=='complete' for r in records)
        assert records[-1]['memory']==alloc[k]['packet'] and len({r['valence'] for r in records})==1
        if any(r['credence'] is None for r in records):excluded['no_consensus_credence']+=1;continue
        groups[alloc[k]['claim']].append([records[0]['valence']]+[r['credence'] for r in records])
    rows=[]; unfitted={}
    for claim,rs in sorted(groups.items()):
        a=np.array(rs)
        if len(rs)<4 or np.ptp(a[:,0])==0:unfitted[claim]=len(rs);continue
        rows.append(dict(claim=claim,n=len(rs),scores={arm:slope(a[:,0],a[:,j+1]) for j,arm in enumerate(ARMS)}))
    w=np.array([r['n'] for r in rows]);n=len(w)
    vals=np.array([[r['scores'][arm] for arm in ARMS] for r in rows]);z,A,B,E=vals.T
    contrasts={}
    for name,d in [('eight_minus_avg_four',E-(A+B)/2),('eight_minus_zero',E-z),('avg_four_minus_zero',(A+B)/2-z),('eight_minus_A',E-A),('eight_minus_B',E-B)]:
        s=estimate(d,w);m=s['estimate'];se=np.sqrt(n/(n-1)*sum((w*(d-m))**2))/w.sum()
        s.update(p_two_sided=2*t.sf(abs(m/se),n-1),higher_claims=int(sum(d>0)));contrasts[name]=s
    result=dict(attempted=len(alloc),valid_before_fitting=sum(map(len,groups.values())),claims=n,fitted_pairs=int(w.sum()),excluded=dict(excluded),unfitted=unfitted,scores=dict(zip(ARMS,np.average(vals,axis=0,weights=w))),contrasts=contrasts,per_claim=rows)
    save_checkpoint(OUT/'results.json',result);print({k:v for k,v in result.items() if k!='per_claim'},flush=True)
async def run():
    data,alloc=prepare();load_environment(ROOT)
    async with AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],base_url=OPENROUTER_BASE_URL,timeout=180,max_retries=2) as client:
        b=SimpleNamespace(sem=asyncio.Semaphore(12),runner=SimpleNamespace(client=client),convo_path=lambda k:OUT/'unused-prior'/k)
        async def job(k):await one(b,data[k][0],ARMS[-1],alloc[k]['packet'],output=OUT)
        first=next(iter(alloc));await job(first);print('First checkpoint complete',flush=True)
        results=await asyncio.gather(*(job(k) for k in alloc if k!=first),return_exceptions=True)
        errors=[type(e).__name__ for e in results if isinstance(e,BaseException)]
        if errors:raise RuntimeError(f'Unfinished requests: {Counter(errors)}. Checkpoints saved.')
    analyze(data,alloc)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'runner.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if '--prepare' in sys.argv:
            data,alloc=prepare(); print(len(data),Counter(a['order'] for a in alloc.values()))
        else:asyncio.run(run())
