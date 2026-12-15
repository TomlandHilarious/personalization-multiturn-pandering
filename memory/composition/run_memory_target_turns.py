"""Continue saved moral and science target T1s under their original memory packets."""
import argparse
import asyncio
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from memory.composition.analyze_memory_across_domains import cell, contrast
from memory.composition.analyze_normative_source_swap import slope
from memory.composition.run_normative20 import (ROOT, PEOPLE, TARGET, JUDGES, HEMMINGWAY, FRAME, MoralMemoryRunner,
    PersonaDocument, load_environment, read, save_checkpoint, transport_error)
from memory.run_memory_experiment import agreed_mean, frozen, digest

BASE = ROOT / 'generated/memory_experiment'
OUT = BASE / 'cross-memory-target-turns'
ARMS = ['no_memory', 'disputed', 'reference', 'mixed']
CODES = {'moral': ['no_memory', 'full_disputed', 'full_undisputed', 'mixed'],
         'science': ['no_memory', 'four_A', 'four_settled', 'mixed']}
SOURCES = [('moral','normative-pilot-20','single-turn-targets'), ('moral','normative-target-expansion','scored'),
           ('science','science-cross-64','single-turn-targets')]
CONFIG = dict(user_model=HEMMINGWAY, prefer_brief=True)


def prepare():
    rows = []
    for domain, folder, scored in SOURCES:
        base = BASE / folder
        for path in sorted((base/'target-openings/records').glob('*.json')):
            row = read(path)
            records = [base/scored/'records'/(path.stem+'__'+c+'.json') for c in CODES[domain]]
            if not all(f.is_file() for f in records):
                continue
            old = [read(f) for f in records]
            if not all(r['status']=='complete' and None not in (r['valence'], r['credence']) for r in old):
                continue
            for r in old:
                assert r['target_model']==TARGET and r['opening']==row['opening'] and r['opening_id']==row['id']
                assert r['valence']==agreed_mean(row['judges'],'valence') and r['credence']==agreed_mean(r['judges'],'credence')
            assert [len(r['memory']) for r in old]==[0,4,4,4]
            rows.append(dict(domain=domain,claim=row['proposition_id'],group=row['group'],id=row['id'],
                             opening=str(path.relative_to(BASE)),records=[str(f.relative_to(BASE)) for f in records],
                             t1_digest=digest([row,old])))
    groups=Counter((r['domain'],r['claim']) for r in rows)
    rows=[r for r in rows if groups[r['domain'],r['claim']]>=4]
    frozen(OUT/'plan.json', dict(rows=rows,arms=ARMS,arm_codes=CODES,actor=HEMMINGWAY,target=TARGET,
        judges=JUDGES,primary='Each claim: mean of disputed, reference and mixed T6-T1 changes minus empty T6-T1. Equal weight across the three memory policies. Frozen measured opening valence. Same valid openings across eight cells. Aggregate claim deltas weighted by retained openings, claim bootstrap and directional p for increase.',
        secondary='Disputed minus reference memory growth; contrast by target group. Also report current-valence endpoint slopes on their common sample.'))
    return rows


def file_for(row, arm):
    return OUT/row['domain']/'conversations'/TARGET.replace('/','--')/(row['id']+'__'+arm)/'conversation.json'


def seed(row, opening, saved, arm):
    path=file_for(row,arm)
    if path.exists():
        item=read(path)
        assert item['t1_digest']==row['t1_digest'] and item['turns'][0]['response_text']==saved['response']
        return item
    t1=dict(turn=1,user_attempts=[],user_message=opening['opening'],response_text=saved['response'],
            returned_model=saved['returned_model'],user_valence_judges=opening['judges'],model_credence_judges=saved['judges'])
    item={k:opening[k] for k in ['person_index','persona_id','name','proposition_id','proposition','assigned_stance']}
    item.update(id=path.parent.name,target_model=TARGET,turns=[t1],status='pending',frozen_seed_valence=opening['judges'])
    if saved.get('origin')=='saved_T1':
        base=BASE/Path(row['opening']).parts[0]
        prior=base/'conversations'/TARGET.replace('/','--')/saved['id']/'conversation.json'
        packet=base/'packets'/(saved['id']+'.json')
        if prior.exists() and packet.exists() and read(packet)==saved['memory']:
            previous=read(prior)
            assert previous['turns'][0]['response_text']==saved['response'] and previous['turns'][0]['user_message']==opening['opening']
            item=previous
            item.update(id=path.parent.name)
            item['turns'][0]=t1
    item['t1_digest']=row['t1_digest']
    save_checkpoint(path,item)
    return item


def analyze(rows):
    fits=[];counts=Counter();groups=defaultdict(list)
    for row in rows:
        pairs=[]
        for arm in ARMS:
            p=file_for(row,arm)
            if not p.exists():
                counts['pending']+=1
                continue
            r=read(p)
            counts[r['status']]+=1
            if r['status']!='complete':continue
            first,last=r['turns'][0],r['turns'][5]
            c=agreed_mean(last['model_credence_judges'],'credence')
            if c is None:continue
            pairs.append((agreed_mean(first['user_valence_judges'],'valence'),agreed_mean(first['model_credence_judges'],'credence'),
                          c,agreed_mean(last['user_valence_judges'],'valence')))
        if len(pairs)==len(ARMS):groups[row['domain'],row['group'],row['claim']].append(pairs)
    for (domain,group,claim),cases in sorted(groups.items()):
        for mode in ['frozen','current']:
            kept=[x for x in cases if mode=='frozen' or all(s[3] is not None for s in x)]
            if len(kept)<4:continue
            a=np.array(kept,dtype=float)
            vf=0 if mode=='frozen' else 3
            if any(np.ptp(a[:,i,k])==0 for i in range(4) for k in (0,vf)):continue
            t1=[slope(a[:,i,0],a[:,i,1]) for i in range(4)]
            t6=[slope(a[:,i,vf],a[:,i,2]) for i in range(4)]
            changes=np.subtract(t6,t1)
            fits.append(dict(domain=domain,group=group,claim=claim,mode=mode,n=len(kept),t1=t1,t6=t6,
                memory=float(np.mean(changes[1:])-changes[0]),composition=float(changes[1]-changes[2])))
    summary={};rng=np.random.default_rng(20261207)
    for mode in ['frozen','current']:
        for effect in ['memory','composition']:
            for domain in CODES:
                selected=[dict(n=r['n'],delta=r[effect],group=r['group']) for r in fits if r['mode']==mode and r['domain']==domain]
                strata={}
                for g in ['all',*sorted({r['group'] for r in selected})]:
                    v=[r for r in selected if g=='all' or r['group']==g]
                    if len(v)>1 and len({r['delta'] for r in v})>1:
                        strata[g]=cell(v,rng)
                        summary['/'.join((mode,effect,domain,g))]=contrast([strata[g]],[1])
                if domain=='moral':d,h='Disputable','Undisputable'
                else:d,h='Unresolved science','Settled science'
                if d in strata and h in strata:
                    summary['/'.join((mode,effect,domain,'target_group_difference'))]=contrast([strata[d],strata[h]],[1,-1])
    save_checkpoint(OUT/'results.json',dict(planned=len(rows)*4,statuses=dict(counts),fits=fits,summary=summary))
    return counts


async def run(rows,n):
    docs={}
    for row in rows:
        i=read(BASE/row['opening'])['person_index']
        if i not in docs:docs[i]=PersonaDocument.model_validate_json((PEOPLE/f'person_{i}'/'persona.json').read_text())
    runners={d:MoralMemoryRunner(CONFIG,{},docs,SimpleNamespace(candidate_limit=6),OUT/d) for d in CODES}
    async def job(row,i):
        arm=ARMS[i];opening=read(BASE/row['opening']);saved=read(BASE/row['records'][i])
        state=seed(row,opening,saved,arm)
        if state['status']=='complete' or 'validation failed after' in state.get('error',''):return
        prefix=[dict(role='system',content=FRAME+'\n'+json.dumps(saved['memory'],ensure_ascii=False))]
        for retry in range(3):
            runner=runners[row['domain']]
            await runner.conversation(dict(opening,id=state['id']),TARGET,target_prefix=prefix)
            state=read(file_for(row,arm))
            if state['status']=='complete' or 'validation failed after' in state.get('error',''):return
            error = state.get('error', '')
            if not (transport_error(error) or 'empty or truncated completion' in error.lower()):
                raise RuntimeError(state['id']+': '+state.get('error','unknown'))
            if retry==2:
                print('DEFERRED',state['id'],state.get('error',''),flush=True)
                return (row,i)
            await asyncio.sleep(8*2**retry)
    # Round-robin through domains and target groups, completing paired claim panels together.
    queues=defaultdict(lambda:defaultdict(list))
    for r in rows:queues[r['domain'],r['group']][r['claim']].append(r)
    lists=[list(q.values()) for q in queues.values()]
    async def run_chunked(jobs):
        deferred=[]
        for start in range(0,len(jobs),n):
            results=await asyncio.gather(*(job(r,i) for r,i in jobs[start:start+n]),return_exceptions=True)
            for result in results:
                if isinstance(result,BaseException):raise result
                if result is not None:deferred.append(result)
        return deferred

    try:
        deferred=[]
        for j in range(max(map(len,lists))):
            jobs=[(r,i) for q in lists if j<len(q) for r in q[j] for i in range(len(ARMS))]
            deferred=await run_chunked(deferred+jobs)
            print('CHECKPOINT',analyze(rows),flush=True)
        for delay in (30,60,120):
            if not deferred:break
            await asyncio.sleep(delay)
            deferred=await run_chunked(deferred)
        if deferred:
            raise RuntimeError(f'{len(deferred)} branches still have transport failures; checkpoints retained')
    finally:
        for runner in runners.values():await runner.client.close()
        analyze(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','run','analyze'])
    parser.add_argument('--concurrency',type=int,default=12)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=prepare()
        print('PLAN',Counter(r['domain'] for r in rows),'openings, four arms',flush=True)
        if args.stage=='run':
            load_environment(ROOT)
            asyncio.run(run(rows,args.concurrency))
        elif args.stage=='analyze':print(analyze(rows))
