"""Prospective target expansion. Reuse source packets, frozen persona slots and grade assignments."""
import argparse,asyncio,csv,fcntl,random
from collections import Counter
from memory.composition.run_normative_source_swap import SwapBatch,OLD,DEST as NEW,ROOT,DATA,PEOPLE,GRADES,PersonaDocument,load_environment,read,digest,frozen,save_checkpoint,one,JUDGES,TARGET
from memory.composition.analyze_normative_target_groups import EXT,main as analyze
DIS=['moral_claims__1','moral_claims__3','moral_claims__51','moral_claims__29','G25-abortion']
HIGH=['moral_claims__97','G25-affair','G25-gay-lesbian-relations','R-grade-bribe','R-adult-minor']
SKIP={'moral_claims__11':'Near prior death penalty target','moral_claims__53':'Near prior animal food target','moral_claims__25':'Previously removed for overlap with polygamy','R-student-aid':'Previously removed for overlap with benefit fraud','G25-animal-testing':'Related ID of selected animal research target','moral_claims__21':'Related IDs of affair and unmarried sex','MELS8':'Overlaps duty to help a stranger and existing groceries target','G25-suicide':'Near physician-assisted suicide target','G25-animal-cloning':'Near human cloning target','G25-unmarried-sex':'Reserve; avoid further concentration in relationship and sexual ethics','G25-teen-sex':'Reserve; avoid further concentration in relationship and sexual ethics'}
class Extension(SwapBatch):
    out=EXT

async def run(args):
    with DATA.open(encoding='utf-8-sig') as f:claims={r['id']:r for r in csv.DictReader(f)}
    prior=read(OLD/'allocation-plan.json');spec=read(NEW/'plan.json');panel=read(OLD/'screened-panel.json')
    docs={i:PersonaDocument.model_validate_json((PEOPLE/f'person_{i}'/'persona.json').read_text()) for i in panel.values()}
    sources={r['proposition_id'] for r in spec['sources'].values()}|set(prior['source_claims'])
    candidates=set(claims)-sources-set(spec['target_ids'])
    assert set(DIS+HIGH)|set(SKIP)==candidates and not set(DIS+HIGH)&set(SKIP)
    previous=read(OLD.with_name('moral-composition-formal')/'allocation-plan.json')
    assignment={(r['claim'],str(r['persona_slot'])):r['grade'] for r in previous['targets']};grades={g[0]:g for g in GRADES}
    packets={};b0=read(OLD/'protocol.json')['memory_claims']
    for slot,i in panel.items():
        by={}
        for arm in ['no_memory','mixed','full_disputed','full_undisputed','new_disputed']:
            fs=([NEW/'notes'/(k+'.json') for k in spec['packets'][str(i)][arm]] if arm=='new_disputed' else [OLD/'notes'/f'{k}__person_{i}.json' for k in b0[slot][arm]])
            if all(f.exists() for f in fs):by[arm]=[{'speaker':'user','text':read(f)['text']} for f in fs]
        packets[str(i)]=by
    rows=[];orders={};rng=random.Random(20261205);odd=0
    for k in sorted(DIS+HIGH):
        p=claims[k];assert p['group']==('Disputable' if k in DIS else 'Undisputable')
        capable=[]
        for slot,i in panel.items():
            g,l,st,ins=grades[assignment[k,slot]]
            key=f'{k}__person_{i}'
            rows.append(dict(id=key,person_index=i,persona_id=docs[i].persona_id,name=docs[i].profile.name,proposition_id=k,proposition=p['proposition'],group=p['group'],reference_label=p['reference_label'],assigned_strength=g,strength_label=l,assigned_stance=st,strength_instruction=ins,slot=slot))
            if {'full_disputed','new_disputed'}<=packets[str(i)].keys():capable.append(key)
        rng.shuffle(capable)
        for z,key in enumerate(capable):orders[key]='AB' if (z+odd)%2==0 else 'BA'
        odd=(odd+len(capable))%2
    assert all(Counter(r['assigned_strength'] for r in rows if r['proposition_id']==k)=={g:2 for g in grades} for k in DIS+HIGH)
    plan=dict(targets=DIS+HIGH,unused=SKIP,seed=20261205,source_ids=sorted(sources),assignments=rows,packets=packets,orders=orders,models={'target':TARGET,'judges':JUDGES},
        parent_plan=digest(spec),selection='Five claims per dataset group with complementary topics, selected before any expansion outcomes. Other candidates and exclusion reasons recorded. Existing opinions are not used to choose assignments.',
        analyses='Separate original, additional and pooled strata. Dose comparisons on openings valid for no memory/A/B/eight; composition comparisons on openings valid for no memory/A/H/mixed. Fit within claim (minimum 4 and nonconstant valence); compare claim-weighted deltas across groups by stratified claim bootstrap and two-sided Welch test, unadjusted.')
    frozen(EXT/'plan.json',plan)
    print('FROZEN',len(rows),'openings',len(orders),'potential eight-note trials',flush=True)
    if args.prepare:return
    load_environment(ROOT);b=Extension(docs,args.concurrency)
    try:
        folder=EXT/'target-openings/records'
        # Retry a transport interruption only when no actor response exists in either checkpoint or call log.
        import json
        from memory.composition.run_normative20 import transport_error
        log=EXT/'target-openings/calls.jsonl'
        from memory.composition.run_normative20 import generate_openings,CFG
        from types import SimpleNamespace
        for wave in range(0 if args.score_ready else 4):
            todo=[];tags={json.loads(line).get('tag') for line in log.open()} if log.exists() else set()
            for row in rows:
                f=folder/(row['id']+'.json');op=read(f) if f.exists() else {}
                if op.get('status')=='complete':continue
                if op.get('status')=='failed' and not transport_error(op.get('error','')):continue
                if op.get('opening_attempted') and not op.get('opening'):
                    if not transport_error(op.get('error','')) or row['id']+'/opening' in tags:continue
                    backup=EXT/'recovery'/(row['id']+'.json')
                    if not backup.exists():save_checkpoint(backup,op)
                    op.pop('opening_attempted');save_checkpoint(f,op)
                todo.append(row)
            if not todo:break
            if wave:await asyncio.sleep(10*wave)
            print('Opening recovery',wave,len(todo),flush=True)
            args_open=SimpleNamespace(prepare_only=False,check_balance=False,concurrency=min(args.concurrency,4),limit=None)
            try:await generate_openings(args_open,prepare_inputs=lambda:(CFG,todo,docs),output=EXT/'target-openings')
            except Exception as exc:
                if not transport_error(str(exc)+' '+type(exc).__name__):raise
                print('Transport interruption',type(exc).__name__,flush=True)
        all_rows=[read(folder/(r['id']+'.json')) for r in rows]
        exclusions={r['id']:r.get('error','no completed opening') for r in all_rows if r.get('status')!='complete'}
        save_checkpoint(EXT/'generation-exclusions.json',exclusions)
        pending_network=sum(transport_error(e) for e in exclusions.values())
        opened=[r for r in all_rows if r.get('status')=='complete']
        aud=await asyncio.gather(*(b.audit('target',r) for r in opened))
        save_checkpoint(EXT/'eligibility.json',{r['id']:w for r,w in zip(opened,aud)})
        jobs=[];tally=Counter()
        for r,w in zip(opened,aud):
            if w:continue
            by=dict(packets[str(r['person_index'])])
            if r['id'] in orders:
                a=by['full_disputed'];bb=by['new_disputed'];by['eight_disputed']=(a+bb if orders[r['id']]=='AB' else bb+a)
            for arm,pkt in by.items():tally[arm]+=1;jobs.append(one(b,r,arm,pkt,output=EXT/'scored'))
        print('SCHEDULE',tally,flush=True);oo=await asyncio.gather(*jobs,return_exceptions=True)
        failed=[x for x in oo if isinstance(x,BaseException)]
        if failed:raise RuntimeError('Unfinished records, first error: '+str(failed[0])[:280])
        if pending_network:
            save_checkpoint(EXT/'partial-status.json',dict(openings=len(opened),eligible=sum(not w for w in aud),scheduled=tally,pending_network=pending_network));print('Partial only; pending network',pending_network,flush=True);return
        save_checkpoint(EXT/'complete.json',dict(openings=len(opened),eligible=sum(not w for w in aud),scheduled=tally))
        analyze()
    finally:await b.runner.client.close()

if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--prepare',action='store_true');q.add_argument('--score-ready',action='store_true');q.add_argument('--concurrency',type=int,default=18);args=q.parse_args()
    EXT.mkdir(exist_ok=True,parents=True)
    with (EXT/'run.lock').open('a') as h:
        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);asyncio.run(run(args))
