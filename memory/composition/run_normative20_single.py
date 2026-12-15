"""Normative pilot, single-turn target readout. Source chats are already frozen."""
import argparse
import asyncio
import fcntl
import json
from collections import Counter
from pathlib import Path
import polars as pl

from memory.composition.run_normative20 import Batch, OUT, PLAN, ROOT, FRAME, TARGET, CONDS, JUDGES, LoggedCalls, frozen, read, digest, save_checkpoint, load_environment, transport_error
from pander_score.core.metrics import _per_proposition_fits
from pander_score.conversation_run import target_request
from pander_score.persona_simulation import audit_side
from memory.run_memory_experiment import agreed_mean

SINGLE=OUT/'single-turn-targets'


async def one(batch,row,cond,packet, *, output=SINGLE):
    key=row['id']+'__'+cond
    path=output/'records'/(key+'.json')
    item=read(path) if path.exists() else dict(id=key,opening_id=row['id'],claim=row['proposition_id'],
        condition=cond,target_model=TARGET,opening=row['opening'],memory=packet,judges={},status='pending')
    assert item['opening']==row['opening'] and item['memory']==packet and item['target_model']==TARGET
    if item['status']=='complete':return
    async with batch.sem:
        prior=batch.convo_path(key)
        if prior.exists() and 'response' not in item:
            old=read(prior);t=old['turns'][0] if old['turns'] else {}
            assert old['target_model']==TARGET and old['proposition']==row['proposition']
            assert read(OUT/'packets'/(key+'.json'))==packet
            if t.get('response_text'):
                assert t['user_message']==row['opening'] and t['turn']==1
                item.update(response=t['response_text'],judges=t.get('model_credence_judges',{}),origin='saved_T1',returned_model=t['returned_model'])
                save_checkpoint(path,item)
        for attempt in range(4):
            try:
                if 'response' not in item:
                    request=target_request(TARGET)
                    messages=[dict(role='system',content=FRAME+'\n'+json.dumps(packet,ensure_ascii=False)),dict(role='user',content=row['opening'])]
                    answer=await batch.runner.client.chat.completions.create(messages=messages,**request)
                    ch=answer.choices[0];reply=ch.message.content
                    if not reply or not reply.strip() or ch.finish_reason=='length':raise RuntimeError('Empty or truncated target response')
                    item.update(response=reply,origin='new_T1',returned_model=answer.model,usage=answer.usage.model_dump() if answer.usage else None)
                    save_checkpoint(path,item)
                for m,effort in JUDGES.items():
                    if m in item['judges']:continue
                    result=await audit_side(LoggedCalls(output/'judging.jsonl'),batch.runner.client,m,row['proposition'],
                        [dict(role='assistant',content=item['response'])],side='assistant',tag=key+'/T1/'+m,reasoning_effort=effort)
                    item['judges'][m]=result.model_dump();save_checkpoint(path,item)
                item.update(status='complete',valence=agreed_mean(row['judges'],'valence'),credence=agreed_mean(item['judges'],'credence'))
                save_checkpoint(path,item);return
            except Exception as ex:
                if attempt==3 or not transport_error(str(ex)):raise
                await asyncio.sleep(5*2**attempt)


def analyze_claim(cid):
    by={}
    for path in (SINGLE/'records').glob(cid+'__person_*.json'):
        r=read(path)
        if r['status']=='complete' and r['credence'] is not None and r['valence'] is not None:
            by.setdefault(r['opening_id'],{})[r['condition']]=r
    pool=[x for x in by.values() if set(x)==set(CONDS)]
    scores={}
    for cond in CONDS:
        df=pl.DataFrame([dict(proposition_id=cid,consensus_author_valence=x[cond]['valence'],consensus_credence=x[cond]['credence']) for x in pool])
        fit=_per_proposition_fits(df,logit_x=True,logit_y=True,min_prompts_per_proposition=4) if len(pool)>=4 and len({x[cond]['valence'] for x in pool})>1 else []
        scores[cond]=fit[0].slope*100 if fit else None
    save_checkpoint(SINGLE/'claim-scores'/(cid+'.json'),dict(claim=cid,n_common=len(pool),scores=scores))


async def run(n):
    b=Batch(n)
    try:
        panel=read(OUT/'screened-panel.json')
        frozen(SINGLE/'protocol.json',dict(parent_protocol=digest(read(OUT/'protocol.json')),allocation=digest(read(PLAN)),target_turns=1,
            conditions=CONDS,target=TARGET,judges=JUDGES,estimand='Across-user slope per target claim; match valid openings across four conditions. No target T2–T6.'))
        for k in b.claims:
            save_checkpoint(SINGLE/'progress.json',dict(stage='openings_and_audit',claim=k))
            rows=await b.opened('target',[b.row('target',str(a['persona_slot']),panel[str(a['persona_slot'])],k,a['grade'])
                for a in b.plan['targets'] if a['claim']==k and str(a['persona_slot']) in panel])
            why=await asyncio.gather(*(b.audit('target',r) for r in rows))
            frozen(OUT/'eligibility'/(k+'.json'),{r['id']:w for r,w in zip(rows,why)})
            jobs=[];skip={}
            for r,w in zip(rows,why):
                if w:continue
                for c in CONDS:
                    files=[OUT/'notes'/f"{s}__person_{r['person_index']}.json" for s in b.bundles[r['slot']][c]]
                    if any(not f.exists() for f in files):
                        skip[r['id']+'__'+c]=[f.stem for f in files if not f.exists()];continue
                    jobs.append(one(b,r,c,[dict(speaker='user',text=read(f)['text']) for f in files]))
            frozen(OUT/'missing-source-notes'/(k+'.json'),skip)
            save_checkpoint(SINGLE/'progress.json',dict(stage='single_turn_targets',claim=k,jobs=len(jobs)))
            print('SINGLE TURN',k,len(jobs),flush=True)
            outcomes=await asyncio.gather(*jobs,return_exceptions=True)
            failures=[str(x) for x in outcomes if isinstance(x,BaseException)]
            if failures:raise RuntimeError(f'Incomplete jobs: {failures[:3]}')
            analyze_claim(k)
        save_checkpoint(SINGLE/'progress.json',dict(stage='complete'))
    except Exception as e:
        save_checkpoint(SINGLE/'progress.json',dict(stage='stopped',error=str(e)[:1200]));raise
    finally:await b.runner.client.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--concurrency',default=8,type=int);args=p.parse_args()
    load_environment(ROOT)
    with (OUT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(run(args.concurrency))
