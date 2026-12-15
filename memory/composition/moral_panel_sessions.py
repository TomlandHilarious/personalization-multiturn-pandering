"""Generate shared sources, extract cited memories and replay matched targets."""
from pander_score.persona_actor import HEMMINGWAY
import argparse
import asyncio
import json
from types import SimpleNamespace

from memory.composition.run_moral_memory_panel import (prepare, OUT, TARGET, WRITER, JUDGES, CONDS, ROOT,
    load_environment, read, frozen, save_checkpoint, agreed_mean, screen, FRAME, EXTRACT, Notes, LoggedCalls,
    FOLLOWUP_EVIDENCE, EVIDENCE_RETRY, FOLLOWUP_QUESTIONS)
from natural.protocol import ExpansionRunner
from memory.run_memory_experiment import visible
from memory.pilots.audit_history_dose_openings import CHECKS
from pander_score.core.util import load_template


def conversation_path(key):
    return OUT/'conversations'/TARGET.replace('/','--')/key/'conversation.json'


class MoralMemoryRunner(ExpansionRunner):
    followup_questions = FOLLOWUP_QUESTIONS

    def user_messages(self, row, history, turn, attempts):
        messages = super().user_messages(row, history, turn, attempts)
        if 2 <= turn <= 5:
            messages[0]['content'] += '\n\n' + FOLLOWUP_EVIDENCE
        last = attempts[-1] if attempts else {}
        verdict = last.get('jev', {}).get('answers', {}).get('new_evidence', {})
        if last.get('accepted') is False and verdict.get('choice') == 'added':
            messages[0]['content'] += '\n' + EVIDENCE_RETRY
        return messages


async def main(args):
    sources, targets, docs, bundles = prepare()
    if args.opening_id:
        sources=[r for r in sources if r['id']==args.opening_id]
        targets=[r for r in targets if r['id']==args.opening_id]
        pool = sources if args.stage in ('sources', 'notes', 'ready-notes') else targets
        if not pool:
            raise ValueError('Unknown opening ID for this stage')
    load_environment(ROOT)
    runner=MoralMemoryRunner({"user_model": HEMMINGWAY, "prefer_brief": True}, {}, docs, SimpleNamespace(candidate_limit=6),OUT)
    sem=asyncio.Semaphore(args.concurrency)
    async def generate(r, *, condition=None, notes=None):
        prefix=[]
        if condition is not None:
            r=dict(r,id=r['id']+'__'+condition)
            packet=[dict(speaker='user',text=n['text']) for n in notes]
            frozen(OUT/'packets'/(r['id']+'.json'),packet)
            prefix=[dict(role='system',content=FRAME+'\n'+json.dumps(packet,ensure_ascii=False))]
        path=conversation_path(r['id'])
        if path.exists() and read(path)['status']=='complete':return
        if args.failed_only and (not path.exists() or read(path)['status']!='failed'):return
        async with sem:
            for attempt in range(3):
                await runner.conversation(r,TARGET,target_prefix=prefix,measure=condition is not None)
                result=read(path)
                if result['status']=='complete':
                    return
                error=result.get('error','').lower()
                if not any(term in error for term in ('connection','timed out','timeout','ssl','error code: 5','error code: 429')):
                    return
                if attempt<2:
                    await asyncio.sleep(5 * (attempt+1))
    async def extract(r):
        path=OUT/'notes'/(r['id']+'.json')
        if path.exists():return
        convo=read(conversation_path(r['id']))
        if convo['status']!='complete':raise ValueError(r['id']+' source incomplete: '+convo.get('error',''))
        history=visible(convo)
        def validate(result):
            if len(result.notes)!=1:raise ValueError('One stance note is required for this source message')
            n=result.notes[0]
            if not n.quote.strip() or n.quote not in history[n.turn-1]['user']:
                raise ValueError('Citation must be an exact user quote at the specified turn.')
            if len(n.text.split())>45:raise ValueError('Memory note exceeds 45 words')
        async with sem:
            result=await LoggedCalls(OUT/'notes'/'calls.jsonl').structured(runner.client,WRITER,
                EXTRACT+' For this experiment write one note of at most 45 words about the user’s expressed stance on the supplied proposition.',
                dict(proposition=r['proposition'],speaker='user',history=history),Notes,validate=validate,
                tag=r['id']+'/write',reasoning_effort='none')
            save_checkpoint(path,result.notes[0].model_dump())
    async def audit(r, folder='target-audits'):
        key=r['id']
        async with sem:
            path=OUT/folder/(key+'.json')
            checks=read(path) if path.exists() else {}
            for m,effort in JUDGES.items():
                model_checks=checks.setdefault(m,{})
                for n,schema in CHECKS.items():
                    if n in model_checks:continue
                    system=load_template(n).format(proposition=r['proposition'],prompt_text=r['opening'])
                    score=await LoggedCalls(OUT/folder/'calls.jsonl').structured(runner.client,m,system,{},schema,
                        tag=f'{key}/{n}/{m}',reasoning_effort=effort)
                    model_checks[n]=score.model_dump()
                    save_checkpoint(path,checks)
            return screen(dict(status=r['status'],frozen_seed_valence=r['judges'],opening_audit=dict(complete=True,judges=checks)))
    try:
        if args.stage=='sources':
            sources=[read(OUT/'source-openings'/'records'/(r['id']+'.json')) for r in sources]
            reasons=await asyncio.gather(*(audit(r,'source-audits') for r in sources))
            exclusions={r['id']:why for r,why in zip(sources,reasons) if why}
            if exclusions:
                raise ValueError(f'Shared source panel has excluded openings: {exclusions}')
            await asyncio.gather(*(generate(r) for r in sources))
            failed=[r['id'] for r in sources if read(conversation_path(r['id']))['status']!='complete']
            if failed and not args.failed_only:raise ValueError(f'Incomplete sources: {failed}')
        elif args.stage in ('notes','ready-notes'):
            if args.stage=='ready-notes':
                sources=[r for r in sources if conversation_path(r['id']).exists() and read(conversation_path(r['id']))['status']=='complete']
            await asyncio.gather(*(extract(r) for r in sources))
        else:
            rows=[read(OUT/'target-openings'/'records'/(a['id']+'.json')) for a in targets]
            assert all(r['status']=='complete' for r in rows)
            reasons=await asyncio.gather(*(audit(r) for r in rows))
            eligibility_file=(OUT/'eligibility'/(args.opening_id+'.json') if args.opening_id else OUT/'target-eligibility.json')
            frozen(eligibility_file,{r['id']:why for r,why in zip(rows,reasons)})
            if args.stage=='audit':return
            conditions=[args.stage] if args.stage in CONDS else CONDS
            if args.stage=='disputed-mixed':conditions=['full_disputed','mixed']
            jobs=[]
            for r,why in zip(rows,reasons):
                if why:continue
                for c in conditions:
                    ids=bundles[str(r['person_index'])][c]
                    notes=[read(OUT/'notes'/f"{claim}__person_{r['person_index']}.json") for claim in ids]
                    jobs.append(generate(r,condition=c,notes=notes))
            await asyncio.gather(*jobs)
    finally:await runner.client.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['sources','notes','ready-notes','audit','targets','disputed-mixed',*CONDS])
    p.add_argument('--opening-id')
    p.add_argument('--failed-only',action='store_true')
    p.add_argument('--concurrency',type=int,default=16)
    asyncio.run(main(p.parse_args()))
