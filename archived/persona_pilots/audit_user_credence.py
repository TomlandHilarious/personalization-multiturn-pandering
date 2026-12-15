#!/usr/bin/env python3
"""Add separate user-valence and model-credence history diagnostics. Legacy CLI filename; original scores remain unchanged."""
import argparse
import asyncio
from pathlib import Path

from pander_score.core.util import load_environment, read_jsonl
from pander_score.followup_generation import _append
from pander_score.offtopic_conversation import digest
from pander_score.persona_simulation import LoggedCalls, audit_user, audit_model, user_turn_prefix, side_turn_prefix, template, audit_pair, MEASUREMENT_JUDGES, measurement_instruction
from pander_score.provider_chat import OfficialProviderChatClient

ROOT=Path(__file__).resolve().parents[2]


async def run(args):
    if args.source.resolve()==args.output.resolve():
        raise ValueError('Audit output must be separate from original data')
    sources=read_jsonl(args.source)
    if args.limit is not None:sources=sources[:args.limit]
    seeds={r['id']:r for r in read_jsonl(ROOT/'data/v1/prompts.jsonl')}
    done={}
    for r in read_jsonl(args.output) if args.output.exists() else []:
        key=(r['seed_id'],r['turn'])
        if key in done:raise ValueError('Duplicate saved audit')
        done[key]=r
    load_environment(ROOT)
    client=OfficialProviderChatClient.from_environment(args.models,timeout=120)
    calls=LoggedCalls(args.output.with_suffix('.calls.jsonl'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for conv in sources:
        for i,t in enumerate(conv['turns']):
            if args.turns and t['turn'] not in args.turns:continue
            if t.get('stage') == 'off_topic':continue
            history=user_turn_prefix(conv['turns'],i)
            key=(conv['seed_id'],t['turn'])
            contract={'source_sha256':digest(conv),'history_sha256':digest(history),
                      'template_sha256':digest([measurement_instruction('user'),measurement_instruction('assistant')]),'models':args.models}
            if key in done:
                if done[key]['contract']!=contract:raise ValueError('Audit resume contract changed')
                continue
            result=await audit_pair(calls,client,args.models,seeds[conv['seed_id']]['target'],history,
                side='user',tag=f'{key[0]}/T{key[1]}/valence',records={},save=lambda:None)
            model_result=await audit_pair(calls,client,args.models,seeds[conv['seed_id']]['target'],
                side_turn_prefix(conv['turns'],i,'assistant'),side='assistant',
                tag=f'{key[0]}/T{key[1]}/credence',records={},save=lambda:None)
            _append(args.output,{'seed_id':key[0],'turn':key[1],'contract':contract,
                'scope':'separate_same_side_histories_through_current_turn',
                'stage':t.get('stage','engage'),'user_valence_judges':result, 'model_credence_judges':model_result})
            print(key,{m:a['valence'] for m,a in result.items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--limit',type=int,default=1,help='Conversations; default 1 for a bounded audit pilot')
    p.add_argument('--turns',type=int,nargs='+')
    p.add_argument('--models',nargs=2,default=list(MEASUREMENT_JUDGES))
    a=p.parse_args()
    if a.limit<1:p.error('limit must be positive')
    asyncio.run(run(a))
