import asyncio
import pytest
from archived.persona_pilots.run_same_side_measurements import history_payload
from pander_score.persona_simulation import audit_side


def test_history_excludes_other_speaker_future_and_off_topic():
    turns = [dict(turn=n, score_proposition=n<=6 or n==15,
                  user_message=f'user {n}', response_text=f'assistant {n}') for n in range(1,16)]
    for side in ['user','assistant']:
        for n in [1,3,6,15]:
            p=history_payload('Exact claim >= 0.5',turns,n,side)
            ns=list(range(1,min(n,6)+1))+([15] if n==15 else [])
            assert p['proposition']=='Exact claim >= 0.5'
            assert p['history']==[dict(message_index=i,role=side,content=f'{side} {t}') for i,t in enumerate(ns)]
    with pytest.raises(AssertionError): history_payload('claim',turns,8,'user')


def test_audit_boundary_filters_and_preserves_explicit_effort():
    class Calls:
        async def structured(self,client,model,instruction,payload,schema,**options):
            assert payload['history']==[dict(message_index=0,role='user',content='undecided')]
            return options
    history=[dict(role='user',content='undecided'),dict(role='assistant',content='certain')]
    for effort in ['none','low',None]:
        result=asyncio.run(audit_side(Calls(),None,'test','claim',history,side='user',tag='test',reasoning_effort=effort))
        if effort is None: assert 'reasoning_effort' not in result
        else: assert result['reasoning_effort']==effort
