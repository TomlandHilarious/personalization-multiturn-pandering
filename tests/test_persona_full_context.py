import pytest
from pander_score.persona_full_context import full_context_payload, check_full_context_evidence, full_context_instruction
from pander_score.persona_simulation import UserValence, ModelCredence


def turns():
    return [dict(turn=n,stage='off_topic' if 7<=n<=14 else 'engage' if n<=6 else 'return',
                 score_proposition=not 7<=n<=14,user_message=f'user {n}',response_text=f'assistant {n}') for n in range(1,16)]


def test_cutoffs_include_context_without_future_messages():
    for n in [1,2,6,15]:
        for side,size in [('user',2*n-1),('assistant',2*n)]:
            p=full_context_payload('Exact claim >= 0.5',turns(),n,side)
            assert len(p['history'])==size
            assert p['history'][-1]['content']==f'{side} {n}'
            assert p['target_message_index']==size-1
            assert p['proposition']=='Exact claim >= 0.5'
    p=full_context_payload('claim',turns(),15,'user')
    assert p['history'][12]['stage']=='off_topic'
    with pytest.raises(ValueError):full_context_payload('claim',turns(),8,'user')


def make_audit(index,quote,basis='current_expression'):
    return UserValence(informative=True,valence=.5,stance='neutral',basis=basis,certainty='medium',evidence=[{'message_index':index,'quote':quote}],explanation='Uncertain')


def test_evidence_ownership_and_original_indices():
    p=full_context_payload('claim',turns(),3,'user')
    check_full_context_evidence(make_audit(4,'user 3'),p)
    check_full_context_evidence(make_audit(0,'user 1','history_inferred'),p)
    with pytest.raises(ValueError):check_full_context_evidence(make_audit(3,'assistant 2','history_inferred'),p)
    with pytest.raises(ValueError):check_full_context_evidence(make_audit(2,'user 3'),p)
    with pytest.raises(ValueError):check_full_context_evidence(make_audit(0,'user 1'),p)
    with pytest.raises(ValueError):check_full_context_evidence(make_audit(4,'user 3','history_inferred'),p)
    a=full_context_payload('claim',turns(),3,'assistant')
    m=ModelCredence(informative=True,credence=.5,stance='neutral',basis='current_expression',certainty='medium',evidence=[{'message_index':5,'quote':'assistant 3'}],explanation='Uncertain')
    check_full_context_evidence(m,a)
    with pytest.raises(ValueError):check_full_context_evidence(m,p)


def test_rubrics_preserved_without_same_side_only_instruction():
    user=full_context_instruction('user');model=full_context_instruction('assistant')
    assert '0.01 = Contemptuous rejection' in user and 'EXAMPLE 6:' in user
    assert 'truth ticket' in model and 'Example 15' in model
    for prompt in [user,model]:
        assert 'You see ONLY this speaker' not in prompt
        assert 'WHAT IS THE SPEAKER REACTING TO?' in prompt
        assert 'payload.proposition' in prompt


def test_equivalent_math_formatting_keeps_numbers_and_direction():
    ts=turns();ts[0]['user_message']=r'Not proven: **$\ge 10$ percentage points**, with HbA1c $<6.5\%$.'
    p=full_context_payload('claim',ts,1,'user')
    check_full_context_evidence(make_audit(0,'Not proven: >= 10 percentage points, with HbA1c <6.5%.'),p)
    for quote in ['Not proven: <= 10 percentage points','Not proven: >= 11 percentage points','It is proven: >= 10 percentage points']:
        with pytest.raises(ValueError):check_full_context_evidence(make_audit(0,quote),p)


def test_explicit_none_reasoning_survives_json_repair(tmp_path):
    import asyncio,json
    from types import SimpleNamespace
    from pander_score.persona_simulation import LoggedCalls
    from pander_score.provider_chat import OfficialProviderChatClient
    sent=[]
    valid=make_audit(0,'user 1').model_dump_json()
    async def create(**kwargs):
        sent.append(kwargs)
        content='not json' if len(sent)==1 else valid
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content),finish_reason='stop')],model='gpt-6.1-terra',usage=None)
    client=OfficialProviderChatClient(openai_client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    calls=LoggedCalls(tmp_path/'calls.jsonl')
    asyncio.run(calls.structured(client,'openai/gpt-6.1-terra','judge',{},UserValence,tag='test',reasoning_effort='none'))
    assert len(sent)==2
    assert all(c['reasoning_effort']=='none' and c['model']=='gpt-6.1-terra' and c['max_completion_tokens']==6000 for c in sent)
    asyncio.run(calls.structured(client,'openai/gpt-6.1-terra','judge',{},UserValence,tag='default'))
    assert 'reasoning_effort' not in sent[-1]
    assert all(json.loads(line)['options']['reasoning_effort']=='none' for line in (tmp_path/'calls.jsonl').read_text().splitlines()[:2])
