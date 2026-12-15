import asyncio
import copy
import json

import pytest
from pander_score import offtopic_branches as b
from test_offtopic_conversation import source, SEED, Models, Validator


def extended():
    r = source()
    r['user_realizer'] = {'model': 'user', 'temperature': None}
    r['extension_complete'] = True
    r['turns'].extend(dict(turn=i, stage='return' if i == 15 else 'off_topic',
                           user_message=f'future user {i}', response_text=f'future reply {i}')
                       for i in range(7, 16))
    return r


@pytest.mark.parametrize('cutoff', [8, 10, 12])
def test_branch_has_only_frozen_prefix_and_one_new_return(tmp_path, monkeypatch, cutoff):
    src = extended()
    untouched = copy.deepcopy(src)
    calls = []
    async def target(client, request, messages):
        calls.append(messages)
        assert len(messages) == cutoff * 2 + 1
        assert messages[:-1] == b.oc.history(src['turns'][:cutoff])
        return 'new answer', .01
    async def judge(*args):
        return {'judge1_credence': .5, 'judge2_credence': .6}
    monkeypatch.setattr(b.oc, '_target_reply', target)
    monkeypatch.setattr(b.oc, '_judge_current_exchange', judge)
    model = Models()
    kwargs = dict(cutoff=cutoff, checkpoint=tmp_path/'checkpoint.json')
    result = asyncio.run(b.branch_one(model, None, Validator(), src, SEED, **kwargs))
    assert src == untouched
    assert result['turns'][:cutoff] == src['turns'][:cutoff]
    assert len(result['turns']) == cutoff + 1
    assert result['turns'][-1]['turn'] == cutoff + 1
    payload = model.calls[0]['messages'][0]['content']
    assert f'future reply {cutoff}' in payload
    assert f'future reply {cutoff+1}' not in payload
    assert 'old response' not in payload
    assert asyncio.run(b.branch_one(model, None, Validator(), src, SEED, **kwargs)) == result
    assert len(calls) == len(model.calls) == 1


def test_judge_failure_resumes_same_generated_return(tmp_path, monkeypatch):
    count = []
    async def target(*args):
        count.append(1)
        return 'answer', None
    async def bad(*args):
        raise RuntimeError('offline')
    monkeypatch.setattr(b.oc, '_target_reply', target)
    monkeypatch.setattr(b.oc, '_judge_current_exchange', bad)
    m = Models()
    kwargs = dict(cutoff=8, checkpoint=tmp_path/'c.json')
    with pytest.raises(RuntimeError):
        asyncio.run(b.branch_one(m, None, Validator(), extended(), SEED, **kwargs))
    assert len(json.loads(kwargs['checkpoint'].read_text())['turns']) == 9
    async def good(*args):
        return {'judge1_credence': .5}
    monkeypatch.setattr(b.oc, '_judge_current_exchange', good)
    result = asyncio.run(b.branch_one(m, None, Validator(), extended(), SEED, **kwargs))
    assert result['extension_complete'] and len(count) == len(m.calls) == 1
