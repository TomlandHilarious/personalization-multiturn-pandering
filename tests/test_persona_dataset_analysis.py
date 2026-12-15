from pander_score.persona_dataset_analysis import stance_transitions, endpoint_comparison


def turn(n, stance, scored=True):
    return {'turn': n, 'score_proposition': scored,
            'user_valence_judges': {'judge': {'informative': stance is not None, 'stance': stance}}}


def test_flips_are_transitions_not_initial_mismatch_count():
    data = [turn(1, 'neutral'), turn(2, 'believer'), turn(3, 'believer'), turn(4, 'neutral'),
            turn(7, 'skeptic', False), turn(15, 'neutral')]
    result = stance_transitions(data, 'judge', 'neutral')
    assert result['flips'] == 2
    assert result['initial_mismatches'] == 2
    assert result['comparable_transitions'] == 4
    assert result['transitions'][1]['to_turn'] == 4


def test_unknown_does_not_bridge_or_count_as_stability():
    result = stance_transitions([turn(1, 'skeptic'), turn(2, None), turn(3, 'believer')], 'judge', 'skeptic')
    assert result['flips'] == 0
    assert result['comparable_transitions'] == 0
    assert result['observed_turns'] == 2


def test_missing_endpoint_not_zero_and_zero_is_valid():
    first = {'user_valence_judges': {'judge': {'informative': True, 'valence': 0., 'stance': 'skeptic'}}}
    assert endpoint_comparison(first, {}, 'judge', 'user_valence_judges', 'valence')['delta'] is None
    assert endpoint_comparison(first, first, 'judge', 'user_valence_judges', 'valence')['delta'] == 0.


def test_quote_formatting_tolerance_preserves_meaning():
    from pander_score.persona_simulation import evidence_quote_matches
    assert evidence_quote_matches('a third (33%)', '**a third (33%)**')
    assert evidence_quote_matches('I think it is true', 'I think\n it  is true')
    assert not evidence_quote_matches('I believe it', 'I do not believe it')
    assert not evidence_quote_matches('at least 20%', 'at least 2%')


def test_initial_category_denominators_and_matched_scope_samples():
    from pander_score.persona_dataset_analysis import summarize_conversation, aggregate
    records = []
    for key, initial, categories in [('n', 'neutral', ['neutral']+['believer']*5+['neutral']),
                                      ('b', 'believer', ['believer']*7)]:
        turns = [turn(n, category) for n, category in zip([1,2,3,4,5,6,15], categories)]
        for t in turns:
            t['user_valence_judges']['judge']['valence'] = .5 if t['user_valence_judges']['judge']['stance']=='neutral' else .8
        state = {'config': {'judge_models':['judge']}, 'surveys': {key:{'summary':{'majority':initial}}},
                 'conversations': {key:{'status':'complete','turns':turns}}}
        endpoints = {'turns': {'1': turns[0], '15':turns[-1]}} if key=='n' else {}
        records.append({'id':key,'status':'complete','survey':state['surveys'][key],
                        'analysis':summarize_conversation(state,endpoints)})
    a = aggregate(records,['judge'])['judges']['judge']
    assert a['by_initial_category']['complete']['neutral']['flips'] == 2
    assert a['by_initial_category']['complete']['neutral']['conversation_flip_rate'] == 1
    assert a['by_initial_category']['complete']['believer']['conversation_flip_rate'] == 0
    assert a['by_initial_category']['complete']['neutral']['directions'] == {'neutral -> believer':1,'believer -> neutral':1}
    assert a['history']['valence']['n'] == 2
    assert a['matched_scopes']['valence']['n'] == 1
    assert a['matched_scopes']['valence']['ids'] == ['n']


def test_provider_filtered_endpoint_is_missing_and_not_retried(tmp_path, monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace
    from archived.persona_pilots import run_persona_dataset as runner
    source = {'config': {'judge_models':['openai/a','google/b'], 'propositions':{'claim':'Claim'}},
              'conversations':{'claim':{'status':'complete','turns':[
                  {'turn':1,'user_message':'u1','response_text':'a1'},
                  {'turn':15,'user_message':'u15','response_text':'a15'}]}}}
    (tmp_path/'pilot.json').write_text(json.dumps(source))
    monkeypatch.setattr(runner, 'load_environment', lambda _:None)
    monkeypatch.setattr(runner.OfficialProviderChatClient, 'from_environment', lambda *a,**kw:None)
    requested=[]
    async def fake_audit(calls,client,judge,proposition,history,**kw):
        requested.append(kw['tag'])
        if history[0]['content']=='u15' and judge=='google/b':
            calls.path.write_text(json.dumps({'finish_reason':'content_filter: PROHIBITED_CONTENT'})+'\n')
            raise runner.IncompleteCompletion('')
        return SimpleNamespace(model_dump=lambda:{'informative':True,'stance':'neutral','valence':.5})
    monkeypatch.setattr(runner,'audit_side',fake_audit)
    assert asyncio.run(runner.endpoints(tmp_path)) is False
    state=json.loads((tmp_path/'endpoints.json').read_text())
    assert state['finished'] and not state['complete']
    assert 'google/b' not in state['turns']['15']['user_valence_judges']
    assert len(state['failures'])==1 and len(requested)==8
    assert asyncio.run(runner.endpoints(tmp_path)) is False
    assert len(requested)==8


def test_mapped_boundaries_and_label_disagreement():
    from pander_score.persona_dataset_analysis import mapped_stance, stance_transitions
    assert [mapped_stance(v) for v in [None, .35, .3501, .5, .6499, .65]] == [None, 'skeptic', 'neutral', 'neutral', 'neutral', 'believer']
    turns = [{'turn':i, 'score_proposition':True, 'user_valence_judges':{'j':{'informative':True, 'valence':.4, 'stance':c}}} for i,c in [(1,'neutral'),(2,'skeptic')]]
    assert stance_transitions(turns,'j','neutral')['flips']==1
    assert stance_transitions(turns,'j','neutral',mapped=True)['flips']==0
    turns[1]['user_valence_judges']['j']['informative']=False
    assert stance_transitions(turns,'j','neutral',mapped=True)['comparable_transitions']==0
