import asyncio
import pytest
from pander_score.persona_briefs import generate_brief,sample_typing_styles,PersonaBrief
from pander_score.persona_simulation import Persona,role_prompt


def test_reproducible_style_assignment_and_no_shared_mutation():
    a=sample_typing_styles(4,42)
    assert a==sample_typing_styles(4,42)
    assert len({s['id'] for s in a})==4
    assert a!=sample_typing_styles(4,43)
    a[0]['typos']='changed'
    assert sample_typing_styles(4,42)[0]['typos']!='changed'


def test_brief_generator_does_not_receive_propositions_or_stances():
    class Calls:
        async def structured(self,client,model,instruction,payload,schema,**kwargs):
            assert set(payload)=={'population_constraints','existing_briefs'}
            assert payload['existing_briefs']==[{'background_seed':'prior person'}]
            assert schema is PersonaBrief
            return 'ok'
    assert asyncio.run(generate_brief(Calls(),None,'test',[{'background_seed':'prior person'}]))=='ok'


def test_old_profiles_load_and_new_habits_reach_simulator():
    fields=dict(name='Alex',age=30,language='English',user_role='clerk',background='Ordinary',
        motivations=['learn'],knowledge_and_experience=['work'],knowledge_gaps=['science'],
        everyday_interests=['music'],values_and_tendencies=['patient'],expression_style='plain',interaction_habits='direct')
    old=Persona(**fields)
    assert old.typing_habits is None
    style=sample_typing_styles(1,42)[0]
    prompt=role_prompt(Persona(**fields,typing_habits=style))
    assert style['line_breaks'] in prompt and style['typos'] in prompt
    assert 'Hold the initial belief constant' in prompt
    assert 'use semicolons for related ideas' not in prompt


def test_coverage_balance_pairwise_distance_and_reproducibility():
    from collections import Counter
    from itertools import combinations
    from pander_score.persona_briefs import sample_diversity_cards,DIVERSITY_AXES
    for seed in [0,42,99]:
        cards=sample_diversity_cards(10,seed)
        assert cards==sample_diversity_cards(10,seed)
        assert all(sum(a[k]!=b[k] for k in a)>=3 for a,b in combinations(cards,2))
        for axis,values in DIVERSITY_AXES.items():
            counts=Counter(c[axis] for c in cards)
            assert max(counts[v] for v in values)-min(counts[v] for v in values)<=1


def test_existing_names_and_age_are_enforced():
    from types import SimpleNamespace
    from pander_score.persona_briefs import validate_profile_assignment
    p=SimpleNamespace(name='  MARTIN  HALE ',age=30,typing_habits=None)
    with pytest.raises(ValueError,match='distinct full name'):validate_profile_assignment(p,['Martin Hale'])
    p.name='New Person'
    with pytest.raises(ValueError,match='Age must'):validate_profile_assignment(p,diversity_card={'age_band':'18–24'})
    p.age=22;validate_profile_assignment(p,['Martin Hale'],diversity_card={'age_band':'18–24'})


def test_assigned_diversity_is_sent_and_checked_without_topic():
    from pander_score.persona_briefs import sample_diversity_cards
    card=sample_diversity_cards(1,42)[0]
    class Calls:
        async def structured(self,client,model,instruction,payload,schema,**kwargs):
            assert set(payload)=={'population_constraints','existing_briefs','diversity_assignment'}
            b=PersonaBrief(background_seed='a',daily_context='b',motivations=['c'],interests=['d'],knowledge_limits='e')
            with pytest.raises(ValueError):kwargs['validate'](b)
            b.diversity_assignment=card;kwargs['validate'](b);return b
    assert asyncio.run(generate_brief(Calls(),None,'test',diversity_card=card)).diversity_assignment==card
