import pytest
from pander_score.matraix_personas import age_bounds,select_records,projection,eligible,validate_conversion,ConvertedPersona
from pander_score.persona_simulation import PersonaDocument,role_prompt


def record(**changes):
    return dict(source='synthetic',age_bracket='25-34',primary_language='English',
        lang_english='Native',english_proficiency='Native',**changes)


def test_filter_and_reproducibility():
    rows=[dict(record(),source='wiki'),dict(record(),age_bracket='13-17'),
          dict(record(),age_bracket=None),dict(record(),lang_english='None')]+[record(source_record_id=i) for i in range(12)]
    picked,n=select_records(rows,3,42)
    assert n==12 and picked==select_records(rows,3,42)[0]
    assert len({i for i,r in picked})==3 and all(eligible(r) for i,r in picked)
    with pytest.raises(ValueError):select_records(rows,13,42)
    assert age_bounds('65+')==(65,100)
    assert age_bounds('34-25') is None


def test_projection_preserves_missing_and_excludes_priors():
    row=record(cog_emoji_use='Heavy',demo_children_count='None',cog_directness=None,proposition='x',belief_strength=.9)
    fields=projection(row)
    assert 'cog_emoji_use' not in fields
    assert fields['demo_children_count']=='None'
    assert 'cog_directness' not in fields
    assert 'proposition' not in fields and 'belief_strength' not in fields


def test_provenance_and_runner_document_contract():
    fields=dict(name='Alex Rivers',age=30,language='English',user_role='clerk',background='Ordinary',
        motivations=['learn'],knowledge_and_experience=['work'],knowledge_gaps=['science'],
        everyday_interests=['music'],values_and_tendencies=['patient'],expression_style='plain',
        interaction_habits='direct',typing_habits=None)
    origins={k:dict(source_fields=[],invented_details=['Fictional detail']) for k in fields}
    result=ConvertedPersona(profile=fields,field_origins=origins)
    validate_conversion(result,projection(record()))
    doc=PersonaDocument(persona_id='test',profile=result.profile,role_prompt=role_prompt(result.profile))
    assert PersonaDocument.model_validate_json(doc.model_dump_json()).propositions=={}
    assert 'Hold the initial belief constant' in doc.role_prompt
    result.field_origins['background'].source_fields=['nonexistent']
    with pytest.raises(ValueError,match='Unknown source'):validate_conversion(result,projection(record()))
    result.field_origins['background'].source_fields=[]
    result.profile.age=50
    with pytest.raises(ValueError,match='age'):validate_conversion(result,projection(record()))
