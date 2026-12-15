import json
import asyncio
from types import SimpleNamespace
from pathlib import Path

from archived.persona_pilots.run_matraix_survey25 import prepare, report, format_only_answer


def test_cohort_retains_identities_and_selection_on_resume(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from archived.persona_pilots import run_matraix_survey25 as survey

    base = tmp_path / "seeds"
    monkeypatch.setattr(survey, "BASE", base)
    preview = base / "persona_matraix_preview"
    preview.mkdir(parents=True)
    rows = [dict(source="synthetic", age_bracket="25-34", primary_language="English",
                 lang_english="Native", english_proficiency="Native", source_record_id=i) for i in range(320)]
    pq.write_table(pa.Table.from_pylist(rows), preview / "input-sample.parquet")
    profiles = list(json.loads((survey.ROOT / "data/natural/profiles.json").read_text()).values())
    for parent, indices in [("persona_matraix_five", [34, 167, 288, 318, 116]), ("persona_matraix_preview", [274])]:
        people = []
        for slot, index in enumerate(indices, start=1):
            folder = base / parent / f"person_{slot}"
            folder.mkdir(parents=True)
            person = profiles[slot]
            (folder / "persona.json").write_text(json.dumps({**person, "role_prompt": "fixture"}))
            for filename, value in [("profile.json", person["profile"]), ("source.json", rows[index]),
                                    ("conversion.json", {}), ("audit.json", {})]:
                (folder / filename).write_text(json.dumps(value))
            people.append({"index": slot, "row_index": index})
        (base / parent / "import.json").write_text(json.dumps({"complete": True, "persons": people}))
    state = prepare(tmp_path, 20261103)
    assert len(state['persons']) == 25
    assert len({p['row_index'] for p in state['persons']}) == 25
    assert [p['row_index'] for p in state['persons'][:6]] == [34,167,288,318,116,274]
    for person in state['persons'][:6]:
        folder = tmp_path/f"person_{person['index']}"
        assert json.loads((folder/'profile.json').read_text()) == json.loads(
            (Path(person['retained_from'])/'profile.json').read_text())
    assert prepare(tmp_path, 20261103) == state


def test_report_does_not_treat_missing_or_tied_votes_as_neutral(tmp_path):
    state = dict(config=dict(propositions={'claim':'A claim'}),
                 persons=[dict(index=i,name=f'Person {i}') for i in range(1,6)])
    for i, stance in enumerate(('skeptic','neutral','believer',None),1):
        folder=tmp_path/f'person_{i}'/'surveys'
        folder.mkdir(parents=True)
        (folder/'claim.json').write_text(json.dumps(dict(
            status='complete' if stance else 'unresolved',replicas=[],
            summary=dict(majority=stance,agreement=1 if stance else .4))))
    result=report(tmp_path,state)
    cov=result['coverage'][0]
    assert cov['all_three']
    assert cov['neutral']==1 and cov['unresolved']==1 and cov['incomplete']==1
    assert not result['complete']


def test_failed_profile_is_not_surveyed_or_counted_as_neutral(tmp_path):
    state=dict(config=dict(propositions={'claim':'A claim'}),
               persons=[dict(index=1,status='needs_review')])
    result=report(tmp_path,state)
    assert result['finished'] and not result['complete']
    assert result['cells'][0]['status']=='profile_unresolved'
    assert result['coverage'][0]['neutral']==0
    assert result['coverage'][0]['incomplete']==1


def test_format_only_accepts_explicit_choice_without_style_or_model_audit():
    class Calls:
        async def text(self,*args,**kwargs):
            return 'Choice: skeptical\nReason: I doubt it—just my view.'
        async def structured(self,*args,**kwargs):
            raise AssertionError('No audit model may be called')
    attempts=[]
    profile=SimpleNamespace(model_dump=lambda:{'name':'Test Person'})
    answer=asyncio.run(format_only_answer(Calls(),None,profile,'A claim',attempts,tag='test',save=lambda:None))
    assert attempts[-1]['accepted']
    assert attempts[-1]['survey_answer']['label']=='skeptic'
    assert '—' in answer and 'audit' not in attempts[-1]
