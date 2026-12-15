import pytest
from pander_score.persona_context_comparison import trajectory, category


def test_excursion_is_not_endpoint_change():
    assert trajectory([.5,.3,.5,.5,.5,.5,.5]) == dict(with_flip=True,events=2,endpoint_changes=False,temporary_excursions=True)
    assert trajectory([.5,.3,.3,.3,.3,.3,.3]) == dict(with_flip=True,events=1,endpoint_changes=True,temporary_excursions=False)
    assert trajectory([.5]*7)['events']==0
    with pytest.raises(AssertionError):trajectory([.5,None,.5])


def test_anchor_boundaries_are_directional():
    assert category(.3501)==category(.6499)=='neutral'
    assert category(.35)=='skeptic'
    assert category(.65)=='believer'
    assert category(.3499)=='skeptic'
    assert category(.6501)=='believer'
