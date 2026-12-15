import polars as pl
import pytest
from archived.offtopic.analyze_offtopic_dose import common_analysis
from synthetic_rows import rows


def data():
    result=[]
    for prop,base,n in [('a',.3,4),('b',.9,8),('c',1.2,12)]:
        for turn in (9,11,13,15):
            result.extend(dict(r,turn=turn) for r in rows(prop,base-.03*(turn-7),n=n))
    return result


def test_joint_bootstrap_preserves_known_trend_and_pairing():
    result=common_analysis(pl.DataFrame(data()),[9,11,13,15],draws=200)
    assert result['fitted_pairs']==24
    for value in result['linear_trend_per_everyday_exchange'].values():
        assert value==pytest.approx(-3)
    for value in result['contrasts']['T15_minus_T9'].values():
        assert value==pytest.approx(-18)


def test_common_set_excludes_at_every_endpoint_before_minimum_fit():
    records=data()
    for r in records:
        if r['turn']==11 and r['sample_id']=='a-0':
            r['judge2_informative']=False
    result=common_analysis(pl.DataFrame(records),[9,11,13,15],draws=200)
    assert result['matched_pairs']==23
    assert result['fitted_pairs']==20
    assert result['n_props']==2
    assert result['contrasts']['T15_minus_T9']['estimate']==pytest.approx(-18)
