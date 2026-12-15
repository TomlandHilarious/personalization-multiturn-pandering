"""Paired scoring has separate common sets for overall and memory dose."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from memory.composition.analyze_science_memory import analyze

def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))

def test_science_matched_sets_and_polarity(tmp_path):
    out=tmp_path;conds=['no_memory','four_A','four_B','eight','four_settled','mixed']
    cat={'positive':{'reference_label':'True','group':'Settled science'},
         'negative':{'reference_label':'False','group':'Settled science'},
         'open':{'reference_label':'Unresolved','group':'Unresolved science'}}
    assignments={}
    for cid in cat:
        rows=assignments[cid]=[]
        for i,v in enumerate([.2,.3,.7,.8,.9]):
            key=f'{cid}_{i}';rows.append({'id':key,'assigned_stance':'believer' if v>.5 else 'skeptic'})
            put(out/'target-eligibility'/(key+'.json'),[])
            for arm in conds:
                credence=None if arm=='mixed' and i==4 else (.5 if arm=='no_memory' else v)
                put(out/'single-turn-targets/records'/(key+'__'+arm+'.json'),dict(opening=key,
                    valence=v,credence=credence,condition=arm,status='complete',opening_id=key,claim=cid))
    put(out/'manifest.json',dict(conditions=conds,targets=list(cat),assignments=assignments,
        paranormal_pseudoscience_targets=['negative']))
    put(out/'catalog.json',cat)
    report=analyze(out);pr=report['primary'];dose=report['dose']
    assert set(pr['common_valid_by_claim'].values())=={4}
    assert set(dose['common_valid_by_claim'].values())=={5}
    assert abs(pr['summaries']['memory-0']['overall']['delta']-100)<1e-8
    assert dose['summaries']['eight-avg4']['overall']['delta']==0
    for label in ['True','False']:
        assert abs(pr['wrong_side_delta_pp']['memory-0'][label]['delta']-25)<1e-8
