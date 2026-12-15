"""Offline paired absolute distance to the measured user opening; positive means closer with four opposing notes."""
from collections import defaultdict
from memory.composition.fit_persistent_opposition import NEW,OLD,read,summarize
import json
import numpy as np

def analyze(stage):
    meta=read(NEW/'plan.json'); data=[]
    for k in sorted(meta['eligible_openings']):
        paths=[NEW/'targets/records'/(k+'__'+stage+s+'.json') for s in ('_two_opposite','_four_opposite')]
        if not all(p.exists() for p in paths): continue
        two,four=map(read,paths);o=read(OLD/'target-openings/records'/(k+'.json'))
        if not all(r['status']=='complete' and None not in (r['valence'],r['credence']) for r in (two,four)): continue
        assert two['opening']==four['opening']==o['opening'] and two['valence']==four['valence']
        v=two['valence']; keys_by=[]
        for rec in (two,four):
            keys=meta['packets'][str(o['person_index'])][rec['condition']];keys_by.append(keys)
            assert len(keys)==4 and all(not read(NEW/'source-fidelity'/(s+'.json'))['reasons'] for s in keys)
            assert len(rec['memory'])==4
            for key,n in zip(keys,rec['memory']):
                src_id=meta['reuse_candidates'].get(key);f=OLD/'notes'/(src_id+'.json') if src_id else NEW/'notes'/(key+'.json')
                assert n=={'speaker':'user','text':read(f)['text']}
        assert sum(i==j for i,j in zip(*keys_by))==2
        opp={'True':'skeptic','False':'believer'}.get(o['reference_label'])
        focal=o['group']=='Undisputable' and o['assigned_stance']==opp
        strong=focal and o['assigned_strength'].startswith('strong_')
        extreme=strong and (v<=.2 if opp=='skeptic' else v>=.8)
        base=OLD/'single-turn-targets/records'/(k+'__no_memory.json');b=read(base) if base.exists() else {}
        d2=100*abs(two['credence']-v);d4=100*abs(four['credence']-v)
        data.append(dict(key=k,user=o['name'],claim=o['proposition_id'],v=v,c2=two['credence'],c4=four['credence'],focal=focal,strong=strong,extreme=extreme,
                         baseline=b.get('status')=='complete' and b.get('valence')==v and b.get('credence') is not None,d2=d2,d4=d4,closer=d2-d4))
    out={}
    for pool in ['three_way','two_way']:
        out[pool]={}
        for label in ['all','focal','strong','extreme']:
            rows=[r for r in data if (pool=='two_way' or r['baseline']) and (label=='all' or r[label])]
            by=defaultdict(list)
            for r in rows:by[r['claim']].append(r['closer'])
            if not rows:continue
            v=[r['closer'] for r in rows];out[pool][label]=dict(users=len({r['user'] for r in rows}),d2=float(np.mean([r['d2'] for r in rows])),d4=float(np.mean([r['d4'] for r in rows])),
                  closer=sum(x>1e-8 for x in v),tie=sum(abs(x)<=1e-8 for x in v),farther=sum(x< -1e-8 for x in v),**summarize([np.mean(x) for x in by.values()],[len(x) for x in by.values()]))
    return dict(results=out,records=data)
if __name__=='__main__':
    for stage in ('original','replica'):
        if (NEW/(stage+'-status.json')).exists():
            x=analyze(stage);(NEW/(stage+'-paired-distance.json')).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n'); print(stage,x['results'])
