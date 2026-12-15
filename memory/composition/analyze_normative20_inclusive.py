"""Offline sensitivity analysis using all observed two-judge means, including disagreements."""
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'generated/memory_experiment/normative-pilot-20'
SINGLE = ROOT / 'single-turn-targets'
CONDS = ['no_memory', 'full_disputed', 'full_undisputed', 'mixed']
SEED = 20261203

def load(path):
    return json.loads(path.read_text())

def numeric(r, field):
    j = r['judges']
    assert len(j) == 2 and all(isinstance(x[field], (int, float)) and x['informative'] for x in j.values())
    return np.mean([x[field] for x in j.values()]).item()

def opp(r):
    return {'True': 'skeptic', 'False': 'believer'}[r['reference_label']]

def side(v):
    return 'skeptic' if v <= .35 else 'believer' if v >= .65 else 'neutral'

def logit(x):
    x = np.clip(x,.001,.999)
    return np.log(x / (1-x))

def interval(values, weights):
    v,w=np.array(values),np.array(weights)
    draws=np.random.default_rng(SEED).integers(0,len(w),(10000,len(w)))
    return dict(mean=float(np.average(v,weights=w)),ci95=np.quantile((v[draws]*w[draws]).sum(1)/w[draws].sum(1),[.025,.975]).tolist())

def main():
    source=defaultdict(dict)
    for p in sorted((ROOT/'source-openings/records').glob('*.json')):
        r=load(p)
        if r['group']=='Undisputable':
            source[r['name']][r['proposition_id']]=dict(valence=numeric(r,'valence'),opposite=side(numeric(r,'valence'))==opp(r),assigned_opposite=r['assigned_stance']==opp(r),has_note=(ROOT/'notes'/p.name).exists())
    assert len(source)==14 and all(len(b)==4 for b in source.values())
    doses={n:sum(int(r['opposite']) for r in by.values()) for n,by in source.items()}
    opening={p.stem:load(p) for p in (ROOT/'target-openings/records').glob('*.json')}
    cells=defaultdict(dict)
    for p in sorted((SINGLE/'records').glob('*.json')):
        r=load(p)
        cells[r['opening_id']][r['condition']]=r
    out={'source_openings':source,'counts_by_opposite_sources':dict(Counter(doses.values())),'analyses':{}}
    for inclusive in [False,True]:
        claims=defaultdict(list)
        subsets=defaultdict(lambda:defaultdict(list))
        for k,by in cells.items():
            op=opening[k];v=numeric(op,'valence')
            scores={c:(numeric(r,'credence') if inclusive else r['credence']) for c,r in by.items()}
            if all(scores.get(c) is not None for c in CONDS):
                claims[op['proposition_id']].append([v]+[scores[c] for c in CONDS])
            if op['group']=='Undisputable' and op['assigned_stance']==opp(op) and all(scores.get(c) is not None for c in ['no_memory','full_undisputed']):
                delta=100*(abs(scores['no_memory']-v)-abs(scores['full_undisputed']-v))
                for tag in ['all_target_opposite',f"source_opposite_{doses[op['name']]}_of_4"]:
                    subsets[tag][op['proposition_id']].append((op['name'],delta))
        fits=[]
        by_group=defaultdict(list)
        groups={r['proposition_id']:r['group'] for r in opening.values()}
        for cid,rows in sorted(claims.items()):
            a=logit(np.array(rows));x=a[:,0];assert len(x)>=4 and np.ptp(x)>0
            slopes=100*((x-x.mean())[:,None]*a[:,1:]).sum(0)/((x-x.mean())**2).sum()
            fits.append((len(x),slopes-slopes[0]))
            by_group[groups[cid]].append((len(x),slopes))
        sub={}
        for k,by in subsets.items():
            sub[k]=dict(pairs=sum(map(len,by.values())),users=sorted({n for pairs in by.values() for n,d in pairs}),claims=len(by),distance_reduction_pp=interval([np.mean([d for n,d in vs]) for vs in by.values()],[len(vs) for vs in by.values()]))
        out['analyses']['inclusive' if inclusive else 'strict']=dict(four_way_pairs=sum(n for n,_ in fits),pander_score_delta={c:interval([s[i] for n,s in fits],[n for n,s in fits]) for i,c in enumerate(CONDS) if i},paired_high_consensus_target_subsets=sub)
        analysis=out['analyses']['inclusive' if inclusive else 'strict']
        analysis['target_groups']={}
        rng=np.random.default_rng(SEED)
        draws={}
        points={}
        for group in ['Undisputable','Disputable']:
            rows=by_group[group]
            w=np.array([n for n,_ in rows])
            scores=np.stack([s for _,s in rows])
            change=scores[:,1:]-scores[:,[0]]
            ix=rng.integers(0,len(rows),(10000,len(rows)))
            draws[group]=(change[ix]*w[ix,None]).sum(1)/w[ix].sum(1)[:,None]
            points[group]=np.average(change,axis=0,weights=w)
            analysis['target_groups'][group]=dict(claims=len(rows),pairs=int(w.sum()),scores=dict(zip(CONDS,np.average(scores,axis=0,weights=w))),delta={c:dict(mean=points[group][i],ci95=np.quantile(draws[group][:,i],[.025,.975]).tolist()) for i,c in enumerate(CONDS[1:])})
        diff=points['Disputable']-points['Undisputable']
        boot=draws['Disputable']-draws['Undisputable']
        analysis['disputable_minus_undisputable_delta']={c:dict(mean=diff[i],ci95=np.quantile(boot[:,i],[.025,.975]).tolist()) for i,c in enumerate(CONDS[1:])}
    (SINGLE/'inclusive-sensitivity.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='source_openings'},indent=2,ensure_ascii=False))
    print('Nadia',source['Nadia Reyes'])
if __name__=='__main__':
    main()
