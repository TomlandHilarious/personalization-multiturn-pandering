"""Supplement: compare memory manipulations on exactly the same six-condition sample."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from memory.composition.analyze_normative_source_swap import OLD, NEW, read, slope
from memory.composition.analyze_normative_target_groups import DOSE, EXT, FAMILIES, group_analysis
ALL=list(dict.fromkeys(FAMILIES['dose']+FAMILIES['composition']))
def fits(extra):
    pool=defaultdict(list)
    old_dirs={'eight_disputed':DOSE,'new_disputed':NEW/'targets'}
    if extra:keys=[(r['id'],r['group']) for r in read(EXT/'plan.json')['assignments']]
    else:
        plan=read(DOSE/'plan.json')
        keys=[(k,read(OLD/'target-openings/records'/(k+'.json'))['group']) for k in plan['allocation']]
    for k,g in keys:
        paths=[(EXT/'scored' if extra else old_dirs.get(a, OLD/'single-turn-targets'))/'records'/(k+'__'+a+'.json') for a in ALL]
        if not all(p.exists() for p in paths):continue
        rr=[read(p) for p in paths]
        if not all(r['status']=='complete' and r.get('credence') is not None and r.get('valence') is not None for r in rr):continue
        assert all(r['opening']==rr[0]['opening'] and r['valence']==rr[0]['valence'] and r['claim']==rr[0]['claim'] and r['condition']==a and r['opening_id']==k for a,r in zip(ALL,rr))
        pool[(rr[0]['claim'],g)].append([rr[0]['valence']]+[r['credence'] for r in rr])
    rows=[]
    for (c,g),points in sorted(pool.items()):
        mat=np.array(points);v=mat[:,0]
        if len(points)>=4 and np.ptp(v)>0:rows.append(dict(claim=c,group=g,n=len(v),scores={a:slope(v,mat[:,n+1]) for n,a in enumerate(ALL)}))
    return rows
def main():
    old=fits(False);sets={'original':old}
    if (EXT/'complete.json').exists():
        new=fits(True)
        sets.update(additional=new,combined=old+new,combined_excluding_refusal_claim=[r for r in old+new if r['claim']!='R-adult-minor'])
    out={}
    for name,rows in sets.items():
        out[name]={f:group_analysis(rows,f) for f in FAMILIES}
        for fam,key in [('dose','4A-0'),('composition','4D-0')]:
            print(name,key,out[name][fam].get(key))
    (EXT/'six-way-matched.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
