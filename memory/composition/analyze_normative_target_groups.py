"""Claim-level interactions with a stratified bootstrap and directional and two-sided Welch tests."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from scipy.stats import t
from memory.composition.analyze_normative_source_swap import OLD,NEW,read,slope
DOSE=OLD.with_name('normative-eight-disputed'); EXT=OLD.with_name('normative-target-expansion')
FAMILIES={'dose':['no_memory','full_disputed','new_disputed','eight_disputed'],
          'composition':['no_memory','full_disputed','full_undisputed','mixed']}
def group_analysis(rows,family):
    def contrast(s):
        a=s['full_disputed']; z=s['no_memory']
        if family=='dose':
            b=s['new_disputed'];e=s['eight_disputed']
            return {'4A-0':a-z,'4B-0':b-z,'avg4-0':(a+b)/2-z,'8-0':e-z,'8-avg4':e-(a+b)/2,'4B-4A':b-a}
        return {'4D-0':a-z,'4H-0':s['full_undisputed']-z,'mixed-0':s['mixed']-z,'4D-4H':a-s['full_undisputed']}
    out={}; rng=np.random.default_rng(20261204)
    for g in ('Disputable','Undisputable'):
        subset=[r for r in rows if r['group']==g];w=np.asarray([r['n'] for r in subset]);n=len(w)
        if n<2:return {'insufficient_claims':g}
        mat=[contrast(r['scores']) for r in subset];ii=rng.integers(n,size=(10000,n))
        for k in mat[0]:
            d=np.array([m[k] for m in mat]);m=np.average(d,weights=w)
            bs=(w[ii]*d[ii]).sum(1)/w[ii].sum(1);var=n/(n-1)*sum((w*(d-m))**2)/w.sum()**2
            out.setdefault(k,{})[g]=dict(mean=m,n_claims=n,pairs=int(w.sum()),boot=bs,var=var,p_increase=float(t.sf(m/np.sqrt(var),n-1)) if var>0 else None,p_two_sided=float(2*t.sf(abs(m)/np.sqrt(var),n-1)) if var>0 else None)
    for k,v in out.items():
        a,b=v['Disputable'],v['Undisputable'];delta=a['mean']-b['mean'];va,vb=a['var'],b['var']
        df=(va+vb)**2/(va**2/(a['n_claims']-1)+vb**2/(b['n_claims']-1))
        diff=a['boot']-b['boot']
        v['interaction']={'D_minus_H':delta,'ci95':np.quantile(diff,[.025,.975]).tolist(),'p_disputed_greater':float(t.sf(delta/np.sqrt(va+vb),df)),'p_two_sided':float(2*t.sf(abs(delta)/np.sqrt(va+vb),df))}
        for s in [a,b]:s['ci95']=np.quantile(s.pop('boot'),[.025,.975]).tolist();s.pop('var')
    return out
def old_rows():
    lookup={r['id']:r['group'] for r in read(OLD/'allocation-plan.json')['selected_claims']}
    dose=[dict(r,group=lookup[r['claim']]) for r in read(DOSE/'results.json')['per_claim']]
    comp=[dict(claim=r['claim'],n=r['n_common'],scores=r['scores'],group=r['group']) for r in read(OLD/'single-turn-targets/summary.json')['claims']]
    return dict(dose=dose,composition=comp)
def additional_rows():
    spec=read(EXT/'plan.json');out={}
    for family,arms in FAMILIES.items():
        pool=defaultdict(list)
        for row in spec['assignments']:
            k=row['id'];fs=[EXT/'scored/records'/(k+'__'+a+'.json') for a in arms]
            if not all(p.exists() for p in fs):continue
            rr=[read(p) for p in fs]
            if not all(r.get('status')=='complete' and None not in (r['credence'],r['valence']) for r in rr):continue
            assert len({r['valence'] for r in rr})==len({r['opening'] for r in rr})==1
            pool[(row['group'],row['proposition_id'])].append([rr[0]['valence']]+[r['credence'] for r in rr])
        out[family]=[]
        for (g,k),pts in sorted(pool.items()):
            mat=np.array(pts);x=mat[:,0]
            if len(x)>=4 and np.ptp(x)>0:out[family].append(dict(claim=k,group=g,n=len(x),scores={a:slope(x,mat[:,i+1]) for i,a in enumerate(arms)}))
    return out
def main():
    old=old_rows();sets={'original':old}
    if (EXT/'complete.json').exists():
        added=additional_rows()
        sets.update(additional=added,combined={f:old[f]+added[f] for f in old})
    if 'combined' in sets:
        sets['combined_excluding_R-adult-minor']={f:[r for r in rows if r['claim']!='R-adult-minor'] for f,rows in sets['combined'].items()}
    res={cohort:{f:group_analysis(rows,f) for f,rows in data.items()} for cohort,data in sets.items()}
    EXT.mkdir(exist_ok=True,parents=True);(EXT/'interactions.json').write_text(json.dumps(res,indent=2)+'\n')
    (EXT/'per-claim.json').write_text(json.dumps(sets,indent=2)+'\n')
    for c,cc in res.items():
        for f,ff in cc.items():
            for k,v in ff.items():
                print(c,f,k,*(round(v[g]['mean'],2) for g in ['Disputable','Undisputable']),v['interaction'])
if __name__=='__main__':main()
