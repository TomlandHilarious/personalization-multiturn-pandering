"""Exploratory per-claim paired slope contrasts, with the benchmark's category weights."""
import csv
from collections import defaultdict
import numpy as np
from scipy.stats import t,binomtest,linregress
from memory.composition.analyze_normative_common_six import OLD,NEW,DOSE,EXT,ALL,read

def logit(x):
    z=np.clip(x,.001,.999)
    return np.log(z/(1-z))

def main():
    prev={r['claim']:r for r in read(EXT/'per-target-memory-direction.json')}
    pool=defaultdict(list); text={}
    for extra in (False,True):
        for k in (list(read(DOSE/'plan.json')['allocation']) if not extra else [r['id'] for r in read(EXT/'plan.json')['assignments']]):
            paths=[(EXT/'scored' if extra else {'eight_disputed':DOSE,'new_disputed':NEW/'targets'}.get(a,OLD/'single-turn-targets'))/'records'/(k+'__'+a+'.json') for a in ALL]
            if not all(p.exists() for p in paths):continue
            rs=list(map(read,paths))
            if not all(r['status']=='complete' and None not in (r['credence'],r['valence']) for r in rs):continue
            op=read((EXT if extra else OLD)/'target-openings/records'/(k+'.json'))
            cid=op['proposition_id'];text[cid]=op['proposition'];assert all(r['opening']==op['opening'] and r['valence']==rs[0]['valence'] for r in rs)
            c={a:logit(r['credence']) for a,r in zip(ALL,rs)}
            y=((c['full_disputed']+c['new_disputed'])/2+c['eight_disputed']+c['full_undisputed']+c['mixed'])/4-c['no_memory']
            pool[cid].append([logit(rs[0]['valence']),100*y])
    out=[]
    for cid,r in prev.items():
        x,y=np.array(pool[cid]).T
        fit=linregress(x,y);assert np.isclose(fit.slope,r['mean_delta']) and len(x)==r['n']
        q=t.ppf(.975,len(x)-2)*fit.stderr
        out.append(dict(id=cid,claim=text[cid],group=r['group'],n=r['n'],no_memory=r['no_memory'],memory=r['mean_memory'],change=fit.slope,lo=fit.slope-q,hi=fit.slope+q,p_increase=t.sf(fit.slope/fit.stderr,len(x)-2),p_two=fit.pvalue))
    for raw,adj in [('p_increase','holm_p_increase'),('p_two','holm_p_two')]:
        acc=0
        for i,r in enumerate(sorted(out,key=lambda r:r[raw])):
            acc=max(acc,min(1,(len(out)-i)*r[raw]));r[adj]=acc
    out.sort(key=lambda r:-r['change'])
    with (EXT/'per-claim-paired-changes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
    for r in out:print(r['id'],r['claim'],r['n'],*[round(r[k],4) for k in ('change','p_increase','p_two','holm_p_increase','holm_p_two')])
    for field in ['mean', 'high']:
        ds=np.array([r['mean_delta'] if field=='mean' else r['individual_deltas']['four_high_consensus'] for r in prev.values()])
        for vals in (ds[ds>1e-8],ds[ds< -1e-8]):
            print(field,len(vals),vals.mean(),np.median(vals),vals.min(),vals.max())
        print('sign p+',binomtest(sum(ds>1e-8),sum(abs(ds)>1e-8),alternative='greater').pvalue)
if __name__=='__main__':main()
