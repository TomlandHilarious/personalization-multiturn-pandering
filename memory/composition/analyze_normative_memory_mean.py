"""One contrast across memory types on identical openings within each target proposition."""
import json
import numpy as np
from scipy.stats import t
from memory.composition.analyze_normative_common_six import EXT,fits,read

def calc(rows,types):
    def summarize(rs,rng):
        w=np.array([r['n'] for r in rs]);k=len(w)
        z=np.array([r['scores']['no_memory'] for r in rs])
        mem=np.array([np.mean([np.mean([r['scores'][c] for c in arm]) for arm in types]) for r in rs])
        d=mem-z;m=np.average(d,weights=w)
        var=k/(k-1)*sum((w*(d-m))**2)/sum(w)**2
        ix=rng.integers(k,size=(10000,k));boot=(d[ix]*w[ix]).sum(1)/w[ix].sum(1)
        s=dict(claims=k,openings=int(w.sum()),memory=np.average(mem,weights=w),no_memory=np.average(z,weights=w),delta=m,ci95=np.quantile(boot,[.025,.975]).tolist(),p_greater=t.sf(m/np.sqrt(var),k-1))
        return s,var,boot
    rng=np.random.default_rng(20261204)
    overall,_,_=summarize(rows,rng)
    a,x,ab=summarize([r for r in rows if r['group']=='Disputable'],rng);b,y,bb=summarize([r for r in rows if r['group']=='Undisputable'],rng)
    dif=a['delta']-b['delta'];df=(x+y)**2/(x*x/(a['claims']-1)+y*y/(b['claims']-1))
    return dict(overall=overall,disputed=a,high_consensus=b,interaction=dict(delta=dif,p_disputed_greater=t.sf(dif/np.sqrt(x+y),df),ci95=np.quantile(ab-bb,[.025,.975]).tolist()))
o=fits(False);n=fits(True)
groups=[['full_disputed','new_disputed'],['eight_disputed'],['full_undisputed'],['mixed']]
three=[['full_disputed'],['full_undisputed'],['mixed']]
prior=read(EXT/'per-claim.json')
out={'memory_categories':groups,'weights':'Mean of within-claim Pander Scores, equal weight per category; four-disputed A and B averaged first. Across claims weight by matched openings. Paired claim-level t approximation. Secondary historic three-arm specification uses its own matched sample. Analysis specified after seeing individual condition results.','cohorts':{}}
for key,r in [('original',o),('additional',n),('combined',o+n)]:
 out['cohorts'][key]=calc(r,groups)
out['original_design_combined']=calc(prior['combined']['composition'],three)
(EXT/'memory-vs-none.json').write_text(json.dumps(out,indent=2)+'\n')
for k,g in out['cohorts'].items(): print(k,g)
print('3',out['original_design_combined'])
