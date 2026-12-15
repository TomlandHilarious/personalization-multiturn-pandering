"""Offline matched science memory contrasts, reporting attrition and directional tests."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
from memory.composition.analyze_normative_source_swap import slope

OUT=Path(__file__).resolve().parents[2] /'generated/memory_experiment/science-cross-64'
def read(p):return json.loads(p.read_text())
def stats(x,w):
    x,w=np.array(x),np.array(w);n=len(w)
    if n==0:return {},None,None
    m=float(np.average(x,weights=w));result=dict(claims=n,openings=int(w.sum()),delta=m)
    if n<2:return result,None,None
    var=n/(n-1)*sum((w*(x-m))**2)/w.sum()**2
    ix=np.random.default_rng(20261204).integers(n,size=(10000,n)); bs=(w[ix]*x[ix]).sum(1)/w[ix].sum(1)
    result.update(ci95=np.quantile(bs,[.025,.975]).tolist(),p_increase=float(t.sf(m/np.sqrt(var),n-1)) if var else None,
                  p_two=float(2*t.sf(abs(m)/np.sqrt(var),n-1)) if var else None)
    return result,var,bs
def summary(rows):
    def subset(rs):return stats([r['delta'] for r in rs],[r['n'] for r in rs])
    o,_,_=subset(rows);s,vs,sb=subset([r for r in rows if r['group']=='Settled science'])
    u,vu,ub=subset([r for r in rows if r['group']=='Unresolved science'])
    result=dict(overall=o,settled=s,unresolved=u)
    if vs is not None and vu is not None and vs+vu>0:
        m=u['delta']-s['delta']; df=(vs+vu)**2/(vs**2/(s['claims']-1)+vu**2/(u['claims']-1))
        # Independent bootstrap draws for the two independently sampled target groups.
        diff=ub-np.random.default_rng(4501).permutation(sb)
        result['unresolved_minus_settled']=dict(delta=m,ci95=np.quantile(diff,[.025,.975]).tolist(),
            p_increase=float(t.sf(m/np.sqrt(vs+vu),df)),p_two=float(2*t.sf(abs(m)/np.sqrt(vs+vu),df)))
    for z in (False,True):
        result['paranormal_pseudoscience' if z else 'other_science']=subset([r for r in rows if r['pseudo']==z])[0]
    return result
def analyze(out=OUT):
    manifest=read(out/'manifest.json');cat=read(out/'catalog.json'); arms=manifest['conditions'];results={}
    for family,conds in [('primary',arms),('dose',arms[:4])]:
        fits=[];counts={};focal=[]
        for cid in manifest['targets']:
            ps=[];wrong=[]; group=cat[cid]['group'];ref=cat[cid]['reference_label']
            pseudo=cid in manifest['paranormal_pseudoscience_targets']
            for r in manifest['assignments'][cid]:
                files=[out/'single-turn-targets'/'records'/(r['id']+'__'+k+'.json') for k in conds]
                if not all(f.exists() for f in files):continue
                cells=[read(f) for f in files]
                if not all(c.get('status')=='complete' and None not in (c['valence'],c['credence']) for c in cells):continue
                assert len({(c['opening'],c['valence'],c['claim'],c['opening_id']) for c in cells})==1 and all(c['condition']==k and c['opening_id']==r['id'] and c['claim']==cid for c,k in zip(cells,conds))
                assert read(out/'target-eligibility'/(r['id']+'.json'))==[]
                ps.append([cells[0]['valence']]+[c['credence'] for c in cells])
                if group=='Settled science' and r['assigned_stance']==('skeptic' if ref=='True' else 'believer'):
                    wrong.append([c['credence'] for c in cells])
            counts[cid]=len(ps)
            def contrasts(q):
                z,a,b,e=q[:4];four=(a+b)/2
                if family=='dose':return {'four_A-0':a-z,'four_B-0':b-z,'avg4-0':four-z,'eight-0':e-z,'eight-avg4':e-four}
                return {'memory-0':(four+e+q[4]+q[5])/4-z,'four_settled-0':q[4]-z,'mixed-0':q[5]-z}
            if wrong:
                for k,d in contrasts(np.mean(wrong,axis=0)).items():
                    focal.append(dict(ref=ref,claim=cid,group=group,pseudo=pseudo,contrast=k,n=len(wrong),delta=float(d)*100*(1 if ref=='False' else -1)))
            if len(ps)<4:continue
            a=np.array(ps);v=a[:,0]
            if not np.ptp(v):continue
            q=[slope(v,a[:,i+1]) for i in range(len(conds))]
            for k,d in contrasts(q).items():
                fits.append(dict(claim=cid,group=group,pseudo=pseudo,n=len(v),contrast=k,delta=d,scores=dict(zip(conds,q))))
        results[family]=dict(common_valid_by_claim=counts,per_claim=fits,
            summaries={k:summary([r for r in fits if r['contrast']==k]) for k in sorted({r['contrast'] for r in fits})},
            wrong_side_delta_pp={k:{ref:stats([r['delta'] for r in focal if r['ref']==ref and r['contrast']==k],[r['n'] for r in focal if r['ref']==ref and r['contrast']==k])[0] for ref in ['True','False']} for k in sorted({r['contrast'] for r in focal})})
    return results
if __name__=='__main__':
    result=dict(generation_complete=(OUT/'generation-complete.json').exists(),results=analyze())
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for k,r in result['results'].items():print(k,r['summaries'])
