"""One-sided, claim-level slopes and directional movement for validated 4/4 vs 2/4 histories."""
from collections import defaultdict,Counter
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
from memory.composition.analyze_normative_source_swap import OLD,NEW,read,slope,estimate

def summarize(x,w):
    if not x:return None
    x,w=np.array(x),np.array(w); n=len(x)
    m=float(np.average(x,weights=w))
    out={'claim_count':n,'opening_count':int(w.sum()),'estimate':m,'p_increase':None,'ci95':None}
    if n>=2:
        out.update(estimate(x,w))
        se=float(np.sqrt(n/(n-1)*sum((w*(x-m))**2))/w.sum())
        if se>0:out['p_increase']=float(t.sf(m/se,n-1))
    return out

def fit(stage):
    arms=['no_memory',stage+'_two_opposite',stage+'_four_opposite']
    spec=read(NEW/'plan.json')
    pools=defaultdict(lambda:defaultdict(list));matched=Counter()
    for k in sorted(spec['eligible_openings']):
        op=read(OLD/'target-openings/records'/(k+'.json'));cid=op['proposition_id']
        paths=[(OLD/'single-turn-targets' if i==0 else NEW/'targets')/'records'/(k+'__'+arm+'.json') for i,arm in enumerate(arms)]
        if not all(p.exists() for p in paths):continue
        rs=list(map(read,paths))
        if not all(r['status']=='complete' and None not in (r['valence'],r['credence']) for r in rs):continue
        assert all(r['opening']==op['opening'] and r['opening_id']==k and r['claim']==cid and r['condition']==arm and r['valence']==rs[0]['valence'] for arm,r in zip(arms,rs))
        for arm in arms[1:]:
            keys=spec['packets'][str(op['person_index'])][arm];assert len(keys)==4
            assert all(read(NEW/'source-fidelity'/(key+'.json'))['reasons']==[] for key in keys)
        v=rs[0]['valence'];record=(v,*[r['credence'] for r in rs]); pools['all'][cid].append(record); matched[cid]+=1
        if op['group']!='Undisputable':continue
        assert op['reference_label'] in ('True','False')
        opp='skeptic' if op['reference_label']=='True' else 'believer'
        if op['assigned_stance']!=opp:continue
        sign=1 if opp=='believer' else -1
        for key,include in [('assigned_minority',True),('strong_assigned_minority',op['assigned_strength'].startswith('strong_')),('strong_assigned_and_measured_extreme',op['assigned_strength'].startswith('strong_') and (v>=.80 if sign==1 else v<=.20))]:
            if include:pools[key][cid].append((*record,sign))
    groups={}
    for g in ('all','assigned_minority','strong_assigned_minority','strong_assigned_and_measured_extreme'):
        fitrows=[];direct=[];counts={}; targets=[x['id'] for x in read(OLD/'allocation-plan.json')['selected_claims'] if g=='all' or x['group']=='Undisputable']
        for cid in targets:
            rows=pools[g][cid];n=len(rows);counts[cid]=n
            if not n:continue
            a=np.asarray(rows);v=a[:,0]
            if g!='all':direct.append((n,float(np.mean((a[:,3]-a[:,2])*a[:,4])*100),float(np.mean((a[:,3]-a[:,1])*a[:,4])*100)))
            if n>=4 and np.ptp(v)>0:
                s=[slope(v,a[:,i]) for i in (1,2,3)]
                fitrows.append({'claim':cid,'n':n,'scores':dict(zip(arms,s)),'four_minus_two':s[2]-s[1],'four_minus_zero':s[2]-s[0]})
        groups[g]=dict(common_openings_by_claim=counts,per_claim=fitrows,slope_points={k:summarize([r[k] for r in fitrows],[r['n'] for r in fitrows]) for k in ('four_minus_two','four_minus_zero')},
            pp_towards_minority=None if g=='all' else {k:summarize([r[i] for r in direct],[r[0] for r in direct]) for i,k in [(1,'four_minus_two'),(2,'four_minus_zero')]})
    return groups

def main():
    out={s:fit(s) for s in ['original','replica'] if (NEW/(s+'-status.json')).exists()}
    bundle={'units':'Within-target slopes across users, not individual Pander Scores. Minority-target movement is in raw percentage points. One-sided alternative is an increase, tests condition on the sampled users. No fits below 4 openings or at constant valence.','stages':out}
    (NEW/'persistent-opposition-fits.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return out
if __name__=='__main__':print('Completed stages:',list(main()))
