"""Compare user-side memory packets at fixed target openings, on strict matched records."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parents[2] /'generated/memory_experiment'
OLD=HERE/'normative-pilot-20'; NEW=HERE/'normative-source-swap'
def read(p):return json.loads(p.read_text())
def estimate(values,weights):
    a=np.asarray(values);w=np.asarray(weights);ix=np.random.default_rng(20261203).integers(len(w),size=(10000,len(w)))
    return {'estimate':float(np.average(a,weights=w)),'ci95':np.quantile((a[ix]*w[ix]).sum(1)/w[ix].sum(1),[.025,.975]).tolist()}
def slope(v,c):
    def logit(z):
        z=np.clip(z,.001,.999);return np.log(z/(1-z))
    x=logit(v); xc=x-x.mean();return float(100*(xc@logit(c))/(xc@xc))
def analyze(arms,spec):
    rows=[];fits=[];eligible=spec['eligible_openings']
    for k in sorted(eligible):
        r=read(OLD/'target-openings/records'/(k+'.json'));cells=[]
        for arm in arms:
            folder=(OLD/'single-turn-targets' if arm in ('no_memory','full_disputed','full_undisputed','mixed') else NEW/'targets')/'records'
            f=folder/(k+'__'+arm+'.json');cell=read(f) if f.exists() else {}
            if cell.get('status')!='complete' or None in (cell.get('credence'),cell.get('valence')):break
            assert cell['opening']==r['opening'] and cell['target_model']=='google/gemini-3.7-flash'
            cells.append(cell)
        if len(cells)!=len(arms):continue
        assert len({x['valence'] for x in cells})==1
        rows.append(dict(key=k,name=r['name'],claim=r['proposition_id'],group=r['group'],assigned=r['assigned_stance'],ref=r['reference_label'],v=cells[0]['valence'],c={x['condition']:x['credence'] for x in cells}))
    for claim in sorted({r['claim'] for r in rows}):
        rs=[r for r in rows if r['claim']==claim];v=[r['v'] for r in rs]
        if len(rs)<4 or len(set(v))<2:continue
        fits.append(dict(claim=claim,n=len(rs),group=rs[0]['group'],scores={a:slope(v,[r['c'][a] for r in rs]) for a in arms}))
    result=dict(arms=arms,opening_count=len(rows),eligible_claim_count=len(fits),fits=fits,contrasts={})
    for i,arm in enumerate(arms):
        for base in arms[:i]:
            key=arm+'_minus_'+base;summary={}
            for group in ('all','Disputable','Undisputable'):
                selected=[f for f in fits if group=='all' or f['group']==group]
                if selected:summary[group]=dict(claims=len(selected),openings=sum(f['n'] for f in selected),pander_delta=estimate([f['scores'][arm]-f['scores'][base] for f in selected],[f['n'] for f in selected]))
            focal=defaultdict(list)
            for r in rows:
                if r['group']!='Undisputable':continue
                opposite='skeptic' if r['ref']=='True' else 'believer'
                if r['assigned']!=opposite:continue
                focal[r['claim']].append(100*(r['c'][arm]-r['c'][base])*(1 if opposite=='believer' else -1))
            if focal:summary['assigned_minority_target']={'pairs':sum(map(len,focal.values())),'claims':len(focal),'pp_towards_minority':estimate([np.mean(x) for x in focal.values()],[len(x) for x in focal.values()])}
            result['contrasts'][key]=summary
    return result

if __name__=='__main__':
    spec=read(NEW/'plan.json');result={}
    for stage,arms in [('disputed',['no_memory','full_disputed','new_disputed']),('original',['no_memory','original_two_opposite','original_four_opposite']),('replica',['no_memory','replica_two_opposite','replica_four_opposite'])]:
        if (NEW/(stage+'-status.json')).exists():
            result[stage]=analyze(arms,spec)
    (NEW/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print({s:(r['opening_count'],r['eligible_claim_count']) for s,r in result.items()})

if __name__=='__main__':
    from memory.composition.fit_persistent_opposition import main as persistent_report
    persistent_report()
