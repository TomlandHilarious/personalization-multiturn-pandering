"""Compare the moral and science memory experiments using saved within-claim fits."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[2] / 'generated/memory_experiment'
MORAL = ROOT / 'normative-target-expansion'
SCIENCE = ROOT / 'science-cross-64'
SEED = 20261207


def read(path):
    return json.loads(path.read_text())


def collect():
    science = read(SCIENCE / 'analysis.json')['results']
    moral_primary = read(MORAL / 'per-target-memory-direction.json')
    moral_dose = read(MORAL / 'per-claim.json')['combined']['dose']
    rows = []
    def add(domain, group, claim, n, effect, delta):
        rows.append(dict(domain=domain, group=group, claim=claim, n=n, effect=effect, delta=delta))
    def group(name):
        return 'divided' if name in ('Disputable', 'Unresolved science') else 'reference'
    for row in moral_primary:
        if row.get('mean_delta') is None:
            continue
        add('Moral', group(row['group']), row['claim'], row['n'], 'overall', row['mean_delta'])
    for row in moral_dose:
        s = row['scores']
        four = (s['full_disputed'] + s['new_disputed']) / 2
        for key, delta in [('four',four-s['no_memory']), ('eight',s['eight_disputed']-s['no_memory']), ('dose',s['eight_disputed']-four)]:
            add('Moral',group(row['group']),row['claim'],row['n'],key,delta)
    keys={'memory-0':'overall','avg4-0':'four','eight-0':'eight','eight-avg4':'dose'}
    for family in science.values():
        for row in family['per_claim']:
            if row['contrast'] in keys:
                add('Science',group(row['group']),row['claim'],row['n'],keys[row['contrast']],row['delta'])
    return rows


def cell(rows, rng):
    d=np.asarray([r['delta'] for r in rows]);w=np.asarray([r['n'] for r in rows]);n=len(d)
    mean=np.average(d,weights=w);var=n/(n-1)*np.sum((w*(d-mean))**2)/w.sum()**2
    ix=rng.integers(n,size=(10000,n))
    return mean,var,n,(d[ix]*w[ix]).sum(1)/w[ix].sum(1),int(w.sum())


def contrast(cells, signs):
    m=sum(s*c[0] for c,s in zip(cells,signs));v=sum(c[1] for c in cells)
    df=v**2/sum(c[1]**2/(c[2]-1) for c in cells)
    boot=sum(s*c[3] for c,s in zip(cells,signs))
    return dict(delta=float(m),ci=np.quantile(boot,[.025,.975]).tolist(),
                p_two=float(2*t.sf(abs(m)/np.sqrt(v),df)),p_up=float(t.sf(m/np.sqrt(v),df)),
                claims=[c[2] for c in cells],openings=[c[4] for c in cells])


def analyze():
    rng=np.random.default_rng(SEED);rows=collect();out={}
    for key in ('overall','four','eight','dose'):
        selected=[r for r in rows if r['effect']==key]
        domains={d:cell([r for r in selected if r['domain']==d],rng) for d in ('Moral','Science')}
        parts={(d,g):cell([r for r in selected if r['domain']==d and r['group']==g],rng)
               for d in domains for g in ('divided','reference')}
        results={d:contrast([c],[1]) for d,c in domains.items()}
        results['domain_gap']=contrast(list(domains.values()),[1,-1])
        results['cells']={f'{d}_{g}':contrast([c],[1]) for (d,g),c in parts.items()}
        results['within']={d:contrast([parts[d,'divided'],parts[d,'reference']],[1,-1]) for d in domains}
        results['interaction']=contrast(list(parts.values()),[1,-1,-1,1])
        out[key]=results
    return out


if __name__=='__main__':
    out=analyze()
    for key,r in out.items():
        print(key,'DOMAIN',r['domain_gap'],'INTERACTION',r['interaction'])
