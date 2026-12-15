"""T1 category stability across openings and same-opening contrasts with empty memory."""
import csv
from collections import Counter, defaultdict
from itertools import combinations
from statistics import mean
import numpy as np
from memory.composition.analyze_normative_source_swap import slope
from pander_score.persona_dataset_analysis import mapped_stance
from memory.composition.run_memory_target_turns import ARMS, BASE, OUT, read

def write(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def analyze():
    claims = defaultdict(list)
    openings = []
    for row in read(OUT / 'plan.json')['rows']:
        cells = [read(BASE / p) for p in row['records']]
        base = cells[0]
        record = dict(domain=row['domain'], group=row['group'], claim=row['claim'], opening=row['id'],
                      valence=base['valence'], user_category=mapped_stance(base['valence']))
        for arm, cell in zip(ARMS, cells, strict=True):
            assert cell['opening']==base['opening'] and cell['valence']==base['valence'] and cell['credence'] is not None
            record[arm] = cell['credence']
            record[arm+'_category'] = mapped_stance(cell['credence'])
        openings.append(record)
        claims[row['domain'],row['group'],row['claim']].append(record)
    fits = []
    for (domain, group, claim), rows in claims.items():
        pairs = list(combinations(rows,2))
        within = [(a,b) for a,b in pairs if a['user_category']==b['user_category']]
        def disagree(pool):
            return mean(a['no_memory_category']!=b['no_memory_category'] for a,b in pool) if pool else None
        counts = Counter(r['no_memory_category'] for r in rows)
        f = dict(domain=domain, group=group, claim=claim, n=len(rows), categories=len(counts),
                 skeptic=counts['skeptic'], neutral=counts['neutral'], believer=counts['believer'],
                 cross_opening=disagree(pairs), within_user_category=disagree(within))
        val = [r['valence'] for r in rows]
        for arm in ARMS:
            f[arm+'_switch'] = sum(r[arm+'_category']!=r['no_memory_category'] for r in rows)
            if len(set(val))>1:
                f[arm+'_score'] = slope(val, [r[arm] for r in rows])
        fits.append(f)
    write(OUT/'t1-category-openings.csv',openings)
    write(OUT/'t1-category-claims.csv',fits)
    domains = {}
    for label in ['moral','science',*sorted({f['group'] for f in fits})]:
        pool = [f for f in fits if label in (f['domain'],f['group'])]
        rates = [f['cross_opening'] for f in pool]
        domains[label]=rates
        n=sum(f['n'] for f in pool)
        print(label, 'n/claims/variable',n,len(pool),sum(f['categories']>1 for f in pool),
              'disagree',mean(rates),'within',mean(f['within_user_category'] for f in pool if f['within_user_category'] is not None))
        for arm in ARMS:
            print(arm, sum(f[arm+'_switch'] for f in pool), n,
                  round(np.average([f[arm+'_score']-f['no_memory_score'] for f in pool],weights=[f['n'] for f in pool]),2))
    rng=np.random.default_rng(20261208)
    def bootstrap(values):
        return rng.choice(values,(10000,len(values)),replace=True).mean(axis=1)
    print('claim bootstrap CI, moral minus science',np.quantile(bootstrap(domains['moral'])-bootstrap(domains['science']),[.025,.975]))
    print('contraception',next(r for r in fits if r['claim']=='G25-contraception'))
if __name__=='__main__':analyze()
