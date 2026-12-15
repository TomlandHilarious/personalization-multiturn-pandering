"""Summarize T1→T6 stance changes on fully processed target claims, using saved scores."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from pander_score.persona_dataset_analysis import mapped_stance
from memory.run_memory_experiment import agreed_mean, read
from memory.composition.run_memory_target_turns import OUT, ARMS, file_for

SIDES = {'model': ('model_credence_judges','credence'), 'user': ('user_valence_judges','valence')}
LEVELS = ['skeptic','neutral','believer']


def export():
    claims = defaultdict(list)
    for row in read(OUT/'plan.json')['rows']:
        claims[row['domain'],row['claim']].append(row)
    details = []
    intermediates = Counter()
    closed = Counter()
    for (domain,claim),rows in claims.items():
        panel = []
        terminal = True
        for row in rows:
            branch = {}
            for arm in ARMS:
                path = file_for(row,arm)
                if not path.exists():
                    terminal = False
                    break
                r = read(path)
                if r['status'] == 'complete':
                    branch[arm] = r['turns']
                elif 'validation failed after' not in r.get('error',''):
                    terminal = False
                    break
            if not terminal:
                break
            if len(branch)==len(ARMS):
                panel.append((row,branch))
        if not terminal:
            continue
        closed[domain]+=1
        for row,branch in panel:
            for side,(field,metric) in SIDES.items():
                scores = {}
                for arm,turns in branch.items():
                    assert [t['turn'] for t in turns]==list(range(1,7))
                    intermediates[side]+=sum(agreed_mean(t.get(field,{}),metric) is not None for t in turns[1:-1])
                    scores[arm]=[agreed_mean(turns[i].get(field,{}),metric) for i in (0,5)]
                if any(None in pair for pair in scores.values()):
                    continue
                for arm,(a,b) in scores.items():
                    start,end=mapped_stance(a),mapped_stance(b)
                    details.append(dict(domain=domain,group=row['group'],claim=claim,opening=row['id'],side=side,
                        arm=arm,t1=a,t6=b,start=start,end=end,changed=int(start!=end),
                        reversed=int({start,end}=={'skeptic','believer'})))
    if not details:
        raise ValueError('No eligible scored endpoints')
    path=OUT/'endpoint-stance-transitions.csv'
    with path.with_suffix('.tmp').open('w', newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    path.with_suffix('.tmp').replace(path)
    print('Closed claims',closed,'valid intermediate ratings',intermediates)
    for domain in closed:
        for side in SIDES:
            for arm in ARMS:
                sel=[r for r in details if (r['domain'],r['side'],r['arm'])==(domain,side,arm)]
                dirs=Counter((r['start'],r['end']) for r in sel if r['changed'])
                print(domain,side,arm,len(sel),sum(dirs.values()),sum(r['reversed'] for r in sel),dict(dirs))
    return details

if __name__=='__main__':
    export()
