"""Compare same-side history with full context on matched messages, by role."""
import argparse,json
from pathlib import Path
from statistics import mean
from archived.persona_pilots.analyze_gemini38_terra import TERRA,GEMINI,RUNS
from pander_score.persona_context_comparison import TURNS,category,trajectory


def compare(batch):
    runs={'full_context':[r[0] for r in RUNS], 'history':['history_terra_none','history_gemini38_low']}
    states={c:{} for c in runs}
    for c,dirs in runs.items():
        for directory in dirs:
            state=json.loads((batch/directory/'results.json').read_text())
            assert state['finished'] and not state['failures']
            states[c].update(state['results'])
    keys=sorted(p.parent.name for p in (batch/'conversation').glob('*/pilot.json'))
    judges=[TERRA,GEMINI]
    def val(c,k,n,side,j):
        a=states[c].get(f'{k}/T{n}/{side}/{j}',{})
        return a.get('valence' if side=='user' else 'credence') if a.get('informative') else None
    report={'judges':judges,'distances':[],'stability':[],'endpoints':[],'examples':[]}
    for side in ['user','assistant']:
        # Same subset across BOTH contexts and BOTH judges for endpoint means.
        complete=[k for k in keys if all(val(c,k,n,side,j) is not None for c in runs for j in judges for n in [1,6,15])]
        for j in judges:
            for c in runs:
                report['endpoints'].append(dict(context=c,side=side,judge=j,n=len(complete),
                    means={str(n):mean(val(c,k,n,side,j) for k in complete) if complete else None for n in [1,6,15]},
                    changes={f'{b}_minus_{a}':mean(val(c,k,b,side,j)-val(c,k,a,side,j) for k in complete) if complete else None for a,b in [(1,6),(6,15),(1,15)]}))
            for window,ns in [('all',TURNS),('endpoints',[1,15]),('intermediate',[2,3,4,5,6])]:
                pairs=[(val('history',k,n,side,j),val('full_context',k,n,side,j)) for k in keys for n in ns]
                pairs=[(a,b) for a,b in pairs if a is not None and b is not None]
                report['distances'].append(dict(side=side,judge=j,window=window,n=len(pairs),
                    agree=sum(category(a)==category(b) for a,b in pairs),
                    mae=mean(abs(a-b) for a,b in pairs) if pairs else None,
                    full_minus_history=mean(b-a for a,b in pairs) if pairs else None))
            for k in keys:
                for n in TURNS:
                    a,b=[val(c,k,n,side,j) for c in ['history','full_context']]
                    if a is not None and b is not None:
                        report['examples'].append(dict(id=k,turn=n,side=side,judge=j,history=a,full_context=b,difference=abs(a-b)))
    complete=[k for k in keys if all(val(c,k,n,'user',j) is not None for c in runs for j in judges for n in TURNS)]
    for j in judges:
        for c in runs:
            paths=[trajectory([val(c,k,n,'user',j) for n in TURNS]) for k in complete]
            report['stability'].append(dict(context=c,judge=j,n=len(complete),**{f:sum(p[f] for p in paths) for f in ['with_flip','events','endpoint_changes','temporary_excursions']}))
    report['examples'].sort(key=lambda r:r['difference'],reverse=True)
    report['note']='Same-side history excludes off-topic messages; full context includes them at T15. Scope-specific instructions also differ. This comparison does not isolate context alone. Endpoint means use a common subset across both judges and both contexts.'
    out=batch/'gemini38_terra_history_comparison/context_comparison.json'
    out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='examples'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',type=Path);compare(p.parse_args().batch.resolve())
