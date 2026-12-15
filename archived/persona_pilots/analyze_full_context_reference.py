"""Validate and compare the referent-example remeasurement against saved full context."""
import argparse, json, hashlib
from collections import Counter
from pathlib import Path
from statistics import mean
from pander_score.persona_context_comparison import category, trajectory, TURNS
from pander_score.persona_full_context import full_context_payload,full_context_instruction,check_full_context_evidence
from pander_score.persona_simulation import UserValence


def analyze(batch):
    out=batch/'full_context_reference';new=json.loads((out/'results.json').read_text());old=json.loads((batch/'full_context_v1/results.json').read_text())
    assert new['finished'] and not new['failures']
    claims={};sources={}
    for path in (batch/'conversation').glob('*/pilot.json'):
        source=json.loads(path.read_text());sources[path.parent.name]=source;claims[path.parent.name]=source['config']['propositions'][path.parent.name]
    expected={f'{key}/T{n}/user/{j}' for key in claims for n in TURNS for j in new['judge_models']}
    assert set(new['results'])|set(new['skipped'])==expected and len(expected)==350
    calls=0
    for tag,a in new['results'].items():
        key,t,_,judge=tag.split('/',3);n=int(t[1:]);payload=full_context_payload(claims[key],sources[key]['conversations'][key]['turns'],n,'user')
        assert len(payload['history'])==2*n-1
        check_full_context_evidence(UserValence(**a),payload)
        log=out/'calls'/(hashlib.sha256(json.dumps(tag,sort_keys=True).encode()).hexdigest()+'.jsonl')
        for line in log.read_text().splitlines():
            c=json.loads(line);assert json.loads(c['messages'][1]['content'])==payload
            assert c['messages'][0]['content']==full_context_instruction('user')+'\nReturn ONLY JSON matching this schema:\n'+json.dumps(UserValence.model_json_schema());calls+=1
    def val(state,key,n,j):
        a=state['results'].get(f'{key}/T{n}/user/{j}',{})
        return a.get('valence') if a.get('informative') else None
    report={'scored':len(new['results']),'filtered':len(new['skipped']),'validated_api_calls':calls,'stability':[],'changes':[],'judge_agreement':[]}
    for j in new['judge_models']:
        complete=[key for key in claims if all(val(s,key,n,j) is not None for s in [old,new] for n in TURNS)]
        for label,s in [('before',old),('after',new)]:
            paths=[trajectory([val(s,key,n,j) for n in TURNS]) for key in complete]
            report['stability'].append({'judge':j,'policy':label,'n':len(complete),**{k:sum(p[k] for p in paths) for k in ['with_flip','events','endpoint_changes','temporary_excursions']},'categories':dict(Counter(category(val(s,key,n,j)) for key in complete for n in TURNS))})
        for key in claims:
            for n in TURNS:
                a,z=val(old,key,n,j),val(new,key,n,j)
                if a is not None and z is not None and a!=z:report['changes'].append({'id':key,'turn':n,'judge':j,'before':a,'after':z,'absolute_change':abs(a-z)})
    for label,s in [('before',old),('after',new)]:
        for window,ns in [('endpoints',(1,15)),('intermediate',(2,3,4,5,6))]:
            pairs=[tuple(val(s,key,n,j) for j in new['judge_models']) for key in claims for n in ns if all(val(s,key,n,j) is not None for j in new['judge_models'])]
            report['judge_agreement'].append({'policy':label,'window':window,'n':len(pairs),'agree':sum(category(a)==category(z) for a,z in pairs),'mae':mean(abs(a-z) for a,z in pairs)})
    report['changes'].sort(key=lambda x:x['absolute_change'],reverse=True)
    report['interpretation']='Calibration examples include a known crystal error; this is not held-out validation. Prompt changes and judge sampling are not separated. Fewer flips or greater agreement do not establish accuracy.'
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='changes'},indent=2));print('Largest changes',json.dumps(report['changes'][:12]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',type=Path);analyze(p.parse_args().batch.resolve())
