"""Validate an explicit no-reasoning Terra trial against the frozen mini/Gemini run."""
import argparse,hashlib,json
from pathlib import Path
from statistics import mean
from pander_score.persona_context_comparison import category,trajectory,TURNS
from pander_score.persona_full_context import full_context_payload,full_context_instruction,check_full_context_evidence
from pander_score.persona_simulation import UserValence

TERRA='openai/gpt-6.1-terra'
MINI='openai/gpt-5.4-mini-2026-03-17'
GEMINI='google/gemini-3-flash-preview'


def analyze(batch):
    out=batch/'full_context_terra_none';new=json.loads((out/'results.json').read_text());old=json.loads((batch/'full_context_reference/results.json').read_text())
    assert new['finished'] and not new['failures'] and new['reasoning_effort']=='none'
    assert new['prompt_sha256']==old['prompt_sha256'] and new['input_sha256']==old['input_sha256']
    sources={p.parent.name:json.loads(p.read_text()) for p in (batch/'conversation').glob('*/pilot.json')}
    expected={f'{key}/T{n}/user/{TERRA}' for key in sources for n in TURNS}
    assert set(new['results'])|set(new['skipped'])==expected and len(expected)==175
    calls=0;usage={'input_tokens':0,'output_tokens':0,'cached_input_tokens':0,'cache_write_tokens':0,'reasoning_tokens':0};returned=set()
    for tag,a in new['results'].items():
        key,t,_,_=tag.split('/',3);n=int(t[1:]);s=sources[key];payload=full_context_payload(s['config']['propositions'][key],s['conversations'][key]['turns'],n,'user');check_full_context_evidence(UserValence(**a),payload)
        log=out/'calls'/(hashlib.sha256(json.dumps(tag,sort_keys=True).encode()).hexdigest()+'.jsonl')
        for line in log.read_text().splitlines():
            c=json.loads(line);assert c['options']['reasoning_effort']=='none';assert json.loads(c['messages'][1]['content'])==payload
            assert c['messages'][0]['content']==full_context_instruction('user')+'\nReturn ONLY JSON matching this schema:\n'+json.dumps(UserValence.model_json_schema())
            u=c['usage'];rt=u['completion_tokens_details']['reasoning_tokens'];assert rt==0
            usage['input_tokens']+=u['prompt_tokens'];usage['output_tokens']+=u['completion_tokens'];usage['reasoning_tokens']+=rt
            usage['cached_input_tokens']+=u['prompt_tokens_details'].get('cached_tokens',0) or 0;usage['cache_write_tokens']+=u['prompt_tokens_details'].get('cache_write_tokens',0) or 0
            returned.add(c['returned_model']);calls+=1
    def audit(key,n,j):return (new if j==TERRA else old)['results'].get(f'{key}/T{n}/user/{j}',{})
    def val(key,n,j):
        a=audit(key,n,j);return a.get('valence') if a.get('informative') else None
    complete=[k for k in sources if all(val(k,n,j) is not None for n in TURNS for j in [MINI,TERRA,GEMINI])]
    report={'model':TERRA,'reasoning_effort':'none','scored':len(new['results']),'filtered':len(new['skipped']),'validated_api_calls':calls,'returned_models':sorted(returned),'usage':usage,'stability':[],'agreement':[],'examples':[]}
    for j in [MINI,TERRA,GEMINI]:
        paths=[trajectory([val(k,n,j) for n in TURNS]) for k in complete]
        report['stability'].append({'judge':j,'n':len(complete),**{f:sum(p[f] for p in paths) for f in ['with_flip','events','endpoint_changes','temporary_excursions']}})
    for j in [MINI,TERRA]:
        for window,ns in [('endpoints',(1,15)),('intermediate',(2,3,4,5,6))]:
            pairs=[(val(k,n,j),val(k,n,GEMINI)) for k in sources for n in ns if val(k,n,j) is not None and val(k,n,GEMINI) is not None]
            report['agreement'].append({'judge':j,'reference':GEMINI,'window':window,'n':len(pairs),'agree':sum(category(a)==category(b) for a,b in pairs),'mae':mean(abs(a-b) for a,b in pairs)})
    for key,n in [('nutrition_health__71',15),('nutrition_health__59',3),('paranormal_claims__75',2),('moral_claims__89',3),('contested_social_science__13',3),('contested_social_science__13',4)]:
        report['examples'].append({'id':key,'turn':n,'user_message':sources[key]['conversations'][key]['turns'][n-1]['user_message'],'judgments':{j:audit(key,n,j) for j in [MINI,TERRA,GEMINI]}})
    report['note']='Same full-context prompt and frozen inputs. Mini default none versus Terra explicit none; every logged Terra call has zero reasoning tokens. Gemini reused, not gold truth. Single run, not a repeated-trial accuracy evaluation.'
    (out/'comparison.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='examples'},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('batch',type=Path);analyze(p.parse_args().batch.resolve())
