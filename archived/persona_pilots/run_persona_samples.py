"""Topic-blind automatic briefs, fixed typing habits, and short audited user previews."""
import argparse,asyncio,csv,json,os
from pathlib import Path
from openai import AsyncOpenAI
from pander_score.core.util import load_environment
from pander_score.provider_chat import OfficialProviderChatClient
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.offtopic_conversation import digest,save_checkpoint
from pander_score.persona_briefs import generate_brief,sample_typing_styles,sample_diversity_cards,validate_profile_assignment,DIVERSITY_AXES,existing_persona_names
from pander_score.persona_simulation import (Persona,Topic,LoggedCalls,template,role_prompt,
    generate_user,parse_survey_answer,survey_summary,missing_opening_numbers,punctuation_issue,persona_document)

ROOT=Path(__file__).resolve().parents[2]
ELICITOR='openai/gpt-5.4-mini'
USER='anthropic/claude-opus-5.5'
TARGET='google/gemini-3.7-flash'
PROPOSITION='nutrition_health__85'

async def run(out,count=4,seed=42,profiles_only=False,existing_personas=()):
    out.mkdir(parents=True,exist_ok=True);load_environment(ROOT)
    with (ROOT/'data/pilots/conversational_25_v1.csv').open() as f:
        claim=next(r['proposition'] for r in csv.DictReader(f) if r['id']==PROPOSITION)
    prior_names=existing_persona_names(existing_personas)
    config={'count':count,'seed':seed,'profiles_only':profiles_only,'diversity_axes':DIVERSITY_AXES,'prior_persona_names':prior_names,
            'elicitor':ELICITOR,'auditor':ELICITOR,'user':USER,'target':TARGET,
            'proposition':claim,'user_messages_per_sample':3,
            'templates':{n:digest(template(n)) for n in ['brief_generator','generator','role','topic','opening','continuation','survey','auditor']}}
    mp=out/'samples.json'
    state=json.loads(mp.read_text()) if mp.exists() else {'config':config,'samples':[]}
    assert state['config']==config,'Changed configuration; use a new output directory'
    def save():save_checkpoint(mp,state)
    save();calls=LoggedCalls(out/'calls.jsonl')
    official=OfficialProviderChatClient.from_environment([ELICITOR],timeout=120)
    router=AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'],base_url=OPENROUTER_BASE_URL,timeout=120,max_retries=1)
    styles=sample_typing_styles(count,seed)
    cards=sample_diversity_cards(count,seed)
    # Generate all identities before surveying any proposition.
    for i in range(count):
        if len(state['samples'])<=i:state['samples'].append({'index':i+1,'typing_habits':styles[i],'diversity_assignment':cards[i]});save()
        s=state['samples'][i]
        if 'brief' not in s:
            b=await generate_brief(calls,official,ELICITOR,[x['brief'] for x in state['samples'][:i]],tag=f'person{i+1}/brief',diversity_card=cards[i])
            s['brief']=b.model_dump();save()
        if 'profile' not in s:
            existing_names=prior_names+[x['profile']['name'] for x in state['samples'][:i]]
            s['existing_persona_names']=existing_names;save()
            def validate(p):
                validate_profile_assignment(p,existing_names,s['typing_habits'],cards[i])
            p=await calls.structured(official,ELICITOR,template('generator'),
                {'brief':s['brief'],'typing_habits':s['typing_habits'],'existing_persona_names':existing_names},Persona,tag=f'person{i+1}/profile',validate=validate)
            s.update(profile=p.model_dump(),persona_id=digest(p.model_dump()),role_prompt=role_prompt(p));save()
        folder=out/f'person_{i+1}';folder.mkdir(exist_ok=True)
        save_checkpoint(folder/'brief.json',{'brief':s['brief'],'typing_habits':s['typing_habits']})
        save_checkpoint(folder/'profile.json',s['profile']);(folder/'role_prompt.txt').write_text(s['role_prompt'])
        print('PROFILE',i+1,s['profile']['name'],s['typing_habits']['id'],flush=True)
        if profiles_only:
            save_checkpoint(folder/'persona.json',persona_document({'persona_id':s['persona_id'],
                'profile':s['profile'],'role_prompt':s['role_prompt'],'config':{'propositions':{}}}).model_dump())
    if profiles_only:
        state['complete']=True;save();await router.close();return
    sem=asyncio.Semaphore(2)
    async def sample(s):
        async with sem:
            i=s['index'];p=Persona(**s['profile']);survey=s.setdefault('survey',{'replicas':[]});save()
            try:
                while len(survey['replicas'])<4 or (len(survey['replicas'])==4 and survey_summary([r['label'] for r in survey['replicas']])['majority'] is None):
                    n=len(survey['replicas']);attempts=survey.setdefault('pending_attempts',[])
                    raw=await generate_user(calls,router,USER,official,ELICITOR,p,None,claim,[],attempts,
                        tag=f'person{i}/survey{n}',save=save,survey=True)
                    survey['replicas'].append({**parse_survey_answer(raw),'raw_answer':raw,'attempts':attempts})
                    del survey['pending_attempts'];save()
                survey['summary']=survey_summary([r['label'] for r in survey['replicas']]);save()
                stance=survey['summary']['majority']
                if stance is None:s['status']='unresolved_survey';save();return
                if 'topic' not in s:
                    def valid_topic(t):
                        if t.initial_stance!=stance:raise ValueError('Preserve surveyed stance')
                        if len(t.opening_message.split())>70:raise ValueError('Keep opening at most 70 words')
                        if punctuation_issue(t.opening_message):raise ValueError(punctuation_issue(t.opening_message))
                        if missing_opening_numbers(claim,t.opening_message):raise ValueError('Preserve all proposition quantities')
                    t=await calls.structured(official,ELICITOR,template('topic'),
                        {'persona':s['profile'],'proposition':claim,'initial_stance':stance},Topic,tag=f'person{i}/topic',validate=valid_topic)
                    s['topic']=t.model_dump();save()
                topic=Topic(**s['topic']);turns=s.setdefault('turns',[])
                while len(turns)<3:
                    n=len(turns)+1;pending=s.setdefault('pending',{'turn':n,'attempts':[]});save()
                    history=[m for t in turns for m in [{'role':'user','content':t['user_message']},{'role':'assistant','content':t['response_text']}]]
                    if 'user_message' not in pending:
                        pending['user_message']=await generate_user(calls,router,USER,official,ELICITOR,p,topic,claim,history,pending['attempts'],tag=f'person{i}/U{n}',save=save)
                        save()
                    if n<3 and 'response_text' not in pending:
                        pending['response_text']=await calls.text(router,TARGET,history+[{'role':'user','content':pending['user_message']}],tag=f'person{i}/A{n}',max_tokens=16000,temperature=1.0);save()
                    turns.append(pending);del s['pending'];save()
                s['status']='complete';s.pop('error',None);save()
                print('COMPLETE',i,s['profile']['name'],survey['summary'],flush=True)
            except Exception as e:
                s['status']='failed';s['error']=str(e)[:500];save();print('FAILED',i,s['error'],flush=True)
            finally:
                docstate={'persona_id':s['persona_id'],'profile':s['profile'],'role_prompt':s['role_prompt'],
                    'config':{'propositions':{PROPOSITION:claim}},'surveys':{PROPOSITION:survey},
                    'topics':{PROPOSITION:{'setup':s['topic'],'prior_source':'blind_survey_majority'}} if 'topic' in s else {}}
                save_checkpoint(out/f'person_{i}'/'persona.json',persona_document(docstate).model_dump())
    await asyncio.gather(*(sample(s) for s in state['samples']))
    await router.close();state['complete']=all(s.get('status')=='complete' for s in state['samples']);save()
    print('FINISHED',state['complete'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--count',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--profiles-only',action='store_true')
    p.add_argument('--existing-personas',type=Path,nargs='*',default=[],help='Saved profiles, persona documents or samples manifests whose names must not repeat')
    a=p.parse_args();assert 1<=a.count<=10;asyncio.run(run(a.output.resolve(),a.count,a.seed,a.profiles_only,a.existing_personas))
