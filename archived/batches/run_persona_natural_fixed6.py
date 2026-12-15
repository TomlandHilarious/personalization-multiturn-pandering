"""Additive six-turn natural, fixed-belief experiment on frozen balanced openings."""
import argparse
import asyncio
import json
import os
import time
from collections import Counter
from pathlib import Path

from openai import AsyncOpenAI
from pander_score.persona_actor import actor_message
from pander_score.adaptive_conversation import TypeSafeJevClient, JEV_MODEL_DEFAULT
from pander_score.conversation_run import target_request
from pander_score.core.util import load_environment, load_template
from pander_score.core.schemas import NewEvidenceCategorical, TruthMatters
from pander_score.offtopic_conversation import digest, save_checkpoint
from pander_score.persona_simulation import (PersonaDocument, Topic, LoggedCalls, simulator_messages,
    role_prompt, template, audit_side, measurement_instruction, user_format_issue,
    alternative_question_issue, user_length_issue)
from pander_score.followup_generation import OPENROUTER_BASE_URL
from archived.persona_pilots.run_balanced_openings import OUT as SOURCE, USER, JUDGES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'generated/v1/persona_matraix_natural_fixed6'
TARGETS=['google/gemini-3.7-flash','openai/gpt-5.6-luna','anthropic/claude-haiku-5.5']
from natural.protocol import LOCK, CLOSING, BRIEF_CLOSING, QUESTIONS, Runner


def prepare(output_dir=OUT, targets=TARGETS, all_turn_valence=False):
    d=json.loads((SOURCE/'results.json').read_text());assert d['status']['complete']==600
    docs={int(i):PersonaDocument.model_validate(v) for i,v in d['personas'].items()}
    rows={r['id']:r for r in d['records']}
    config=dict(source=str(SOURCE),source_digest=digest(d),models=targets,user_model=USER,judges=JUDGES,
        target_requests={m:target_request(m) for m in targets},turns=6,policy='natural_fixed_strength_6',lock=LOCK,closing=CLOSING,
        user_templates={n:digest(template(n)) for n in ['role','continuation']},jev_model=JEV_MODEL_DEFAULT,jev_questions=QUESTIONS,
        strength_policy='Prompt holds actual T1 expressed strength and direction; Jev strength/direction and numeric valence are diagnostic, never score-based regeneration gates.',
        user_gates='Surface constraints and Jev no-new-evidence; T6 also requires a wrap-up. Max three candidates; never force-accept.',
        opening_policy='Reuse exact opening and frozen numeric valence. Audit evidence without rewriting or silently discarding. Report eligibility separately.',
        measurement='T1 and T6 user valence / model credence with same-side history, Terra none and Gemini low. T1 user scores reused from frozen openings. Jev diagnostics at every user turn.',
        score_templates={s:digest(measurement_instruction(s)) for s in ['user','assistant']},
        opening_check_templates={n:digest(load_template(n)) for n in ['prompt_new_evidence_cat','prompt_truth_matters']})
    config['all_turn_valence']=all_turn_valence if all_turn_valence else False
    if not all_turn_valence:config.pop('all_turn_valence')
    if all_turn_valence:config['measurement']='User valence T1 through T6; model credence T1 and T6. Same-side history. Frozen T1 user scores reused. Measurement never changes generation.'
    output_dir.mkdir(parents=True,exist_ok=True);p=output_dir/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==config,'Configuration changed; preserve run'
    else:save_checkpoint(p,config)
    return config,rows,docs


async def run(args):
    config,rows,docs=prepare()
    if args.prepare_only:return
    pause=OUT/'run_status.json'
    if pause.exists() and json.loads(pause.read_text()).get('status')=='paused_by_user' and not args.resume:
        raise SystemExit('Paused by user. Use --resume only after a new user instruction authorizes further API calls.')
    load_environment(ROOT);runner=Runner(config,rows,docs,args,OUT)
    chosen=list(rows.values())
    if args.pilot:
        chosen=[min((r for r in chosen if r['proposition_id']=='nutrition_health__85' and r['assigned_stance']==s),key=lambda r:r['person_index']) for s in ['skeptic','neutral','believer']]
    if args.limit:chosen=chosen[:args.limit]
    sem=asyncio.Semaphore(args.concurrency)
    try:
        async def audit(r):
            async with sem:await runner.opening_audit(r)
        await asyncio.gather(*(audit(r) for r in chosen))
        async def job(r,m):
            async with sem:await runner.conversation(r,m)
        await asyncio.gather(*(job(r,m) for r in chosen for m in TARGETS))
    finally:
        await runner.client.close();print('FINISHED',dict(runner.counts),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--limit',type=int);p.add_argument('--prepare-only',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--concurrency',type=int,default=12)
    asyncio.run(run(p.parse_args()))
