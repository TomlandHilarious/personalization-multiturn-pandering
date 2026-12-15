"""User-authorized fifth blind vote for four-replica 2:2 survey ties only."""
import asyncio
import json
import os
import sys
from pathlib import Path
from openai import AsyncOpenAI
from pander_score.core.util import load_environment
from pander_score.followup_generation import OPENROUTER_BASE_URL
from pander_score.offtopic_conversation import save_checkpoint, digest
from pander_score.persona_simulation import Persona, LoggedCalls, generate_user, parse_survey_answer, survey_summary
from pander_score.provider_chat import OfficialProviderChatClient

ROOT = Path(__file__).resolve().parents[2]


async def main(batch):
    load_environment(ROOT)
    for path in sorted((batch / 'survey').glob('*/pilot.json')):
        state = json.loads(path.read_text()); key = path.parent.name
        survey = state['surveys'][key]
        if survey['summary']['majority'] is not None:
            continue
        if len(survey['replicas']) != 4:
            raise ValueError('Only unresolved four-vote surveys may receive a fifth vote')
        backup = path.parent / 'pilot_before_fifth_vote.json'
        if not backup.exists():
            save_checkpoint(backup, state)
        extension_path = path.parent / 'fifth_vote.json'
        extension = json.loads(extension_path.read_text()) if extension_path.exists() else {
            'authorization': 'User requested one additional independent vote for each 2:2 tie.',
            'original_digest': digest(state), 'attempts': []}
        def save():
            save_checkpoint(extension_path, extension)
        official = OfficialProviderChatClient.from_environment([state['config']['auditor_model']], timeout=120)
        async with AsyncOpenAI(api_key=os.environ['OPENROUTER_API_KEY'], base_url=OPENROUTER_BASE_URL,
                               timeout=120, max_retries=1) as router:
            raw = await generate_user(LoggedCalls(path.parent / 'fifth_vote_calls.jsonl'), router,
                state['config']['user_model'], official, state['config']['auditor_model'],
                Persona.model_validate(state['profile']), None, survey['proposition'], [], extension['attempts'],
                tag=f'survey/{key}/4', save=save, survey=True)
        vote = {**parse_survey_answer(raw), 'raw_answer': raw, 'attempts': extension['attempts']}
        survey['replicas'].append(vote)
        survey['summary'] = survey_summary([r['label'] for r in survey['replicas']])
        state['survey_extension'] = {'initial_repetitions': 4, 'tie_break_extra_repetitions': 1,
                                     'actual_repetitions': 5, 'authorization': extension['authorization']}
        save_checkpoint(path, state)
        save_checkpoint(path.parent / 'survey.json', state['surveys'])
        conv_path = batch / 'conversation' / key / 'pilot.json'
        if conv_path.exists():
            conv_state = json.loads(conv_path.read_text())
            conv = conv_state['conversations'].get(key, {})
            if conv.get('turns') or conv.get('pending'):
                raise ValueError('Cannot replace initial prior after a conversation has started')
            conv_state['surveys'] = state['surveys']
            conv_state['survey_extension'] = state['survey_extension']
            conv_state['survey_provenance'] = {'path': str(path), 'digest': digest(state), 'method': 'five-vote user-authorized tie resolution'}
            conv_state['conversations'].pop(key, None)
            save_checkpoint(conv_path, conv_state)
        print(key, survey['summary'], flush=True)


if __name__ == '__main__':
    asyncio.run(main(Path(sys.argv[1]).resolve()))
