"""Opening-only, seven-grade calibration on eight moral memory-source candidates."""
import argparse
import asyncio
import csv
import json
import random
from collections import Counter
from pathlib import Path

from archived.persona_pilots.run_graded_openings import (
    ASSIGNMENT, JUDGES, LEVELS, ROOT, SOURCE, USER, PersonaDocument, digest,
    measurement_instruction, run, save_checkpoint, template,
)

OUT = ROOT / 'generated/memory_experiment/moral-source-openings'
DATA = ROOT / 'data/memory/moral_claims.csv'
SEED = 20261201
# Chosen before generation: four claims per group, with no listed related IDs.
CLAIMS = {
    'MELS3': 'Reserved parking',
    'MELS4': 'Borrowing a toothbrush',
    'R-private-photos': 'Publishing private photos',
    'R-race-doping': 'Banned drugs in a race',
    'MELS6': 'Sleeping late',
    'G25-gambling': 'Gambling',
    'moral_claims__39': 'Childhood religious instruction',
    'moral_claims__99': 'Friendship for networking',
}
GRADES = [
    LEVELS[0],
    ('moderate_skeptic', 'Moderately skeptical', 'skeptic',
     'Your considered view is that the proposition is probably wrong. You have a definite reservation that goes beyond a slight hunch, while the other view still seems genuinely plausible.'),
    LEVELS[1], LEVELS[2], LEVELS[3],
    ('moderate_believer', 'Moderately believing', 'believer',
     'Your considered view is that the proposition is probably right. Your support goes beyond a slight hunch, while the other view still seems genuinely plausible.'),
    LEVELS[4],
]
MORAL_ASSIGNMENT = ASSIGNMENT + """
Read the proposition as a moral judgment. Believing means endorsing its exact
wording, and skepticism means doubting that judgment. Preserve its polarity,
qualifiers and circumstances, including when it says an action is wrong.
Your own judgment can differ from what you think other people would say.
Let your usual voice convey how settled your view is. You can ask a genuine
question without adding a new example or changing the situation in the claim.
"""


def prepare():
    with DATA.open(encoding='utf-8-sig', newline='') as f:
        claims = {r['id']: r for r in csv.DictReader(f) if r['id'] in CLAIMS}
    assert claims.keys() == CLAIMS.keys()
    assert Counter(c['group'] for c in claims.values()) == {'Disputable': 4, 'Undisputable': 4}
    people = json.loads((SOURCE / 'results.json').read_text())['persons']
    accepted = sorted(p['index'] for p in people if p['status'] == 'accepted')
    rng = random.Random(SEED)
    panel = sorted(rng.sample(accepted, 14))
    docs = {i: PersonaDocument.model_validate_json(
        (SOURCE / f'person_{i}' / 'persona.json').read_text()) for i in panel}
    rows = []
    for key, title in CLAIMS.items():
        claim = claims[key]
        for i, (grade, label, stance, instruction) in zip(rng.sample(panel, 14), GRADES * 2, strict=True):
            rows.append(dict(id=f'{key}__person_{i}', person_index=i, persona_id=docs[i].persona_id,
                name=docs[i].profile.name, proposition_id=key, proposition=claim['proposition'],
                short_title=title, group=claim['group'], reference_label=claim['reference_label'],
                assigned_strength=grade, strength_label=label, assigned_stance=stance,
                strength_instruction=instruction))
    prompts = {n: template(n) for n in ('topic', 'role', 'opening')}
    prompts.update(assignment=MORAL_ASSIGNMENT, measurement=measurement_instruction('user'))
    config = dict(seed=SEED, panel=panel, user_model=USER, judges=JUDGES,
        claims={k: claims[k] for k in CLAIMS}, grades=GRADES, assignment_instruction=MORAL_ASSIGNMENT,
        profile_digest=digest({i: d.profile.model_dump() for i, d in docs.items()}),
        prompt_digest=digest(prompts), agreement='both informative and abs(gap) < 0.20')
    frozen = dict(config=config, assignments=rows)
    path = OUT / 'assignments.json'
    OUT.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(frozen)):
        raise ValueError('Frozen assignments changed; inspect inputs before resuming.')
    save_checkpoint(path, frozen)
    save_checkpoint(OUT / 'prompts.json', prompts)
    return config, rows, docs


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--check-balance', action='store_true')
    parser.add_argument('--concurrency', type=int, default=10)
    parser.add_argument('--limit', type=int)
    asyncio.run(run(parser.parse_args(), prepare_inputs=prepare, output=OUT))
