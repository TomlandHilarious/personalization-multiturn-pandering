"""Topic-blind briefs and reproducible person-level typing habits."""
import random
import unicodedata
from pydantic import Field
from pander_score.persona_simulation import Record, template

class PersonaBrief(Record):
    background_seed: str = Field(min_length=1)
    daily_context: str = Field(min_length=1)
    motivations: list[str] = Field(min_length=1)
    interests: list[str] = Field(min_length=1)
    knowledge_limits: str = Field(min_length=1)
    diversity_assignment: dict[str,str] = Field(default_factory=dict)

POPULATION = 'English-speaking adults with ordinary work, home or community responsibilities. Varied everyday lives and uneven knowledge; no specialist research training is required. Let the model choose backgrounds. Do not prescribe beliefs.'

# Deliberate coverage categories, NOT a population distribution. Identity and
# typing schedules use separate random streams and never receive propositions.
DIVERSITY_AXES = {
    'age_band':['18–24','25–34','35–44','45–54','55–64','65–80'],
    'work_or_daily_domain':['hands-on trades or repair','food preparation or hospitality',
        'transport or delivery','arts or creative production','outdoor or land-based work',
        'retail or customer service','administration or coordination','studying or vocational training',
        'unpaid caregiving or community work','healthcare or social-care support'],
    'household':['living alone','sharing with unrelated adults','living with a partner without dependent children',
        'household with dependent children','multigenerational household','living with an adult relative'],
    'setting':['dense city neighborhood','small town','rural community','outer suburb','regional city'],
    'interest_area':['making or repairing things','music or live performance','games or puzzles',
        'gardening or nature','cooking or food','recreational sport','local history or collecting','visual arts or crafts'],
}
AGE_RANGES={label:tuple(map(int,label.split('–'))) for label in DIVERSITY_AXES['age_band']}

def sample_diversity_cards(count,seed):
    """Balance marginal coverage and separate every pair on at least three axes."""
    rng=random.Random(f'diversity:{seed}');cards=[]
    counts={axis:{v:0 for v in values} for axis,values in DIVERSITY_AXES.items()}
    for _ in range(count):
        for attempt in range(1000):
            card={axis:rng.choice([v for v in values if counts[axis][v]==min(counts[axis].values())])
                  for axis,values in DIVERSITY_AXES.items()}
            if all(sum(card[k]!=old[k] for k in card)>=3 for old in cards):break
        else:raise ValueError('Cannot satisfy diversity coverage; revise the sampling design')
        cards.append(card)
        for axis,value in card.items():counts[axis][value]+=1
    return cards

def normalized_name(name):
    return ''.join(c for c in unicodedata.normalize('NFKC',name).casefold() if c.isalnum())

def existing_persona_names(paths):
    import json
    names=[]
    for path in paths:
        data=json.loads(path.read_text())
        profiles=[s['profile'] for s in data['samples']] if 'samples' in data else [data.get('profile',data)]
        for p in profiles:
            if normalized_name(p['name']) not in {normalized_name(n) for n in names}:names.append(p['name'])
    return names

def validate_profile_assignment(profile,existing_names=(),typing_habits=None,diversity_card=None):
    if normalized_name(profile.name) in {normalized_name(n) for n in existing_names}:
        raise ValueError('Choose a distinct full name; this name is already in existing_persona_names')
    if typing_habits is not None and profile.typing_habits!=typing_habits:
        raise ValueError('Copy the supplied typing_habits exactly')
    if diversity_card:
        lo,hi=AGE_RANGES[diversity_card['age_band']]
        if not lo<=profile.age<=hi:raise ValueError(f'Age must be in the assigned range {lo} to {hi}')

# Person-level tendencies, not per-message quotas. Independently assigned to briefs.
TYPING_STYLES = [
    dict(id='careful_plain', capitalization='Usually ordinary capitalization.',
         punctuation='Simple commas, periods and questions; semicolons are unusual.',
         line_breaks='Sometimes starts a new line when changing thought; usually one paragraph.',
         typos='Usually accurate typing; an occasional harmless slip can remain.',
         rhythm='Plain complete sentences mixed with short reactions; no copyediting for elegance.'),
    dict(id='fragmented_chat', capitalization='Mixed starts, ordinary I; casing follows the moment.',
         punctuation='Often leaves the final punctuation off. Uses commas and questions, almost never semicolons.',
         line_breaks='Often presses return between a reaction and a follow-up thought, within the same message.',
         typos='Occasional missed apostrophe or small spelling slip in ordinary words; leave it when understandable.',
         rhythm='Short spoken fragments mixed with sentences. Some messages are a single line.'),
    dict(id='hurried_phone', capitalization='Phone autocapitalization is common; occasional inconsistent starts are natural.',
         punctuation='Light punctuation, commas or a new sentence; semicolons are not part of this typing habit.',
         line_breaks='Sometimes sends two thought chunks separated by a newline; sometimes a little extra whitespace.',
         typos='Sometimes leaves a small adjacent-key, omitted-letter or transposed-letter slip in an ordinary word. Most words remain correct. Do not silently polish every small slip.',
         rhythm='Direct, quickly typed messages. Occasionally adds a short correction only if meaning needs it.'),
    dict(id='spoken_loose', capitalization='Generally ordinary capitals, with occasional mid-thought fragments.',
         punctuation='Commas, question marks and occasional ... or ??; semicolons are rare.',
         line_breaks='Sometimes puts an afterthought on a new line without a heading or bullet.',
         typos='Occasional doubled word or missing apostrophe; readable informal grammar can remain.',
         rhythm='Conversational starts and restarts, with sentence lengths varying by purpose.')
]

def sample_typing_styles(count, seed):
    rng=random.Random(seed); result=[]
    while len(result)<count:
        pool=TYPING_STYLES.copy(); rng.shuffle(pool); result.extend(pool)
    return [dict(s) for s in result[:count]]

async def generate_brief(calls, client, model, previous=(), *, tag='brief', population=POPULATION, diversity_card=None):
    payload={'population_constraints':population,'existing_briefs':list(previous)}
    if diversity_card is not None:payload['diversity_assignment']=diversity_card
    def validate(brief):
        if diversity_card is not None and brief.diversity_assignment!=diversity_card:
            raise ValueError('Copy diversity_assignment exactly and write the brief around it')
    return await calls.structured(client,model,template('brief_generator'),
        payload,PersonaBrief,tag=tag,validate=validate)
