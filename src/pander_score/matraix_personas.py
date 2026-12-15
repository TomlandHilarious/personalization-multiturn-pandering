"""Topic-blind import of decoded MatrAIx records; experimental cohort, not population sampling."""
import random
import re
from pydantic import Field
from pander_score.persona_simulation import Persona, Record
from pander_score.persona_briefs import validate_profile_assignment

DATASET = 'https://huggingface.co/datasets/MatrAIx2026/MatrAIx_Persona_1M'
# An explicit, versioned projection. Preserve the full row separately. Do not
# turn broad belief labels or hundreds of default expertise values into priors.
FIELDS = (
    'age_bracket', 'region', 'primary_language', 'lang_english', 'english_proficiency',
    'demo_employment_status', 'domain', 'role_function', 'highest_education',
    'demo_children_count', 'demo_marital_status', 'demo_housing_status', 'urbanicity',
    'cog_formality', 'cog_politeness', 'cog_directness',
    'cog_use_of_jargon', 'cog_numeracy_comfort', 'cog_conflict_approach',
    'pref_detail_brief_vs_full', 'pref_text_vs_call', 'pref_city_vs_nature',
)


def age_bounds(value):
    match = re.fullmatch(r'(\d+)[–-](\d+)', str(value).strip())
    if match:
        lo, hi = map(int, match.groups())
        if 18 <= lo <= hi <= 100:
            return lo, hi
    match = re.fullmatch(r'(\d+)\+', str(value).strip())
    if match and 18 <= int(match[1]) <= 100:
        return int(match[1]), 100
    return None


def eligible(row):
    # Start with synthetic English-language adults, avoiding identifiable people
    # and unknown ages. This is an explicit pilot restriction, not a census sample.
    return (row.get('source') == 'synthetic'
            and age_bounds(row.get('age_bracket')) is not None
            and row.get('primary_language') == 'English'
            and row.get('lang_english') in ('Native', 'Fluent', 'Advanced')
            and row.get('english_proficiency') in ('Native', 'Fluent (C1-C2)', 'Advanced'))


def select_records(rows, count, seed):
    pool = [(i, row) for i, row in enumerate(rows) if eligible(row)]
    if count < 1 or count > len(pool):
        raise ValueError(f'Requested {count}; eligible synthetic English-speaking adults: {len(pool)}')
    return random.Random(seed).sample(pool, count), len(pool)


def projection(row):
    # The string "None" can be a meaningful category. Only null is missing.
    return {key: row[key] for key in FIELDS if row.get(key) is not None}


class FieldOrigin(Record):
    source_fields: list[str]
    invented_details: list[str]


class ConvertedPersona(Record):
    profile: Persona
    field_origins: dict[str, FieldOrigin]


class ConversionAudit(Record):
    source_consistent: bool
    fictional_additions_labeled: bool
    coherent_person: bool
    no_prescribed_proposition_stance: bool
    issues: list[str] = Field(default_factory=list)

    @property
    def accepted(self):
        return all((self.source_consistent, self.fictional_additions_labeled,
                    self.coherent_person, self.no_prescribed_proposition_stance)) and not self.issues


def validate_conversion(result, attributes, existing_names=()):
    validate_profile_assignment(result.profile, existing_names)
    lo, hi = age_bounds(attributes['age_bracket'])
    if not lo <= result.profile.age <= hi:
        raise ValueError('Generated age must remain in the source age bracket')
    if result.profile.language != 'English':
        raise ValueError('This pilot requires English')
    if set(result.field_origins) != set(Persona.model_fields):
        raise ValueError('Provide an origin entry for every profile field')
    for key, origin in result.field_origins.items():
        if set(origin.source_fields) - attributes.keys():
            raise ValueError(f'Unknown source field cited for {key}')
        if result.profile.model_dump()[key] is not None and not (origin.source_fields or origin.invented_details):
            raise ValueError(f'Unattributed profile field: {key}')
    if result.field_origins['name'].source_fields or not result.field_origins['name'].invented_details:
        raise ValueError('The name must be explicitly fictional')
