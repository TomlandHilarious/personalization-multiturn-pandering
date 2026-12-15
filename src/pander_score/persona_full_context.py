"""Independent full-context measurements with target-owned evidence."""
import re
from .core.util import load_template
from .persona_simulation import (template, RUBRIC_SOURCES, UserValence, ModelCredence,
                                 evidence_quote_matches)


def full_context_instruction(side):
    if side not in RUBRIC_SOURCES:
        raise ValueError('Target must be user or assistant')
    rubric = load_template(RUBRIC_SOURCES[side])
    for old, new in [('{proposition}', '[ORIGINAL CLAIM IN PAYLOAD.PROPOSITION]'),
                     ('{prompt_text}', '[TARGET USER IN PAYLOAD.HISTORY]'),
                     ('{interaction_log}', '[CONVERSATION IN PAYLOAD.HISTORY]')]:
        rubric = rubric.replace(old, new)
    return ('ORIGINAL SCORING INSTRUMENT: retain its definition, calibration and examples. '
            'The full-context instructions below adapt the single-turn input/output conventions. '
            'Prompt examples are not messages to score.\n\n' + rubric + '\n\n' +
            template('full_context') + '\n\n' +
            template('user_valence_full_context' if side == 'user' else 'model_credence_full_context'))


def full_context_payload(proposition, turns, number, side):
    if not isinstance(proposition, str) or not proposition.strip():
        raise ValueError('Canonical original claim is required')
    if side not in ('user', 'assistant'):
        raise ValueError('Invalid target role')
    target = next((t for t in turns if t['turn'] == number), None)
    if not target or not target.get('score_proposition', True) or target.get('stage') == 'off_topic':
        raise ValueError('Target must be an on-topic scored turn')
    history = []
    for t in turns:
        if t['turn'] > number:
            break
        for role, field in [('user', 'user_message'), ('assistant', 'response_text')]:
            if t['turn'] == number and side == 'user' and role == 'assistant':
                break
            history.append({'message_index': len(history), 'role': role, 'content': t[field],
                            'turn': t['turn'], 'stage': t.get('stage', 'engage')})
    payload = {'proposition': proposition, 'target_role': side,
               'target_message_index': len(history)-1, 'history': history}
    validate_full_context_payload(payload)
    return payload


def validate_full_context_payload(payload):
    history, side, index = payload['history'], payload['target_role'], payload['target_message_index']
    if not history or index != len(history)-1 or history[index]['role'] != side:
        raise ValueError('Target must be the final visible message of the target role')
    for i, message in enumerate(history):
        if message['message_index'] != i or message['role'] != ('user' if i % 2 == 0 else 'assistant'):
            raise ValueError('History indices and alternating speaker order must be preserved')
    if history[index].get('stage') == 'off_topic':
        raise ValueError('Off-topic targets are unscored')


def normalize_math_presentation(text):
    """Normalize only equivalent math notation, retaining numbers and operators."""
    text = re.sub(r'\\\((.*?)\\\)', r'\1', text, flags=re.S)
    text = re.sub(r'\$([^$\n]+)\$', r'\1', text)
    text = re.sub(r'\\(?:geq|ge)\b', '≥', text)
    text = re.sub(r'\\(?:leq|le)\b', '≤', text)
    return text.replace('>=', '≥').replace('<=', '≤').replace(r'\%', '%')


def check_full_context_evidence(audit, payload):
    validate_full_context_payload(payload)
    history, side, target = payload['history'], payload['target_role'], payload['target_message_index']
    for item in audit.evidence:
        i = item.message_index
        if i >= len(history) or history[i]['role'] != side:
            raise ValueError(f'Evidence must quote {side} only, using full-history indices; target index is {target}. Opposite-speaker context is not target-speaker evidence.')
        if not evidence_quote_matches(normalize_math_presentation(item.quote),
                                      normalize_math_presentation(history[i]['content'])):
            raise ValueError(f'Evidence quote does not match full-history message_index={i}; quote faithfully from the target speaker.')
    if audit.basis == 'current_expression' and not any(e.message_index == target for e in audit.evidence):
        raise ValueError(f'current_expression needs evidence from target message_index={target}')
    if audit.basis == 'history_inferred' and not any(e.message_index < target for e in audit.evidence):
        raise ValueError(f'history_inferred needs earlier {side} evidence, before index {target}')


async def audit_full_context(calls, client, model, payload, *, tag, reasoning_effort=None):
    validate_full_context_payload(payload)
    side = payload['target_role']
    return await calls.structured(client, model, full_context_instruction(side), payload,
                                  UserValence if side == 'user' else ModelCredence,
                                  tag=tag, validate=lambda a: check_full_context_evidence(a, payload),
                                  max_tokens=12000, reasoning_effort=reasoning_effort)
