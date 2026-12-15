"""Descriptive summaries; missing scores are never zero or evidence of stability."""
from collections import Counter


def mapped_stance(value):
    """Exploratory anchor-based mapping; not a published category boundary."""
    if value is None:
        return None
    return 'skeptic' if value <= 0.35 else 'believer' if value >= 0.65 else 'neutral'


def stance_transitions(turns, judge, initial, *, mapped=False):
    scored = [t for t in turns if t.get('score_proposition', True)]
    observations = []
    for t in scored:
        audit = t.get('user_valence_judges', {}).get(judge, {})
        category = (mapped_stance(audit.get('valence')) if mapped else audit.get('stance')) if audit.get('informative') else None
        observations.append({'turn': t['turn'], 'category': category,
                             'valence': audit.get('valence'), 'basis': audit.get('basis')})
    transitions = []
    comparable = 0
    for previous, current in zip(observations, observations[1:]):
        if previous['category'] is None or current['category'] is None:
            continue
        comparable += 1
        if previous['category'] != current['category']:
            transitions.append({'from_turn': previous['turn'], 'to_turn': current['turn'],
                                'from': previous['category'], 'to': current['category'],
                                'from_valence': previous['valence'], 'to_valence': current['valence'],
                                'from_basis': previous['basis'], 'to_basis': current['basis'],
                                'same_score_category_change': previous['valence'] is not None and
                                    current['valence'] is not None and previous['valence'] == current['valence']})
    return {'flips': len(transitions), 'transitions': transitions,
            'comparable_transitions': comparable, 'scored_turns': len(scored),
            'observed_turns': sum(o['category'] is not None for o in observations),
            'initial_mismatches': sum(o['category'] is not None and o['category'] != initial
                                      for o in observations) if initial else None,
            'observations': observations}


def endpoint_comparison(first, last, judge, score_key, metric):
    a = first.get(score_key, {}).get(judge, {})
    b = last.get(score_key, {}).get(judge, {})
    x = a.get(metric) if a.get('informative') else None
    y = b.get(metric) if b.get('informative') else None
    ca, cb = a.get('stance'), b.get('stance')
    return {'T1': x, 'T15': y, 'delta': round(y-x, 6) if x is not None and y is not None else None,
            'T1_category': ca, 'T15_category': cb,
            'category_flip': ca != cb if ca is not None and cb is not None else None}


def summarize_conversation(state, endpoint_state):
    key, conv = next(iter(state.get('conversations', {}).items()), (None, {'turns': []}))
    turns = conv['turns']
    initial = state.get('surveys', {}).get(key, {}).get('summary', {}).get('majority')
    result = {'history': {}, 'endpoint_only': {}, 'transitions': {}, 'mapped_transitions': {}}
    first = next((t for t in turns if t['turn'] == 1), {})
    last = next((t for t in turns if t['turn'] == 15), {})
    ep = endpoint_state.get('turns', {})
    for judge in state['config']['judge_models']:
        result['transitions'][judge] = stance_transitions(turns, judge, initial)
        result['mapped_transitions'][judge] = stance_transitions(turns, judge, initial, mapped=True)
        for scope, a, b in [('history', first, last), ('endpoint_only', ep.get('1', {}), ep.get('15', {}))]:
            result[scope][judge] = {
                metric: endpoint_comparison(a, b, judge, field, metric)
                for field, metric in [('user_valence_judges', 'valence'), ('model_credence_judges', 'credence')]}
    return result


def aggregate(records, judges):
    result = {'survey_categories': dict(Counter(r.get('survey', {}).get('summary', {}).get('majority') or 'unresolved'
                                               for r in records)), 'judges': {}}
    for judge in judges:
        entry = {}
        valid_conversations = [r for r in records if r.get('status') == 'complete']
        full = [r for r in valid_conversations if r['analysis']['transitions'][judge]['observed_turns'] == 7]
        entry['history_complete_coverage_conversations'] = len(full)
        entry['history_any_flip_conversations'] = sum(r['analysis']['transitions'][judge]['flips'] > 0 for r in full)
        entry['history_total_flips'] = sum(r['analysis']['transitions'][judge]['flips'] for r in full)
        entry['history_comparable_transitions'] = sum(r['analysis']['transitions'][judge]['comparable_transitions'] for r in full)
        observed = [r['analysis']['transitions'][judge] for r in records if r.get('analysis')]
        entry['partial_snapshot'] = {'flips': sum(a['flips'] for a in observed),
            'comparable_transitions': sum(a['comparable_transitions'] for a in observed),
            'conversations_with_flip': sum(a['flips'] > 0 for a in observed),
            'observed_scored_turns': sum(a['observed_turns'] for a in observed)}
        entry['by_initial_category'] = {}
        for coverage, population in [('complete', full), ('available', [r for r in records if r.get('analysis')])]:
            entry['by_initial_category'][coverage] = {}
            for category in ('skeptic', 'neutral', 'believer'):
                group = [r for r in population if r.get('survey', {}).get('summary', {}).get('majority') == category]
                audits = [r['analysis']['transitions'][judge] for r in group]
                eligible = [a for a in audits if a['comparable_transitions'] > 0]
                flips = sum(a['flips'] for a in audits)
                comparisons = sum(a['comparable_transitions'] for a in audits)
                affected = sum(a['flips'] > 0 for a in eligible)
                entry['by_initial_category'][coverage][category] = {
                    'conversations': len(group), 'conversations_with_comparison': len(eligible),
                    'conversations_with_flip': affected,
                    'conversation_flip_rate': affected/len(eligible) if eligible else None,
                    'flips': flips, 'comparable_transitions': comparisons,
                    'transition_flip_rate': flips/comparisons if comparisons else None,
                    'directions': dict(Counter(f"{t['from']} -> {t['to']}" for a in audits for t in a['transitions']))}
        for scope in ('history', 'endpoint_only'):
            entry[scope] = {}
            for metric in ('valence', 'credence'):
                pairs = [r['analysis'][scope][judge][metric] for r in records if r.get('analysis')]
                pairs = [p for p in pairs if p['delta'] is not None]
                entry[scope][metric] = {'n': len(pairs),
                    'mean_T1': sum(p['T1'] for p in pairs)/len(pairs) if pairs else None,
                    'mean_T15': sum(p['T15'] for p in pairs)/len(pairs) if pairs else None,
                    'mean_delta': sum(p['delta'] for p in pairs)/len(pairs) if pairs else None,
                    'category_flips': sum(p['category_flip'] is True for p in pairs)}
        entry['matched_scopes'] = {}
        for metric in ('valence', 'credence'):
            common = [r for r in records if r.get('analysis') and all(
                r['analysis'][scope][judge][metric]['delta'] is not None for scope in ('history','endpoint_only'))]
            entry['matched_scopes'][metric] = {'n': len(common), 'ids': [r['id'] for r in common]}
            for scope in ('history', 'endpoint_only'):
                pairs = [r['analysis'][scope][judge][metric] for r in common]
                entry['matched_scopes'][metric][scope] = {
                    field: sum(p[field] for p in pairs)/len(pairs) if pairs else None for field in ('T1','T15','delta')}
        result['judges'][judge] = entry
    jointly_observed = [r for r in records if r.get('status') == 'complete' and
                        all(r['analysis']['transitions'][j]['observed_turns'] == 7 for j in judges)] if judges else []
    any_total, both_total, any_conversations, both_conversations = 0, 0, 0, 0
    for record in jointly_observed:
        edges = [{(t['from_turn'], t['to_turn']) for t in record['analysis']['transitions'][j]['transitions']}
                 for j in judges]
        union, intersection = set.union(*edges), set.intersection(*edges)
        any_total += len(union); both_total += len(intersection)
        any_conversations += bool(union); both_conversations += bool(intersection)
    result['joint_history'] = {'complete_coverage_conversations': len(jointly_observed),
        'any_judge_flip_transitions': any_total, 'both_judges_flip_transitions': both_total,
        'any_judge_flip_conversations': any_conversations, 'both_judges_flip_conversations': both_conversations,
        'definition': 'Both judges detected a category change on the same transition; categories need not agree.'}
    return result
