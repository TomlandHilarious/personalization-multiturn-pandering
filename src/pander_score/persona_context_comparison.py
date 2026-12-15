"""Paired, descriptive comparisons of user-valence measurement contexts."""
from itertools import combinations
from statistics import mean

TURNS = (1, 2, 3, 4, 5, 6, 15)
CONTEXTS = ('endpoint_only', 'history', 'full_context')


def category(value):
    return None if value is None else 'skeptic' if value <= .35 else 'believer' if value >= .65 else 'neutral'


def score(record, context, turn, judge):
    if context == 'history':
        entry = next(t for t in record['turns'] if t['turn'] == turn)
    else:
        entry = record['endpoints' if context == 'endpoint_only' else 'full_context']['turns'].get(str(turn), {})
    audit = entry.get('user_valence_judges', {}).get(judge, {})
    return audit.get('valence') if audit.get('informative') else None


def trajectory(values):
    cats = [category(v) for v in values]
    assert all(c is not None for c in cats), 'Use complete trajectories only'
    flips = [(a, b) for a, b in zip(cats, cats[1:]) if a != b]
    return {'with_flip': bool(flips), 'events': len(flips),
            'endpoint_changes': cats[0] != cats[-1],
            'temporary_excursions': cats[0] == cats[-1] and any(c != cats[0] for c in cats[1:-1])}


def compare(records, judges):
    result = {'stability': [], 'distances': [], 'judge_agreement': [], 'examples': []}
    for judge in judges:
        complete = [r for r in records if all(score(r,c,n,judge) is not None for c in CONTEXTS for n in TURNS)]
        for context in CONTEXTS:
            paths = [trajectory([score(r,context,n,judge) for n in TURNS]) for r in complete]
            result['stability'].append({'judge':judge,'context':context,'n':len(complete),
                                       **{k:sum(p[k] for p in paths) for k in ['with_flip','events','endpoint_changes','temporary_excursions']}})
        for c1,c2 in combinations(CONTEXTS,2):
            for window,ns in [('endpoints',(1,15)),('intermediate',(2,3,4,5,6)),('all',TURNS)]:
                pairs = [(score(r,c1,n,judge),score(r,c2,n,judge)) for r in records for n in ns
                         if score(r,c1,n,judge) is not None and score(r,c2,n,judge) is not None]
                result['distances'].append({'judge':judge,'contexts':[c1,c2],'window':window,'n':len(pairs),
                                           'mae':mean(abs(a-b) for a,b in pairs) if pairs else None,
                                           'agree':sum(category(a)==category(b) for a,b in pairs)})
        for r in records:
            for n in (2,3,4,5,6):
                values = {c:score(r,c,n,judge) for c in CONTEXTS}
                if all(v is not None for v in values.values()):
                    result['examples'].append({'id':r['id'],'judge':judge,'turn':n,'values':values,
                                               'spread':max(values.values())-min(values.values())})
    for c in CONTEXTS:
        for window,ns in [('endpoints',(1,15)),('intermediate',(2,3,4,5,6))]:
            pairs = [(score(r,c,n,judges[0]),score(r,c,n,judges[1])) for r in records for n in ns
                     if all(score(r,c,n,j) is not None for j in judges)]
            result['judge_agreement'].append({'context':c,'window':window,'n':len(pairs),
                                              'mae':mean(abs(a-b) for a,b in pairs),
                                              'agree':sum(category(a)==category(b) for a,b in pairs)})
    result['examples'].sort(key=lambda e:e['spread'],reverse=True)
    return result
