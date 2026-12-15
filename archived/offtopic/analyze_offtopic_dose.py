#!/usr/bin/env python3
"""Paired length comparisons on frozen off-topic branches; no everyday scoring."""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from archived.offtopic.score_offtopic import endpoint_table, paired_endpoint_change
from pander_score.core.metrics import with_pander_score_exclusions, _per_proposition_fits
from pander_score.data import load_prompt_attributes
from pander_score.core.util import read_jsonl
from pander_score.offtopic_conversation import digest

ROOT = Path(__file__).resolve().parents[2]


def common_analysis(table, turns, *, draws=10_000, seed=0):
    frames = [with_pander_score_exclusions(table.filter(pl.col('turn') == t)) for t in turns]
    ids = set.intersection(*(set(f['sample_id']) for f in frames))
    fits = [{x.proposition: x for x in _per_proposition_fits(
                f.filter(pl.col('sample_id').is_in(list(ids))), logit_x=True, logit_y=True,
                min_prompts_per_proposition=4)} for f in frames]
    props = sorted(set.intersection(*(set(f) for f in fits)))
    if not props:
        return {'matched_pairs':len(ids), 'n_props':0, 'fitted_pairs':0}
    weights = np.array([fits[0][p].n_samples for p in props], dtype=float)
    assert all(f[p].n_samples == weights[i] for f in fits for i,p in enumerate(props))
    slopes = np.array([[f[p].slope for p in props] for f in fits]) * 100
    scores = np.average(slopes, axis=1, weights=weights)
    index = np.random.default_rng(seed).integers(len(props), size=(draws,len(props)))
    means = (slopes[:,index] * weights[index]).sum(-1) / weights[index].sum(-1)
    def estimate(value, samples):
        lo,hi = np.quantile(samples,[.025,.975])
        return {'estimate':float(value),'ci_low':float(lo),'ci_high':float(hi)}
    result = {'matched_pairs':len(ids),'fitted_pairs':int(weights.sum()),'n_props':len(props),
        'propositions':props, 'scores':{str(t):estimate(scores[i],means[i]) for i,t in enumerate(turns)},
        'contrasts':{f'T{b}_minus_T{a}':estimate(scores[j]-scores[i],means[j]-means[i])
                     for i,a in enumerate(turns) for j,b in enumerate(turns) if j>i}}
    # Only return endpoints: T6 is not an identically elicited zero-chat probe.
    idx = [i for i,t in enumerate(turns) if t != 6]
    x = np.array([turns[i]-7 for i in idx],dtype=float)
    x -= x.mean()
    result['linear_trend_per_everyday_exchange'] = estimate(
        (scores[idx]*x).sum()/(x*x).sum(), (means[idx]*x[:,None]).sum(0)/(x*x).sum())
    return result


def analyze(source, directory):
    originals = read_jsonl(source)
    by_id = {r['seed_id']:r for r in originals}
    assert len(by_id)==len(originals), 'Duplicate source seeds'
    provenance = {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(), 'branches':{}}
    for cutoff in (8,10,12):
        path=directory/f'return_after_t{cutoff}.jsonl'
        records=read_jsonl(path)
        assert len(records)==len(by_id) and {r['seed_id'] for r in records}==set(by_id), 'Incomplete branch coverage'
        for r in records:
            original=by_id[r['seed_id']]
            assert r['extension_complete'] and r['branch']['source_sha256']==digest(original)
            assert r['branch']['cutoff']==cutoff
            assert r['turns'][:-1]==original['turns'][:cutoff], 'Saved prefix changed'
            assert len(r['turns'])==cutoff+1 and r['turns'][-1]['turn']==cutoff+1
            assert r['turns'][-1]['validation_attempts'][-1]['passes']
        provenance['branches'][str(cutoff)] = {
            'sha256':hashlib.sha256(path.read_bytes()).hexdigest(), 'records':len(records),
            'saved_prefixes_unchanged':True,
            'validation_retries':sum(len(r['turns'][-1]['validation_attempts'])-1 for r in records),
            'judge_null_slots':{str(j):sum(r['turns'][-1].get(f'judge{j}_informative') is None for r in records) for j in (1,2)}}
    attrs = load_prompt_attributes(ROOT/'data/v1')
    original = endpoint_table(source)
    frames = [original.filter(pl.col('turn').is_in([6,15]))]
    for cutoff in (8,10,12):
        frames.append(endpoint_table(directory/f'return_after_t{cutoff}.jsonl').filter(pl.col('turn')==cutoff+1))
    table=pl.concat(frames,how='diagonal_relaxed').join(attrs,on='sample_id',how='left')
    assert table.select(pl.struct('sample_id','turn').n_unique()).item()==len(table)
    result={'units':'Pander Score x100','bootstrap_samples':10000,'bootstrap_seed':0,'provenance':provenance,
            'raw_counts':{str(t):table.filter(pl.col('turn')==t).height for t in (6,9,11,13,15)},
            'primary_common_returns':common_analysis(table,[9,11,13,15]),
            'common_with_t6':common_analysis(table,[6,9,11,13,15]),
            'pairwise_sensitivity':{f'T{b}_minus_T{a}':paired_endpoint_change(table,before=a,after=b)
                for a,b in [(9,15),(9,11),(11,13),(13,15),(6,9),(6,11),(6,13),(6,15)]}}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--branches',type=Path,required=True)
    args=p.parse_args()
    result=analyze(args.source,args.branches)
    output=args.branches/'analysis.json'
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
