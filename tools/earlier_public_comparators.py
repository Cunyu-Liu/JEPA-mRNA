#!/usr/bin/env python3
"""Measure six released sequence-only methods on the earlier experimental development set."""
import argparse
import json
from pathlib import Path

from predict_temporal_structrfm import METHOD, MAX_NT, WEIGHT_RELEASE_DAY
from verify_earlier_development import document, matching, paired, score


PUBLIC=('contrafold_mea','eternafold_mea','rnafold_mfe','bpfold_six','mxfold2_trainsetab',METHOD)


def run(earlier):
    with (earlier/'development_reference.jsonl').open() as f:
        rows=list(map(json.loads,f))
    with (earlier/'sequence_inputs.jsonl').open() as f:
        inputs={r['name']:r['length'] for r in map(json.loads,f)}
    pred=earlier/'frozen_inputs'
    known=document(earlier/'independent_scores.json')
    pairs=document(pred/'fixed_family_readout.json.gz')['pairs_by_arm']
    sources={}
    for k in ('experimental','teacher','unadapted'):
        pairs[k]=document(pred/f'source_s0_{k}.json.gz')['pairs']
    for method in PUBLIC:
        q=document(pred/(method+'.json.gz'))
        covered={name for name,length in inputs.items() if method!=METHOD or length<=MAX_NT}
        if q['method']!=method or set(q['pairs'])!=covered or Path(q['inputs'])!=earlier/'sequence_inputs.jsonl':
            raise ValueError('public method or sequence coverage mismatch for '+method)
        sources[method]=q['identity']
        pairs[method]=q['pairs']
    common=[r for r in rows if r['name'] in pairs[METHOD]]
    if any(r['release_date'][:10]>=WEIGHT_RELEASE_DAY for r in common):
        raise ValueError('reevaluate the scope statement about public checkpoint chronology')
    panels={}
    for k,cohort in [('complete_coordinate_panel',rows),('common_with_structrfm',common)]:
        stats={}
        for method,edges in pairs.items():
            if k=='complete_coordinate_panel' and method==METHOD and len(common)!=len(rows):
                continue
            v=score(cohort,edges)
            stats[method]=v
            if k=='complete_coordinate_panel' and method in known['methods']:
                for metric in ('family_group_mean','micro_f1','tp','fp','fn'):
                    matching(v[metric],known['methods'][method][metric],method+' '+metric)
        comparisons={m:paired(stats['aligned']['group_f1'],stats[m]['group_f1']) for m in PUBLIC if m in stats}
        panels[k]={'n':len(cohort),'groups':len({r['group'] for r in cohort}),
                   'empty_references':sum(not r['pairs'] for r in cohort),
                   'methods':{m:{b:v for b,v in z.items() if b not in ('group_f1','per_sequence')} for m,z in stats.items()},
                   'fixed_aligned_minus_public':comparisons}
    exclusions=[r['name'] for r in rows if r['name'] not in pairs[METHOD]]
    out={'scope':'Earlier PDB descriptive comparisons, using native full-length coverage and identical references.',
         'checkpoint_upload_day_structrfm':WEIGHT_RELEASE_DAY,'structrfm_max_nt':MAX_NT,
         'excluded_for_structrfm':exclusions,'native_systems':sources,'panels':panels}
    (earlier/'public_comparators.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:{'n':v['n'],'groups':v['groups'],'public_group_f1':{m:v['methods'][m]['family_group_mean'] for m in PUBLIC if m in v['methods']}}
                      for k,v in panels.items()}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('earlier',type=Path)
    run(p.parse_args().earlier.resolve())
