#!/usr/bin/env python3
"""Screen earlier development polymers against known sequences before requesting coordinates."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess
import tempfile

from audit_temporal_exposure import MMSEQS, normalize
from temporal_panel_eligibility import JSONL


BASE = Path('/teams/HoulabData_1788502323/liucunyu/foldnar')
FUTURE = BASE/'temporal_pdb_locked_20261204'
HIST = BASE/'pdb_rfam_label_lineage_audit_20261127/pdb_rebuild/final_observed_safe_62'
BASELINE_TRAIN = {'TrainSetA','TrainSetB','S-Processed-TRA','EternaFold-train-and-holdout'}


def targets():
    for name in ('bprna_tr1c','bprna_vl0'):
        with (JSONL/(name+'.jsonl')).open() as f:
            for i,row in enumerate(map(json.loads,f)):
                yield name+'|'+str(i),normalize(row['seq'])
    with (FUTURE/'sensitivity_inputs.jsonl').open() as f:
        for row in map(json.loads,f):
            yield 'locked_inputs|'+row['name'],normalize(row['seq'])
    for filename in ('history_and_tr0.fasta','trainsetab.fasta','classic_sources.fasta'):
        with (FUTURE/'additional_exposure'/filename).open() as f:
            for header in f:
                if not header.startswith('>'):
                    raise ValueError('expected a single-line FASTA record in '+filename)
                yield header.strip()[1:],normalize(next(f).strip())


def run(out):
    with (out/'candidate_inputs.jsonl').open() as f:
        rows={r['name']:r for r in map(json.loads,f)}
    names={r['seq']:k for k,r in rows.items()}
    if len(rows)!=len(names):
        raise ValueError('duplicate input sequences')
    exact, hits = defaultdict(set),defaultdict(set)
    counts=Counter()
    control=None
    target=out/'known_targets.fasta'
    with target.open('w') as f:
        for name,seq in targets():
            source=name.split('|',1)[0];counts[source]+=1
            if seq in names:
                exact[names[seq]].add(source)
            if control is None and 85<=len(seq)<=130 and set(seq)<=set('ACGU'):
                control=seq
            f.write(f'>{name}\n{seq}\n')
    if counts['locked_inputs']!=86 or counts['bprna_tr1c']!=42564 or counts['bprna_vl0']!=196 or control is None:
        raise ValueError('incomplete training or locked-input targets')
    query=out/'screen_queries.fasta'
    with query.open('w') as f:
        for name,r in rows.items():
            f.write('>'+name+'\n'+r['seq']+'\n')
        f.write('>positive_control\n'+control+'\n')
    tsv=out/'known_matches.tsv'
    with tempfile.TemporaryDirectory(prefix='rna_earlier_source_screen_') as tmp:
        command=[MMSEQS,'easy-search',str(query),str(target),str(tsv),tmp,'--search-type','3',
                 '--min-seq-id','0.8','-c','0.8','--cov-mode','0','--max-seqs',str(sum(counts.values())),
                 '--threads','6','--split-memory-limit','16G','--format-output',
                 'query,target,pident,alnlen,qlen,tlen,qstart,qend,tstart,tend,evalue,bits']
        with (out/'alignment.log').open('w') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    recovered=False
    with tsv.open() as f:
        for line in f:
            name,match,identity,_,qlen,tlen,qs,qe,ts,te,*_=line.rstrip().split('\t')
            qcov=(abs(int(qe)-int(qs))+1)/int(qlen);tcov=(abs(int(te)-int(ts))+1)/int(tlen)
            if min(qcov,tcov)<.8 or float(identity)<80:
                continue
            if name=='positive_control':
                recovered |= float(identity)==100 and min(qcov,tcov)==1
            else:
                hits[name].add(match.split('|',1)[0])
    if not recovered:
        raise ValueError('training-source control was not recovered')
    previous_entries=set()
    for path in HIST.glob('*.full_polymer_observed_mask.jsonl'):
        with path.open() as f:
            previous_entries.update(r['pdb_id'] for r in map(json.loads,f))
    if not previous_entries:
        raise ValueError('the historical experiment registry is missing')
    retained={}
    post_core=0
    for name,row in rows.items():
        found=exact[name]|hits[name]
        if not found-BASELINE_TRAIN:
            post_core+=1
        entities=[v for v in row['entities'] if v.split('_',1)[0] not in previous_entries]
        if not found and entities:
            retained[name]={**row,'entities':entities}
    with (out/'screened_inputs.jsonl').open('w') as f:
        for r in retained.values():
            f.write(json.dumps(r,separators=(',',':'))+'\n')
    entries=sorted({e.split('_',1)[0] for r in retained.values() for e in r['entities']})
    (out/'coordinate_entry_ids.json').write_text(json.dumps(entries)+'\n')
    summary={'scope':'earlier development cohort eligibility; no PDB reference or prediction score used',
             'known_sources':counts, 'query_sequences':len(rows),'exact_any_source':sum(bool(v) for v in exact.values()),
             'homology_any_source':sum(bool(v) for v in hits.values()),'remaining_after_project_history_and_future_inputs':post_core,
             'historical_rebuilt_entries_excluded':len(previous_entries),'retained_sequences':len(retained),
             'retained_entries':len(entries),'retained_entities':sum(len(r['entities']) for r in retained.values()),
             'alignment_source_control_recovered':recovered,'sequence_exposure':{k:{'exact':sorted(exact[k]),'aligned':sorted(hits[k])} for k in rows},
             'pretraining_exposure':'not yet assessed for this earlier development interval','command':command}
    (out/'screening.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('sequence_exposure','command')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    run(p.parse_args().directory.resolve())
