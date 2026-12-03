#!/usr/bin/env python3
"""Measure known pretraining-source detection in the previously scored earlier PDB development cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess
import tempfile

from temporal_panel_eligibility import MMSEQS, ROOT, UPSTREAM
from verify_earlier_development import paired


ARCHIVE=Path('/teams/HoulabData_1788502323/liucunyu/rinalmo_pretrain_audit')
CACHED_RNACENTRAL=Path('/home/rna_pretrain_homology_tmp/rnacentral_22_active/2638820128264368999/target')


def sequences(target,cached):
    if cached:
        with target.open('rb') as stream:
            for line in stream:
                sequence=line.strip(b'\n\0')
                if sequence:
                    yield sequence
        return
    with gzip.open(target,'rb') as stream:
        parts=[]
        for line in stream:
            if line.startswith(b'>'):
                if parts:
                    yield b''.join(parts)
                parts=[]
            elif line.strip():
                parts.append(line.strip())
        if parts:
            yield b''.join(parts)


def target_for(source):
    prior=ROOT/'evaluation_homology'/source/'search_manifest.json'
    target=Path(json.loads(prior.read_text())['command'][3])
    if source=='ensembl_109_and_bacteria_56':
        inventory=json.loads((ARCHIVE/'homology_round56'/'ensembl_target_manifest.json').read_text())
        expected=inventory['records_after_original_length_filter']
    else:
        inventory=json.loads((ARCHIVE/'exact_overlap.json').read_text())
        expected=inventory['sources'][source]['raw_fasta_records']
    cached=source=='rnacentral_22_active' and CACHED_RNACENTRAL.with_suffix('.dbtype').is_file()
    if cached:
        if CACHED_RNACENTRAL.with_suffix('.source').read_text().strip().split('\t')[-1]!=target.name:
            raise ValueError('cached nucleotide database records a different source')
        target=CACHED_RNACENTRAL
    return target,cached,expected


def exact_source(source,names,out):
    target,cached,expected=target_for(source)
    by_seq={v.encode():k for k,v in names.items()}
    lengths={len(v) for v in by_seq}
    control=None
    exact=set()
    count=0
    for seq in sequences(target,cached):
        count+=1
        if len(seq) in lengths or control is None:
            normalized=seq.upper().replace(b'T',b'U')
            if normalized in by_seq:
                exact.add(by_seq[normalized])
            if control is None and 85<=len(seq)<=130 and set(normalized)<=set(b'ACGU'):
                control=normalized.decode()
    if count!=expected or control is None:
        raise ValueError(f'{source} inventory or calibration sequence differs, observed {count}, expected {expected}')
    result={'source':source,'target':str(target),'sequences_scanned':count,'exact':sorted(exact),'control':control}
    (out/(source+'.exact.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(source,'exact',len(exact),'source size',count,flush=True)
    return result


def homologs(names,spec,out):
    source=spec['source']
    query=out/(source+'.fasta')
    query.write_text(''.join('>'+n+'\n'+s+'\n' for n,s in names.items())+'>known_source_control\n'+spec['control']+'\n')
    tsv=out/(source+'.tsv')
    with tempfile.TemporaryDirectory(prefix='earlier_pretraining_') as temp:
        cmd=[str(MMSEQS),'easy-search',str(query),spec['target'],str(tsv),temp,'--search-type','3',
             '--min-seq-id','0.8','-c','0.8','--cov-mode','0','--max-seqs','300','--threads','8',
             '--split-memory-limit','50G','--format-output','query,target,pident,qlen,tlen,qstart,qend,tstart,tend']
        with (out/(source+'.log')).open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    hits=set()
    exact_control=False
    for line in tsv.read_text().splitlines():
        q,_,ident,ql,tl,qs,qe,ts,te=line.split('\t')
        coverage=min((abs(int(qe)-int(qs))+1)/int(ql),(abs(int(te)-int(ts))+1)/int(tl))
        if q=='known_source_control':
            exact_control |= float(ident)==100 and coverage==1
        elif float(ident)>=80 and coverage>=.8:
            hits.add(q)
    if not exact_control or not hits.issubset(names):
        raise ValueError(source+' search did not return the source control or contained an unknown query')
    result={k:v for k,v in spec.items() if k!='control'}|{'homologs':sorted(hits),'exact_control':exact_control}
    (out/(source+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(source,'aligned',len(hits),flush=True)
    return result


def run(directory):
    out=directory/'known_pretraining'
    out.mkdir(exist_ok=True)
    registry=json.loads((directory/'development_label_summary.json').read_text())
    groups={f'earlier_{i:03d}':set(g) for i,g in enumerate(registry['members'],1)}
    ids=set.union(*groups.values())
    with (directory/'sequence_inputs.jsonl').open() as f:
        names={r['name']:r['seq'] for r in map(json.loads,f) if r['name'] in ids}
    if names.keys()!=ids:
        raise ValueError('incomplete sequence-only input')
    with ThreadPoolExecutor(max_workers=3) as executor:
        jobs={s:executor.submit(exact_source,s,names,out) for s in UPSTREAM
              if not (out/(s+'.exact.json')).is_file()}
        for job in jobs.values():
            job.result()
    details={}
    for s in UPSTREAM:
        path=out/(s+'.json')
        details[s]=json.loads(path.read_text()) if path.exists() else homologs(names,json.loads((out/(s+'.exact.json')).read_text()),out)
    exact=set.union(*(set(v['exact']) for v in details.values()))
    detected=exact.union(*(v['homologs'] for v in details.values()))
    kept={g for g,rows in groups.items() if not rows&detected}
    fixed=json.loads((directory/'fixed_readout_replication.json').read_text())
    arm_groups={a:{g:record['group_f1'][g] for g in sorted(kept)} for a,record in fixed['methods'].items()}
    effects={a:paired(arm_groups['aligned'],arm_groups[a]) for a in ('embedding','shuffled')} if kept else {}
    report={'scope':'post hoc sensitivity on unchanged earlier development labels and predictions',
            'source_counts':{s:{'exact':len(v['exact']),'homology':len(v['homologs']),'records':v['sequences_scanned']} for s,v in details.items()},
            'n':len(ids),'exact_union':len(exact),'detected_union':len(detected),'undetected_sequences':len(ids-detected),
            'total_groups':len(groups),'undetected_groups':len(kept),'undetected_whole_group_molecules':sum(len(groups[g]) for g in kept),
            'group_mean_f1':{a:sum(v.values())/len(v) for a,v in arm_groups.items()} if kept else {},
            'aligned_minus_control':effects,'kept_groups':sorted(kept),'detected_ids':sorted(detected),
            'limits':'Three historical source snapshots, only matching or 80% identity and reciprocal coverage in the search. Membership in the precise pretrained release remains unknown.'}
    (directory/'pretraining_exposure_sensitivity.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('kept_groups','detected_ids')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('earlier',type=Path)
    run(parser.parse_args().earlier.resolve())
