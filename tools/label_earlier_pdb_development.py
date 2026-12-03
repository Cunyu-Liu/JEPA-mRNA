#!/usr/bin/env python3
"""Extract and group complete earlier experimental RNA chains without reading predictions."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import gemmi
from collect_rna_complex_temporal import collect
from prepare_rna_complex_round49 import CANONICAL, nested_canonical, observed_residue_map, one_letter, parse_nt
from temporal_coordinate_units import grouped
from temporal_panel_eligibility import MMSEQS


DSSR = '/home/rna_jev/third_party/DSSR-v1.9.10/x3dna-dssr'


def native_labels(entry, directory):
    saved=directory/'native_labels'/entry
    saved.mkdir(parents=True,exist_ok=True)
    if (saved/'labels.json.gz').is_file():
        return True
    with tempfile.TemporaryDirectory(prefix='rna_earlier_coordinates_') as tmp:
        work=Path(tmp); sub=work/entry; sub.mkdir()
        with gzip.open(directory/'coordinates'/(entry+'.cif.gz'),'rb') as src, (sub/(entry+'.cif')).open('wb') as dst:
            shutil.copyfileobj(src,dst)
        _,result=collect(entry,work,sys.executable,DSSR)
        if not (sub/'labels.json').exists():
            detail=result.get('error','No native label file') if isinstance(result,dict) else str(result)
            (saved/'error.txt').write_text(detail+'\n')
            return False
        with (sub/'labels.json').open() as stream:
            labels=json.load(stream)
        if not isinstance(labels.get('chains'),list):
            raise ValueError('malformed native output for '+entry)
        for name in ('dssr.json','labels.json'):
            source=sub/name
            if source.exists():
                pending=saved/(name+'.gz.pending')
                with source.open('rb') as src, gzip.open(pending,'wb',compresslevel=4) as dst:
                    shutil.copyfileobj(src,dst)
                pending.replace(saved/(name+'.gz'))
    return True


def alignment_groups(directory, rows, entity_membership):
    query=directory/'complete_sequences.fasta'
    with query.open('w') as f:
        for name,r in sorted(rows.items()):
            f.write('>'+name+'\n'+r['seq']+'\n')
    tsv=directory/'complete_homology.tsv'
    with tempfile.TemporaryDirectory(prefix='rna_earlier_group_') as tmp:
        cmd=[str(MMSEQS),'easy-search',str(query),str(query),str(tsv),tmp,'--search-type','3','--min-seq-id','0.8',
             '-c','0.8','--cov-mode','0','--max-seqs',str(len(rows)),'--threads','6',
             '--format-output','query,target,pident,qlen,tlen,qstart,qend,tstart,tend']
        with (directory/'group_alignment.log').open('w') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    edges=set()
    for line in tsv.read_text().splitlines():
        a,b,ident,ql,tl,qs,qe,ts,te=line.split('\t')
        if a!=b and float(ident)>=80 and min((abs(int(qe)-int(qs))+1)/int(ql),(abs(int(te)-int(ts))+1)/int(tl))>=.8:
            edges.add(tuple(sorted((a,b))))
    homologs=len(edges)
    by_entry=defaultdict(set)
    for name in rows:
        for entity in entity_membership[name]:
            by_entry[entity.split('_',1)[0]].add(name)
    for names in by_entry.values():
        first=min(names)
        edges.update((first,other) for other in names if other!=first)
    return grouped(set(rows),sorted(edges)),homologs


def coordinate_residues(chosen, seq, block, dssr, source):
    chain=chosen['auth_chain']
    columns=['asym_id','seq_id','mon_id','auth_seq_num','pdb_strand_id','pdb_ins_code']
    parents=dict(source['modified_parent_map'])
    # The deposited polymer 8XZE contains a 5'-triphosphorylated G which DSSR also calls G.
    if any(nt['nt_name']=='GTP' and nt.get('nt_type')=='RNA' and nt.get('nt_code','').upper()=='G'
           and parse_nt(nt['nt_id'])[0]==chain for nt in dssr['nts']):
        parents['GTP']={'parent':'G'}
    mapping={}
    for row in block.find('_pdbx_poly_seq_scheme.',columns):
        asym, idx, mon, auth, strand, ins=map(str,row)
        if asym!=chosen['label_asym']:
            continue
        pos=int(idx)
        if pos in mapping or strand!=chain:
            raise ValueError('ambiguous polymer or author chain')
        mapping[pos]={'seq_id':pos,'observed':auth!='?','letter':one_letter(mon,parents),
                      'auth_seq':None if auth in ('?','.') else auth,
                      'insertion':'' if ins in ('?','.') else ins.upper()}
    if sorted(mapping)!=list(range(1,len(seq)+1)) or ''.join(mapping[i]['letter'] for i in sorted(mapping))!=seq:
        raise ValueError('polymer scheme does not match the input sequence')
    lookup=observed_residue_map(dssr,{chain:mapping},parents)
    mapped={v['seq_id'] for v in lookup.values()}
    if mapped!=set(mapping) or len(lookup)!=len(mapping):
        raise ValueError(f'DSSR identifies {len(mapped)} of {len(seq)} polymer residues uniquely')
    return mapping,lookup


def coordinate_pairs(chosen, seq, block, dssr, source):
    chain=chosen['auth_chain']
    mapping,lookup=coordinate_residues(chosen,seq,block,dssr,source)
    canonical=[]
    outside=0
    polymer_auth={(row['auth_seq'],row['insertion']) for row in mapping.values() if row['auth_seq'] is not None}
    for pair in dssr.get('pairs',[]):
        a,b=pair['nt1'],pair['nt2']
        if parse_nt(a)[0]!=chain or parse_nt(b)[0]!=chain:
            continue
        if a not in lookup or b not in lookup:
            for missing in (v for v in (a,b) if v not in lookup):
                _,number,insertion,_=parse_nt(missing)
                if (str(number),insertion.lstrip('^').upper()) in polymer_auth:
                    raise ValueError('unresolved DSSR endpoint inside the polymer scheme')
            outside+=1
            continue
        i,j=sorted((lookup[a]['seq_id'],lookup[b]['seq_id']))
        if pair.get('LW')=='cWW' and seq[i-1]+'-'+seq[j-1] in CANONICAL:
            canonical.append([i,j])
    return sorted((i-1,j-1) for i,j in nested_canonical(canonical)),outside


def run(directory,workers):
    inventory=json.loads((directory/'complete_coordinates.json').read_text())
    selected=inventory['selected']
    with (directory/'screened_inputs.jsonl').open() as f:
        records={r['name']:r for r in map(json.loads,f)}
    entries=sorted({r['entry'] for r in selected.values()})
    failed=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(native_labels,entry,directory):entry for entry in entries}
        for i,job in enumerate(as_completed(jobs),1):
            if not job.result():
                failed.append(jobs[job])
            if i%20==0:
                print('native entries processed',i,'of',len(jobs),'failed',len(failed),flush=True)
    rows,unresolved={},{}
    by_entry=defaultdict(list)
    for name,chosen in selected.items():
        by_entry[chosen['entry']].append(name)
    historical=0
    for entry,names in sorted(by_entry.items()):
        if entry in failed:
            unresolved.update(dict.fromkeys(names,'native_annotation_failed'))
            continue
        with gzip.open(directory/'native_labels'/entry/'labels.json.gz','rt') as f:
            native=json.load(f)
        with gzip.open(directory/'native_labels'/entry/'dssr.json.gz','rt') as f:
            dssr=json.load(f)
        block=gemmi.cif.read(str(directory/'coordinates'/(entry+'.cif.gz'))).sole_block()
        for name in sorted(names):
            chosen=selected[name]
            seq=records[name]['seq']
            match=[c for c in native['chains'] if chosen['label_asym'] in c['asym_ids'] and c['sequence']==seq]
            historical+=bool(match)
            try:
                pairs,outside=coordinate_pairs(chosen,seq,block,dssr,native)
            except ValueError as error:
                unresolved[name]=str(error)
                continue
            if match and (len(match)!=1 or pairs!=sorted((i-1,j-1) for i,j in match[0]['canonical_nested_pairs'])):
                raise ValueError('archived native endpoints disagree for '+name)
            rows[name]={'name':name,'seq':seq,'length':len(seq),'pairs':pairs,'observed':list(range(len(seq))),
                        'release_date':chosen['release_date'],'entry':entry,'auth_chain':chosen['auth_chain'],
                        'label_asym':chosen['label_asym'],'native_id':entry+'_'+chosen['auth_chain'],
                        'historical_extractor_eligible':bool(match),'nonpolymer_pairs_excluded':outside}
    if not rows:
        raise RuntimeError('no complete native experimental labels')
    groups,n_hom=alignment_groups(directory,rows,{k:v['entities'] for k,v in records.items()})
    for i,group in enumerate(groups,1):
        for name in group:
            rows[name]['group']=f'earlier_{i:03d}'
    with (directory/'development_reference.jsonl').open('w') as f:
        for name in sorted(rows):
            f.write(json.dumps(rows[name],separators=(',',':'))+'\n')
    report={'purpose':'earlier development for experimental-source intervention',
            'selected_complete_sequences':len(selected),'sequences':len(rows),'groups':len(groups),
            'unique_representative_entries':len({r['entry'] for r in rows.values()}),
            'reference_pairs':sum(len(r['pairs']) for r in rows.values()),
            'empty_references':sum(not r['pairs'] for r in rows.values()),'direct_homology_edges':n_hom,
            'historical_extractor_sequences':historical,
            'historical_exact_pair_replays':sum(r['historical_extractor_eligible'] for r in rows.values()),
            'nonpolymer_pairs_excluded':sum(r['nonpolymer_pairs_excluded'] for r in rows.values()),
            'failed_native_entries':sorted(failed),'unresolved_chains':unresolved,'members':groups}
    (directory/'development_label_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='members'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    run(a.directory.resolve(),a.workers)
