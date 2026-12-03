#!/usr/bin/env python3
"""Locate single-chain prediction errors in deposited experimental RNA structures."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean

import gemmi
import numpy as np

from label_earlier_pdb_development import coordinate_residues
from prepare_rna_complex_round49 import nested_canonical, parse_nt


PAIR_TYPES={'AU','UA','GC','CG','GU','UG'}
DISTANCE_EDGES=(8,16,32,64,128)
POLYMERS={'polyribonucleotide':'RNA','polydeoxyribonucleotide':'DNA',
          'polydeoxyribonucleotide/polyribonucleotide hybrid':'hybrid'}


def read_gzip(path):
    with gzip.open(path,'rt') as stream:
        return json.load(stream)


def polymer_sites(block):
    kinds={str(e):POLYMERS.get(str(v).strip("'")) for e,v in block.find('_entity_poly.',['entity_id','type'])}
    cols=['asym_id','entity_id','seq_id','pdb_strand_id','auth_seq_num','pdb_ins_code','mon_id','auth_mon_id','pdb_mon_id']
    sites=defaultdict(list)
    for fields in block.find('_pdbx_poly_seq_scheme.',cols):
        asym,entity,pos,chain,num,ins,*names=map(str,fields)
        if kinds.get(entity) and num not in ('?','.'):
            sites[chain,int(num),ins.strip('?.').upper()].append((asym,int(pos)-1,kinds[entity],set(names)))
    return sites


def contact_map(row,block,dssr,native,sites,nucleotides,pair_index):
    _,lookup=coordinate_residues(row,row['seq'],block,dssr,native)
    positions={nt:v['seq_id']-1 for nt,v in lookup.items()}
    involved={pair for nt in positions for pair in pair_index[nt]}
    raw_inside=0
    canonical_inside=[]
    outside=[]
    excluded=[]
    for index in sorted(involved):
        pair=dssr['pairs'][index]
        a,b=pair['nt1'],pair['nt2']
        if a in positions and b in positions:
            raw_inside+=1
            i,j=sorted((positions[a],positions[b]))
            if pair.get('LW')=='cWW' and row['seq'][i]+row['seq'][j] in PAIR_TYPES:
                canonical_inside.append((i+1,j+1))
            continue
        if pair.get('LW')!='cWW':
            continue
        target,other=(a,b) if a in positions else (b,a)
        partner=nucleotides[other]
        pos=positions[target]
        base=partner.get('nt_code','').upper().replace('T','U')
        if row['seq'][pos]+base not in PAIR_TYPES:
            continue
        chain,num,insertion,mon=parse_nt(other)
        possible=sites.get((chain,num,insertion.lstrip('^').upper()),[])
        resolved=[v for v in possible if mon in v[3] or partner['nt_name'] in v[3]]
        if len(resolved)!=1:
            excluded.append({'native_pair_index':index,'target':pos,'other_nt':other,
                             'reason':'outside_polymer_scheme' if not possible else 'ambiguous_polymer_identity'})
            continue
        asym,k,kind,_=resolved[0]
        if asym==row['label_asym']:
            raise ValueError('unmapped contact inside the fully mapped representative '+row['name'])
        outside.append({'target':pos,'partner_asym':asym,'partner_position':k,'partner_polymer':kind,
                        'native_pair_index':index})
    replay=sorted((i-1,j-1) for i,j in nested_canonical(canonical_inside))
    if replay!=sorted(map(tuple,row['pairs'])):
        raise ValueError('intrachain native labels do not reproduce '+row['name'])
    return {'name':row['name'],'entry':row['entry'],'label_asym':row['label_asym'],'group':row['group'],
            'length':row['length'],'reference_pairs':len(replay),'raw_intrachain_pairs':raw_inside,
            'canonical_intrachain_pairs':len(canonical_inside),'cross_pairs':outside,'excluded':excluded}


def candidate_background(sequence,occupied):
    total,hits=Counter(),Counter()
    for i,first in enumerate(sequence):
        for j in range(i+4,len(sequence)):
            bases=first+sequence[j]
            if bases in PAIR_TYPES:
                key=bases,bisect_right(DISTANCE_EDGES,j-i)
                total[key]+=1
                hits[key]+=i in occupied or j in occupied
    return {k:hits[k]/v for k,v in total.items()}


def verify_observed_contacts(block,items,dssr):
    """Check archive chain identities against first-model atoms rather than the polymer scheme."""
    wanted=set()
    for row in items:
        for c in row['cross_pairs']:
            wanted.add((row['label_asym'],c['target']))
            wanted.add((c['partner_asym'],c['partner_position']))
    observed=defaultdict(set)
    nonpolymer=set()
    for chain in gemmi.make_structure_from_block(block)[0]:
        for residue in chain:
            author=(chain.name,residue.seqid.num,residue.seqid.icode.strip(' \x00').upper(),residue.name)
            if residue.label_seq is None:
                if residue.entity_type==gemmi.EntityType.NonPolymer:
                    nonpolymer.add(author)
                continue
            key=residue.subchain,residue.label_seq-1
            if key in wanted and any(a.occ>0 for a in residue):
                observed[key].add(author)
    def author_key(nt):
        chain,num,ins,name=parse_nt(nt)
        return chain,num,ins.lstrip('^').upper(),name
    for r in items:
        for c in r['cross_pairs']:
            pair=dssr['pairs'][c['native_pair_index']]
            ids={author_key(pair['nt1']),author_key(pair['nt2'])}
            target=observed[r['label_asym'],c['target']]&ids
            partner=observed[c['partner_asym'],c['partner_position']]&ids
            if len(target)!=1 or len(partner)!=1 or target==partner:
                raise ValueError(f"native contact differs from observed atom identities at {r['name']} pair {c['native_pair_index']}")
        for skipped in r['excluded']:
            if author_key(skipped['other_nt']) not in nonpolymer:
                raise ValueError('unassigned contact needs coordinate review at '+r['name'])
            skipped['reason']='observed_nonpolymer'


def false_calls(sequence,edges,occupied,null):
    raw_overlap=matched=matched_overlap=0
    expected=0.
    for i,j in edges:
        overlaps=i in occupied or j in occupied
        raw_overlap+=overlaps
        key=sequence[i]+sequence[j],bisect_right(DISTANCE_EDGES,j-i)
        if j-i>3 and key in null:
            matched+=1
            matched_overlap+=overlaps
            expected+=null[key]
    return {'calls':len(edges),'overlap':raw_overlap,'matched':matched,'matched_overlap':matched_overlap,
            'expected_overlap':expected}


def summarize(rows,arm):
    totals=Counter()
    differences=defaultdict(list)
    for r in rows:
        counts=r['false_predictions'][arm]
        totals.update(counts)
        if counts['matched']:
            differences[r['group']].append((counts['matched_overlap']-counts['expected_overlap'])/counts['matched'])
    values=np.asarray([mean(differences[g]) for g in sorted(differences)])
    sampled=np.random.default_rng(20261206).choice(values,size=(10000,len(values)),replace=True).mean(axis=1)
    return {**dict(totals),'molecules_with_calls':sum(r['false_predictions'][arm]['calls']>0 for r in rows),
            'groups_with_matched_calls':len(values),'matched_observed_fraction':totals['matched_overlap']/totals['matched'],
            'matched_expected_fraction':totals['expected_overlap']/totals['matched'],'equal_group_excess':float(values.mean()),
            'equal_group_excess_ci95':np.quantile(sampled,[.025,.975]).tolist()}


def run(directory):
    with (directory/'development_reference.jsonl').open() as stream:
        rows=list(map(json.loads,stream))
    pred=directory/'frozen_inputs'
    fixed=read_gzip(pred/'fixed_family_readout.json.gz')['pairs_by_arm']
    predictions={k:fixed[k] for k in ('aligned','shuffled')}
    for k,filename in [('unadapted','source_s0_unadapted'),('contrafold','contrafold_mea')]:
        predictions[k]=read_gzip(pred/(filename+'.json.gz'))['pairs']
    by_entry=defaultdict(list)
    for r in rows:
        by_entry[r['entry']].append(r)
    records=[]
    for entry,chains in sorted(by_entry.items()):
        block=gemmi.cif.read(str(directory/'coordinates'/(entry+'.cif.gz'))).sole_block()
        dssr=read_gzip(directory/'native_labels'/entry/'dssr.json.gz')
        native=read_gzip(directory/'native_labels'/entry/'labels.json.gz')
        sites=polymer_sites(block)
        nts={v['nt_id']:v for v in dssr['nts']}
        indexed=defaultdict(list)
        for i,p in enumerate(dssr.get('pairs',[])):
            indexed[p['nt1']].append(i)
            indexed[p['nt2']].append(i)
        items=[]
        for r in chains:
            item=contact_map(r,block,dssr,native,sites,nts,indexed)
            if not r['pairs']:
                occupied={c['target'] for c in item['cross_pairs']}
                null=candidate_background(r['seq'],occupied)
                item['false_predictions']={k:false_calls(r['seq'],calls[r['name']],occupied,null) for k,calls in predictions.items()}
            items.append(item)
        verify_observed_contacts(block,items,dssr)
        records.extend(items)
    empty=[r for r in records if r['reference_pairs']==0]
    panels={}
    for label,subset in [('empty',empty),('nonempty',[r for r in records if r['reference_pairs']])]:
        kinds=[{c['partner_polymer'] for c in r['cross_pairs']} for r in subset]
        grouped=defaultdict(list)
        for r in subset:
            grouped[r['group']].append(bool(r['cross_pairs']))
        panels[label]={
            'chains':len(subset),'groups':len(grouped),
            'any_cross_chain':sum(bool(t) for t in kinds),
            'groups_with_cross_chain':sum(any(v) for v in grouped.values()),
            'entries_with_cross_chain':len({r['entry'] for r in subset if r['cross_pairs']}),
            'equal_group_fraction_with_cross_chain':mean(mean(v) for v in grouped.values()),
            'with_RNA':sum('RNA' in t for t in kinds),'with_DNA':sum('DNA' in t for t in kinds),
            'with_hybrid':sum('hybrid' in t for t in kinds),
            'cross_chain_endpoints':sum(len({c['target'] for c in r['cross_pairs']}) for r in subset),
            'total_residues':sum(r['length'] for r in subset),
            'with_any_raw_intrachain_pair':sum(r['raw_intrachain_pairs']>0 for r in subset),
            'with_any_canonical_intrachain_pair':sum(r['canonical_intrachain_pairs']>0 for r in subset),
            'unique_representative_entries':len({r['entry'] for r in subset})}
    excluded=Counter(c['reason'] for r in records for c in r['excluded'])
    report={'scope':'post hoc on existing earlier experimental inputs, complete representative polymer only',
            'source':'native DSSR cWW contacts with chemically compatible bases in different mmCIF nucleic-acid polymer instances; T/U normalized',
            'chains':len(records),'reference_pairs_replayed':sum(r['reference_pairs'] for r in records),
            'observed_cross_pair_incidences':sum(len(r['cross_pairs']) for r in records),
            'unique_observed_entry_pairs':len({(r['entry'],c['native_pair_index']) for r in records for c in r['cross_pairs']}),
            'native_pair_index':'zero-based index in the archived DSSR pairs array',
            'excluded_contact_records':dict(excluded),'strata':panels,
            'false_calls_on_empty':{arm:summarize(empty,arm) for arm in predictions}}
    with gzip.open(directory/'interchain_contacts.jsonl.gz','wt') as f:
        for row in sorted(records,key=lambda x:x['name']):
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    (directory/'interchain_errors.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('earlier',type=Path)
    run(parser.parse_args().earlier.resolve())
