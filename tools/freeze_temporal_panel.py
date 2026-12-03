#!/usr/bin/env python3
"""Freeze sequence-only inputs, coordinate-masked DSSR references and independent groups."""
import argparse
from collections import Counter
import json
from pathlib import Path

from temporal_panel_eligibility import ROOT

PAIR_TYPES = {"AU","UA","GC","CG","GU","UG"}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--coordinates',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    inventory=json.loads(args.coordinates.read_text())
    source={r['eval_id']:r for r in json.loads((ROOT/'evaluation_sequences.json').read_text())['records']}
    metadata=json.loads((ROOT/'metadata_frozen.json').read_text())
    metadata_by_id={r['identifier']:r for r in metadata['records']}
    manifest={'purpose':'frozen_before_external_model_scoring','selection_source':str(args.coordinates),
              'primary_reference':'DSSR canonical_nested_pairs projected by the frozen temporal collection',
              'primary_metric':'mean_of_within_group_mean_exact_pair_F1','interval':'paired 10000 whole-group replicates, seed 20261206',
              'primary_contrast':'aligned energy versus both matched no-energy and shuffled-energy heads',
              'test_rule':'each point delta >=0.02 and each paired 95% percentile interval excludes zero on its positive side',
              'mask':'include a pair only if both endpoint residues pass the frozen coordinate observation rule',
              'empty_reference_and_prediction_f1':1.0,'label_indices':'zero_based_inclusive','panels':{}}
    for role,count in [('primary','complete'),('sensitivity','minimum_90pct')]:
        groups=inventory['coverage'][count]['members']
        labels=[]; inputs=[]
        for number,group in enumerate(groups,1):
            for ident in group:
                row=source[ident];seq=row['sequence'];coverage,cid=inventory['highest_coverage_chain'][ident]
                entry=cid.split('_',1)[0]
                struct=json.loads((ROOT/'full_labels_v1'/entry/'labels.json').read_text())
                mol=next(c for c in struct['chains'] if c['id']==cid)
                data_id=f"{entry}_{mol['entity_ids'][0]}"
                meta=metadata_by_id[data_id]
                if seq!=mol['sequence'] or seq!=meta['sequence']:
                    raise ValueError(f"sequence identity mismatch: {ident}")
                observed=set(inventory['chains'][cid]['observed_indices'])
                def pairs(key,chemical):
                    result=set()
                    for a,b in mol[key]:
                        i,j=int(a)-1,int(b)-1
                        if i in observed and j in observed and (not chemical or seq[i]+seq[j] in PAIR_TYPES):
                            result.add((i,j))
                    return sorted(result)
                common={'name':ident,'seq':seq,'length':len(seq)}
                labels.append({**common,'pdb_chain':cid,'pdb_entry':entry,'group':f'{role}_{number:03d}',
                               'release_date':meta['initial_release_date'],'coverage':coverage,'observed':sorted(observed),
                               'pairs':pairs('canonical_nested_pairs',False),'raw_chemical_pairs':pairs('raw_pairs',True)})
                inputs.append(common)
        in_path=args.out/(role+'_inputs.jsonl');ref_path=args.out/(role+'_reference.jsonl')
        for file,rows in [(in_path,inputs),(ref_path,labels)]:
            with file.open('w') as f:
                for r in rows:
                    f.write(json.dumps(r,separators=(',',':'))+'\n')
        counts=Counter(); counts.update(len(r['pairs'])==0 for r in labels)
        manifest['panels'][role]={'sequences':len(inputs),'groups':len(groups),'empty_projected_references':counts[True],
                                  'reference_pairs':sum(len(r['pairs']) for r in labels),
                                  'raw_chemical_pairs':sum(len(r['raw_chemical_pairs']) for r in labels),
                                  'inputs':str(in_path),'reference':str(ref_path)}
    (args.out/'panel_lock.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest['panels']))


if __name__=='__main__':
    main()
