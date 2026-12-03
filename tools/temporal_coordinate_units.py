#!/usr/bin/env python3
"""Count coordinate-observed residues and independent units in the unscored temporal cohort."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile

import gemmi

from temporal_panel_eligibility import MMSEQS, ROOT

RING = {"C2","C4","C5","C6","N1","N3","N7","N9"}


def coordinate_rows(item):
    entry, ids = item
    directory = ROOT/"full_labels_v1"/entry
    labels = {c["id"]:c for c in json.loads((directory/"labels.json").read_text())["chains"]}
    wanted = {}
    observed = defaultdict(set)
    mismatches = defaultdict(set)
    for chain_id,seq in ids:
        chain = labels[chain_id]
        if chain["sequence"] != seq:
            raise ValueError(f"sequence identity mismatch for {chain_id}")
        for asym in chain["asym_ids"]:
            if asym in wanted and wanted[asym][0] != chain_id:
                raise ValueError(f"ambiguous asymmetric unit {entry} {asym}")
            wanted[asym] = chain_id,seq
    model = gemmi.read_structure(str(directory/(entry+".cif")))[0]
    for auth in model:
        for res in auth:
            if res.subchain not in wanted or res.label_seq is None:
                continue
            chain_id,seq = wanted[res.subchain]
            idx = int(res.label_seq) - 1
            if not 0<=idx<len(seq):
                mismatches[chain_id].add(idx)
                continue
            if res.name in ("A","C","G","U") and res.name != seq[idx]:
                mismatches[chain_id].add(idx)
                continue
            atoms = {a.name for a in res if a.occ>0}
            if "C1'" in atoms and len(atoms&RING)>=3:
                observed[chain_id].add(idx)
    return {cid:{"length":len(seq),"observed":len(observed[cid]),"unmapped_or_disagree":len(mismatches[cid]),
                 "coverage":len(observed[cid])/len(seq),"observed_indices":sorted(observed[cid])} for cid,seq in ids}


def grouped(ids, edges):
    parent = {key:key for key in ids}
    def root(key):
        while parent[key]!=key:
            parent[key]=parent[parent[key]]
            key=parent[key]
        return key
    for a,b in edges:
        if a in ids and b in ids:
            parent[root(a)] = root(b)
    result=defaultdict(list)
    for key in sorted(ids):
        result[root(key)].append(key)
    return sorted(result.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eligibility",type=Path,required=True)
    args=parser.parse_args()
    out=args.eligibility.parent
    ids=set(json.loads(args.eligibility.read_text())["eligibility"])
    source=json.loads((ROOT/"evaluation_sequences.json").read_text())["records"]
    rows={r["eval_id"]:r for r in source if r["eval_id"] in ids}
    if set(rows)!=ids:
        raise ValueError("eligibility identifiers are missing from the original index")
    query=out/"eligible_candidates.fasta"
    with query.open("w") as stream:
        for key in sorted(rows):
            stream.write(f">{key}\n{rows[key]['sequence']}\n")
    tsv=out/"candidate_homology.tsv"
    with tempfile.TemporaryDirectory(prefix="rna_jev_candidate_overlap_") as scratch:
        cmd=[str(MMSEQS),"easy-search",str(query),str(query),str(tsv),scratch,"--search-type","3",
             "--min-seq-id","0.8","-c","0.8","--cov-mode","0","--max-seqs","300","--threads","6",
             "--format-output","query,target,pident,alnlen,qlen,tlen,qstart,qend,tstart,tend"]
        with (out/"candidate_homology.log").open("a") as stream:
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
    homo=set()
    for line in tsv.read_text().splitlines():
        a,b,pi,_,qa,tb,qs,qe,ts,te=line.split("\t")
        q=(abs(int(qe)-int(qs))+1)/int(qa)
        t=(abs(int(te)-int(ts))+1)/int(tb)
        if a!=b and float(pi)>=80 and min(q,t)>=.8:
            homo.add(tuple(sorted((a,b))))
    entries=defaultdict(list)
    owners={}
    for key,row in rows.items():
        for cid in row["chain_ids"]:
            entries[cid.split("_",1)[0]].append((cid,row["sequence"]))
            owners[cid]=key
    from itertools import combinations
    edges=set(homo)
    for chains in entries.values():
        edges.update(combinations(sorted({owners[cid] for cid,_ in chains}),2))
    observed={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in pool.map(coordinate_rows,sorted(entries.items())):
            observed.update(batch)
    best={}
    for key,row in rows.items():
        valid=[(observed[cid]["coverage"],cid) for cid in row["chain_ids"] if observed[cid]["unmapped_or_disagree"]==0]
        best[key]=sorted(valid,key=lambda item:(-item[0],item[1]))[0] if valid else (0,None)
    results={}
    for name,eligible in [("unfiltered",ids),("minimum_90pct",{k for k,v in best.items() if v[0]>=.9}),
                          ("complete",{k for k,v in best.items() if v[0]==1.})]:
        groups=grouped(eligible,edges)
        results[name]={"sequences":len(eligible),"groups":len(groups),"largest_group":max(map(len,groups),default=0),
                       "members":groups}
    result={"status":"unscored_coordinate_and_group_inventory","gemmi_version":gemmi.__version__,
            "coordinate_rule":"first model; positive-occupancy C1' and at least three distinct purine/pyrimidine ring atoms in the same polymer residue",
            "groups":"union of detected 80% identity/bidirectional-coverage edges and shared PDB entries, within each coverage pool",
            "detected_homology_edges":len(homo),"chains_with_coordinate_identity_disagreement":sum(v["unmapped_or_disagree"]>0 for v in observed.values()),
            "coverage":results,"highest_coverage_chain":best,"chains":observed}
    (out/"temporal_coordinates_and_groups.json").write_text(json.dumps(result,separators=(",",":"))+"\n")
    print({n:{k:v for k,v in d.items() if k!="members"} for n,d in results.items()},flush=True)


if __name__=="__main__":
    main()
