#!/usr/bin/env python3
"""Count eligible time-split PDB sequences without using any predictor's outputs."""
import argparse
import collections
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path("/teams/HoulabData_1788502323/liucunyu/rna_jev_xens2_dualview_round56/artifacts/v2/temporal_structure")
JSONL = Path("/root/rna_jepa_data/ss_data/jsonl")
MMSEQS = Path("/home/rna_pretrain_audit_env/bin/mmseqs")
UPSTREAM = ("rfam_14_9", "ensembl_109_and_bacteria_56", "rnacentral_22_active")


def matches(path, queries):
    hits = set()
    with path.open() as stream:
        for line in stream:
            query, _, ident, _, qlen, tlen, qs, qe, ts, te, *_ = line.rstrip().split("\t")
            query = query.split("|", 1)[0]
            if query not in queries:
                raise ValueError(f"unknown query {query}")
            qcov = (abs(int(qe)-int(qs))+1)/int(qlen)
            tcov = (abs(int(te)-int(ts))+1)/int(tlen)
            if float(ident) >= 80 and min(qcov,tcov) >= .8:
                hits.add(query)
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT/"evaluation_sequences.json").read_text())["records"]
    records = {r["eval_id"]:r for r in data}
    exact = set(json.loads((ROOT/"evaluation_exact_exposure.json").read_text())["matched_sequence_sha256"])
    exact_pre = {k for k,r in records.items() if r["sequence_sha256"] in exact}
    query = ROOT/"evaluation_homology/queries.fasta"
    sources = {s:matches(ROOT/"evaluation_homology"/s/"matches.tsv",records) for s in UPSTREAM}
    downstream = {}
    for split in ("bprna_tr1c","bprna_vl0"):
        with (JSONL/f"{split}.jsonl").open() as stream:
            for row in map(json.loads,stream):
                downstream[row["seq"].upper().replace("T","U")] = split
    train_fasta = out/"downstream.fasta"
    with train_fasta.open("w") as stream:
        for idx,(seq,split) in enumerate(downstream.items()):
            stream.write(f">{split}_{idx}\n{seq}\n")
    hits_file = out/"downstream_matches.tsv"
    with tempfile.TemporaryDirectory(prefix="rna_jev_temporal_mmseqs_") as scratch:
        cmd = [str(MMSEQS),"easy-search",str(query),str(train_fasta),str(hits_file),scratch,
           "--search-type","3","--min-seq-id","0.8","-c","0.8","--cov-mode","0","--max-seqs","300",
           "--threads","6","--format-output","query,target,pident,alnlen,qlen,tlen,qstart,qend,tstart,tend,evalue,bits"]
        with (out/"downstream_search.log").open("a") as stream:
            subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True)
    exact_down = {k for k,r in records.items() if r["sequence"] in downstream}
    hits_down = matches(hits_file,records)
    known = exact_pre.union(*sources.values())
    eligible = set(records) - known - hits_down - exact_down
    supported = {k for k in eligible if 16 <=len(records[k]["sequence"]) <= 1022
                 and set(records[k]["sequence"]) <= set("ACGU")}
    memberships = collections.Counter(cid.split("_",1)[0] for k in supported for cid in records[k]["chain_ids"])
    # Distinct sequences can share a PDB entry, so resampling them separately can inflate precision.
    parent = {k:k for k in supported}
    def root(k):
        while parent[k] != k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    entries = {}
    for k in sorted(supported):
        for cid in records[k]["chain_ids"]:
            pdb = cid.split("_",1)[0]
            if pdb in entries:
                parent[root(k)] = root(entries[pdb])
            else:
                entries[pdb] = k
    comps = collections.Counter(root(k) for k in supported)
    result = {"source":str(ROOT), "evaluation_sequences":len(records), "accepted_chain_records":sum(len(r["chain_ids"]) for r in data),
              "exact_pretrain":len(exact_pre), "homology_by_source":{s:len(hits) for s,hits in sources.items()},
              "exact_or_homology_pretrain":len(known), "exact_downstream":len(exact_down), "homology_downstream":len(hits_down),
              "unknown_after_pretrain":len(records)-len(known), "unknown_after_pretrain_and_downstream":len(eligible),
              "supported_known_sources_undetected":len(supported), "chains_for_supported":sum(memberships.values()),
              "entries_for_supported":len(entries), "entry_connected_sequence_groups":len(comps),
              "largest_entry_connected_group":max(comps.values(),default=0),
              "eligibility":sorted(supported), "source_release_window":["2025-07-02","2026-11-18"], "downstream_command":cmd,
              "scope":"Unscored inventory. Known-source non-detection does not establish clean pretraining or independent families. Shared-entry groups need downstream homology clustering and coordinate coverage before model ranking."}
    (out/"temporal_eligibility.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if isinstance(v,int)})


if __name__ == "__main__":
    main()
