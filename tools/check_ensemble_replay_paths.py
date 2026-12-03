#!/usr/bin/env python3
"""Compare the production and streamed inference paths on real archive-disagreement records."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np
import torch

from xens2_ensemble_sweep import D, FROZEN, PLANA, R2D, X, nussinov_map, valid_pair_mask


def structures(path):
    return {r["name"]:set(map(tuple,r["pred_pairs"])) for r in json.loads(path.read_text())["per_sequence"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    old = structures(FROZEN)
    other_path = D/"eval_decision_ref/xens2_bprna_new_w0.7/result.json"
    alternate = structures(other_path)
    agree = [i for i in sorted(old) if old[i]==alternate[i]][:8]
    different = [i for i in sorted(old) if old[i]!=alternate[i]][:8]
    names = agree+different
    with (D/"ss_data/jsonl/bprna_new.jsonl").open() as stream:
        seqs = {r["name"]:r["seq"].upper().replace("T","U") for r in map(json.loads,stream) if r["name"] in names}
    store = X.EmbeddingStore.from_dir(str(D/"embeddings/rinalmo-giga"), split="bprna_new", required_sequences=set(seqs.values()))
    matrices = {mode:collections.defaultdict(list) for mode in ["production","streamed"]}
    stream = torch.cuda.Stream()
    for member,path in [("plana",PLANA["s0"]),("plana",PLANA["s1"]),("r2d",R2D["s0"])]:
        model = (X.load_plana if member=="plana" else X.load_r2d)(str(path),"cuda")
        for name,seq in seqs.items():
            def score():
                return X.plana_scores(*model,seq,"cuda") if member=="plana" else X.r2d_scores(model,seq,store.get(seq),"cuda")
            with torch.no_grad():
                matrices["production"][name].append(score().cpu().numpy())
            with torch.cuda.stream(stream), torch.inference_mode():
                matrices["streamed"][name].append(score().float().cpu().numpy())
        del model
    results=[]
    for name in names:
        raw, parallel = matrices["production"][name],matrices["streamed"][name]
        weights = .7
        values = {"production":weights*(.5*raw[0]+.5*raw[1])+(1-weights)*raw[2],
                  "streamed":weights*np.mean(parallel[:2],axis=0)+(1-weights)*np.mean(parallel[2:],axis=0)}
        mask=valid_pair_mask(seqs[name])
        predictions={k:set(nussinov_map(np.where(mask,a,-np.inf),mask)) for k,a in values.items()}
        results.append({"id":name,"archives_agree":old[name]==alternate[name],
                        "same_member_scores":all(np.array_equal(a,b,equal_nan=True) for a,b in zip(raw,parallel)),
                        "same_mixed_scores":np.array_equal(values["production"],values["streamed"],equal_nan=True),
                        "same_decoded_structure":predictions["production"]==predictions["streamed"],
                        "production_matches_historical":predictions["production"]==old[name],
                        "production_matches_alternate":predictions["production"]==alternate[name]})
    meta = {"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,
            "numpy":np.__version__,"matmul_tf32":torch.backends.cuda.matmul.allow_tf32,"cudnn_tf32":torch.backends.cudnn.allow_tf32,
            "archive":str(FROZEN),"alternate":str(other_path),"sampling":"first eight sorted IDs agreeing and disagreeing between two archives; no reference labels used","records":results}
    args.out.write_text(json.dumps(meta,indent=2)+"\n")
    print({k:sum(r[k] for r in results) for k in results[0] if k not in ("id",)})


if __name__=="__main__":
    main()
