#!/usr/bin/env python3
"""Score naturally converged deep heads on the registered internal development families."""
import argparse
from collections import defaultdict
import gzip
import json
import numpy as np
import torch

from train_family_resnet_energy_family_balanced import ARMS, OUT as ROOT, TRIAL, Data, EnergyHead, scores
from family_motif_probe import nussinov_map, valid_pair_mask


def paired_result(candidate,control):
    families=sorted(candidate.keys())
    diff=np.array([candidate[k]-control[k] for k in families])
    rng=np.random.default_rng(20261206)
    values=rng.choice(diff,(10000,len(diff)),replace=True).mean(1)
    return {"n_families":len(diff),"delta_macro":float(diff.mean()),"ci95":np.quantile(values,[.025,.975]).tolist()}


@torch.inference_mode()
def run(seed):
    if not torch.cuda.is_available():raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    out=ROOT/f"resnet_seed{seed}"
    convergence=json.loads((out/"convergence.json").read_text())
    if convergence["status"]!="all_arms_converged":raise ValueError("internal readout requires three converged arms")
    data=Data(("development",));models={}
    for arm in ARMS:
        state=torch.load(out/(arm+".pt"),map_location="cpu",weights_only=False)
        if (state["trial"],state["seed"],state["arm"],state["epoch"])!=(TRIAL,seed,arm,convergence["best_epoch"][arm]):
            raise ValueError("development evaluation would load an unintended checkpoint")
        model=EnergyHead().cuda().eval();model.load_state_dict(state["state_dict"]);models[arm]=model
    per={k:{} for k in ARMS}
    stem={k:[0,0] for k in ARMS}
    for rows in data.batches(data.rows["development"]):
        batch=data.batch(rows)
        for arm,model in models.items():
            logits=scores(model,batch,arm).cpu().numpy()
            start=0
            for row in rows:
                x=data.candidate(row);L=len(row["seq"]);n=len(x[0]);matrix=np.full((L,L),-np.inf)
                matrix[x[0],x[1]]=logits[start:start+n];start+=n
                preds=set(nussinov_map(matrix,valid_pair_mask(row["seq"])))
                truth=row["truth"];tp=len(preds&truth);fp=len(preds-truth);fn=len(truth-preds)
                interior={(i,j) for i,j in truth if (i-1,j+1) in truth and (i+1,j-1) in truth}
                stem[arm][0]+=len(preds&interior);stem[arm][1]+=len(interior)
                per[arm][row["sequence_id"]]={"family":row["family_id"],"tp":tp,"fp":fp,"fn":fn,
                                              "f1":2*tp/(2*tp+fp+fn) if (preds or truth) else 1.,"pairs":sorted(preds)}
            if start!=len(logits):raise ValueError("pair-score slices do not cover the batch")
    report={"scope":"model_development_all_families","seed":seed,"arms":{},"gpu":torch.cuda.get_device_name(0),"paired":{}}
    means={}
    for arm in ARMS:
        groups=defaultdict(list);tallies=np.zeros(3,dtype=np.int64)
        for d in per[arm].values():
            groups[d["family"]].append(d["f1"]);tallies+=d["tp"],d["fp"],d["fn"]
        family={k:float(np.mean(f)) for k,f in groups.items()}
        tp,fp,fn=map(int,tallies);means[arm]=family
        report["arms"][arm]={"n_sequences":len(per[arm]),"n_families":len(family),"family_mean":float(np.mean(list(family.values()))),
                            "micro_f1":2*tp/(2*tp+fp+fn),"micro_precision":tp/max(1,tp+fp),"micro_recall":tp/max(1,tp+fn),
                            "stem_interior_recall":stem[arm][0]/max(1,stem[arm][1]),"stem_interior_tp":stem[arm][0],"stem_interior_total":stem[arm][1],
                            "tp":tp,"fp":fp,"fn":fn,"family_f1":family}
    report["paired"]={k:paired_result(means["aligned"],means[k]) for k in ("no_energy","shuffled")}
    base=report["arms"]["no_energy"]
    aligned=report["arms"]["aligned"]
    report["precision_delta"]=aligned["micro_precision"]-base["micro_precision"]
    report["stem_interior_recall_delta"]=aligned["stem_interior_recall"]-base["stem_interior_recall"]
    report["passed"]=all(v["delta_macro"]>=.02 and v["ci95"][0]>0 for v in report["paired"].values()) and report["precision_delta"]>=-.005 and report["stem_interior_recall_delta"]>=0
    with gzip.open(out/"development_pairs.json.gz","wt") as f:json.dump(per,f,separators=(",",":"))
    (out/"development_gate.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"seed":seed,"passed":report["passed"],"paired":report["paired"]}),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--seed",type=int,required=True)
    run(ap.parse_args().seed)
