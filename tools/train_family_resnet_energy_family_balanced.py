#!/usr/bin/env python3
"""Matched deep RNA pair heads under no, aligned or position-permuted motif energy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from family_embedding_motif_probe import read_embeddings
from family_motif_probe import BPfoldEnergyTable, TABLE, features, nussinov_map, valid_pair_mask
from rnajepa.decision_head import FlatDecisionHead
from rnajepa.encoder import BASE_TO_INDEX, UNK_INDEX

ARMS=("no_energy","aligned","shuffled")
ROOT=Path("/teams/HoulabData_1788502323/liucunyu/foldnar/family_supervised_heads_20261204")
OUT=ROOT.parent/"family_balanced_heads_20261204"
TRIAL="family_resnet_energy_family_balanced_r1"
PATIENCE=5
MIN_DELTA=1e-5


def family_weights(rows):
    counts=Counter(r["family_id"] for r in rows)
    n_families=len(counts)
    return [1.0/(n_families*counts[r["family_id"]]) for r in rows]


class EnergyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=FlatDecisionHead(d_model=1280,d_z=128,scorer="resnet2d",resnet_blocks=4,resnet_hidden=64,
                                   use_turner_prior=True,grad_checkpoint=True,resnet_per_block_checkpoint=True)
        self.energy=nn.Parameter(torch.zeros(2))

    def forward(self,h,bases,lengths):
        return self.head(h,bases,lengths=lengths,include_types=False).scores


class Data:
    def __init__(self,cohorts):
        self.rows={k:[json.loads(line) for line in (ROOT/(k+".jsonl")).open()] for k in cohorts}
        all_rows=[r for rows in self.rows.values() for r in rows]
        for row in all_rows:
            row["seq"]=row["seq"].upper().replace("T","U")
            row["truth"]={tuple(p) for p in row["pairs"]}
        self.emb=read_embeddings(all_rows)
        self.table=BPfoldEnergyTable(TABLE)
        self.cache={}

    def candidate(self,r):
        key=r["sequence_id"]
        if key not in self.cache:
            x=features(r,self.table)
            target=x["observed"]
            pos,neg=int(target.sum()),int(len(target)-target.sum())
            weights=np.zeros(len(target),np.float32)
            if pos:
                weights[target]=(.5 if neg else 1.)/pos
            if neg:
                weights[~target]=(.5 if pos else 1.)/neg
            self.cache[key]=(x["i"].astype(np.int16),x["j"].astype(np.int16),
                             target,weights,x["aligned"],x["shuffled"])
        return self.cache[key]

    def batches(self,rows,seed=None):
        buckets=defaultdict(list)
        for r in rows:
            buckets[len(r["seq"])].append(r)
        rng=np.random.default_rng(seed)
        out=[]
        for length,group in sorted(buckets.items()):
            if seed is not None:
                rng.shuffle(group)
            capacity=max(1,min(8,48000//(length*length)))
            out.extend(group[i:i+capacity] for i in range(0,len(group),capacity))
        if seed is not None:
            rng.shuffle(out)
        return out

    def batch(self,rows):
        lengths=[len(r["seq"]) for r in rows]
        if min(lengths)!=max(lengths):raise ValueError("batch mixes sequence lengths")
        h=torch.as_tensor(np.stack([self.emb[r["seq"]] for r in rows]),device="cuda",dtype=torch.float32)
        ids=torch.as_tensor([[BASE_TO_INDEX.get(c,UNK_INDEX) for c in r["seq"]] for r in rows],device="cuda")
        lens=torch.as_tensor(lengths,device="cuda")
        xs=[self.candidate(r) for r in rows]
        indices=[np.concatenate([np.full(len(x[0]),k,dtype=np.int64) for k,x in enumerate(xs)]),
                 np.concatenate([x[0] for x in xs]),np.concatenate([x[1] for x in xs])]
        ind=tuple(torch.as_tensor(a,device="cuda",dtype=torch.long) for a in indices)
        target,weight,aligned,shuffled=(torch.as_tensor(np.concatenate([x[j] for x in xs]),device="cuda",dtype=torch.float32) for j in (2,3,4,5))
        return (h,ids,lens,ind,target,weight,{"aligned":aligned,"shuffled":shuffled})


def scores(model,batch,arm):
    h,ids,lens,ind,_,_,energy=batch
    with torch.autocast("cuda",dtype=torch.bfloat16):
        matrix=model(h,ids,lens)
    logits=matrix[ind].float()
    if arm in energy:
        logits=logits+energy[arm]@model.energy
    return logits


def mol_loss(model,batch,arm):
    logits=scores(model,batch,arm)
    target,weight=batch[4:6]
    value=F.binary_cross_entropy_with_logits(logits,target,weight=weight,reduction="none")
    return torch.zeros(len(batch[2]),device="cuda").scatter_add(0,batch[3][0],value)


def fit_batch(models,optimizers,active,batch,streams,sample_weights=None):
    # Concurrent heads share the input. Long batches execute sequentially to bound activation memory.
    parallel=batch[0].shape[1]<=160 and len(active)>1
    producer=torch.cuda.current_stream()
    losses={}
    for arm in active:
        stream=streams[arm] if parallel else producer
        stream.wait_stream(producer)
        with torch.cuda.stream(stream):
            opt=optimizers[arm]
            opt.zero_grad(set_to_none=True)
            per_molecule=mol_loss(models[arm],batch,arm)
            loss=per_molecule.mean() if sample_weights is None else (per_molecule*sample_weights).sum()
            loss.backward()
            nn.utils.clip_grad_norm_(models[arm].parameters(),1.0,error_if_nonfinite=True)
            opt.step()
            losses[arm]=loss.detach()
    for arm in active:
        producer.wait_stream(streams[arm])
    values={arm:float(v.item()) for arm,v in losses.items()}
    if not all(np.isfinite(v) for v in values.values()):raise RuntimeError("nonfinite training loss")
    return values


@torch.no_grad()
def validation(data,models,active):
    values={k:defaultdict(list) for k in active}
    for k in active:models[k].eval()
    for rows in data.batches(data.rows["early_stop"]):
        batch=data.batch(rows)
        for k in active:
            loss=mol_loss(models[k],batch,k).cpu().tolist()
            for r,v in zip(rows,loss):
                values[k][r["family_id"]].append(v)
    result={k:float(np.mean([np.mean(v) for v in families.values()])) for k,families in values.items()}
    if not all(np.isfinite(x) for x in result.values()):raise RuntimeError("nonfinite held-out loss")
    return result


def cpu_weights(module):
    return {k:v.detach().cpu().clone() for k,v in module.state_dict().items()}


def checkpoint(path,models,opts,state,seed):
    temp=path.with_name(path.name+".tmp")
    torch.save({"trial":TRIAL,"seed":seed,"state":state,"models":{k:v.state_dict() for k,v in models.items()},
                "opts":{k:v.state_dict() for k,v in opts.items()}},temp)
    temp.replace(path)


def emit(path,item):
    with path.open("a") as stream:stream.write(json.dumps(item,allow_nan=False)+"\n")
    print(json.dumps(item,allow_nan=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed",required=True,type=int)
    args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.manual_seed(args.seed)
    out=OUT/f"resnet_seed{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    ck=out/"resume.pt"
    print("Loading frozen residue embeddings for fit and early stopping",flush=True)
    data=Data(("fit","early_stop"))
    fit_family_weights=family_weights(data.rows["fit"])
    fit_weight_by_id={r["sequence_id"]:w for r,w in zip(data.rows["fit"],fit_family_weights)}
    prototype=EnergyHead().cuda()
    models={arm:deepcopy(prototype) for arm in ARMS}
    opts={arm:torch.optim.AdamW(m.parameters(),lr=1e-4,weight_decay=.001) for arm,m in models.items()}
    streams={arm:torch.cuda.Stream() for arm in ARMS}
    if ck.exists():
        restored=torch.load(ck,map_location="cpu",weights_only=False)
        if restored["trial"]!=TRIAL or restored["seed"]!=args.seed:raise ValueError("unexpected resume identity")
        state=restored["state"]
        for k in ARMS:
            models[k].load_state_dict(restored["models"][k]);opts[k].load_state_dict(restored["opts"][k])
        del restored
    else:
        smoke=deepcopy(prototype);opt=torch.optim.AdamW(smoke.parameters(),lr=1e-4)
        longest=max(data.rows["fit"],key=lambda r:len(r["seq"]))
        batch=data.batch([longest])
        val=fit_batch({"aligned":smoke},{"aligned":opt},["aligned"],batch,streams)
        if smoke.energy.grad is None or not smoke.energy.grad.abs().max().item()>0:
            raise RuntimeError("motif coefficient has no gradient on the longest training example")
        emit(out/"progress.jsonl",{"stage":"separate_long_sequence_preflight","length":len(longest["seq"]),
                                  "loss":val["aligned"],"gpu":torch.cuda.get_device_name(0)})
        del smoke,opt,batch
        torch.cuda.empty_cache()
        state={"epoch":1,"cursor":0,"best":{k:None for k in ARMS},"best_loss":{k:None for k in ARMS},
               "best_epoch":{k:0 for k in ARMS},"reference":{k:None for k in ARMS},
               "stale":{k:0 for k in ARMS},"history":[]}
        checkpoint(ck,models,opts,state,args.seed)
    del prototype
    while any(state["stale"][k]<PATIENCE for k in ARMS):
        epoch=state["epoch"]
        active=[k for k in ARMS if state["stale"][k]<PATIENCE]
        for k in active:models[k].train()
        batches=data.batches(data.rows["fit"],20261206+100000*args.seed+epoch)
        start=time.monotonic()
        for i in range(state["cursor"],len(batches)):
            batch=data.batch(batches[i])
            sample_weights=torch.as_tensor([fit_weight_by_id[r["sequence_id"]] for r in batches[i]],device="cuda",dtype=torch.float32)
            vals=fit_batch(models,opts,active,batch,streams,sample_weights)
            state["cursor"]=i+1
            if (i+1)%250==0 or i==0:
                emit(out/"progress.jsonl",{"stage":"training","epoch":epoch,"batch":i+1,"total_batches":len(batches),
                                         "batch_loss":vals,"elapsed":time.monotonic()-start})
            if (i+1)%500==0:
                checkpoint(ck,models,opts,state,args.seed)
        losses=validation(data,models,active)
        for k,v in losses.items():
            if state["best_loss"][k] is None or v<state["best_loss"][k]:
                state["best_loss"][k]=v
                state["best_epoch"][k]=epoch
                state["best"][k]=cpu_weights(models[k])
            if state["reference"][k] is None or v<state["reference"][k]-MIN_DELTA:
                state["stale"][k]=0
                state["reference"][k]=v
            else:state["stale"][k]+=1
        event={"epoch":epoch,"family_validation_loss":losses,"stale":state["stale"].copy()}
        state["history"].append(event)
        state["epoch"]+=1;state["cursor"]=0
        checkpoint(ck,models,opts,state,args.seed)
        emit(out/"progress.jsonl",{"stage":"validation",**event})
    for k in ARMS:
        torch.save({"trial":TRIAL,"seed":args.seed,"arm":k,"state_dict":state["best"][k],"epoch":state["best_epoch"][k]},out/(k+".pt"))
    report={"status":"all_arms_converged","trial":TRIAL,"seed":args.seed,"best_epoch":state["best_epoch"],
            "best_loss":state["best_loss"],"history":state["history"],"cuda_peak_allocated_bytes":torch.cuda.max_memory_allocated()}
    (out/"convergence.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
