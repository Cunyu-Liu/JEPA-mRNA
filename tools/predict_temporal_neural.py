#!/usr/bin/env python3
"""Run frozen RNA structure systems on locked sequence-only temporal inputs."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

from family_embedding_motif_probe import read_embeddings
from family_motif_probe import BPfoldEnergyTable, TABLE, nussinov_map, position_features, valid_pair_mask
from train_family_resnet_energy import ARMS, ROOT, EnergyHead, TRIAL
from rnajepa.encoder import BASE_TO_INDEX, UNK_INDEX
from xens2_ensemble_sweep import BASELINE, CONFIGS, FOLDNAR, locked_selection, score_members

sys.path.insert(0,"/home/rna_jev_xens2_dualview_round56/tools")
import extract_rinalmo_embeddings as extractor


def save(out,method,values,inputs,identity):
    tmp=out/(method+".json.gz.tmp")
    with gzip.open(tmp,"wt") as f:
        json.dump({"method":method,"inputs":str(inputs),"identity":identity,"n":len(values),"pairs":values},
                  f,separators=(",",":"))
    tmp.replace(out/(method+".json.gz"))


def decode(seq,score):
    mask=valid_pair_mask(seq)
    return sorted(nussinov_map(np.where(mask,score,-np.inf),mask))


def ensemble(rows,embedded,out,inputs):
    report=json.loads((FOLDNAR/"official_label_training_v1/ensemble_sweep.json").read_text())
    selected=locked_selection(report)
    configs=list(dict.fromkeys([BASELINE,selected]))
    recs=[(r['name'],r['seq'],None) for r in rows]
    ps=sorted({s for cfg in configs for s in CONFIGS[cfg][0]})
    rs=sorted({s for cfg in configs for s in CONFIGS[cfg][1]})
    # This short panel uses sequential member loading to limit shared-card memory.
    pscore=score_members("plana",ps,recs,None,"PDB_inputs")
    rscore=score_members("r2d",rs,recs,embedded,"PDB_inputs")
    for cfg in configs:
        ps,rs,w=CONFIGS[cfg]; values={}
        for i,r in enumerate(rows):
            sp=np.mean([pscore[s][i] for s in ps],axis=0);sr=np.mean([rscore[s][i] for s in rs],axis=0)
            values[r['name']]=decode(r['seq'],w*sp+(1-w)*sr)
        save(out,cfg,values,inputs,{"device":torch.cuda.get_device_name(0),"plan_a":ps,"r2d":rs,"w_plana":w})


@torch.inference_mode()
def heads(rows,embedded,out,inputs,seed):
    fitted=ROOT/f"resnet_seed{seed}"
    gate=json.loads((fitted/"development_gate.json").read_text())
    if not gate["passed"]:raise ValueError(f"seed {seed} did not pass the internal development gate")
    table=BPfoldEnergyTable(TABLE); models={}; values={arm:{} for arm in ARMS}; epochs={}
    for arm in ARMS:
        obj=torch.load(fitted/(arm+".pt"),map_location="cpu",weights_only=False)
        if (obj['trial'],obj['seed'],obj['arm'])!=(TRIAL,seed,arm):raise ValueError("incorrect ensemble member")
        m=EnergyHead().cuda().eval();m.load_state_dict(obj['state_dict']);models[arm]=m;epochs[arm]=obj['epoch']
    for r in rows:
        seq=r['seq'];L=len(seq);ident=r['name']
        x=position_features(seq,int(ident.split("_")[-1]),table)
        h=torch.as_tensor(embedded[seq],device="cuda",dtype=torch.float32).unsqueeze(0)
        ids=torch.tensor([[BASE_TO_INDEX.get(c,UNK_INDEX) for c in seq]],device="cuda")
        lengths=torch.tensor([L],device="cuda")
        i,j=(torch.as_tensor(x[key],device="cuda",dtype=torch.long) for key in ('i','j'))
        for arm,model in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                matrix=model(h,ids,lengths)
            logits=matrix[0,i,j].float()
            if arm!='no_energy':
                logits=logits+torch.as_tensor(x[arm],device="cuda")@model.energy
            square=np.full((L,L),-np.inf);square[x['i'],x['j']]=logits.cpu().numpy()
            values[arm][ident]=decode(seq,square)
    for arm in ARMS:
        method=f"resnet_s{seed}_{arm}"
        save(out,method,values[arm],inputs,{"device":torch.cuda.get_device_name(0),"seed":seed,"arm":arm,
                                            "epoch":epochs[arm],"checkpoint":str(fitted/(arm+".pt"))})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--inputs",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--mode",choices=['embeddings','ensembles','heads'],required=True)
    ap.add_argument("--seed",type=int,default=0);args=ap.parse_args()
    if not torch.cuda.is_available():raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    with args.inputs.open() as f:rows=list(map(json.loads,f))
    if any(set(r)!={'name','seq','length'} or len(r['seq'])!=r['length'] for r in rows) or len({r['name'] for r in rows})!=len(rows):
        raise ValueError("requires unique sequence-only inputs")
    args.out.mkdir(parents=True,exist_ok=True)
    shard=args.out/(args.inputs.stem+".shard0of1.npz")
    if args.mode=="embeddings":
        extractor.JSONL_DIR=str(args.inputs.parent);extractor.OUT_DIR=str(args.out)
        entry=extractor.embed_split(args.inputs.stem,0,1,1,"cuda",1024,torch.bfloat16)
        embedded=read_embeddings(rows,shard)
        if len(embedded)!=len(rows):raise ValueError("incomplete external embedding coverage")
        if not entry.get("skipped"):
            (args.out/"pretrained_embedding_identity.json").write_text(json.dumps(entry,indent=2)+"\n")
        return
    embedded=read_embeddings(rows,shard)
    if args.mode=="ensembles":ensemble(rows,embedded,args.out,args.inputs)
    else:heads(rows,embedded,args.out,args.inputs,args.seed)


if __name__=="__main__":main()
