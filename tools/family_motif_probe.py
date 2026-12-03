#!/usr/bin/env python3
"""Test incremental BPfold motif information within chemistry/span strata on TR1c families."""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("/home/rna_jev_xens2_dualview_round56")
sys.path.insert(0, str(REPO / "src"))
from rnajepa.bpfold_motif import BPfoldEnergyTable, motif_keys
from rnajepa.harness import valid_pair_mask, nussinov_map

ROOT = Path("/teams/HoulabData_1788502323/liucunyu/foldnar")
META = ROOT / "model_dev_v1/tr1c_panel_records.jsonl.gz"
DATA = Path("/root/rna_jepa_data/ss_data/jsonl/bprna_tr1c.jsonl")
TABLE = Path("/home/rna_jev/third_party/BPfold/src/BPfold/paras/key.energy")
TYPES = ("AU", "UA", "GC", "CG", "GU", "UG")
EDGES = np.array([8, 16, 32, 64, 128])
SEED = 20261204
PENALTY = .001
TOL = 1e-7


def pick(rows, count, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family_id"]].append(row)
    keys = sorted(groups)
    chosen = rng.choice(keys, min(len(keys), count), replace=False)
    return [groups[k][rng.integers(len(groups[k]))] for k in chosen]


def read_split():
    with gzip.open(META, "rt") as f:
        meta = [json.loads(l) for l in f]
    with DATA.open() as f:
        original = [json.loads(l) for l in f]
    rng = np.random.default_rng(SEED)
    train = pick((r for r in meta if r["family_assignment"] == "train"), 384, rng)
    clusters = {r["cluster_id"] for r in train}
    eligible = [r for r in meta if r["family_assignment"] == "dev" and r["cluster_id"] not in clusters]
    dev = pick(eligible, 192, rng)
    if {r["family_id"] for r in train} & {r["family_id"] for r in dev}:
        raise ValueError("overlapping RNA families")
    for r in train + dev:
        orig = original[r["source_row_index"]]
        if (orig["name"], len(orig["seq"])) != (r["name"], r["length"]):
            raise ValueError("source rows and family annotations disagree")
        r["seq"] = orig["seq"].upper().replace("T", "U")
        r["truth"] = {tuple(pair) for pair in orig["pairs"]}
    return train, dev


def position_features(seq, source_index, table, check_native=False):
    i, j = np.nonzero(np.triu(valid_pair_mask(seq), k=1))
    oriented = np.fromiter((TYPES.index(seq[a] + seq[b]) for a,b in zip(i,j)), dtype=np.int64, count=len(i))
    group = 6 * oriented + np.searchsorted(EDGES, j-i, side="right")
    aligned = np.empty((len(i), 2), dtype=np.float32)
    for k,(a,b) in enumerate(zip(i.tolist(),j.tolist())):
        outer, inner = motif_keys(seq, a, b)
        aligned[k] = table.normalized[outer], table.normalized[inner]
    if check_native:
        reference = table.maps(seq).numpy()[:, i, j].T
        np.testing.assert_array_equal(aligned, reference)
    shuffled = aligned.copy()
    rng = np.random.default_rng(SEED + source_index)
    for g in np.unique(group):
        loc = np.flatnonzero(group == g)
        shuffled[loc] = aligned[rng.permutation(loc)]
    return {"i": i, "j": j, "group": group, "aligned": aligned, "shuffled": shuffled}


def features(row, table, check_native=False):
    item = position_features(row["seq"], row["source_row_index"], table, check_native)
    i, j = item["i"], item["j"]
    item["observed"] = np.fromiter(((int(a), int(b)) in row["truth"] for a, b in zip(i, j)),
                                   dtype=np.bool_, count=len(i))
    return item


def cuda(array, dtype=torch.float64):
    return torch.as_tensor(array, device="cuda", dtype=dtype)


def fit(x, arm):
    group = cuda(np.concatenate([v["group"] for v in x]), torch.long)
    y = cuda(np.concatenate([v["observed"] for v in x]))
    inputs = None if arm == "geometry" else cuda(np.concatenate([v[arm] for v in x]))
    width = 0 if inputs is None else inputs.shape[1]
    p = torch.zeros(36 + width, dtype=torch.float64, device="cuda", requires_grad=True)
    total_pos, total_neg = int(y.sum().item()), int(y.numel()-y.sum().item())
    weight = torch.where(y.bool(), 0.5 / total_pos, 0.5 / total_neg).double()
    solver = torch.optim.LBFGS([p], lr=1, max_iter=12, tolerance_grad=TOL/10,
                               tolerance_change=0.0, line_search_fn="strong_wolfe")

    def closure():
        solver.zero_grad()
        logits = p[group]
        if inputs is not None:
            logits = logits + inputs @ p[36:]
        loss = F.binary_cross_entropy_with_logits(logits, y, weight=weight, reduction="sum")
        loss = loss + (PENALTY/2) * p.square().sum()
        loss.backward()
        return loss

    history = []
    while True:
        loss = float(closure().detach().item())
        grad = float(p.grad.abs().max().item())
        print(f"[{arm}] loss={loss:.12f}, max_abs_gradient={grad:.3g}", flush=True)
        if not np.isfinite([loss, grad]).all():
            raise RuntimeError(f"nonfinite objective: {arm}")
        if history and loss >= history[-1]["loss"] and grad > TOL:
            raise RuntimeError(f"solver stalled before convergence: {arm}")
        history.append({"loss": loss, "gradient_max_abs": grad})
        if grad < TOL:
            break
        solver.step(closure)
    return p.detach(), {"history": history, "coefs": p.detach().cpu().tolist(), "n_positive": total_pos,
                         "n_negative": total_neg, "stop_reason": "full_objective_gradient_below_tolerance"}


def evaluate(p, rows, feats, arm):
    per_family = {}
    total = np.zeros(3, dtype=np.int64)
    for row, x in zip(rows, feats):
        score = p[cuda(x["group"], torch.long)]
        if arm != "geometry":
            score = score + cuda(x[arm]) @ p[36:]
        n = row["length"]
        matrix = np.full((n,n), -np.inf)
        matrix[x["i"], x["j"]] = score.cpu().numpy()
        pairs = set(nussinov_map(matrix, valid_pair_mask(row["seq"])))
        truth = row["truth"]
        tp, fp, fn = len(pairs & truth), len(pairs-truth), len(truth-pairs)
        f1 = 2*tp/(2*tp+fp+fn) if (pairs or truth) else 1.0
        total += (tp, fp, fn)
        per_family[row["family_id"]] = {"id": row["sequence_id"], "tp": tp, "fp": fp, "fn": fn,
                                       "f1": f1, "pred_pairs": sorted(pairs)}
    tp, fp, fn = map(int,total)
    return {"tp":tp, "fp":fp, "fn":fn, "micro_precision":tp/max(1,tp+fp), "micro_recall":tp/max(1,tp+fn),
            "micro_f1":2*tp/max(1,2*tp+fp+fn), "macro_f1":float(np.mean([r["f1"] for r in per_family.values()])),
            "per_family":per_family}


def compare(candidate, control):
    keys = sorted(candidate["per_family"])
    diff = np.array([candidate["per_family"][k]["f1"] - control["per_family"][k]["f1"] for k in keys])
    rng = np.random.default_rng(SEED)
    boots = diff[rng.integers(len(diff), size=(10000,len(diff)))].mean(axis=1)
    return {"delta_macro":float(diff.mean()), "ci95":np.percentile(boots,[2.5,97.5]).tolist(), "n_families":len(keys)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args=ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    start=time.monotonic()
    train,dev=read_split()
    print(f"CUDA {torch.cuda.get_device_name(0)}, train/dev families={len(train)}/{len(dev)}", flush=True)
    table=BPfoldEnergyTable(TABLE)
    train_x, dev_x = ([features(row,table,check_native=(i==0)) for i,row in enumerate(rows)] for rows in (train,dev))
    out={"protocol":"one_representative_per_disjoint_Rfam_family_and_no_shared_80pct_clusters",
         "seed":SEED, "data":str(DATA), "panel":str(META), "table":str(TABLE), "pair_types":TYPES,
         "span_edges":EDGES.tolist(), "l2":PENALTY, "gradient_tolerance":TOL, "device":"cuda",
         "gpu":torch.cuda.get_device_name(0), "train":{row["family_id"]:row["sequence_id"] for row in train},
         "dev":{row["family_id"]:row["sequence_id"] for row in dev}, "arms":{}}
    for arm in ("geometry","aligned","shuffled"):
        param, meta = fit(train_x,arm)
        out["arms"][arm] = {**meta, **evaluate(param,dev,dev_x,arm)}
    out["paired"] = {k:compare(out["arms"]["aligned"],out["arms"][k]) for k in ("geometry","shuffled")}
    out["passed"] = all(v["delta_macro"] >= .02 and v["ci95"][0] > 0 for v in out["paired"].values())
    out["duration_seconds"]=time.monotonic()-start
    out["gpu_peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(args.out,"wt") as f:
        json.dump(out,f,allow_nan=False,separators=(",",":"))
    print(json.dumps({"passed":out["passed"], "paired":out["paired"]}), flush=True)


if __name__=="__main__":
    main()
