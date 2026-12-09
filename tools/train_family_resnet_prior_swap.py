#!/usr/bin/env python3
"""E1/E2: matched deep RNA pair heads dissecting prior redundancy and injection point.

Pre-registration: 交接文档/docs/plans/2026-12-09-utilization-mechanism-dissection.md.

mode=e1 (H_prior test): identical to train_family_resnet_energy.py except
use_turner_prior=False. Arms no_energy/aligned/shuffled keep the registered
post-calibration two-parameter energy injection.

mode=e2 (H_inject test / prior replacement): arms
  turner                 registered head with the Turner nearest-neighbor prior
  no_prior               no physical prior at all
  bpfold_prior           BPfold motif energy as a PRE-calibration direct score via
                         the library BPfoldMotifInput(direct_score=True) path
                         (zero-init Linear(2->1), same injection point as Turner)
  bpfold_prior_shuffled  same with stratum-shuffled BPfold maps (seed 20261204+row)

All other protocol fields (data, splits, optimizer, lr, weight decay, patience,
batching, shared initialization, validation, checkpointing) match the registered
trainer. CUDA is required; CPU fallback aborts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from family_motif_probe import SEED, TABLE
from train_family_resnet_energy import Data, ROOT as REGISTERED_ROOT
from rnajepa.bpfold_motif import BPfoldMotifInput
from rnajepa.decision_head import FlatDecisionHead

ROOT = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/utilization_mechanism_20261209")
PATIENCE = 5
MIN_DELTA = 1e-5
MODE_ARMS = {"e1": ("no_energy", "aligned", "shuffled"),
             "e2": ("turner", "no_prior", "bpfold_prior", "bpfold_prior_shuffled")}


class SeqData(Data):
    """Registered Data with the batch extended by the member sequence strings."""

    def batch(self, rows):
        return (*super().batch(rows), tuple(r["seq"] for r in rows))


def maps_from_candidates(row, item):
    """Full symmetric (L, L, 2) BPfold maps assembled from the registered candidate features."""
    n = len(row["seq"])
    out = {}
    for name in ("aligned", "shuffled"):
        matrix = np.zeros((n, n, 2), dtype=np.float32)
        matrix[item["i"], item["j"]] = item[name]
        matrix[item["j"], item["i"]] = item[name]
        out[name] = torch.as_tensor(matrix)
    return out


class CachedBPfoldInput(BPfoldMotifInput):
    """BPfoldMotifInput whose features() serves precomputed per-sequence maps."""

    def __init__(self, cache):
        super().__init__(TABLE, direct_score=True)
        self.cache = cache

    def features(self):
        return torch.stack([self.cache[seq] for seq in self.sequences])


class PriorHead(nn.Module):
    def __init__(self, use_turner_prior, motif_input=None, post_energy=False):
        super().__init__()
        self.head = FlatDecisionHead(d_model=1280, d_z=128, scorer="resnet2d", resnet_blocks=4,
                                     resnet_hidden=64, use_turner_prior=use_turner_prior,
                                     grad_checkpoint=True, resnet_per_block_checkpoint=True)
        if motif_input is not None:
            self.head.motif_input = motif_input
        self.post_energy = nn.Parameter(torch.zeros(2)) if post_energy else None

    def forward(self, h, bases, lengths, seqs=None):
        if self.head.motif_input is not None:
            self.head.motif_input.sequences = list(seqs)
        return self.head(h, bases, lengths=lengths, include_types=False).scores


def build_models(arms, mode, caches):
    models = {}
    for arm in arms:
        if mode == "e1":
            models[arm] = PriorHead(use_turner_prior=False, post_energy=True)
        elif arm == "turner":
            models[arm] = PriorHead(use_turner_prior=True)
        elif arm == "no_prior":
            models[arm] = PriorHead(use_turner_prior=False)
        elif arm == "bpfold_prior":
            models[arm] = PriorHead(use_turner_prior=False,
                                    motif_input=CachedBPfoldInput(caches["aligned"]))
        elif arm == "bpfold_prior_shuffled":
            models[arm] = PriorHead(use_turner_prior=False,
                                    motif_input=CachedBPfoldInput(caches["shuffled"]))
        else:
            raise ValueError(f"unknown arm {arm}")
    return models


def scores(model, batch, arm):
    h, ids, lens, ind, _, _, energy, seqs = batch
    with torch.autocast("cuda", dtype=torch.bfloat16):
        matrix = model(h, ids, lens, seqs=seqs)
    logits = matrix[ind].float()
    if model.post_energy is not None and arm in energy:
        logits = logits + energy[arm] @ model.post_energy
    return logits


def mol_loss(model, batch, arm):
    logits = scores(model, batch, arm)
    target, weight = batch[4:6]
    value = F.binary_cross_entropy_with_logits(logits, target, weight=weight, reduction="none")
    return torch.zeros(len(batch[2]), device="cuda").scatter_add(0, batch[3][0], value)


def fit_batch(models, optimizers, active, batch, streams):
    parallel = batch[0].shape[1] <= 160 and len(active) > 1
    producer = torch.cuda.current_stream()
    losses = {}
    for arm in active:
        stream = streams[arm] if parallel else producer
        stream.wait_stream(producer)
        with torch.cuda.stream(stream):
            opt = optimizers[arm]
            opt.zero_grad(set_to_none=True)
            loss = mol_loss(models[arm], batch, arm).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(models[arm].parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            losses[arm] = loss.detach()
    for arm in active:
        producer.wait_stream(streams[arm])
    values = {arm: float(v.item()) for arm, v in losses.items()}
    if not all(np.isfinite(v) for v in values.values()):
        raise RuntimeError("nonfinite training loss")
    return values


@torch.no_grad()
def validation(data, models, active):
    values = {k: defaultdict(list) for k in active}
    for k in active:
        models[k].eval()
    for rows in data.batches(data.rows["early_stop"]):
        batch = data.batch(rows)
        for k in active:
            loss = mol_loss(models[k], batch, k).cpu().tolist()
            for r, v in zip(rows, loss):
                values[k][r["family_id"]].append(v)
    result = {k: float(np.mean([np.mean(v) for v in families.values()]))
              for k, families in values.items()}
    if not all(np.isfinite(x) for x in result.values()):
        raise RuntimeError("nonfinite held-out loss")
    return result


def cpu_weights(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def checkpoint(path, models, opts, state, seed, trial):
    temp = path.with_name(path.name + ".tmp")
    torch.save({"trial": trial, "seed": seed, "state": state,
                "models": {k: v.state_dict() for k, v in models.items()},
                "opts": {k: v.state_dict() for k, v in opts.items()}}, temp)
    temp.replace(path)


def emit(path, item):
    with path.open("a") as stream:
        stream.write(json.dumps(item, allow_nan=False) + "\n")
    print(json.dumps(item, allow_nan=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--mode", required=True, choices=sorted(MODE_ARMS))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.manual_seed(args.seed)
    arms = MODE_ARMS[args.mode]
    trial = f"family_resnet_prior_swap_{args.mode}_r1"
    out = ROOT / f"{args.mode}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "resume.pt"
    print("Loading frozen residue embeddings for fit and early stopping", flush=True)
    data = SeqData(("fit", "early_stop"))
    caches = None
    if args.mode == "e2":
        caches = {"aligned": {}, "shuffled": {}}
        for rows in data.rows.values():
            for r in rows:
                if r["seq"] in caches["aligned"]:
                    continue
                item = data.candidate(r)
                maps = maps_from_candidates(r, {"i": item[0], "j": item[1],
                                                "aligned": item[4], "shuffled": item[5]})
                for name in caches:
                    caches[name][r["seq"]] = maps[name]
        emit(out / "progress.jsonl", {"stage": "bpfold_maps_cached",
                                      "n_sequences": len(caches["aligned"])})
    if args.mode == "e1":
        prototype = build_models(arms, args.mode, caches)[arms[0]]
        models = {arm: deepcopy(prototype).cuda() for arm in arms}
        del prototype
    else:
        # Shared trunk initialization without deepcopying the multi-GB maps cache:
        # every arm loads the no_prior trunk weights; arm-specific modules
        # (prior_weight, direct_projection) keep their registered initialization.
        reference = PriorHead(use_turner_prior=False)
        models = build_models(arms, args.mode, caches)
        for arm in arms:
            models[arm].head.load_state_dict(reference.head.state_dict(), strict=False)
            models[arm] = models[arm].cuda()
        del reference
    opts = {arm: torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=.001)
            for arm, m in models.items()}
    streams = {arm: torch.cuda.Stream() for arm in arms}
    if ck.exists():
        restored = torch.load(ck, map_location="cpu", weights_only=False)
        if restored["trial"] != trial or restored["seed"] != args.seed:
            raise ValueError("unexpected resume identity")
        state = restored["state"]
        for k in arms:
            models[k].load_state_dict(restored["models"][k])
            opts[k].load_state_dict(restored["opts"][k])
        del restored
    else:
        longest = max(data.rows["fit"], key=lambda r: len(r["seq"]))
        batch = data.batch([longest])
        if args.mode == "e1":
            smoke = deepcopy(models["aligned"])
            opt = torch.optim.AdamW(smoke.parameters(), lr=1e-4)
            val = fit_batch({"aligned": smoke}, {"aligned": opt}, ["aligned"], batch, streams)
            if smoke.post_energy.grad is None or not smoke.post_energy.grad.abs().max().item() > 0:
                raise RuntimeError("motif coefficient has no gradient on the longest training example")
        else:
            smoke = deepcopy(models["bpfold_prior"])
            opt = torch.optim.AdamW(smoke.parameters(), lr=1e-4)
            val = fit_batch({"bpfold_prior": smoke}, {"bpfold_prior": opt}, ["bpfold_prior"],
                            batch, streams)
            grad = smoke.head.motif_input.direct_projection.weight.grad
            if grad is None or not grad.abs().max().item() > 0:
                raise RuntimeError("BPfold direct projection has no gradient on the longest example")
            smoke_t = deepcopy(models["turner"])
            opt_t = torch.optim.AdamW(smoke_t.parameters(), lr=1e-4)
            fit_batch({"turner": smoke_t}, {"turner": opt_t}, ["turner"], batch, streams)
            if smoke_t.head.prior_weight.grad is None or not smoke_t.head.prior_weight.grad.abs().max().item() > 0:
                raise RuntimeError("Turner prior weight has no gradient on the longest example")
            del smoke_t, opt_t
        emit(out / "progress.jsonl", {"stage": "separate_long_sequence_preflight",
                                      "length": len(longest["seq"]), "loss": val,
                                      "gpu": torch.cuda.get_device_name(0)})
        del smoke, opt, batch
        torch.cuda.empty_cache()
        state = {"epoch": 1, "cursor": 0, "best": {k: None for k in arms},
                 "best_loss": {k: None for k in arms}, "best_epoch": {k: 0 for k in arms},
                 "reference": {k: None for k in arms}, "stale": {k: 0 for k in arms},
                 "history": []}
        checkpoint(ck, models, opts, state, args.seed, trial)
    while any(state["stale"][k] < PATIENCE for k in arms):
        epoch = state["epoch"]
        active = [k for k in arms if state["stale"][k] < PATIENCE]
        for k in active:
            models[k].train()
        batches = data.batches(data.rows["fit"], 20261206 + 100000 * args.seed + epoch)
        start = time.monotonic()
        for i in range(state["cursor"], len(batches)):
            batch = data.batch(batches[i])
            vals = fit_batch(models, opts, active, batch, streams)
            state["cursor"] = i + 1
            if (i + 1) % 250 == 0 or i == 0:
                emit(out / "progress.jsonl", {"stage": "training", "epoch": epoch,
                                              "batch": i + 1, "total_batches": len(batches),
                                              "batch_loss": vals,
                                              "elapsed": time.monotonic() - start})
            if (i + 1) % 500 == 0:
                checkpoint(ck, models, opts, state, args.seed, trial)
        losses = validation(data, models, active)
        for k, v in losses.items():
            if state["best_loss"][k] is None or v < state["best_loss"][k]:
                state["best_loss"][k] = v
                state["best_epoch"][k] = epoch
                state["best"][k] = cpu_weights(models[k])
            if state["reference"][k] is None or v < state["reference"][k] - MIN_DELTA:
                state["stale"][k] = 0
                state["reference"][k] = v
            else:
                state["stale"][k] += 1
        event = {"epoch": epoch, "family_validation_loss": losses, "stale": state["stale"].copy()}
        state["history"].append(event)
        state["epoch"] += 1
        state["cursor"] = 0
        checkpoint(ck, models, opts, state, args.seed, trial)
        emit(out / "progress.jsonl", {"stage": "validation", **event})
    for k in arms:
        torch.save({"trial": trial, "seed": args.seed, "arm": k,
                    "state_dict": state["best"][k], "epoch": state["best_epoch"][k]},
                   out / (k + ".pt"))
    report = {"status": "all_arms_converged", "trial": trial, "seed": args.seed,
              "mode": args.mode, "best_epoch": state["best_epoch"],
              "best_loss": state["best_loss"], "history": state["history"],
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    (out / "convergence.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()