#!/usr/bin/env python3
"""Cross-backbone BPfold complementarity probe (dynamic embedding dimension).

Tests whether the BPfold motif-energy complementarity observed on frozen RiNALMo-giga
generalizes to a second RNA foundation backbone (e.g. NucleicBERT) on the SAME TR1c
family panel and protocol. Three matched arms (embedding / aligned / shuffled) on the
full-rank whitened embedding readout; the embedding dimension is read from the shard so
any backbone width is supported. Solver, seed, L2, tolerance, bootstrap and checkpoint
conventions match family_full_embedding_motif_probe.py / family_full_embedding_turner_probe.py.

Read-only with respect to existing artifacts; writes a fresh result directory.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from family_motif_probe import (
    DATA, META, PENALTY, SEED, TOL, TABLE, BPfoldEnergyTable, compare, features
)
from family_embedding_motif_probe import load_rows, read_json
from family_full_embedding_turner_probe import (
    BLOCK, OBJECTIVE_SCALE, STALL_WINDOW, STALL_LOSS_DELTA, STALL_GRAD_REL,
    require_cuda, block_features
)
from dp_decode_c_wrapper import nussinov_map_single
from rnajepa.harness import valid_pair_mask

ARMS = ("embedding", "aligned", "shuffled")


def read_embeddings(rows, shard):
    """Dim-agnostic packed-shard reader (same seek logic as the registered reader,
    but without the hardcoded 1280-width assertion)."""
    import zipfile
    wanted = {r["seq"] for r in rows}
    with np.load(shard, allow_pickle=True) as data:
        seqs, offsets = data["seqs"], data["offsets"]
    values = {}
    with zipfile.ZipFile(shard) as z, z.open("h.npy") as raw:
        version = np.lib.format.read_magic(raw)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = reader(raw)
        if fortran:
            raise ValueError(f"unexpected embedding ordering: {shape}")
        start = raw.tell()
        stride = shape[1] * dtype.itemsize
        for seq, lo, hi in zip(seqs, offsets[:-1], offsets[1:]):
            seq = str(seq)
            if seq in wanted:
                if hi - lo != len(seq):
                    raise ValueError("residue offset does not agree with sequence length")
                raw.seek(start + int(lo) * stride)
                arr = np.frombuffer(raw.read((int(hi) - int(lo)) * stride), dtype=dtype)
                values[seq] = arr.reshape(len(seq), shape[1]).copy()
    if values.keys() != wanted:
        raise ValueError(f"missing {len(wanted - values.keys())} frozen embeddings")
    return values


def infer_dim(embeddings):
    return int(next(iter(embeddings.values())).shape[1])


def project(train, embeddings, dim, device="cuda"):
    train_residues = torch.as_tensor(np.concatenate([embeddings[r["seq"]] for r in train]),
                                     dtype=torch.float64, device=device)
    mean = train_residues.mean(dim=0)
    train_residues -= mean
    cov = train_residues.T @ train_residues / (len(train_residues) - 1)
    eigenvalues, axes = torch.linalg.eigh(cov)
    scale = eigenvalues[-dim:].sqrt()
    transform = axes[:, -dim:] / scale
    explained = float(eigenvalues[-dim:].sum() / eigenvalues.sum())
    projected = {}
    for seq, arr in embeddings.items():
        h = torch.as_tensor(arr, dtype=torch.float64, device=device)
        projected[seq] = ((h - mean) @ transform).float().cpu().numpy()
    return projected, mean.cpu().numpy(), transform.cpu().numpy(), eigenvalues.cpu().numpy(), explained


def prepare(rows, embeddings, table, device="cuda"):
    items = []
    for row in rows:
        item = features(row, table)
        items.append({
            "group": torch.as_tensor(item["group"], dtype=torch.long, device=device),
            "observed": torch.as_tensor(item["observed"], dtype=torch.float64, device=device),
            "i": torch.as_tensor(item["i"], dtype=torch.long, device=device),
            "j": torch.as_tensor(item["j"], dtype=torch.long, device=device),
            "aligned": torch.as_tensor(item["aligned"], dtype=torch.float64, device=device),
            "shuffled": torch.as_tensor(item["shuffled"], dtype=torch.float64, device=device),
            "h": torch.as_tensor(embeddings[row["seq"]], dtype=torch.float32),
        })
    return items


def assign_weights(items):
    total_pos = int(sum(rec["observed"].sum().item() for rec in items))
    total_neg = int(sum(rec["observed"].numel() for rec in items)) - total_pos
    for rec in items:
        y = rec["observed"]
        rec["weight"] = torch.where(y.bool(), 0.5 / total_pos, 0.5 / total_neg).double()
    return total_pos, total_neg


def arm_features(rec, h, lo, hi, arm):
    base = block_features(h, rec["i"][lo:hi], rec["j"][lo:hi])
    if arm == "embedding":
        return base
    return torch.cat((base, rec[arm][lo:hi]), dim=1)


def objective(p, items, arm, block=BLOCK):
    grad = torch.zeros_like(p)
    loss = torch.zeros((), dtype=p.dtype, device=p.device)
    for rec in items:
        h = rec["h"].to(p.device)
        group, y, w = rec["group"], rec["observed"], rec["weight"]
        for lo in range(0, group.numel(), block):
            hi = min(lo + block, group.numel())
            x = arm_features(rec, h, lo, hi, arm)
            logits = p[group[lo:hi]] + x @ p[36:]
            loss = loss + F.binary_cross_entropy_with_logits(
                logits, y[lo:hi], weight=w[lo:hi], reduction="sum")
            delta = w[lo:hi] * (torch.sigmoid(logits) - y[lo:hi])
            grad[:36].index_add_(0, group[lo:hi], delta)
            grad[36:] += x.T @ delta
        del h
    loss = loss + (PENALTY / 2) * p.square().sum()
    grad += PENALTY * p
    return loss, grad


def fit_full(items, arm, width, block=BLOCK):
    device = items[0]["group"].device
    total_pos, total_neg = assign_weights(items)
    p = torch.zeros(36 + width + (0 if arm == "embedding" else 2), dtype=torch.float64, device=device)
    solver = torch.optim.LBFGS([p], lr=1, max_iter=1, history_size=100,
                               tolerance_grad=TOL / 100, tolerance_change=0.0,
                               line_search_fn="strong_wolfe")
    unscaled_loss = unscaled_grad = 0.0

    def closure():
        nonlocal unscaled_loss, unscaled_grad
        loss, grad = objective(p, items, arm, block)
        unscaled_loss = float(loss.item())
        unscaled_grad = float(grad.abs().max().item())
        p.grad = grad * OBJECTIVE_SCALE
        return loss * OBJECTIVE_SCALE

    history = []
    stagnant = 0
    while True:
        closure()
        loss, grad = unscaled_loss, unscaled_grad
        print(f"[{arm}] loss={loss:.12f}, max_abs_gradient={grad:.3g}", flush=True)
        if not np.isfinite([loss, grad]).all():
            raise RuntimeError(f"nonfinite objective: {arm}")
        if history:
            prev = history[-1]
            if loss >= prev["loss"] and grad > TOL:
                raise RuntimeError(f"solver stalled before convergence: {arm}")
            flat_loss = abs(loss - prev["loss"]) < STALL_LOSS_DELTA
            flat_grad = grad >= prev["gradient_max_abs"] * (1.0 - STALL_GRAD_REL)
            stagnant = stagnant + 1 if flat_loss and flat_grad else 0
            if stagnant >= STALL_WINDOW:
                raise RuntimeError(f"ENGINEERING_STAGNATION: {arm}; refusing silent convergence")
        history.append({"loss": loss, "gradient_max_abs": grad})
        if grad < TOL:
            break
        solver.step(closure)
    return p.detach(), {"history": history, "coefs": p.detach().cpu().tolist(),
                        "n_positive": total_pos, "n_negative": total_neg,
                        "stop_reason": "full_objective_gradient_below_tolerance"}


def evaluate_full(p, rows, items, arm, block=BLOCK):
    per_family = {}
    total = np.zeros(3, dtype=np.int64)
    for row, rec in zip(rows, items):
        h = rec["h"].to(p.device)
        scores = []
        for lo in range(0, rec["group"].numel(), block):
            hi = min(lo + block, rec["group"].numel())
            x = arm_features(rec, h, lo, hi, arm)
            scores.append(p[rec["group"][lo:hi]] + x @ p[36:])
        score = torch.cat(scores)
        del h
        n = row["length"]
        matrix = np.full((n, n), -np.inf)
        matrix[rec["i"].cpu().numpy(), rec["j"].cpu().numpy()] = score.cpu().numpy()
        pairs = set(nussinov_map_single(matrix, valid_pair_mask(row["seq"])))
        truth = row["truth"]
        tp, fp, fn = len(pairs & truth), len(pairs - truth), len(truth - pairs)
        f1 = 2 * tp / (2 * tp + fp + fn) if (pairs or truth) else 1.0
        total += (tp, fp, fn)
        per_family[row["family_id"]] = {"id": row["sequence_id"], "tp": tp, "fp": fp, "fn": fn,
                                       "f1": f1, "pred_pairs": sorted(pairs)}
    tp, fp, fn = map(int, total)
    return {"tp": tp, "fp": fp, "fn": fn, "micro_precision": tp / max(1, tp + fp),
            "micro_recall": tp / max(1, tp + fn), "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "macro_f1": float(np.mean([r["f1"] for r in per_family.values()])),
            "per_family": per_family}


def add_paired_verdicts(output):
    for name in ("dev", "confirm"):
        measures = output[name]
        paired = {arm: compare(measures["aligned"], measures[arm]) for arm in ("embedding", "shuffled")}
        measures["paired"] = paired
        measures["passed"] = all(e["delta_macro"] >= .02 and e["ci95"][0] > 0 for e in paired.values())
    output["passed"] = bool(output["dev"]["passed"] and output["confirm"]["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--backbone", type=str, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=BLOCK)
    args = parser.parse_args()
    require_cuda()
    started = time.monotonic()
    pilot, hold = read_json(args.fit), read_json(args.confirmation)
    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    rows = load_rows(splits)
    embeddings = read_embeddings([r for cohort in rows.values() for r in cohort], args.shard)
    dim = infer_dim(embeddings)
    width = 2 * dim
    projected, mean, transform, eigenvalues, explained = project(rows["train"], embeddings, dim)
    del embeddings
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_name("cross_backbone_projection.npz"),
                        train_mean=mean, train_transform=transform, train_eigenvalues=eigenvalues)
    table = BPfoldEnergyTable(TABLE)
    items = {key: prepare(mols, projected, table) for key, mols in rows.items()}
    del projected
    n_parameters = {arm: 36 + width + (0 if arm == "embedding" else 2) for arm in ARMS}
    n_candidates = {key: int(sum(rec["group"].numel() for rec in cohort)) for key, cohort in items.items()}
    output = {"protocol": "cross_backbone_full_rank_whitened_BPfold_complementarity",
              "backbone": args.backbone, "shard": str(args.shard),
              "data": str(DATA), "family_panel": str(META), "energy_table": str(TABLE),
              "embedding_dim": dim, "feature_width": width, "components": dim, "projection_rank": dim,
              "projected_variance_fraction": explained, "block_pairs": args.block,
              "embedding_dtype": "float32", "feature_dtype": "float32", "loss_dtype": "float64",
              "n_parameters": n_parameters, "n_candidates": n_candidates,
              "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL, "objective_scale": OBJECTIVE_SCALE,
              "gpu": torch.cuda.get_device_name(0), "device": "cuda", "splits": splits,
              "fit": {}, "dev": {}, "confirm": {}}
    for arm in ARMS:
        params, details = fit_full(items["train"], arm, width, args.block)
        output["fit"][arm] = details
        for name in ("dev", "confirm"):
            output[name][arm] = evaluate_full(params, rows[name], items[name], arm, args.block)
    add_paired_verdicts(output)
    output["duration_seconds"] = time.monotonic() - started
    output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    with gzip.open(args.out, "wt") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps({"backbone": args.backbone, "embedding_dim": dim, "passed": output["passed"],
                      **{name: output[name]["paired"] for name in ("dev", "confirm")}}), flush=True)


if __name__ == "__main__":
    main()