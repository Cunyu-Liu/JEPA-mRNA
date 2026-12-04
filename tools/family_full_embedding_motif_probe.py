#!/usr/bin/env python3
"""Test incremental positional motif energy conditional on full-rank whitened RiNALMo embeddings.

The frozen 1280-dim embeddings are PCA-whitened with the same training-mean centering and
sqrt-eigenvalue scaling as family_embedding_motif_probe.py, but keeping all 1280 components:
no truncation and no per-dimension std normalization. Projected embeddings are float32; each
candidate pair's residue product/absolute-difference readout is formed in float32 and then
promoted to float64 for the BCE objective and LBFGS solve. Pair features are never materialized
for the whole panel; each LBFGS closure recomputes them molecule by molecule in fixed-size
blocks and accumulates the analytic BCE gradient, keeping GPU use < 4 GiB.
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
if not (Path("/home/rna_jev_xens2_dualview_round56") / "src" / "rnajepa").is_dir():
    # Local mirror of the server checkout, used only when the server path is absent.
    sys.path.insert(0, str(HERE.parent / ".round57_work" / "remote_code" / "src"))

from family_motif_probe import (
    BPfoldEnergyTable, DATA, META, PENALTY, SEED, TABLE, TOL, compare, features
)
from family_embedding_motif_probe import SHARD, load_rows, read_embeddings, read_json
from rnajepa.harness import valid_pair_mask, nussinov_map

DIM = 1280
WIDTH = 2 * DIM
COMPONENTS = DIM
BLOCK = 4096
ARMS = ("embedding", "aligned", "shuffled")


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)


def project(train, embeddings, device="cuda"):
    # Full-rank counterpart of family_embedding_motif_probe.project: identical training-mean
    # centering and sqrt-eigenvalue whitening, with all DIM components kept (no truncation).
    train_residues = torch.as_tensor(np.concatenate([embeddings[r["seq"]] for r in train]),
                                     dtype=torch.float64, device=device)
    mean = train_residues.mean(dim=0)
    train_residues -= mean
    cov = train_residues.T @ train_residues / (len(train_residues) - 1)
    eigenvalues, axes = torch.linalg.eigh(cov)
    scale = eigenvalues[-COMPONENTS:].sqrt()
    transform = axes[:, -COMPONENTS:] / scale
    explained = float(eigenvalues[-COMPONENTS:].sum() / eigenvalues.sum())
    projected = {}
    for seq, arr in embeddings.items():
        h = torch.as_tensor(arr, dtype=torch.float64, device=device)
        projected[seq] = ((h - mean) @ transform).float().cpu().numpy()
    return (projected, mean.cpu().numpy(), transform.cpu().numpy(),
            eigenvalues.cpu().numpy(), explained)


def save_projection(path, mean, transform, eigenvalues):
    np.savez_compressed(path, train_mean=mean, train_transform=transform,
                        train_eigenvalues=eigenvalues)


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
            # Projected residue embeddings stay on CPU in float32; one molecule at a time moves to device.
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


def block_features(h, i, j):
    # Per-dimension product / absolute difference are formed in float32, then promoted to
    # float64 so the BCE objective and LBFGS solve run in double precision.
    left, right = h[i].float(), h[j].float()
    base = torch.cat((left * right, (left - right).abs()), dim=1)
    return base.double()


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


def fit_full(items, arm, block=BLOCK, tolerance=TOL):
    device = items[0]["group"].device
    total_pos, total_neg = assign_weights(items)
    width = WIDTH + (0 if arm == "embedding" else 2)
    p = torch.zeros(36 + width, dtype=torch.float64, device=device)
    solver = torch.optim.LBFGS([p], lr=1, max_iter=100, tolerance_grad=tolerance / 10,
                               tolerance_change=0.0, line_search_fn="strong_wolfe")

    def closure():
        loss, grad = objective(p, items, arm, block)
        p.grad = grad
        return loss

    history = []
    while True:
        loss = float(closure().item())
        grad = float(p.grad.abs().max().item())
        print(f"[{arm}] loss={loss:.12f}, max_abs_gradient={grad:.3g}", flush=True)
        if not np.isfinite([loss, grad]).all():
            raise RuntimeError(f"nonfinite objective: {arm}")
        if history and loss >= history[-1]["loss"] and grad > tolerance:
            raise RuntimeError(f"solver stalled before convergence: {arm}")
        history.append({"loss": loss, "gradient_max_abs": grad})
        if grad < tolerance:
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
        pairs = set(nussinov_map(matrix, valid_pair_mask(row["seq"])))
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
    # Four paired comparisons (aligned vs embedding/shuffled on dev and confirm); the
    # top-level passed is their conjunction. Bootstrap reuses legacy compare (seed 20261204).
    for name in ("dev", "confirm"):
        measures = output[name]
        paired = {arm: compare(measures["aligned"], measures[arm]) for arm in ("embedding", "shuffled")}
        measures["paired"] = paired
        measures["passed"] = all(e["delta_macro"] >= .02 and e["ci95"][0] > 0 for e in paired.values())
    output["passed"] = bool(output["dev"]["passed"] and output["confirm"]["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--grad-tolerance", type=float, default=TOL)
    args = parser.parse_args()
    if not 0 < args.grad_tolerance <= 2.5e-7:
        raise ValueError("gradient tolerance outside the registered engineering range")
    require_cuda()
    started = time.monotonic()
    pilot, hold = read_json(args.fit), read_json(args.confirmation)
    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    rows = load_rows(splits)
    embeddings = read_embeddings([r for cohort in rows.values() for r in cohort])
    projected, mean, transform, eigenvalues, explained = project(rows["train"], embeddings)
    del embeddings
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pca_file = args.out.with_name("family_full_embedding_projection.npz")
    save_projection(pca_file, mean, transform, eigenvalues)
    table = BPfoldEnergyTable(TABLE)
    items = {key: prepare(mols, projected, table) for key, mols in rows.items()}
    del projected
    n_parameters = {arm: 36 + WIDTH + (0 if arm == "embedding" else 2) for arm in ARMS}
    n_candidates = {key: int(sum(rec["group"].numel() for rec in cohort)) for key, cohort in items.items()}
    output = {"protocol": "conditional_full_rank_whitened_1280d_RiNALMo_matched_readout",
              "data": str(DATA), "embedding_shard": str(SHARD), "family_panel": str(META),
              "embedding_dim": DIM, "feature_width": WIDTH, "block_pairs": args.block,
              "components": COMPONENTS, "projection_rank": COMPONENTS,
              "projected_variance_fraction": explained, "projection": str(pca_file),
              "embedding_dtype": "float32", "feature_dtype": "float32", "loss_dtype": "float64",
              "n_parameters": n_parameters, "n_candidates": n_candidates,
              "seed": SEED, "l2": PENALTY, "gradient_tolerance": args.grad_tolerance,
              "gpu": torch.cuda.get_device_name(0), "device": "cuda", "splits": splits,
              "fit": {}, "dev": {}, "confirm": {}}
    for arm in ARMS:
        params, details = fit_full(items["train"], arm, args.block, args.grad_tolerance)
        output["fit"][arm] = details
        for name in ("dev", "confirm"):
            output[name][arm] = evaluate_full(params, rows[name], items[name], arm, args.block)
    add_paired_verdicts(output)
    output["duration_seconds"] = time.monotonic() - started
    output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    with gzip.open(args.out, "wt") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps({"passed": output["passed"],
                      **{name: output[name]["paired"] for name in ("dev", "confirm")}}), flush=True)


if __name__ == "__main__":
    main()