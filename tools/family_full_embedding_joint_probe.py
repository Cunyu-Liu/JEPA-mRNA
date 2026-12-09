#!/usr/bin/env python3
"""E0: conditional linear probe of BPfold motif energy given Turner features on full-rank embeddings.

Pre-registration: 交接文档/docs/plans/2026-12-09-utilization-mechanism-dissection.md (E0).
Question: is BPfold motif energy linearly redundant with Turner thermodynamic features,
or does it carry conditional information beyond them? Five matched arms on the frozen
1280-dim RiNALMo embeddings (same full-rank whitening, solver, seed, L2 and tolerance as
family_full_embedding_turner_probe.py):

  embedding       pair readout only (width 2560)
  turner          + Turner partition-function features (width 2562)
  bpfold          + BPfold motif energy (width 2562)
  joint           + Turner + BPfold aligned (width 2564)
  joint_shuffled  + Turner aligned + BPfold stratum-shuffled (width 2564)

Primary contrasts (dev and confirm, paired family bootstrap seed 20261204):
  bpfold - embedding        replication of the known BPfold complement
  joint - turner            KEY: BPfold conditional gain given Turner (H_prior vs H_absorb)
  joint - joint_shuffled    positional specificity of BPfold within the joint readout
Descriptive: turner - embedding (known negative), joint - bpfold.

Per-arm checkpoints and --resume follow the turner probe conventions; the final result
is written only when all five arms are available.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import RNA
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from family_motif_probe import (
    DATA, META, PENALTY, SEED, TOL, TABLE, BPfoldEnergyTable, compare, features
)
from family_embedding_motif_probe import SHARD, load_rows, read_embeddings, read_json
from family_full_embedding_turner_probe import (
    DIM, WIDTH, COMPONENTS, BLOCK, OBJECTIVE_SCALE,
    STALL_WINDOW, STALL_LOSS_DELTA, STALL_GRAD_REL,
    require_cuda, project, save_projection, block_features, turner_features
)
from dp_decode_c_wrapper import nussinov_map_single
from rnajepa.harness import valid_pair_mask

ARMS = ("embedding", "turner", "bpfold", "joint", "joint_shuffled")
ARM_WIDTH = {"embedding": 0, "turner": 2, "bpfold": 2, "joint": 4, "joint_shuffled": 4}
# arm -> tuple of per-candidate feature columns stored on each record
ARM_COLUMNS = {"embedding": (), "turner": ("turner",), "bpfold": ("bpfold_aligned",),
               "joint": ("turner", "bpfold_aligned"),
               "joint_shuffled": ("turner", "bpfold_shuffled")}
PAIRED = {"bpfold": ("embedding",), "turner": ("embedding",),
          "joint": ("turner", "bpfold", "joint_shuffled")}
PRIMARY = (("bpfold", "embedding"), ("joint", "turner"), ("joint", "joint_shuffled"))


def prepare(rows, embeddings, table, device="cuda"):
    items = []
    for row in rows:
        tf = turner_features(row)
        bf = features(row, table)
        for key in ("i", "j", "group", "observed"):
            np.testing.assert_array_equal(tf[key], bf[key],
                                          err_msg=f"turner/bpfold candidate mismatch: {key}")
        items.append({
            "group": torch.as_tensor(tf["group"], dtype=torch.long, device=device),
            "observed": torch.as_tensor(tf["observed"], dtype=torch.float64, device=device),
            "i": torch.as_tensor(tf["i"], dtype=torch.long, device=device),
            "j": torch.as_tensor(tf["j"], dtype=torch.long, device=device),
            "turner": torch.as_tensor(tf["aligned"], dtype=torch.float64, device=device),
            "bpfold_aligned": torch.as_tensor(bf["aligned"], dtype=torch.float64, device=device),
            "bpfold_shuffled": torch.as_tensor(bf["shuffled"], dtype=torch.float64, device=device),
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
    columns = [rec[name][lo:hi] for name in ARM_COLUMNS[arm]]
    if not columns:
        return base
    return torch.cat((base, *columns), dim=1)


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


def fit_full(items, arm, block=BLOCK):
    device = items[0]["group"].device
    total_pos, total_neg = assign_weights(items)
    width = WIDTH + ARM_WIDTH[arm]
    p = torch.zeros(36 + width, dtype=torch.float64, device=device)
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
                raise RuntimeError(
                    f"ENGINEERING_STAGNATION: {arm} had no significant gradient decrease and "
                    f"loss change < {STALL_LOSS_DELTA:g} for {STALL_WINDOW} consecutive outer "
                    f"iterations (loss={loss:.12f}, max_abs_gradient={grad:.3g}, TOL={TOL:g}); "
                    "refusing silent convergence")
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
        paired = {}
        for arm, controls in PAIRED.items():
            for control in controls:
                paired[f"{arm}_minus_{control}"] = compare(measures[arm], measures[control])
        measures["paired"] = paired
        measures["primary_passed"] = all(
            paired[f"{a}_minus_{b}"]["delta_macro"] >= .02
            and paired[f"{a}_minus_{b}"]["ci95"][0] > 0 for a, b in PRIMARY)
    output["passed"] = bool(output["dev"]["primary_passed"] and output["confirm"]["primary_passed"])
    output["conditional_bpfold_given_turner_passed"] = bool(all(
        output[name]["paired"]["joint_minus_turner"]["delta_macro"] >= .02
        and output[name]["paired"]["joint_minus_turner"]["ci95"][0] > 0
        for name in ("dev", "confirm")))


def arm_checkpoint_path(out, arm):
    return out.with_name(out.name + f".arm-{arm}.json.gz")


def write_arm_checkpoint(path, payload):
    record = {"seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL,
              "objective_scale": OBJECTIVE_SCALE, **payload}
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def read_arm_checkpoint(path, arm):
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    expected = {"arm": arm, "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL,
                "objective_scale": OBJECTIVE_SCALE}
    for key, value in expected.items():
        if record.get(key) != value:
            raise RuntimeError(f"checkpoint mismatch for {key} in {path}: "
                               f"expected {value!r}, got {record.get(key)!r}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.arms))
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
    n_parameters = {arm: 36 + WIDTH + ARM_WIDTH[arm] for arm in ARMS}
    n_candidates = {key: int(sum(rec["group"].numel() for rec in cohort))
                    for key, cohort in items.items()}
    output = {"protocol": "conditional_full_rank_whitened_1280d_RiNALMo_joint_turner_bpfold_readout",
              "preregistration": "交接文档/docs/plans/2026-12-09-utilization-mechanism-dissection.md",
              "viennarna_version": RNA.__version__,
              "data": str(DATA), "embedding_shard": str(SHARD), "family_panel": str(META),
              "energy_table": str(TABLE),
              "embedding_dim": DIM, "feature_width": WIDTH, "block_pairs": args.block,
              "components": COMPONENTS, "projection_rank": COMPONENTS,
              "projected_variance_fraction": explained, "projection": str(pca_file),
              "embedding_dtype": "float32", "feature_dtype": "float32", "loss_dtype": "float64",
              "n_parameters": n_parameters, "n_candidates": n_candidates,
              "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL,
              "objective_scale": OBJECTIVE_SCALE,
              "gpu": torch.cuda.get_device_name(0), "device": "cuda", "splits": splits,
              "fit": {}, "dev": {}, "confirm": {}}
    results, resumed = {}, []
    for arm in selected:
        checkpoint = arm_checkpoint_path(args.out, arm)
        if args.resume and checkpoint.exists():
            results[arm] = read_arm_checkpoint(checkpoint, arm)
            resumed.append(arm)
            print(f"[{arm}] resumed from {checkpoint}", flush=True)
            continue
        params, details = fit_full(items["train"], arm, args.block)
        payload = {"arm": arm, "fit": details,
                   **{name: evaluate_full(params, rows[name], items[name], arm, args.block)
                      for name in ("dev", "confirm")}}
        write_arm_checkpoint(checkpoint, payload)
        results[arm] = payload
    for arm in ARMS:
        if arm not in results:
            checkpoint = arm_checkpoint_path(args.out, arm)
            if checkpoint.exists():
                results[arm] = read_arm_checkpoint(checkpoint, arm)
    missing = [arm for arm in ARMS if arm not in results]
    if missing:
        print(json.dumps({"final_written": False, "missing_arms": missing}), flush=True)
        return
    for arm in ARMS:
        output["fit"][arm] = results[arm]["fit"]
        for name in ("dev", "confirm"):
            output[name][arm] = results[arm][name]
    output["selected_arms"] = selected
    output["resumed_arms"] = resumed
    add_paired_verdicts(output)
    output["duration_seconds"] = time.monotonic() - started
    output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    with gzip.open(args.out, "wt") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps({"passed": output["passed"],
                      "conditional_bpfold_given_turner_passed":
                          output["conditional_bpfold_given_turner_passed"],
                      **{name: output[name]["paired"] for name in ("dev", "confirm")}}), flush=True)


if __name__ == "__main__":
    main()