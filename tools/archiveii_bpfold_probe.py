#!/usr/bin/env python3
"""ArchiveII cross-dataset BPfold complementarity probe (RiNALMo-giga full-rank readout).

Pre-registration: 交接文档/docs/plans/2026-12-10-archiveii-cross-dataset-audit.md.
Reuses the verified probe math from family_cross_backbone_probe (project/prepare/fit_full/
objective/arm_features) and the dynamic packed-shard reader. Evaluation aggregates F1 by
homology cluster (mean over member sequences, then mean over clusters) so multi-sequence
clusters are handled correctly; the paired bootstrap resamples clusters. Three matched arms
embedding/aligned/shuffled; gate aligned-minus-control >= 0.02 with CI lower > 0 on dev and
confirm. CUDA required.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from family_cross_backbone_probe import (
    ARMS, read_embeddings, infer_dim, project, prepare, fit_full, assign_weights
)
from family_motif_probe import BPfoldEnergyTable, TABLE, SEED, PENALTY, TOL, compare
from family_full_embedding_turner_probe import BLOCK, OBJECTIVE_SCALE
from dp_decode_c_wrapper import nussinov_map_single
from rnajepa.harness import valid_pair_mask


def load_archiveii(rows_path, split_path):
    raw = [json.loads(line) for line in rows_path.read_text().splitlines() if line]
    split = json.loads(split_path.read_text())
    bucket_of = {}
    for bucket, clusters in split.items():
        for c in clusters:
            bucket_of[c] = bucket
    rows = {"train": [], "dev": [], "confirm": []}
    for r in raw:
        r["truth"] = {tuple(p) for p in r["pairs"]}
        bucket = bucket_of.get(r["family_id"])
        if bucket is None:
            raise ValueError(f"row {r['sequence_id']} cluster {r['family_id']} absent from split")
        rows[bucket].append(r)
    return rows, split


@torch.no_grad()
def evaluate_cluster(p, rows, items, arm, block=BLOCK):
    per_seq = []
    total = np.zeros(3, dtype=np.int64)
    for row, rec in zip(rows, items):
        h = rec["h"].to(p.device)
        scores = []
        for lo in range(0, rec["group"].numel(), block):
            hi = min(lo + block, rec["group"].numel())
            from family_cross_backbone_probe import arm_features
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
        per_seq.append({"family": row["family_id"], "id": row["sequence_id"],
                        "tp": tp, "fp": fp, "fn": fn, "f1": f1, "pred_pairs": sorted(pairs)})
    groups = defaultdict(list)
    for d in per_seq:
        groups[d["family"]].append(d["f1"])
    per_family = {k: {"f1": float(np.mean(v)), "n_sequences": len(v)} for k, v in groups.items()}
    tp, fp, fn = map(int, total)
    return {"tp": tp, "fp": fp, "fn": fn, "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "micro_precision": tp / max(1, tp + fp), "micro_recall": tp / max(1, tp + fn),
            "macro_f1": float(np.mean([r["f1"] for r in per_family.values()])),
            "n_clusters": len(per_family), "per_family": per_family, "per_sequence": per_seq}


def add_paired_verdicts(output):
    for name in ("dev", "confirm"):
        measures = output[name]
        paired = {arm: compare(measures["aligned"], measures[arm]) for arm in ("embedding", "shuffled")}
        measures["paired"] = paired
        measures["passed"] = all(e["delta_macro"] >= .02 and e["ci95"][0] > 0 for e in paired.values())
    output["passed"] = bool(output["dev"]["passed"] and output["confirm"]["passed"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--shard", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--block", type=int, default=BLOCK)
    ap.add_argument("--dataset", type=str, default="ArchiveII (archiveii_embok_clean)")
    ap.add_argument("--protocol", type=str, default="archiveii_cross_dataset_full_rank_BPfold_complementarity")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    started = time.monotonic()
    rows, split = load_archiveii(args.rows, args.split)
    embeddings = read_embeddings([r for cohort in rows.values() for r in cohort], args.shard)
    dim = infer_dim(embeddings)
    width = 2 * dim
    projected, mean, transform, eigenvalues, explained = project(rows["train"], embeddings, dim)
    del embeddings
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_name("archiveii_projection.npz"),
                        train_mean=mean, train_transform=transform, train_eigenvalues=eigenvalues)
    table = BPfoldEnergyTable(TABLE)
    items = {key: prepare(mols, projected, table) for key, mols in rows.items()}
    del projected
    n_parameters = {arm: 36 + width + (0 if arm == "embedding" else 2) for arm in ARMS}
    n_candidates = {key: int(sum(rec["group"].numel() for rec in cohort)) for key, cohort in items.items()}
    output = {"protocol": args.protocol,
              "preregistration": "交接文档/docs/plans/2026-12-10-archiveii-cross-dataset-audit.md",
              "dataset": args.dataset, "shard": str(args.shard),
              "energy_table": str(TABLE), "embedding_dim": dim, "feature_width": width,
              "components": dim, "projection_rank": dim, "projected_variance_fraction": explained,
              "block_pairs": args.block, "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL,
              "objective_scale": OBJECTIVE_SCALE, "n_parameters": n_parameters,
              "n_candidates": n_candidates, "gpu": torch.cuda.get_device_name(0), "device": "cuda",
              "split_cluster_counts": {k: len(v) for k, v in split.items()},
              "split_sequence_counts": {k: len(v) for k, v in rows.items()},
              "fit": {}, "dev": {}, "confirm": {}}
    for arm in ARMS:
        params, details = fit_full(items["train"], arm, width, args.block)
        output["fit"][arm] = details
        for name in ("dev", "confirm"):
            output[name][arm] = evaluate_cluster(params, rows[name], items[name], arm, args.block)
    add_paired_verdicts(output)
    output["duration_seconds"] = time.monotonic() - started
    output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    with gzip.open(args.out, "wt") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps({"passed": output["passed"],
                      **{name: output[name]["paired"] for name in ("dev", "confirm")}}), flush=True)


if __name__ == "__main__":
    main()