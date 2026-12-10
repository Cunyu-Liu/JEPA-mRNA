#!/usr/bin/env python3
"""Protein secondary-structure audit with an INDEPENDENT feature family: Chou-Fasman
helix/sheet/turn propensities (windowed), distinct from the hydrophobic-moment family.

Reuses the verified protein SS audit machinery (load_split/train_arm/evaluate/bootstrap)
by overriding the feature constructor. Three matched arms (no-feature / aligned / shuffled)
on frozen ESM-2 35M; the shuffled control permutes feature rows within each amino-acid type,
preserving residue identity. Primary metric per-protein Q3, delta=0.005 dual-control gate;
pooled residue Q3 sensitivity. Pre-registration: feature-breadth expansion (independent
biophysical feature family) under the 2026-12-10 authorized direction.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import protein_ss_audit as ps

# Chou-Fasman (1974) conformational propensities P(helix), P(sheet), P(turn).
HELIX = {"A": 1.42, "R": 0.98, "N": 0.67, "D": 1.01, "C": 0.70, "Q": 1.11, "E": 1.51,
         "G": 0.57, "H": 1.00, "I": 1.08, "L": 1.21, "K": 1.16, "M": 1.45, "F": 1.13,
         "P": 0.57, "S": 0.77, "T": 0.83, "W": 1.08, "Y": 0.69, "V": 1.06}
SHEET = {"A": 0.83, "R": 0.93, "N": 0.89, "D": 0.54, "C": 1.19, "Q": 1.10, "E": 0.37,
         "G": 0.75, "H": 0.87, "I": 1.60, "L": 1.30, "K": 0.74, "M": 1.05, "F": 1.38,
         "P": 0.55, "S": 0.75, "T": 1.19, "W": 1.37, "Y": 1.47, "V": 1.70}
TURN = {"A": 0.66, "R": 0.95, "N": 1.56, "D": 1.46, "C": 1.19, "Q": 0.98, "E": 0.74,
        "G": 1.56, "H": 0.95, "I": 0.47, "L": 0.59, "K": 1.01, "M": 0.60, "F": 0.60,
        "P": 1.52, "S": 1.43, "T": 0.96, "W": 0.96, "Y": 1.14, "V": 0.50}


def propensity_features(seq):
    h = np.array([HELIX.get(aa, 1.0) for aa in seq], dtype=np.float64)
    s = np.array([SHEET.get(aa, 1.0) for aa in seq], dtype=np.float64)
    t = np.array([TURN.get(aa, 1.0) for aa in seq], dtype=np.float64)
    output = np.zeros((len(seq), 3), dtype=np.float32)
    for i in range(len(seq)):
        lo, hi = max(0, i - 5), min(len(seq), i + 6)
        output[i, 0] = h[lo:hi].mean()
        output[i, 1] = s[lo:hi].mean()
        output[i, 2] = t[lo:hi].mean()
    return output


# Override the feature constructor so the reused make_features/shuffled_features/train_arm
# operate on Chou-Fasman propensities. The "no_moment" arm is the no-feature (embedding-only)
# control; it is relabelled "no_propensity" in this tool's output.
ps.moment_features = propensity_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--shuffle-seed", type=int, default=20261205)
    parser.add_argument("--batch-proteins", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--fixed-epochs", type=int, default=11)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    train_rows = ps.load_split(args.embeddings, "train")
    dev_rows = ps.load_split(args.embeddings, "dev")
    test_rows = ps.load_split(args.embeddings, "test")
    args.out.mkdir(parents=True, exist_ok=True)
    arms = ps.ARMS  # ("no_moment", "aligned", "shuffled"); no_moment == no-feature control
    report = {"protocol": "protein_ss_esm_choufasman_propensity_audit",
              "feature_family": "Chou-Fasman helix/sheet/turn propensity (windowed 11-residue)",
              "seed": args.seed, "shuffle_seed": args.shuffle_seed, "fixed_epochs": args.fixed_epochs,
              "train_n": len(train_rows), "dev_n": len(dev_rows), "test_n": len(test_rows), "arms": {}}
    test_scores, test_records = {}, {}
    for arm in arms:
        model, fit = ps.train_arm(train_rows, dev_rows, arm, args)
        dev = ps.evaluate(model, ps.make_features(dev_rows, arm, args.shuffle_seed), dev_rows)
        test = ps.evaluate(model, ps.make_features(test_rows, arm, args.shuffle_seed), test_rows)
        test_scores[arm] = {row["id"]: row["accuracy"] for row in test["per_protein"]}
        test_records[arm] = test["per_protein"]
        torch.save(model.state_dict(), args.out / f"{arm}.pt")
        label = "no_propensity" if arm == "no_moment" else arm
        report["arms"][label] = {"fit": fit, "dev_q3": dev["q3"], "test_q3": test["q3"],
                                 "test_pooled_q3": test["pooled_q3"], "test_n_residues": test["n_residues"],
                                 "test_per_protein": test["per_protein"]}
    report["paired"] = {
        "no_propensity": ps.paired_bootstrap(test_scores["aligned"], test_scores["no_moment"], args.seed),
        "shuffled": ps.paired_bootstrap(test_scores["aligned"], test_scores["shuffled"], args.seed)}
    report["paired_pooled"] = {
        "no_propensity": ps.pooled_paired_bootstrap(test_records["aligned"], test_records["no_moment"], args.seed),
        "shuffled": ps.pooled_paired_bootstrap(test_records["aligned"], test_records["shuffled"], args.seed)}
    report["threshold_sensitivity"] = {
        metric: {str(th): ps.classify_effects(effects, th) for th in (0.004, 0.005, 0.006)}
        for metric, effects in (("per_protein", report["paired"]), ("pooled_residue", report["paired_pooled"]))}
    report["passed"] = all(v["delta"] >= 0.005 and v["ci95"][0] > 0 for v in report["paired"].values())
    report["duration_seconds"] = time.monotonic() - started
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "paired": report["paired"],
                      "test_q3": {("no_propensity" if a == "no_moment" else a): report["arms"]["no_propensity" if a == "no_moment" else a]["test_q3"] for a in arms}}), flush=True)


if __name__ == "__main__":
    main()