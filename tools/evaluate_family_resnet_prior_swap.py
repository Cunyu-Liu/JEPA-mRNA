#!/usr/bin/env python3
"""Score naturally converged E1/E2 prior-swap heads on the registered development families.

mode=e1: arms no_energy/aligned/shuffled; gate = aligned minus both controls >= +0.02
with bootstrap CI lower bound > 0 (paired family bootstrap, seed 20261206, 10000 draws).
mode=e2: arms turner/no_prior/bpfold_prior/bpfold_prior_shuffled; gate = bpfold_prior
minus no_prior and minus bpfold_prior_shuffled both >= +0.02 with CI lower bound > 0;
bpfold_prior minus turner is reported as the prior-replacement contrast.

Checkpoint identity (trial, seed, arm, best epoch) is enforced before scoring.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from train_family_resnet_prior_swap import (
    ROOT, MODE_ARMS, SeqData, build_models, maps_from_candidates, scores
)
from family_motif_probe import nussinov_map, valid_pair_mask


def paired_result(candidate, control):
    families = sorted(candidate.keys())
    diff = np.array([candidate[k] - control[k] for k in families])
    rng = np.random.default_rng(20261206)
    values = rng.choice(diff, (10000, len(diff)), replace=True).mean(1)
    return {"n_families": len(diff), "delta_macro": float(diff.mean()),
            "ci95": np.quantile(values, [.025, .975]).tolist()}


@torch.inference_mode()
def run(seed, mode):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    arms = MODE_ARMS[mode]
    trial = f"family_resnet_prior_swap_{mode}_r1"
    out = ROOT / f"{mode}_seed{seed}"
    convergence = json.loads((out / "convergence.json").read_text())
    if convergence["status"] != "all_arms_converged":
        raise ValueError("internal readout requires all arms converged")
    data = SeqData(("development",))
    caches = None
    if mode == "e2":
        caches = {"aligned": {}, "shuffled": {}}
        for r in data.rows["development"]:
            if r["seq"] in caches["aligned"]:
                continue
            item = data.candidate(r)
            maps = maps_from_candidates(r, {"i": item[0], "j": item[1],
                                            "aligned": item[4], "shuffled": item[5]})
            for name in caches:
                caches[name][r["seq"]] = maps[name]
    models = {}
    for arm, model in build_models(arms, mode, caches).items():
        state = torch.load(out / (arm + ".pt"), map_location="cpu", weights_only=False)
        if (state["trial"], state["seed"], state["arm"], state["epoch"]) != (
                trial, seed, arm, convergence["best_epoch"][arm]):
            raise ValueError("development evaluation would load an unintended checkpoint")
        model = model.cuda().eval()
        model.load_state_dict(state["state_dict"])
        models[arm] = model
    per = {k: {} for k in arms}
    for rows in data.batches(data.rows["development"]):
        batch = data.batch(rows)
        for arm, model in models.items():
            logits = scores(model, batch, arm).cpu().numpy()
            start = 0
            for row in rows:
                x = data.candidate(row)
                L = len(row["seq"])
                n = len(x[0])
                matrix = np.full((L, L), -np.inf)
                matrix[x[0], x[1]] = logits[start:start + n]
                start += n
                preds = set(nussinov_map(matrix, valid_pair_mask(row["seq"])))
                truth = row["truth"]
                tp, fp, fn = len(preds & truth), len(preds - truth), len(truth - preds)
                per[arm][row["sequence_id"]] = {
                    "family": row["family_id"], "tp": tp, "fp": fp, "fn": fn,
                    "f1": 2 * tp / (2 * tp + fp + fn) if (preds or truth) else 1.,
                    "pairs": sorted(preds)}
            if start != len(logits):
                raise ValueError("pair-score slices do not cover the batch")
    report = {"scope": "model_development_all_families", "seed": seed, "mode": mode,
              "trial": trial, "arms": {}, "gpu": torch.cuda.get_device_name(0), "paired": {}}
    means = {}
    for arm in arms:
        groups = defaultdict(list)
        tallies = np.zeros(3, dtype=np.int64)
        for d in per[arm].values():
            groups[d["family"]].append(d["f1"])
            tallies += d["tp"], d["fp"], d["fn"]
        family = {k: float(np.mean(f)) for k, f in groups.items()}
        tp, fp, fn = map(int, tallies)
        means[arm] = family
        report["arms"][arm] = {
            "n_sequences": len(per[arm]), "n_families": len(family),
            "family_mean": float(np.mean(list(family.values()))),
            "micro_f1": 2 * tp / (2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn,
            "family_f1": family}
    if mode == "e1":
        report["paired"] = {f"aligned_minus_{k}": paired_result(means["aligned"], means[k])
                            for k in ("no_energy", "shuffled")}
        gate = list(report["paired"].values())
    else:
        report["paired"] = {
            f"bpfold_prior_minus_{k}": paired_result(means["bpfold_prior"], means[k])
            for k in ("turner", "no_prior", "bpfold_prior_shuffled")}
        gate = [report["paired"]["bpfold_prior_minus_no_prior"],
                report["paired"]["bpfold_prior_minus_bpfold_prior_shuffled"]]
    report["passed"] = all(v["delta_macro"] >= .02 and v["ci95"][0] > 0 for v in gate)
    with gzip.open(out / "development_pairs.json.gz", "wt") as f:
        json.dump(per, f, separators=(",", ":"))
    (out / "development_gate.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"seed": seed, "mode": mode, "passed": report["passed"],
                      "paired": report["paired"]}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mode", required=True, choices=sorted(MODE_ARMS))
    args = ap.parse_args()
    run(args.seed, args.mode)