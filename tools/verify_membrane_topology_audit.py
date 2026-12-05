#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

from scientific_feature_audit import classify_effects


ARMS = ("no_moment", "aligned", "shuffled")
CONTRASTS = ("no_moment", "shuffled")


def confusion(pred, truth):
    pred, truth = np.asarray(pred), np.asarray(truth)
    return {"tp": int(np.sum((pred == 1) & (truth == 1))),
            "tn": int(np.sum((pred == 0) & (truth == 0))),
            "fp": int(np.sum((pred == 1) & (truth == 0))),
            "fn": int(np.sum((pred == 0) & (truth == 1)))}


def metrics(counts):
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    return {"balanced_accuracy": 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)),
            "macro_f1": 0.5 * (2 * tp / max(1, 2 * tp + fp + fn) + 2 * tn / max(1, 2 * tn + fp + fn)),
            "tmd_recall": tp / max(1, tp + fn), "non_tmd_recall": tn / max(1, tn + fp)}


def paired(candidate, control, seed, draws=10000):
    candidate = {row["id"]: row for row in candidate}
    control = {row["id"]: row for row in control}
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("protein sets differ")
    diff = np.array([candidate[key]["balanced_accuracy"] - control[key]["balanced_accuracy"] for key in keys])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_proteins": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def pooled_paired(candidate, control, seed, draws=10000):
    candidate = {row["id"]: row for row in candidate}
    control = {row["id"]: row for row in control}
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("protein sets differ")
    c_counts = np.array([[candidate[key]["counts"][name] for name in ("tp", "tn", "fp", "fn")] for key in keys])
    n_counts = np.array([[control[key]["counts"][name] for name in ("tp", "tn", "fp", "fn")] for key in keys])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(keys), size=(draws, len(keys)))
    c_total = c_counts[indices].sum(axis=1)
    n_total = n_counts[indices].sum(axis=1)
    diff = np.array([metrics(dict(zip(("tp", "tn", "fp", "fn"), c)))["macro_f1"] -
                     metrics(dict(zip(("tp", "tn", "fp", "fn"), n)))["macro_f1"]
                     for c, n in zip(c_total, n_total)])
    point = metrics(dict(zip(("tp", "tn", "fp", "fn"), c_counts.sum(axis=0))))["macro_f1"] - \
        metrics(dict(zip(("tp", "tn", "fp", "fn"), n_counts.sum(axis=0))))["macro_f1"]
    return {"n_proteins": len(keys), "delta": float(point),
            "ci95": np.quantile(diff, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    errors = []
    records_by_arm = {}
    summary = {}
    for arm in ARMS:
        records = result["arms"][arm]["test_per_protein"]
        records_by_arm[arm] = records
        totals = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
        per_metrics = []
        for record in records:
            pred, truth = record["pred"], record["truth"]
            if len(pred) != len(truth) or len(pred) != record["n"]:
                errors.append(f"{arm}/{record['id']}: length mismatch")
                continue
            counts = confusion(pred, truth)
            if counts != record["counts"]:
                errors.append(f"{arm}/{record['id']}: counts differ")
            values = metrics(counts)
            for key, value in values.items():
                if abs(value - record[key]) > 1e-12:
                    errors.append(f"{arm}/{record['id']}: {key} differs")
            per_metrics.append(values)
            for key in totals:
                totals[key] += counts[key]
        pooled = metrics(totals)
        stored = result["arms"][arm]["test"]
        for key in ("balanced_accuracy", "macro_f1"):
            value = float(np.mean([row[key] for row in per_metrics]))
            if abs(value - stored[key]) > 1e-12:
                errors.append(f"{arm}: {key} differs")
        for key, value in pooled.items():
            if abs(value - stored["pooled"][key]) > 1e-12:
                errors.append(f"{arm}: pooled {key} differs")
        if sum(totals.values()) != stored["n_residues"]:
            errors.append(f"{arm}: residue count differs")
        summary[arm] = {"balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in per_metrics])),
                        "macro_f1": float(np.mean([row["macro_f1"] for row in per_metrics])),
                        "pooled": pooled, "n_residues": sum(totals.values())}
    recomputed = {
        "no_moment": paired(records_by_arm["aligned"], records_by_arm["no_moment"], result["seed"]),
        "shuffled": paired(records_by_arm["aligned"], records_by_arm["shuffled"], result["seed"]),
    }
    recomputed_pooled = {
        "no_moment": pooled_paired(records_by_arm["aligned"], records_by_arm["no_moment"], result["seed"]),
        "shuffled": pooled_paired(records_by_arm["aligned"], records_by_arm["shuffled"], result["seed"]),
    }
    for key, value in recomputed.items():
        stored = result["paired"][key]
        if abs(value["delta"] - stored["delta"]) > 1e-12 or not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
            errors.append(f"paired/{key} differs")
    for key, value in recomputed_pooled.items():
        stored = result["paired_pooled"][key]
        if abs(value["delta"] - stored["delta"]) > 1e-12 or not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
            errors.append(f"paired_pooled/{key} differs")
    threshold = {
        metric: {str(value): classify_effects(effects, value) for value in (0.005, 0.01, 0.015)}
        for metric, effects in (("per_protein", recomputed), ("pooled_residue", recomputed_pooled))
    }
    verdict = {"per_protein": classify_effects(recomputed, result["minimum_effect"]),
               "pooled_residue": classify_effects(recomputed_pooled, result["minimum_effect"])}
    if threshold != result["threshold_sensitivity"]:
        errors.append("threshold sensitivity differs")
    if verdict != result["verdict"]:
        errors.append("verdict differs")
    if result["passed"] != (verdict["per_protein"] == "complement"):
        errors.append("passed differs")
    cluster_splits = {}
    for split in ("train", "dev", "test"):
        with (args.embeddings / f"{split}_rows.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                cluster_splits.setdefault(row["cluster"], set()).add(split)
    if any(len(splits) > 1 for splits in cluster_splits.values()):
        errors.append("homology cluster crosses splits")
    print(json.dumps({"verified": not errors, "verdict": verdict, "summary": summary,
                      "paired": recomputed, "paired_pooled": recomputed_pooled,
                      "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
