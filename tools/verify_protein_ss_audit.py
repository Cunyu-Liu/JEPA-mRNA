#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np

from scientific_feature_audit import classify_effects


ARMS = ("no_moment", "aligned", "shuffled")


def paired(candidate, control, seed, draws=10000):
    keys = sorted(candidate)
    diff = np.array([candidate[key] - control[key] for key in keys])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_proteins": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def pooled_paired(candidate, control, seed, draws=10000):
    candidate = {row["id"]: row for row in candidate}
    control = {row["id"]: row for row in control}
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("candidate and control protein sets differ")
    total = sum(candidate[key]["n"] for key in keys)
    diff = np.array([
        (np.sum(np.array(candidate[key]["pred"]) == np.array(candidate[key]["truth"])) -
         np.sum(np.array(control[key]["pred"]) == np.array(control[key]["truth"]))) / total
        for key in keys
    ], dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).sum(axis=1)
    return {"n_proteins": len(diff), "delta": float(diff.sum()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    errors = []
    scores = {}
    records_by_arm = {}
    summary = {}
    for arm in ARMS:
        records = result["arms"][arm]["test_per_protein"]
        records_by_arm[arm] = records
        accuracies = {}
        correct = total = 0
        for record in records:
            pred, truth = record["pred"], record["truth"]
            if len(pred) != len(truth) or len(pred) != record["n"]:
                errors.append(f"{arm}/{record['id']}: length mismatch")
                continue
            accuracy = float(np.mean(np.array(pred) == np.array(truth)))
            if abs(accuracy - record["accuracy"]) > 1e-12:
                errors.append(f"{arm}/{record['id']}: accuracy differs")
            accuracies[record["id"]] = accuracy
            correct += int(np.sum(np.array(pred) == np.array(truth)))
            total += len(truth)
        scores[arm] = accuracies
        q3 = float(np.mean(list(accuracies.values())))
        pooled_q3 = correct / total
        if abs(q3 - result["arms"][arm]["test_q3"]) > 1e-12:
            errors.append(f"{arm}: Q3 differs")
        if "test_pooled_q3" in result["arms"][arm] and abs(pooled_q3 - result["arms"][arm]["test_pooled_q3"]) > 1e-12:
            errors.append(f"{arm}: pooled Q3 differs")
        summary[arm] = {"q3": q3, "pooled_q3": pooled_q3,
                        "n_residues": total, "n_proteins": len(accuracies)}
    recomputed = {
        "no_moment": paired(scores["aligned"], scores["no_moment"], result["seed"]),
        "shuffled": paired(scores["aligned"], scores["shuffled"], result["seed"]),
    }
    for key, value in recomputed.items():
        stored = result["paired"][key]
        if abs(value["delta"] - stored["delta"]) > 1e-12:
            errors.append(f"paired/{key}: delta differs")
        if not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
            errors.append(f"paired/{key}: CI differs")
    recomputed_pooled = {
        "no_moment": pooled_paired(records_by_arm["aligned"], records_by_arm["no_moment"], result["seed"]),
        "shuffled": pooled_paired(records_by_arm["aligned"], records_by_arm["shuffled"], result["seed"]),
    }
    if "paired_pooled" in result:
        for key, value in recomputed_pooled.items():
            stored = result["paired_pooled"][key]
            if abs(value["delta"] - stored["delta"]) > 1e-12:
                errors.append(f"paired_pooled/{key}: delta differs")
            if not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
                errors.append(f"paired_pooled/{key}: CI differs")
    threshold_sensitivity = {
        metric: {str(threshold): classify_effects(effects, threshold)
                 for threshold in (0.004, 0.005, 0.006)}
        for metric, effects in (("per_protein", recomputed), ("pooled_residue", recomputed_pooled))
    }
    if "threshold_sensitivity" in result and result["threshold_sensitivity"] != threshold_sensitivity:
        errors.append("threshold sensitivity differs")
    passed = all(value["delta"] >= 0.005 and value["ci95"][0] > 0 for value in recomputed.values())
    if passed != bool(result["passed"]):
        errors.append("top-level passed differs")
    print(json.dumps({"verified": not errors, "passed": passed, "summary": summary,
                      "paired": recomputed, "paired_pooled": recomputed_pooled,
                      "threshold_sensitivity": threshold_sensitivity, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
