#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


ARMS = ("no_moment", "aligned", "shuffled")


def paired(candidate, control, seed, draws=10000):
    keys = sorted(candidate)
    diff = np.array([candidate[key] - control[key] for key in keys])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_proteins": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    errors = []
    scores = {}
    summary = {}
    for arm in ARMS:
        records = result["arms"][arm]["test_per_protein"]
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
    passed = all(value["delta"] >= 0.005 and value["ci95"][0] > 0 for value in recomputed.values())
    if passed != bool(result["passed"]):
        errors.append("top-level passed differs")
    print(json.dumps({"verified": not errors, "passed": passed, "summary": summary,
                      "paired": recomputed, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
