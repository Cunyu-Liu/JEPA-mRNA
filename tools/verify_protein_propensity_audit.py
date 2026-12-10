#!/usr/bin/env python3
"""Independent readback of the protein Chou-Fasman propensity audit result.

Recomputes per-protein accuracy/Q3 from saved per-residue predictions, the paired and
pooled cluster/protein bootstrap contrasts, threshold sensitivity and the verdict, using
the same independent helpers as verify_protein_ss_audit. The control arm is "no_propensity"
(embedding-only). Exit 0 on verified readback; ``passed`` is reported but does not change exit.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from verify_protein_ss_audit import paired, pooled_paired
from scientific_feature_audit import classify_effects

ARMS = ("no_propensity", "aligned", "shuffled")
CONTROL = "no_propensity"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    result = json.loads(args.result.read_text())
    errors = []
    scores, records_by_arm, summary = {}, {}, {}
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
        summary[arm] = {"q3": q3, "pooled_q3": pooled_q3, "n_residues": total, "n_proteins": len(accuracies)}
    recomputed = {
        CONTROL: paired(scores["aligned"], scores[CONTROL], result["seed"]),
        "shuffled": paired(scores["aligned"], scores["shuffled"], result["seed"])}
    for key, value in recomputed.items():
        stored = result["paired"][key]
        if abs(value["delta"] - stored["delta"]) > 1e-12:
            errors.append(f"paired/{key}: delta differs")
        if not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
            errors.append(f"paired/{key}: CI differs")
    recomputed_pooled = {
        CONTROL: pooled_paired(records_by_arm["aligned"], records_by_arm[CONTROL], result["seed"]),
        "shuffled": pooled_paired(records_by_arm["aligned"], records_by_arm["shuffled"], result["seed"])}
    if "paired_pooled" in result:
        for key, value in recomputed_pooled.items():
            stored = result["paired_pooled"][key]
            if abs(value["delta"] - stored["delta"]) > 1e-12:
                errors.append(f"paired_pooled/{key}: delta differs")
            if not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
                errors.append(f"paired_pooled/{key}: CI differs")
    threshold_sensitivity = {
        metric: {str(th): classify_effects(effects, th) for th in (0.004, 0.005, 0.006)}
        for metric, effects in (("per_protein", recomputed), ("pooled_residue", recomputed_pooled))}
    if "threshold_sensitivity" in result and result["threshold_sensitivity"] != threshold_sensitivity:
        errors.append("threshold sensitivity differs")
    passed = all(v["delta"] >= 0.005 and v["ci95"][0] > 0 for v in recomputed.values())
    if passed != bool(result["passed"]):
        errors.append("top-level passed differs")
    report = {"verified": not errors, "passed": passed, "summary": summary,
              "paired": recomputed, "paired_pooled": recomputed_pooled,
              "threshold_sensitivity": threshold_sensitivity, "errors": errors}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verified": report["verified"], "passed": passed,
                      "paired": {k: (round(v["delta"], 5), [round(x, 5) for x in v["ci95"]]) for k, v in recomputed.items()},
                      "errors": errors[:10]}))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()