#!/usr/bin/env python3
import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np


def close(a, b, tol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)


def verify_arm(arm):
    tp, fp, fn = (int(arm[k]) for k in ("tp", "fp", "fn"))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    micro = 2 * tp / max(1, 2 * tp + fp + fn)
    macro = float(np.mean([row["f1"] for row in arm["per_family"].values()]))
    assert close(precision, arm["micro_precision"]), (precision, arm["micro_precision"])
    assert close(recall, arm["micro_recall"]), (recall, arm["micro_recall"])
    assert close(micro, arm["micro_f1"]), (micro, arm["micro_f1"])
    assert close(macro, arm["macro_f1"]), (macro, arm["macro_f1"])
    for row in arm["per_family"].values():
        tp_i, fp_i, fn_i = (int(row[k]) for k in ("tp", "fp", "fn"))
        expected = 2 * tp_i / (2 * tp_i + fp_i + fn_i) if (tp_i or fp_i or fn_i) else 1.0
        assert close(expected, row["f1"]), (expected, row["f1"])
    return macro, micro


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path)
    parser.add_argument("--expect-rank", type=int)
    parser.add_argument("--projection", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    with gzip.open(args.result, "rt") as stream:
        result = json.load(stream)

    if args.expect_rank is not None:
        assert int(result["components"]) == args.expect_rank
        if "projection_rank" in result:
            assert int(result["projection_rank"]) == args.expect_rank
    if args.projection is not None:
        with np.load(args.projection) as projection:
            assert projection["train_mean"].shape == (1280,)
            assert projection["train_transform"].shape == (1280, 1280)
            assert projection["train_eigenvalues"].shape == (1280,)

    summary = {"result": str(args.result), "protocol": result["protocol"], "splits": {}}
    for split in ("dev", "confirm"):
        measures = result[split]
        macro_micro = {arm: verify_arm(measures[arm]) for arm in ("embedding", "aligned", "shuffled")}
        paired = {}
        for control in ("embedding", "shuffled"):
            item = measures["paired"][control]
            delta = macro_micro["aligned"][0] - macro_micro[control][0]
            assert close(delta, item["delta_macro"]), (split, control, delta, item["delta_macro"])
            assert len(item["ci95"]) == 2 and item["ci95"][0] <= item["ci95"][1]
            paired[control] = {
                "delta_macro": delta,
                "ci95": item["ci95"],
                "n_families": item["n_families"],
                "meets_effect_gate": delta >= 0.02 and item["ci95"][0] > 0,
            }
        split_passed = all(item["meets_effect_gate"] for item in paired.values())
        assert split_passed == bool(measures["passed"])
        summary["splits"][split] = {
            "macro_micro": macro_micro,
            "paired": paired,
            "passed": split_passed,
        }

    expected_passed = all(summary["splits"][s]["passed"] for s in ("dev", "confirm"))
    if "passed" in result:
        assert expected_passed == bool(result["passed"])
    summary["passed"] = expected_passed
    summary["duration_seconds"] = result["duration_seconds"]
    summary["cuda_peak_allocated_bytes"] = result["cuda_peak_allocated_bytes"]
    if "n_parameters" in result:
        summary["n_parameters"] = result["n_parameters"]
    if "n_candidates" in result:
        summary["n_candidates"] = result["n_candidates"]

    text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
