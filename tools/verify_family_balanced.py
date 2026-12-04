#!/usr/bin/env python3
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np


ARMS = ("no_energy", "aligned", "shuffled")


def paired(candidate, control):
    keys = sorted(candidate)
    diff = np.array([candidate[k] - control[k] for k in keys])
    rng = np.random.default_rng(20261206)
    draws = rng.choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    return {"n_families": len(diff), "delta_macro": float(diff.mean()),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.run / "development_gate.json").read_text())
    with gzip.open(args.run / "development_pairs.json.gz", "rt") as stream:
        predictions = json.load(stream)
    truth = {}
    with args.data.open() as stream:
        for line in stream:
            row = json.loads(line)
            truth[row["sequence_id"]] = ({tuple(p) for p in row["pairs"]}, row["family_id"], len(row["seq"]))

    errors = []
    summary = {}
    family_means = {}
    for arm in ARMS:
        if set(predictions[arm]) != set(truth):
            errors.append(f"{arm}: prediction ids differ from development data")
            continue
        groups = defaultdict(list)
        totals = np.zeros(3, dtype=np.int64)
        stem_tp = stem_total = 0
        for ident, record in predictions[arm].items():
            target, family, length = truth[ident]
            predicted = {tuple(p) for p in record["pairs"]}
            if len(predicted) != len(record["pairs"]):
                errors.append(f"{arm}/{ident}: duplicate predicted pairs")
            if any(not 0 <= i < j < length for i, j in predicted):
                errors.append(f"{arm}/{ident}: predicted endpoint out of range")
            tp = len(predicted & target)
            fp = len(predicted - target)
            fn = len(target - predicted)
            f1 = 2 * tp / (2 * tp + fp + fn) if predicted or target else 1.0
            if (record["family"], record["tp"], record["fp"], record["fn"]) != (family, tp, fp, fn):
                errors.append(f"{arm}/{ident}: stored counts or family differ")
            if abs(record["f1"] - f1) > 1e-12:
                errors.append(f"{arm}/{ident}: stored F1 differs")
            interior = {(i, j) for i, j in target
                        if (i - 1, j + 1) in target and (i + 1, j - 1) in target}
            stem_tp += len(predicted & interior)
            stem_total += len(interior)
            groups[family].append(f1)
            totals += (tp, fp, fn)
        means = {family: float(np.mean(values)) for family, values in groups.items()}
        family_means[arm] = means
        tp, fp, fn = map(int, totals)
        micro = 2 * tp / max(1, 2 * tp + fp + fn)
        stored = report["arms"][arm]
        if abs(stored["family_mean"] - float(np.mean(list(means.values())))) > 1e-12:
            errors.append(f"{arm}: family_mean differs")
        if abs(stored["micro_f1"] - micro) > 1e-12:
            errors.append(f"{arm}: micro_f1 differs")
        if abs(stored["micro_precision"] - tp / max(1, tp + fp)) > 1e-12:
            errors.append(f"{arm}: micro_precision differs")
        if abs(stored["micro_recall"] - tp / max(1, tp + fn)) > 1e-12:
            errors.append(f"{arm}: micro_recall differs")
        if abs(stored["stem_interior_recall"] - stem_tp / max(1, stem_total)) > 1e-12:
            errors.append(f"{arm}: stem_interior_recall differs")
        summary[arm] = {"family_mean": float(np.mean(list(means.values()))), "micro_f1": micro,
                        "micro_precision": tp / max(1, tp + fp), "micro_recall": tp / max(1, tp + fn),
                        "stem_interior_recall": stem_tp / max(1, stem_total),
                        "tp": tp, "fp": fp, "fn": fn}

    recomputed = {
        "no_energy": paired(family_means["aligned"], family_means["no_energy"]),
        "shuffled": paired(family_means["aligned"], family_means["shuffled"]),
    }
    for key, value in recomputed.items():
        stored = report["paired"][key]
        if abs(stored["delta_macro"] - value["delta_macro"]) > 1e-12:
            errors.append(f"paired/{key}: delta differs")
        if not np.allclose(stored["ci95"], value["ci95"], rtol=0, atol=1e-12):
            errors.append(f"paired/{key}: CI differs")
    precision_delta = summary["aligned"]["micro_precision"] - summary["no_energy"]["micro_precision"]
    stem_delta = summary["aligned"]["stem_interior_recall"] - summary["no_energy"]["stem_interior_recall"]
    passed = (all(recomputed[key]["delta_macro"] >= 0.02 and recomputed[key]["ci95"][0] > 0
                  for key in ("no_energy", "shuffled"))
              and precision_delta >= -0.005 and stem_delta >= 0)
    if passed != bool(report["passed"]):
        errors.append("top-level passed differs")
    print(json.dumps({"verified": not errors, "passed": passed, "arms": summary,
                      "paired": recomputed, "precision_delta": precision_delta,
                      "stem_interior_recall_delta": stem_delta, "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()
