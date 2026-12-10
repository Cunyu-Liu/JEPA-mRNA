#!/usr/bin/env python3
"""Independent readback of the ArchiveII cross-dataset BPfold probe result.

Rebuilds truth from the ArchiveII rows file and the cluster-disjoint split (no import of
the probe fitting module), recomputes per-sequence TP/FP/FN/F1 from saved pred_pairs with
structure-legality checks, aggregates by homology cluster (mean over member sequences, then
mean over clusters), recomputes macro/micro aggregates and the two paired cluster-bootstrap
contrasts (seed 20261204, 10000 resamples), and checks the verdict, parameter counts and final
gradients. Exit 0 on verified readback; the experimental ``passed`` verdict is reported but
does not change the exit code.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from verify_full_embedding_probe import structure_errors, close, bootstrap_paired, SEED, TOL

ARMS = ("embedding", "aligned", "shuffled")
CONTROLS = ("embedding", "shuffled")
DELTA_MIN = 0.02


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-gradient", type=float, default=TOL)
    args = ap.parse_args()
    with gzip.open(args.result, "rt") as f:
        result = json.load(f)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line]
    split = json.loads(args.split.read_text())
    by_id = {r["sequence_id"]: r for r in rows}
    bucket_of = {}
    for bucket, clusters in split.items():
        for c in clusters:
            bucket_of[c] = bucket
    errors = []

    def check(ok, msg):
        if not ok:
            errors.append(msg)

    dim = result.get("embedding_dim")
    width = 2 * dim
    expected_params = {a: 36 + width + (0 if a == "embedding" else 2) for a in ARMS}
    check(result.get("n_parameters") == expected_params, "n_parameters mismatch")
    check(result.get("seed") == SEED, "seed mismatch")
    check(set(result.get("fit", {})) == set(ARMS), "fit arms mismatch")
    final_gradients = {}
    for arm in ARMS:
        fit = result["fit"][arm]
        hist = fit.get("history", [])
        check(bool(hist), f"{arm}: empty history")
        if hist:
            final_gradients[arm] = hist[-1]["gradient_max_abs"]
            check(hist[-1]["gradient_max_abs"] < args.max_gradient,
                  f"{arm}: final gradient {hist[-1]['gradient_max_abs']} >= {args.max_gradient}")
        check(len(fit.get("coefs", [])) == expected_params[arm], f"{arm}: coef count mismatch")
        check(fit.get("stop_reason") == "full_objective_gradient_below_tolerance",
              f"{arm}: stop_reason mismatch")

    recomputed = {}
    for name in ("dev", "confirm"):
        recomputed[name] = {}
        cohort_ids = {r["sequence_id"] for r in rows if bucket_of.get(r["family_id"]) == name}
        for arm in ARMS:
            saved = result[name][arm]
            per_seq = saved.get("per_sequence", [])
            check({d["id"] for d in per_seq} == cohort_ids, f"{name}/{arm}: sequence coverage mismatch")
            groups = defaultdict(list)
            total = np.zeros(3, dtype=np.int64)
            for d in per_seq:
                r = by_id[d["id"]]
                seq = r["seq"]
                pairs = [tuple(p) for p in d["pred_pairs"]]
                for msg in structure_errors(pairs, seq):
                    errors.append(f"{name}/{arm}/{d['id']}: {msg}")
                pred = set(pairs)
                truth = {tuple(p) for p in r["pairs"]}
                tp, fp, fn = len(pred & truth), len(pred - truth), len(truth - pred)
                f1 = 2 * tp / (2 * tp + fp + fn) if (pred or truth) else 1.0
                check(d["tp"] == tp and d["fp"] == fp and d["fn"] == fn,
                      f"{name}/{arm}/{d['id']}: tp/fp/fn mismatch")
                check(close(d["f1"], f1), f"{name}/{arm}/{d['id']}: f1 mismatch")
                total += (tp, fp, fn)
                groups[r["family_id"]].append(f1)
            per_family = {k: float(np.mean(v)) for k, v in groups.items()}
            macro = float(np.mean(list(per_family.values())))
            check(close(saved["macro_f1"], macro), f"{name}/{arm}: macro_f1 mismatch")
            check(saved.get("n_clusters") == len(per_family), f"{name}/{arm}: n_clusters mismatch")
            tp, fp, fn = map(int, total)
            check(saved["tp"] == tp and saved["fp"] == fp and saved["fn"] == fn,
                  f"{name}/{arm}: pooled tp/fp/fn mismatch")
            micro = 2 * tp / max(1, 2 * tp + fp + fn)
            check(close(saved["micro_f1"], micro), f"{name}/{arm}: micro_f1 mismatch")
            recomputed[name][arm] = per_family

    paired_report = {}
    for name in ("dev", "confirm"):
        saved_paired = result[name]["paired"]
        paired_report[name] = {}
        for control in CONTROLS:
            rec = bootstrap_paired(recomputed[name]["aligned"], recomputed[name][control])
            saved = saved_paired[control]
            check(close(saved["delta_macro"], rec["delta_macro"]), f"{name}/aligned-{control}: delta mismatch")
            check(all(close(a, b) for a, b in zip(saved["ci95"], rec["ci95"])),
                  f"{name}/aligned-{control}: ci95 mismatch")
            check(saved["n_families"] == rec["n_families"], f"{name}/aligned-{control}: n_families mismatch")
            paired_report[name][control] = rec
        primary = all(paired_report[name][c]["delta_macro"] >= DELTA_MIN
                      and paired_report[name][c]["ci95"][0] > 0 for c in CONTROLS)
        check(result[name]["passed"] == primary, f"{name}: passed verdict mismatch")
    passed = all(paired_report[name][c]["delta_macro"] >= DELTA_MIN
                 and paired_report[name][c]["ci95"][0] > 0
                 for name in ("dev", "confirm") for c in CONTROLS)
    check(result["passed"] == passed, "top-level passed mismatch")

    report = {"verified": not errors, "error_count": len(errors), "errors": errors,
              "passed": passed, "final_gradients": final_gradients, "paired": paired_report}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verified": report["verified"], "error_count": report["error_count"],
                      "passed": report["passed"]}))
    if not report["verified"]:
        for m in report["errors"][:20]:
            print(m, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()