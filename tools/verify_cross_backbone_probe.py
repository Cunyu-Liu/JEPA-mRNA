#!/usr/bin/env python3
"""Independent readback of a cross-backbone BPfold complementarity probe result.

Rebuilds TR1c truth from source jsonl + family panel via the independent helpers in
verify_full_embedding_probe (no import of any probe fitting module), then rechecks every
saved endpoint: prediction legality/uniqueness/nesting, TP/FP/FN, per-family F1,
macro/micro aggregates, the two paired bootstrap contrasts (seed 20261204, 10000
resamples), the top-level verdict, parameter counts and final gradients. The embedding
dimension is read from the result so any backbone width is supported. Exit 0 on verified
readback; the experimental ``passed`` verdict is reported but does not change the exit code.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from verify_full_embedding_probe import (
    SEED, TOL, EXPECTED, DATA, META,
    read_json, rebuild_rows, bootstrap_paired, candidate_pairs, legal_pair,
    structure_errors, close
)

ARMS = ("embedding", "aligned", "shuffled")
CONTROLS = ("embedding", "shuffled")
DELTA_MIN = 0.02


def verify(result, pilot, hold, source, panel, max_gradient=TOL):
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)
        return ok

    dim = result.get("embedding_dim")
    width = 2 * dim
    check(result.get("feature_width") == width, "feature_width != 2*embedding_dim")
    expected_params = {arm: 36 + width + (0 if arm == "embedding" else 2) for arm in ARMS}
    check(result.get("n_parameters") == expected_params, "n_parameters mismatch")

    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    check(result.get("splits") == splits, "result splits differ from pilot/confirmation files")
    for name, families in splits.items():
        check(len(families) == EXPECTED["families"][name],
              f"{name} family count {len(families)} != {EXPECTED['families'][name]}")
    for a, b in (("train", "dev"), ("train", "confirm"), ("dev", "confirm")):
        check(not (set(splits[a]) & set(splits[b])), f"families overlap between {a} and {b}")
        check(not (set(splits[a].values()) & set(splits[b].values())),
              f"sequence ids overlap between {a} and {b}")
    check(result.get("seed") == SEED, f"seed {result.get('seed')} != {SEED}")
    check(result.get("gradient_tolerance") == TOL, "gradient_tolerance != 1e-7")

    try:
        rows = rebuild_rows(splits, panel, source)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        errors.append(f"truth reconstruction failed: {exc}")
        return {"verified": False, "error_count": len(errors), "errors": errors}

    candidates = {name: sum(len(candidate_pairs(row["seq"])) for row in cohort.values())
                  for name, cohort in rows.items()}
    for name in splits:
        check(result.get("n_candidates", {}).get(name) == candidates[name],
              f"n_candidates[{name}] mismatch")
    check(candidates["train"] == EXPECTED["train_candidates"], "train candidates mismatch")
    n_positive = sum(1 for row in rows["train"].values()
                     for i, j in row["truth"] if legal_pair(row["seq"], i, j))
    check(n_positive == EXPECTED["n_positive"], "train positives mismatch")

    check(set(result.get("fit", {})) == set(ARMS), "fit arms differ from embedding/aligned/shuffled")
    final_gradients = {}
    for arm in ARMS:
        fit = result.get("fit", {}).get(arm, {})
        history = fit.get("history", [])
        check(bool(history), f"{arm}: empty fit history")
        if history:
            final_gradients[arm] = history[-1]["gradient_max_abs"]
            check(history[-1]["gradient_max_abs"] < max_gradient,
                  f"{arm}: final gradient {history[-1]['gradient_max_abs']} >= {max_gradient}")
        check(len(fit.get("coefs", [])) == expected_params[arm], f"{arm}: coefficient count mismatch")
        check(fit.get("n_positive") == n_positive, f"{arm}: n_positive mismatch")
        check(fit.get("n_negative") == candidates["train"] - n_positive, f"{arm}: n_negative mismatch")
        check(fit.get("stop_reason") == "full_objective_gradient_below_tolerance",
              f"{arm}: unexpected stop_reason")

    recomputed = {}
    for name in ("dev", "confirm"):
        recomputed[name] = {}
        for arm in ARMS:
            saved = result.get(name, {}).get(arm, {})
            per_family = saved.get("per_family", {})
            check(set(per_family) == set(rows[name]), f"{name}/{arm}: per_family keys mismatch")
            total_tp = total_fp = total_fn = 0
            f1s = {}
            for family, row in rows[name].items():
                record = per_family.get(family, {})
                check(record.get("id") == row["sequence_id"], f"{name}/{arm}/{family}: id mismatch")
                pairs = [tuple(p) for p in record.get("pred_pairs", [])]
                for message in structure_errors(pairs, row["seq"]):
                    errors.append(f"{name}/{arm}/{family}: {message}")
                pred = set(pairs)
                truth = row["truth"]
                tp, fp, fn = len(pred & truth), len(pred - truth), len(truth - pred)
                f1 = 2 * tp / (2 * tp + fp + fn) if (pred or truth) else 1.0
                check(record.get("tp") == tp and record.get("fp") == fp and record.get("fn") == fn,
                      f"{name}/{arm}/{family}: tp/fp/fn mismatch")
                check(close(record.get("f1", float("nan")), f1), f"{name}/{arm}/{family}: f1 mismatch")
                total_tp += tp
                total_fp += fp
                total_fn += fn
                f1s[family] = f1
            macro = sum(f1s.values()) / len(f1s)
            check(close(saved.get("macro_f1", float("nan")), macro), f"{name}/{arm}: macro_f1 mismatch")
            check(saved.get("tp") == total_tp and saved.get("fp") == total_fp and saved.get("fn") == total_fn,
                  f"{name}/{arm}: pooled tp/fp/fn mismatch")
            micro = 2 * total_tp / max(1, 2 * total_tp + total_fp + total_fn)
            check(close(saved.get("micro_f1", float("nan")), micro), f"{name}/{arm}: micro_f1 mismatch")
            recomputed[name][arm] = f1s

    paired_report = {}
    for name in ("dev", "confirm"):
        saved_paired = result.get(name, {}).get("paired", {})
        paired_report[name] = {}
        for control in CONTROLS:
            rec = bootstrap_paired(recomputed[name]["aligned"], recomputed[name][control])
            saved = saved_paired.get(control, {})
            check(close(saved.get("delta_macro", float("nan")), rec["delta_macro"]),
                  f"{name}/aligned-{control}: delta_macro mismatch")
            check(all(close(a, b) for a, b in zip(saved.get("ci95", [float("nan")] * 2), rec["ci95"])),
                  f"{name}/aligned-{control}: ci95 mismatch")
            check(saved.get("n_families") == rec["n_families"], f"{name}/aligned-{control}: n_families mismatch")
            paired_report[name][control] = rec
        primary_passed = all(paired_report[name][c]["delta_macro"] >= DELTA_MIN
                             and paired_report[name][c]["ci95"][0] > 0 for c in CONTROLS)
        check(result.get(name, {}).get("passed") == primary_passed, f"{name}: passed verdict mismatch")
    passed = all(paired_report[name][c]["delta_macro"] >= DELTA_MIN
                 and paired_report[name][c]["ci95"][0] > 0
                 for name in ("dev", "confirm") for c in CONTROLS)
    check(result.get("passed") == passed, "top-level passed verdict mismatch")

    return {"verified": not errors, "error_count": len(errors), "errors": errors,
            "backbone": result.get("backbone"), "embedding_dim": dim,
            "passed": passed, "final_gradients": final_gradients, "paired": paired_report,
            "n_candidates": candidates, "n_positive": n_positive}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-gradient", type=float, default=TOL)
    args = parser.parse_args()
    result = read_json(args.result)
    pilot, hold = read_json(args.fit), read_json(args.confirmation)
    with DATA.open() as stream:
        source = [json.loads(line) for line in stream]
    with gzip.open(META, "rt") as stream:
        panel = [json.loads(line) for line in stream]
    report = verify(result, pilot, hold, source, panel, args.max_gradient)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verified": report["verified"], "error_count": report["error_count"],
                      "backbone": report["backbone"], "embedding_dim": report["embedding_dim"],
                      "passed": report["passed"]}))
    if not report["verified"]:
        for message in report["errors"][:20]:
            print(message, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()