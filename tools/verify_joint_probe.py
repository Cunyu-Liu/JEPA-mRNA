#!/usr/bin/env python3
"""Independent readback verification of the E0 joint Turner/BPfold conditional probe.

Rebuilds TR1c truth from the source jsonl and family panel registry via the independent
helpers in verify_full_embedding_probe (no import of any probe fitting module), then
rechecks every saved endpoint: prediction legality/uniqueness/nesting, TP/FP/FN,
per-family F1, macro/micro aggregates, the five paired bootstrap contrasts
(seed 20261204, 10000 resamples), primary verdicts, parameter counts and final gradients.

Exit code 0 means the readback verification succeeded; the experimental ``passed``
verdict is reported but does not by itself change the exit code.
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
    SEED, TOL, DIM, WIDTH, EXPECTED, DATA, META,
    read_json, rebuild_rows, bootstrap_paired, candidate_pairs, legal_pair,
    structure_errors, close
)

ARMS = ("embedding", "turner", "bpfold", "joint", "joint_shuffled")
ARM_WIDTH = {"embedding": 0, "turner": 2, "bpfold": 2, "joint": 4, "joint_shuffled": 4}
CONTRASTS = (("bpfold", "embedding"), ("turner", "embedding"),
             ("joint", "turner"), ("joint", "bpfold"), ("joint", "joint_shuffled"))
PRIMARY = (("bpfold", "embedding"), ("joint", "turner"), ("joint", "joint_shuffled"))
DELTA_MIN = 0.02


def verify(result, pilot, hold, source, panel, max_gradient=TOL):
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)
        return ok

    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    check(result.get("splits") == splits, "result splits differ from the pilot/confirmation files")
    for name, families in splits.items():
        check(len(families) == EXPECTED["families"][name],
              f"{name} family count {len(families)} != {EXPECTED['families'][name]}")
    for a, b in (("train", "dev"), ("train", "confirm"), ("dev", "confirm")):
        check(not (set(splits[a]) & set(splits[b])), f"families overlap between {a} and {b}")
        check(not (set(splits[a].values()) & set(splits[b].values())),
              f"sequence ids overlap between {a} and {b}")
    check(result.get("seed") == SEED, f"seed {result.get('seed')} != {SEED}")
    check(result.get("gradient_tolerance") == TOL, "gradient_tolerance != 1e-7")
    check(result.get("embedding_dim") == DIM, "embedding_dim != 1280")
    check(result.get("feature_width") == WIDTH, "feature_width != 2560")
    expected_params = {arm: 36 + WIDTH + ARM_WIDTH[arm] for arm in ARMS}
    check(result.get("n_parameters") == expected_params, "n_parameters mismatch")

    try:
        rows = rebuild_rows(splits, panel, source)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        errors.append(f"truth reconstruction failed: {exc}")
        return {"verified": False, "error_count": len(errors), "errors": errors}

    candidates = {name: sum(len(candidate_pairs(row["seq"])) for row in cohort.values())
                  for name, cohort in rows.items()}
    for name in splits:
        check(result.get("n_candidates", {}).get(name) == candidates[name],
              f"n_candidates[{name}] {result.get('n_candidates', {}).get(name)} != recomputed {candidates[name]}")
    check(candidates["train"] == EXPECTED["train_candidates"],
          f"recomputed train candidates {candidates['train']} != {EXPECTED['train_candidates']}")
    n_positive = sum(1 for row in rows["train"].values()
                     for i, j in row["truth"] if legal_pair(row["seq"], i, j))
    check(n_positive == EXPECTED["n_positive"],
          f"recomputed train positives {n_positive} != {EXPECTED['n_positive']}")

    check(set(result.get("fit", {})) == set(ARMS), "fit arms differ from the five registered arms")
    final_gradients = {}
    for arm in ARMS:
        fit = result.get("fit", {}).get(arm, {})
        history = fit.get("history", [])
        check(bool(history), f"{arm}: empty fit history")
        if history:
            final_gradients[arm] = history[-1]["gradient_max_abs"]
            check(history[-1]["gradient_max_abs"] < max_gradient,
                  f"{arm}: final gradient {history[-1]['gradient_max_abs']} >= {max_gradient}")
        check(len(fit.get("coefs", [])) == expected_params[arm],
              f"{arm}: coefficient count != {expected_params[arm]}")
        check(fit.get("n_positive") == n_positive, f"{arm}: n_positive mismatch")
        check(fit.get("n_negative") == candidates["train"] - n_positive,
              f"{arm}: n_negative mismatch")
        check(fit.get("stop_reason") == "full_objective_gradient_below_tolerance",
              f"{arm}: unexpected stop_reason {fit.get('stop_reason')!r}")

    recomputed = {}
    for name in ("dev", "confirm"):
        recomputed[name] = {}
        for arm in ARMS:
            saved = result.get(name, {}).get(arm, {})
            per_family = saved.get("per_family", {})
            check(set(per_family) == set(rows[name]),
                  f"{name}/{arm}: per_family keys differ from rebuilt families")
            total_tp = total_fp = total_fn = 0
            f1s = {}
            for family, row in rows[name].items():
                record = per_family.get(family, {})
                check(record.get("id") == row["sequence_id"],
                      f"{name}/{arm}/{family}: sequence id mismatch")
                pairs = [tuple(p) for p in record.get("pred_pairs", [])]
                for message in structure_errors(pairs, row["seq"]):
                    errors.append(f"{name}/{arm}/{family}: {message}")
                pred = set(pairs)
                truth = row["truth"]
                tp, fp, fn = len(pred & truth), len(pred - truth), len(truth - pred)
                f1 = 2 * tp / (2 * tp + fp + fn) if (pred or truth) else 1.0
                check(record.get("tp") == tp and record.get("fp") == fp and record.get("fn") == fn,
                      f"{name}/{arm}/{family}: tp/fp/fn mismatch")
                check(close(record.get("f1", float("nan")), f1),
                      f"{name}/{arm}/{family}: f1 mismatch")
                total_tp += tp
                total_fp += fp
                total_fn += fn
                f1s[family] = f1
            macro = sum(f1s.values()) / len(f1s)
            check(close(saved.get("macro_f1", float("nan")), macro),
                  f"{name}/{arm}: macro_f1 mismatch")
            check(saved.get("tp") == total_tp and saved.get("fp") == total_fp
                  and saved.get("fn") == total_fn, f"{name}/{arm}: pooled tp/fp/fn mismatch")
            micro = 2 * total_tp / max(1, 2 * total_tp + total_fp + total_fn)
            check(close(saved.get("micro_f1", float("nan")), micro),
                  f"{name}/{arm}: micro_f1 mismatch")
            recomputed[name][arm] = f1s

    paired_report = {}
    for name in ("dev", "confirm"):
        saved_paired = result.get(name, {}).get("paired", {})
        paired_report[name] = {}
        for arm, control in CONTRASTS:
            key = f"{arm}_minus_{control}"
            recomputed_contrast = bootstrap_paired(recomputed[name][arm], recomputed[name][control])
            saved = saved_paired.get(key, {})
            check(close(saved.get("delta_macro", float("nan")), recomputed_contrast["delta_macro"]),
                  f"{name}/{key}: delta_macro mismatch")
            saved_ci = saved.get("ci95", [float("nan"), float("nan")])
            check(all(close(a, b) for a, b in zip(saved_ci, recomputed_contrast["ci95"])),
                  f"{name}/{key}: ci95 mismatch")
            check(saved.get("n_families") == recomputed_contrast["n_families"],
                  f"{name}/{key}: n_families mismatch")
            paired_report[name][key] = recomputed_contrast
        primary_passed = all(
            paired_report[name][f"{a}_minus_{b}"]["delta_macro"] >= DELTA_MIN
            and paired_report[name][f"{a}_minus_{b}"]["ci95"][0] > 0 for a, b in PRIMARY)
        check(result.get(name, {}).get("primary_passed") == primary_passed,
              f"{name}: primary_passed verdict mismatch")
    passed = all(
        paired_report[name][f"{a}_minus_{b}"]["delta_macro"] >= DELTA_MIN
        and paired_report[name][f"{a}_minus_{b}"]["ci95"][0] > 0
        for name in ("dev", "confirm") for a, b in PRIMARY)
    check(result.get("passed") == passed, "top-level passed verdict mismatch")
    conditional = all(
        paired_report[name]["joint_minus_turner"]["delta_macro"] >= DELTA_MIN
        and paired_report[name]["joint_minus_turner"]["ci95"][0] > 0
        for name in ("dev", "confirm"))
    check(result.get("conditional_bpfold_given_turner_passed") == conditional,
          "conditional_bpfold_given_turner_passed verdict mismatch")

    return {"verified": not errors, "error_count": len(errors), "errors": errors,
            "passed": passed, "conditional_bpfold_given_turner_passed": conditional,
            "final_gradients": final_gradients, "paired": paired_report,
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
                      "passed": report["passed"],
                      "conditional_bpfold_given_turner_passed":
                          report["conditional_bpfold_given_turner_passed"]}))
    if not report["verified"]:
        for message in report["errors"][:20]:
            print(message, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()