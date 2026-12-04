#!/usr/bin/env python3
"""Recomputable readback comparison of the full-rank (1280-d) vs 16-d embedding motif probes.

Reads only the two saved result JSONs (full-rank output of family_full_embedding_motif_probe.py
and the 16-component family_embedding.json.gz); no training, no GPU, no external data. Checks
that the train/dev/confirm splits agree item by item, extracts macro/micro F1 and TP/FP/FN for
every split/arm from both sources (cross-checked against the stored per-family records),
recomputes the aligned-vs-embedding/shuffled paired bootstrap contrasts (seed 20261204, 10000
resamples, identical to the legacy compare) and cross-checks the stored deltas/CIs, and reports
the 16-d -> full-rank effect change per contrast.

Top-level ``passed`` is the conjunction of: no consistency errors, splits identical, and both
sources' top-level verdicts true (aligned beats both controls by >= 0.02 macro F1 with a
positive bootstrap CI lower bound on dev and confirm). The legacy 16-component result has no
top-level ``passed`` field; for it the verdict is derived from the split-level conjunction.
Prints the full JSON report to stdout; exit code 0 iff ``passed``. A consistent comparison
whose effect verdict fails still prints the complete report and exits 1.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "dev", "confirm")
EVAL_SPLITS = ("dev", "confirm")
ARMS = ("embedding", "aligned", "shuffled")
CONTROLS = ("embedding", "shuffled")
SEED = 20261204
BOOTSTRAP = 10000
DELTA_MIN = 0.02
FLOAT_TOL = 1e-9
DEFAULT_PROBE16 = (HERE.parent / "交接文档/records/2026-12-03_bprna_review"
                   / "family_embedding.json.gz")


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as stream:
        return json.load(stream)


def paired_bootstrap(aligned, control):
    # Mirrors family_motif_probe.compare exactly: sorted family keys, seed 20261204,
    # 10000 family-level resamples, percentile 95% CI.
    keys = sorted(aligned["per_family"])
    diff = np.array([aligned["per_family"][k]["f1"] - control["per_family"][k]["f1"]
                     for k in keys])
    rng = np.random.default_rng(SEED)
    boots = diff[rng.integers(len(diff), size=(BOOTSTRAP, len(diff)))].mean(axis=1)
    return {"delta_macro": float(diff.mean()),
            "ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
            "n_families": len(keys)}


def verdict(entry):
    return bool(entry["delta_macro"] >= DELTA_MIN and entry["ci95"][0] > 0)


def check_splits(full, probe16, errors):
    report = {}
    full_splits, probe_splits = full.get("splits", {}), probe16.get("splits", {})
    for name in SPLITS:
        a, b = full_splits.get(name), probe_splits.get(name)
        if not isinstance(a, dict) or not isinstance(b, dict):
            errors.append(f"splits.{name}: missing or malformed in one source")
            report[name] = {"match": False}
            continue
        missing_full = sorted(set(b) - set(a))
        missing_probe16 = sorted(set(a) - set(b))
        mismatched = sorted(k for k in set(a) & set(b) if a[k] != b[k])
        match = not (missing_full or missing_probe16 or mismatched)
        if not match:
            errors.append(f"splits.{name} differ: missing_in_full={missing_full}, "
                          f"missing_in_probe16={missing_probe16}, id_mismatches={mismatched}")
        report[name] = {"match": match, "n_families_full": len(a),
                        "n_families_probe16": len(b), "missing_in_full": missing_full,
                        "missing_in_probe16": missing_probe16, "id_mismatches": mismatched}
    return report


def extract_metrics(result, split, arm, label, errors):
    try:
        measure = result[split][arm]
        tp, fp, fn = int(measure["tp"]), int(measure["fp"]), int(measure["fn"])
        per_family = measure["per_family"]
        macro_stored = float(measure["macro_f1"])
        micro_stored = float(measure["micro_f1"])
        precision_stored = float(measure["micro_precision"])
        recall_stored = float(measure["micro_recall"])
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"{label} {split}/{arm}: missing measure fields ({exc})")
        return None
    expected_keys = set(result.get("splits", {}).get(split, {}))
    if set(per_family) != expected_keys:
        errors.append(f"{label} {split}/{arm}: per_family keys differ from splits.{split}")
    for family, rec in per_family.items():
        t, f, n = int(rec["tp"]), int(rec["fp"]), int(rec["fn"])
        f1 = 2 * t / (2 * t + f + n) if (t + f + n) else 1.0
        if abs(f1 - float(rec["f1"])) > FLOAT_TOL:
            errors.append(f"{label} {split}/{arm}/{family}: f1 inconsistent with tp/fp/fn")
        sid = result.get("splits", {}).get(split, {}).get(family)
        if sid is not None and rec.get("id") != sid:
            errors.append(f"{label} {split}/{arm}/{family}: id differs from splits mapping")
    if per_family:
        macro = float(np.mean([rec["f1"] for rec in per_family.values()]))
        if abs(macro - macro_stored) > FLOAT_TOL:
            errors.append(f"{label} {split}/{arm}: macro_f1 inconsistent with per_family mean")
        for key, total in (("tp", tp), ("fp", fp), ("fn", fn)):
            if sum(int(rec[key]) for rec in per_family.values()) != total:
                errors.append(f"{label} {split}/{arm}: aggregate {key} differs from per_family sum")
    micro = 2 * tp / max(1, 2 * tp + fp + fn)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    if abs(micro - micro_stored) > FLOAT_TOL:
        errors.append(f"{label} {split}/{arm}: micro_f1 inconsistent with tp/fp/fn")
    if abs(precision - precision_stored) > FLOAT_TOL:
        errors.append(f"{label} {split}/{arm}: micro_precision inconsistent with tp/fp")
    if abs(recall - recall_stored) > FLOAT_TOL:
        errors.append(f"{label} {split}/{arm}: micro_recall inconsistent with tp/fn")
    return {"macro_f1": macro_stored, "micro_f1": micro_stored,
            "micro_precision": precision_stored, "micro_recall": recall_stored,
            "tp": tp, "fp": fp, "fn": fn}


def paired_for_source(result, split, label, errors):
    out = {}
    measures = result.get(split, {})
    aligned = measures.get("aligned")
    for control in CONTROLS:
        other = measures.get(control)
        if not isinstance(aligned, dict) or not isinstance(other, dict) \
                or "per_family" not in aligned or "per_family" not in other:
            errors.append(f"{label} {split}: missing per_family for aligned/{control}")
            out[control] = None
            continue
        if set(aligned["per_family"]) != set(other["per_family"]):
            errors.append(f"{label} {split}: aligned/{control} per_family keys differ")
            out[control] = None
            continue
        entry = paired_bootstrap(aligned, other)
        entry["passed"] = verdict(entry)
        stored = measures.get("paired", {}).get(control)
        if not isinstance(stored, dict):
            errors.append(f"{label} {split}: stored paired.{control} missing")
        else:
            if abs(float(stored["delta_macro"]) - entry["delta_macro"]) > FLOAT_TOL:
                errors.append(f"{label} {split}: stored paired.{control}.delta_macro "
                              "differs from recomputation")
            if len(stored["ci95"]) != 2 or any(
                    abs(float(s) - r) > FLOAT_TOL for s, r in zip(stored["ci95"], entry["ci95"])):
                errors.append(f"{label} {split}: stored paired.{control}.ci95 "
                              "differs from recomputation")
            if int(stored["n_families"]) != entry["n_families"]:
                errors.append(f"{label} {split}: stored paired.{control}.n_families "
                              "differs from recomputation")
        out[control] = entry
    recomputed = all(entry is not None and entry["passed"] for entry in out.values())
    stored_passed = measures.get("passed")
    if stored_passed is not recomputed:
        errors.append(f"{label} {split}: stored passed differs from recomputed verdict")
    return out, recomputed


def check_top_verdict(result, split_verdicts, label, errors):
    # The legacy 16-component result predates the top-level passed field; when absent it is
    # derived from the split-level conjunction instead of being flagged as inconsistent.
    expected = bool(split_verdicts) and all(split_verdicts.values())
    if "passed" not in result:
        return expected, False
    stored = result["passed"]
    if stored is not expected:
        errors.append(f"{label}: top-level passed differs from dev/confirm conjunction")
    return stored, True


def compare_results(full, probe16, full_path=None, probe16_path=None):
    errors = []
    split_report = check_splits(full, probe16, errors)
    splits_match = all(rep["match"] for rep in split_report.values())
    metrics, paired, effect_change, verdicts = {}, {}, {}, {}
    split_verdicts = {"full": {}, "probe16": {}}
    for split in EVAL_SPLITS:
        metrics[split] = {}
        for arm in ARMS:
            full_m = extract_metrics(full, split, arm, "full", errors)
            probe_m = extract_metrics(probe16, split, arm, "probe16", errors)
            change = None
            if full_m is not None and probe_m is not None:
                change = {key: full_m[key] - probe_m[key]
                          for key in ("macro_f1", "micro_f1", "tp", "fp", "fn")}
            metrics[split][arm] = {"full": full_m, "probe16": probe_m, "change": change}
        if not split_report[split]["match"]:
            errors.append(f"{split}: splits differ; paired comparison skipped")
            paired[split] = None
            effect_change[split] = None
            continue
        paired[split] = {}
        effect_change[split] = {}
        for label, result in (("full", full), ("probe16", probe16)):
            entries, split_passed = paired_for_source(result, split, label, errors)
            paired[split][label] = entries
            split_verdicts[label][split] = split_passed
        for control in CONTROLS:
            full_e = paired[split]["full"][control]
            probe_e = paired[split]["probe16"][control]
            if full_e is None or probe_e is None:
                effect_change[split][control] = None
                continue
            effect_change[split][control] = {
                "delta_macro_probe16": probe_e["delta_macro"],
                "delta_macro_full": full_e["delta_macro"],
                "delta_macro_change": full_e["delta_macro"] - probe_e["delta_macro"],
                "ci95_probe16": probe_e["ci95"], "ci95_full": full_e["ci95"],
                "passed_probe16": probe_e["passed"], "passed_full": full_e["passed"],
                "aligned_macro_probe16": metrics[split]["aligned"]["probe16"]["macro_f1"],
                "aligned_macro_full": metrics[split]["aligned"]["full"]["macro_f1"],
                "control_macro_probe16": metrics[split][control]["probe16"]["macro_f1"],
                "control_macro_full": metrics[split][control]["full"]["macro_f1"],
            }
    for label, result in (("full", full), ("probe16", probe16)):
        top, present = check_top_verdict(result, split_verdicts[label], label, errors)
        verdicts[label] = {**split_verdicts[label], "passed": top,
                           "top_level_passed_present": present}
    passed = bool(not errors and splits_match
                  and verdicts["full"]["passed"] is True
                  and verdicts["probe16"]["passed"] is True)
    return {"protocol": "full_rank_1280d_vs_16d_conditional_motif_probe_readback_comparison",
            "inputs": {"full": str(full_path) if full_path else None,
                       "probe16": str(probe16_path) if probe16_path else None,
                       "full_embedding_dim": full.get("embedding_dim"),
                       "probe16_components": probe16.get("components")},
            "bootstrap": {"seed": SEED, "resamples": BOOTSTRAP, "delta_min": DELTA_MIN},
            "splits": split_report, "splits_match": splits_match,
            "metrics": metrics, "paired": paired, "effect_change": effect_change,
            "verdicts": verdicts, "errors": errors, "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True,
                        help="full-rank probe result (family_full_embedding_motif_probe output)")
    parser.add_argument("--probe16", type=Path, default=DEFAULT_PROBE16,
                        help="16-component probe result JSON(.gz)")
    parser.add_argument("--out", type=Path, default=None,
                        help="optional path to also write the JSON report (.gz supported)")
    args = parser.parse_args()
    try:
        full, probe16 = read_json(args.full), read_json(args.probe16)
    except (OSError, ValueError) as exc:
        report = {"errors": [f"input read failed: {exc}"], "passed": False}
        print(json.dumps(report, allow_nan=False))
        sys.exit(1)
    report = compare_results(full, probe16, args.full, args.probe16)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        opener = gzip.open if args.out.suffix == ".gz" else open
        with opener(args.out, "wt") as stream:
            json.dump(report, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps(report, allow_nan=False))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()