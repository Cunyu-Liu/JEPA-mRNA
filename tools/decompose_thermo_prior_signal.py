#!/usr/bin/env python3
"""Test whether thermodynamic priors carry the marginal-pair signal that xens2 misses.

Stratified recall (isolated / stacked / wobble / canonical / span / length) for xens2, BPfold
replay, BPfold official release, Vienna MEA/MFE, and CONTRAfold on official-reference bpRNA-new
5388. Pure CPU on frozen predictions; descriptive mechanism audit, no training/selection/GPU.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

REFERENCE = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
V4 = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/baseline_recovery_v4_thermodynamic/predictions")
SYSTEMS = {
    "xens2": ("json", Path("/root/rna_jepa_data/eval_decision/xens2_board_4090/bprna_new.json")),
    "bpfold_replay": ("json", Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/eval_decision/round39_clean_benchmark/bpfold/raw/bprna_new.json")),
    "bpfold_official_release": ("jsonl", Path("/teams/HoulabData_1788502323/liucunyu/foldnar/baseline_recovery_v2/predictions/bpfold_official_release/bprna_new_all_official_v2.jsonl")),
    "vienna_mea": ("jsonl", V4 / "vienna_mea/bprna_new_raw_v4.jsonl"),
    "vienna_mfe": ("jsonl", V4 / "vienna_mfe/bprna_new_raw_v4.jsonl"),
    "contrafold": ("jsonl", V4 / "contrafold_mea/bprna_new_raw_v4.jsonl"),
}
CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference():
    recs = {}
    with gzip.open(REFERENCE, "rt") as handle:
        for line in handle:
            r = json.loads(line)
            recs[r["name"]] = r
    return recs


def load_system(kind: str, path: Path):
    out = {}
    if kind == "json":
        data = json.loads(path.read_text())
        for row in data["per_sequence"]:
            out[row["name"]] = {tuple(p) for p in row["pred_pairs"]}
    else:
        with open(path) as handle:
            for line in handle:
                r = json.loads(line)
                out[r["name"]] = {tuple(p) for p in r["pairs"]}
    return out


def span_bucket(s):
    return "le3" if s <= 3 else "4_15" if s <= 15 else "16_31" if s <= 31 else "32_63" if s <= 63 else "64_127" if s <= 127 else "ge128"


def length_bucket(n):
    return "le100" if n <= 100 else "101_200" if n <= 200 else "201_400" if n <= 400 else "gt400"


def chemistry(seq, i, j):
    p = seq[i] + seq[j]
    return "canonical" if p in CANONICAL else "wobble" if p in WOBBLE else "noncanonical"


def micro(truth, pred):
    tp = fp = fn = 0
    for name, t in truth.items():
        p = pred.get(name, set())
        tp += len(t & p); fp += len(p - t); fn += len(t - p)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "micro_precision": pr, "micro_recall": rc, "micro_f1": f1}


def strata_recall(reference, truth, pred):
    cells = {}

    def cell(key, val):
        return cells.setdefault(key, {}).setdefault(val, {"n_truth": 0, "tp": 0})

    for name, rec in reference.items():
        seq = rec["seq"]; t = truth[name]; p = pred.get(name, set())
        lb = length_bucket(len(seq))
        for (i, j) in t:
            hit = (i, j) in p
            iso = (i + 1, j - 1) not in t
            for key, val in (("stacking", "isolated" if iso else "stacked"),
                             ("chemistry", chemistry(seq, i, j)),
                             ("span", span_bucket(j - i)), ("length", lb)):
                c = cell(key, val); c["n_truth"] += 1; c["tp"] += int(hit)
    for key, vals in cells.items():
        for val, c in vals.items():
            c["recall"] = c["tp"] / c["n_truth"] if c["n_truth"] else 0.0
    return cells


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = load_reference()
    truth = {n: {tuple(p) for p in r["pairs"]} for n, r in reference.items()}
    results = {}
    for name, (kind, path) in SYSTEMS.items():
        pred = load_system(kind, path)
        missing = set(truth) - set(pred)
        results[name] = {"path": str(path), "sha256": sha256(path),
                         "n_records": len(pred), "missing_names": len(missing),
                         "micro": micro(truth, pred), "strata": strata_recall(reference, truth, pred)}
    report = {
        "schema_version": 1,
        "status": "DESCRIPTIVE_THERMO_PRIOR_SIGNAL_NOT_MODEL_SELECTION",
        "panel": {"n_sequences": len(truth), "n_truth_pairs": sum(len(t) for t in truth.values()),
                  "reference_sha256": sha256(REFERENCE)},
        "systems": results,
        "scope": {"model_selection": False, "gpu_used": False, "training": False, "ranking_claim": False},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    # Compact console summary: isolated / wobble / canonical recall + micro-F1 per system.
    print("%-26s%9s%9s%9s%9s%9s" % ("system", "microF1", "isolated", "wobble", "canonical", "ge128"))
    for name, r in results.items():
        s = r["strata"]
        print("%-26s%9.4f%9.4f%9.4f%9.4f%9.4f" % (
            name, r["micro"]["micro_f1"], s["stacking"]["isolated"]["recall"],
            s["chemistry"]["wobble"]["recall"], s["chemistry"]["canonical"]["recall"],
            s["span"]["ge128"]["recall"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())