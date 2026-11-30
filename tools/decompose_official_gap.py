#!/usr/bin/env python3
"""Independent paired error decomposition: xens2 vs BPfold replay on official-reference bpRNA-new 5388.

Reads frozen predictions + official reference, recomputes micro TP/FP/FN (reconciles with the
prediction registry), and stratifies the recall gap by span / isolated-stacked / pair chemistry /
length. Pure CPU; no training, no model selection, no GPU. Descriptive mechanism audit only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

REGISTRY = Path("/home/rna_jev_foldnar_integration/manifests/foldnar_v1/bprna_new_official_reference_5388_prediction_registry.json")
REFERENCE = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
XENS2 = Path("/root/rna_jepa_data/eval_decision/xens2_board_4090/bprna_new.json")
BPFOLD = Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/eval_decision/round39_clean_benchmark/bpfold/raw/bprna_new.json")

CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference() -> dict:
    records = {}
    with gzip.open(REFERENCE, "rt") as handle:
        for line in handle:
            rec = json.loads(line)
            records[rec["name"]] = rec
    return records


def load_predictions(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {row["name"]: {tuple(p) for p in row["pred_pairs"]} for row in data["per_sequence"]}


def span_bucket(span: int) -> str:
    if span <= 3:
        return "le3"
    if span <= 15:
        return "4_15"
    if span <= 31:
        return "16_31"
    if span <= 63:
        return "32_63"
    if span <= 127:
        return "64_127"
    return "ge128"


def length_bucket(n: int) -> str:
    if n <= 100:
        return "le100"
    if n <= 200:
        return "101_200"
    if n <= 400:
        return "201_400"
    return "gt400"


def chemistry(seq: str, i: int, j: int) -> str:
    pair = seq[i] + seq[j]
    if pair in CANONICAL:
        return "canonical"
    if pair in WOBBLE:
        return "wobble"
    return "noncanonical"


def micro(truth: dict, pred: dict) -> dict:
    tp = fp = fn = 0
    for name, t in truth.items():
        p = pred.get(name, set())
        tp += len(t & p)
        fp += len(p - t)
        fn += len(t - p)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "micro_precision": precision,
            "micro_recall": recall, "micro_f1": f1}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = load_reference()
    truth = {name: {tuple(p) for p in rec["pairs"]} for name, rec in reference.items()}
    xens2 = load_predictions(XENS2)
    bpfold = load_predictions(BPFOLD)
    registry = json.loads(REGISTRY.read_text())

    assert set(truth) == set(xens2) == set(bpfold), "name sets differ across panel/predictions"
    assert len(truth) == 5388

    x_micro = micro(truth, xens2)
    b_micro = micro(truth, bpfold)

    # Reconcile with the frozen registry (independent recompute must match).
    reg_x = registry["xens2_reference"]["metrics"]
    reg_b = registry["strongest_overall"]["metrics"]
    reconcile = {
        "xens2_tp_match": x_micro["tp"] == reg_x["tp"],
        "xens2_micro_f1_match": abs(x_micro["micro_f1"] - reg_x["micro_f1"]) < 1e-9,
        "bpfold_tp_match": b_micro["tp"] == reg_b["tp"],
        "bpfold_fp_match": b_micro["fp"] == reg_b["fp"],
        "bpfold_fn_match": b_micro["fn"] == reg_b["fn"],
        "bpfold_micro_f1_match": abs(b_micro["micro_f1"] - reg_b["micro_f1"]) < 1e-9,
    }

    # Stratify truth pairs (recall side) and predicted-only pairs (precision side).
    strata: dict = {}

    def bucket(key: str, value: str) -> dict:
        return strata.setdefault(key, {}).setdefault(value, {
            "n_truth": 0, "xens2_tp": 0, "bpfold_tp": 0, "gap_tp_bpfold_only": 0,
            "xens2_fp": 0, "bpfold_fp": 0})

    for name, rec in reference.items():
        seq = rec["seq"]
        t = truth[name]
        xp = xens2[name]
        bp = bpfold[name]
        lb = length_bucket(len(seq))
        for (i, j) in t:
            span = j - i
            isolated = (i + 1, j - 1) not in t
            chem = chemistry(seq, i, j)
            x_hit = (i, j) in xp
            b_hit = (i, j) in bp
            for key, value in (("span", span_bucket(span)),
                               ("stacking", "isolated" if isolated else "stacked"),
                               ("chemistry", chem), ("length", lb)):
                cell = bucket(key, value)
                cell["n_truth"] += 1
                cell["xens2_tp"] += int(x_hit)
                cell["bpfold_tp"] += int(b_hit)
                cell["gap_tp_bpfold_only"] += int(b_hit and not x_hit)
        for (i, j) in xp - t:
            bucket("span", span_bucket(j - i))["xens2_fp"] += 1
            bucket("chemistry", chemistry(seq, i, j))["xens2_fp"] += 1
        for (i, j) in bp - t:
            bucket("span", span_bucket(j - i))["bpfold_fp"] += 1
            bucket("chemistry", chemistry(seq, i, j))["bpfold_fp"] += 1

    for key, values in strata.items():
        for value, cell in values.items():
            n = cell["n_truth"]
            cell["xens2_recall"] = cell["xens2_tp"] / n if n else 0.0
            cell["bpfold_recall"] = cell["bpfold_tp"] / n if n else 0.0
            cell["recall_gap"] = cell["bpfold_recall"] - cell["xens2_recall"]

    # Per-sequence recall comparison.
    seq_rows = []
    for name in truth:
        t = truth[name]
        if not t:
            continue
        xr = len(t & xens2[name]) / len(t)
        br = len(t & bpfold[name]) / len(t)
        seq_rows.append((name, len(t), xr, br))
    n_better = sum(1 for _, _, xr, br in seq_rows if br > xr)
    n_worse = sum(1 for _, _, xr, br in seq_rows if br < xr)
    n_equal = sum(1 for _, _, xr, br in seq_rows if br == xr)

    total_truth = sum(len(t) for t in truth.values())
    report = {
        "schema_version": 1,
        "status": "DESCRIPTIVE_GAP_DECOMPOSITION_NOT_MODEL_SELECTION",
        "panel": {"dataset_id": registry["label_panel"]["dataset_id"],
                  "n_sequences": len(truth), "n_truth_pairs": total_truth,
                  "reference_sha256": sha256(REFERENCE)},
        "inputs": {"xens2": {"path": str(XENS2), "sha256": sha256(XENS2)},
                   "bpfold_replay": {"path": str(BPFOLD), "sha256": sha256(BPFOLD)},
                   "registry": {"path": str(REGISTRY), "sha256": sha256(REGISTRY)}},
        "recompute": {"xens2": x_micro, "bpfold_replay": b_micro},
        "registry_reconcile": reconcile,
        "micro_f1_gap": b_micro["micro_f1"] - x_micro["micro_f1"],
        "recall_gap": b_micro["micro_recall"] - x_micro["micro_recall"],
        "precision_gap": b_micro["micro_precision"] - x_micro["micro_precision"],
        "differential_tp_bpfold_only_total": sum(c["gap_tp_bpfold_only"] for c in strata["span"].values()),
        "per_sequence_recall": {"n_with_truth": len(seq_rows), "bpfold_better": n_better,
                                "bpfold_worse": n_worse, "equal": n_equal},
        "strata": strata,
        "scope": {"model_selection": False, "gpu_used": False, "training": False,
                  "ranking_claim": False, "purpose": "locate recall-gap mechanism to ground next candidate"},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"reconcile": reconcile, "xens2": x_micro, "bpfold": b_micro,
                      "micro_f1_gap": report["micro_f1_gap"], "recall_gap": report["recall_gap"],
                      "precision_gap": report["precision_gap"],
                      "per_sequence_recall": report["per_sequence_recall"]}, ensure_ascii=False, indent=2))
    return 0 if all(reconcile.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())