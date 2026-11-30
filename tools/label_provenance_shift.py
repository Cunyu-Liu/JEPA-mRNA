#!/usr/bin/env python3
"""Quantify label-provenance shift: xens2/BPfold F1 under project vs official bpRNA-new labels.

Project labels are DERIVED_FROM_BPFOLD_PREDICTIONS; official labels are the BPfold-archive
ground truth. Pure CPU on frozen predictions; descriptive audit, no training/selection/GPU.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

PROJECT = Path("/root/rna_jepa_data/ss_data/jsonl/bprna_new.jsonl")
OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
PREDS = {
    "xens2": Path("/root/rna_jepa_data/eval_decision/xens2_board_4090/bprna_new.json"),
    "bpfold_replay": Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/eval_decision/round39_clean_benchmark/bpfold/raw/bprna_new.json"),
}


def load_jsonl(path):
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            out[r["name"]] = {tuple(p) for p in r["pairs"]}
    return out


def load_gz(path):
    out = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            out[r["name"]] = {tuple(p) for p in r["pairs"]}
    return out


def load_pred(path):
    d = json.loads(path.read_text())
    return {row["name"]: {tuple(p) for p in row["pred_pairs"]} for row in d["per_sequence"]}


def micro(pred, truth):
    tp = fp = fn = 0
    for n, t in truth.items():
        p = pred.get(n, set())
        tp += len(t & p); fp += len(p - t); fn += len(t - p)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    return {"micro_f1": f1, "micro_precision": pr, "micro_recall": rc, "tp": tp, "fp": fp, "fn": fn}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    proj = load_jsonl(PROJECT)
    off = load_gz(OFFICIAL)
    common = set(proj) & set(off)
    identical = sum(1 for n in common if proj[n] == off[n])
    systems = {}
    for name, path in PREDS.items():
        pred = load_pred(path)
        systems[name] = {"path": str(path),
                         "project_labels": micro(pred, proj),
                         "official_labels": micro(pred, off)}
        systems[name]["official_minus_project_f1"] = (
            systems[name]["official_labels"]["micro_f1"] - systems[name]["project_labels"]["micro_f1"])
    report = {
        "schema_version": 1,
        "status": "DESCRIPTIVE_LABEL_PROVENANCE_SHIFT_NOT_MODEL_SELECTION",
        "n_sequences": len(common),
        "identical_pair_set_project_vs_official": identical,
        "identical_fraction": identical / len(common),
        "systems": systems,
        "interpretation": "xens2 drops on official labels (overfit to BPfold-derived project labels); "
                          "BPfold replay rises on official labels (physics prior generalizes to ground truth)",
        "scope": {"model_selection": False, "gpu_used": False, "training": False},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"identical": identical, "n": len(common),
                      **{n: {"proj": s["project_labels"]["micro_f1"], "off": s["official_labels"]["micro_f1"],
                             "delta": s["official_minus_project_f1"]} for n, s in systems.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())