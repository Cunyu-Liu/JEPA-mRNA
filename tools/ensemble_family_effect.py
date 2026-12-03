#!/usr/bin/env python3
"""Recompute panel scores from structures and estimate the equal-family ensemble effect."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

FAMILY_MAP = Path("/teams/HoulabData_1788502323/liucunyu/rinalmo_pretrain_audit/rfam14_9_exact_sequence_family_mapping.jsonl.gz")
REFERENCE = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    report = json.loads(args.report.read_text())["official_panel_heldout"]
    with gzip.open(report["pairs_path"], "rt") as f:
        predictions = json.load(f)
    with gzip.open(REFERENCE, "rt") as f:
        truth = {r["name"]: set(map(tuple, r["pairs"])) for r in map(json.loads, f)}
    with gzip.open(FAMILY_MAP, "rt") as f:
        families = {r["name"]: r["rfam_families"][0] for r in map(json.loads, f)
                    if r["dataset"] == "bprna_new" and r["status"] == "PASS_UNIQUE_EXACT_SEQUENCE_FAMILY"}
    result = {}
    f1s = {}
    for key, label in (("xens2_baseline", "baseline"), (report["selected_config"], "selected")):
        if truth.keys() != predictions[key].keys():
            raise ValueError("prediction IDs disagree with full reference")
        counts = np.zeros(3, dtype=np.int64)
        f1s[label] = {}
        for name, pairs in truth.items():
            predicted = set(map(tuple, predictions[key][name]))
            tp = len(pairs & predicted)
            counts += [tp, len(predicted) - tp, len(pairs) - tp]
            f1s[label][name] = 2 * tp / (len(pairs) + len(predicted)) if pairs or predicted else 1.
        tp, fp, fn = map(int, counts)
        macro = float(np.mean(list(f1s[label].values())))
        result[label] = {"tp": tp, "fp": fp, "fn": fn, "micro_f1": 2*tp/(2*tp+fp+fn), "macro_f1": macro}
        for metric, value in result[label].items():
            if not np.isclose(value, report[label][metric], rtol=0, atol=1e-12):
                raise ValueError(f"recomputed {label}.{metric} disagrees with published report")
    groups = defaultdict(list)
    for name in truth.keys() & families.keys():
        groups[families[name]].append(f1s["selected"][name] - f1s["baseline"][name])
    values = np.array([np.mean(groups[k]) for k in sorted(groups)])
    rng = np.random.default_rng(20261204)
    sample = np.empty(10000)
    for i in range(0, len(sample), 100):
        sample[i:i+100] = values[rng.integers(len(values), size=(100,len(values)))].mean(axis=1)
    result["equal_family"] = {"n_families": len(groups), "n_mapped": sum(map(len,groups.values())),
                              "n_unmapped": len(truth) - sum(map(len,groups.values())),
                              "macro_delta": float(values.mean()), "ci95": np.percentile(sample, [2.5,97.5]).tolist(),
                              "family_mapping": str(FAMILY_MAP), "bootstrap_seed": 20261204}
    result["scope"] = "Descriptive robustness analysis on the previously viewed panel, restricted to uniquely mapped Rfam families."
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["equal_family"]))


if __name__ == "__main__":
    main()
