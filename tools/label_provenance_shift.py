#!/usr/bin/env python3
"""Rescore frozen bpRNA-new predictions against two aligned label sources.

The official BPSEQ reference and the historical BPfold-derived labels refer to
the same RNA sequences. Their shared and source-specific pairs distinguish
reference disagreement from misses on pairs both annotations contain.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

PROJECT = Path("/root/rna_jepa_data/ss_data/jsonl/bprna_new.jsonl")
OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
PREDS = {
    "xens2": Path("/root/rna_jepa_data/eval_decision/xens2_board_4090/bprna_new.json"),
    "bpfold_replay": Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/eval_decision/round39_clean_benchmark/bpfold/raw/bprna_new.json"),
}
CANONICAL = {"AU", "UA", "CG", "GC", "GU", "UG"}


def load_labels(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    result = {r["name"]: (r["seq"].upper().replace("T", "U"), {tuple(p) for p in r["pairs"]}) for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"duplicate sequence names in {path}")
    return result


def load_pred(path, names):
    rows = json.loads(path.read_text())["per_sequence"]
    result = {r["name"]: {tuple(p) for p in r["pred_pairs"]} for r in rows}
    if len(rows) != len(result) or result.keys() != names:
        raise ValueError(f"prediction IDs do not match the complete panel: {path}")
    return result


def attainable(seq, pairs):
    """Maximum number of reference pairs in a legal nested matching.

    If legal reference pairs are already nested, they can all be returned.
    For crossing pairs, use the exact interval recurrence on their ordered
    endpoints. No positive score is possible for an edge outside the reference.
    """
    legal = sorted((i, j) for i, j in pairs if j - i > 3 and seq[i] + seq[j] in CANONICAL)
    points = sorted({p for edge in legal for p in edge})
    if len(points) != 2 * len(legal):
        raise ValueError("BPSEQ reference contains multiple partners for one base")
    ends = []
    for i, j in legal:
        while ends and ends[-1] < i:
            ends.pop()
        if ends and j > ends[-1]:
            break
        ends.append(j)
    else:
        return len(legal)
    index = {p: k for k, p in enumerate(points)}
    ending = {index[j]: index[i] for i, j in legal}
    n = len(points)
    dp = [[0] * n for _ in points]
    for j in range(1, n):
        k = ending.get(j, -1)
        for i in range(j - 1, -1, -1):
            best = dp[i][j - 1]
            if i <= k:
                left = dp[i][k - 1] if i < k else 0
                inside = dp[k + 1][j - 1] if k + 1 < j else 0
                best = max(best, 1 + left + inside)
            dp[i][j] = best
    return dp[0][-1]


def pooled(tp, n_pred, n_truth):
    return {"micro_f1": 2 * tp / (n_pred + n_truth), "micro_precision": tp / n_pred,
            "micro_recall": tp / n_truth, "tp": tp, "fp": n_pred - tp, "fn": n_truth - tp}


def audit(project, official, predictions):
    if project.keys() != official.keys():
        raise ValueError("label IDs differ")
    cells = {k: Counter({"n_pairs": 0, **{m: 0 for m in predictions}}) for k in ("shared", "official_only", "project_only")}
    predicted = Counter()
    n_identical = ceiling = constrained_records = total_official = 0
    for name, (seq, ref) in official.items():
        old_seq, old = project[name]
        if old_seq != seq:
            raise ValueError(f"same ID with different sequence: {name}")
        n_identical += int(ref == old)
        max_hits = attainable(seq, ref)
        ceiling += max_hits
        constrained_records += int(max_hits < len(ref))
        total_official += len(ref)
        groups = {"shared": ref & old, "official_only": ref - old, "project_only": old - ref}
        for group, truth in groups.items():
            cell = cells[group]
            cell["n_pairs"] += len(truth)
            for method, pred in predictions.items():
                cell[method] += len(truth & pred[name])
        for method, pred in predictions.items():
            predicted[method] += len(pred[name])
    systems = {}
    for method, count in predicted.items():
        by_ref = {}
        for category, which in (("project_labels", "project_only"), ("official_labels", "official_only")):
            tp = cells["shared"][method] + cells[which][method]
            denom = cells["shared"]["n_pairs"] + cells[which]["n_pairs"]
            by_ref[category] = pooled(tp, count, denom)
        systems[method] = {"path": str(PREDS[method]), **by_ref, "official_minus_project_f1":
                           by_ref["official_labels"]["micro_f1"] - by_ref["project_labels"]["micro_f1"]}
    return {"n_sequences": len(official), "identical_pair_set_project_vs_official": n_identical,
            "identical_fraction": n_identical / len(official), "systems": systems,
            "label_partition": {k: dict(v) for k, v in cells.items()},
            "nested_reference_ceiling": {"total_reference_pairs": total_official, "max_attainable_tp": ceiling,
                "sequences_losing_at_least_one_pair": constrained_records, "min_unavoidable_fn": total_official - ceiling,
                "max_micro_recall": ceiling / total_official, "max_micro_f1": 2 * ceiling / (ceiling + total_official)}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    project = load_labels(PROJECT)
    official = load_labels(OFFICIAL)
    if len(official) != 5388:
        raise ValueError("incomplete bpRNA-new intersection")
    predictions = {m: load_pred(path, official.keys()) for m, path in PREDS.items()}
    report = {"schema_version": 2, "status": "DESCRIPTIVE_LABEL_PROVENANCE_SHIFT_NOT_MODEL_SELECTION",
              "sources": {"project_labels": str(PROJECT), "official_reference": str(OFFICIAL)},
              **audit(project, official, predictions),
              "interpretation": "Changing only the reference changes measured scores. The pair partition measures "
                                "remaining differences under both references. It cannot identify a training mechanism.",
              "scope": {"model_selection": False, "training": False, "gpu_used": False}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("n_sequences", "label_partition", "nested_reference_ceiling")}, indent=2))


if __name__ == "__main__":
    main()
