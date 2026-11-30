#!/usr/bin/env python3
"""Evaluate a single plana checkpoint on the official bpRNA-new 5388 panel (official labels).

Isolates the training-label effect: run tr0-trained vs tr1c-trained plana on the same official
panel. CUDA required; no CPU fallback. Descriptive comparison, not model selection on test.
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path("/home/rna_jev_xens2_dualview_round56")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
spec = importlib.util.spec_from_file_location("xens2_eval", REPO / "tools/xens2_eval.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
from rnajepa.harness import nussinov_map, valid_pair_mask  # noqa: E402
from eval.ss.metrics import PairLevelMetrics  # noqa: E402

OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}


def chemistry(seq, i, j):
    p = seq[i] + seq[j]
    return "canonical" if p in CANONICAL else "wobble" if p in WOBBLE else "noncanonical"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE_ABORT"); return 2
    device = "cuda"
    enc, head = X.load_plana(str(args.checkpoint), device)
    pw = float(head.prior_weight.detach().cpu())
    records = []
    with gzip.open(OFFICIAL, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            records.append((str(r["seq"]).upper().replace("T", "U"),
                            [tuple(p) for p in r["pairs"]], r["name"]))
    if args.limit:
        records = records[:args.limit]
    tp = fp = fn = 0
    per_seq = []
    strata = {}
    t0 = time.time()
    n = 0
    for seq, gt, name in records:
        if len(seq) > 1024:
            continue
        s = X.plana_scores(enc, head, seq, device).cpu().numpy()
        mask = valid_pair_mask(seq)
        s = np.where(mask, s, -np.inf)
        pred = [tuple(p) for p in nussinov_map(s, mask)]
        gtset = set(gt); predset = set(pred)
        pm = PairLevelMetrics.from_pairs(pred, gt, L=len(seq), mask=mask)
        tp += pm.tp; fp += pm.fp; fn += pm.fn
        per_seq.append((name, pm.f1))
        for (i, j) in gtset:
            hit = (i, j) in predset
            iso = (i + 1, j - 1) not in gtset
            for key, val in (("stacking", "isolated" if iso else "stacked"),
                             ("chemistry", chemistry(seq, i, j))):
                c = strata.setdefault(key, {}).setdefault(val, {"n_truth": 0, "tp": 0})
                c["n_truth"] += 1; c["tp"] += int(hit)
        n += 1
        if n % 500 == 0:
            print(f"[{args.label}] {n} ({n/(time.time()-t0):.1f} seq/s)", flush=True)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
    macro = float(np.mean([f for _, f in per_seq])) if per_seq else 0.0
    strat = {k: {v: {"n_truth": c["n_truth"], "recall": c["tp"] / c["n_truth"] if c["n_truth"] else 0.0}
                 for v, c in vals.items()} for k, vals in strata.items()}
    report = {"label": args.label, "checkpoint": str(args.checkpoint), "trained_prior_weight": pw,
              "device": "cuda", "gpu_name": torch.cuda.get_device_name(0),
              "n_sequences": n, "tp": tp, "fp": fp, "fn": fn,
              "micro_precision": pr, "micro_recall": rc, "micro_f1": f1, "macro_f1": macro,
              "strata": strat, "per_sequence_f1": dict(per_seq),
              "scope": {"model_selection": False, "official_labels": True}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"[{args.label}] microF1={f1:.4f} P={pr:.4f} R={rc:.4f} iso={strat['stacking']['isolated']['recall']:.4f} "
          f"wob={strat['chemistry']['wobble']['recall']:.4f} n={n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())