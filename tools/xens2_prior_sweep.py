#!/usr/bin/env python3
"""Zero-training Turner-prior-weight sweep for xens2 with a clean selection protocol.

Phase 1 selects the prior weight on bpRNA VL0 (196 dev seqs, project labels) by micro-F1.
Phase 2 freezes that weight and evaluates it on the official-reference bpRNA-new 5388 panel
(official labels) against the trained-weight baseline, with a paired sequence bootstrap CI.
The prior weight enters affinely (s_w = (base + w*prior)/T), so each sequence needs only the
w=0 and w=1 mixed scores; any weight is then exact interpolation. CUDA required; no CPU fallback.
Descriptive mechanism audit + held-out comparison; not model selection on the external panel.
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

D = Path("/root/rna_jepa_data")
W = Path("/teams/HoulabData_1788502323/liucunyu/rna_jev_data")
OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
CK = {"plana": W / "weights_20261013/ckpts/plana_giga_tr1c_s0_step20000.pt",
      "plana2": W / "weights_20261013/ckpts/plana_giga_tr1c_s1_step20000.pt",
      "r2d": D / "ckpts_1014/rinalmo_r2dtr1c_b4_s0_step20000.pt"}
CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}
BASELINE_WEIGHT = 0.7017


def chemistry(seq, i, j):
    p = seq[i] + seq[j]
    return "canonical" if p in CANONICAL else "wobble" if p in WOBBLE else "noncanonical"


def span_bucket(s):
    return "le3" if s <= 3 else "4_15" if s <= 15 else "16_31" if s <= 31 else "32_63" if s <= 63 else "64_127" if s <= 127 else "ge128"


class Accum:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.per_seq_f1 = []
        self.strata = {}

    def cell(self, key, val):
        return self.strata.setdefault(key, {}).setdefault(val, {"n_truth": 0, "tp": 0})

    def add(self, seq, gt, pred, mask, name):
        gt = set(gt); pred = set(pred)
        pm = PairLevelMetrics.from_pairs(sorted(pred), sorted(gt), L=len(seq), mask=mask)
        self.tp += pm.tp; self.fp += pm.fp; self.fn += pm.fn
        self.per_seq_f1.append((name, pm.f1))
        for (i, j) in gt:
            hit = (i, j) in pred
            iso = (i + 1, j - 1) not in gt
            for key, val in (("stacking", "isolated" if iso else "stacked"),
                             ("chemistry", chemistry(seq, i, j)), ("span", span_bucket(j - i))):
                c = self.cell(key, val); c["n_truth"] += 1; c["tp"] += int(hit)

    def summary(self):
        pr = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        rc = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        macro = float(np.mean([f for _, f in self.per_seq_f1])) if self.per_seq_f1 else 0.0
        strata = {}
        for key, vals in self.strata.items():
            strata[key] = {v: {"n_truth": c["n_truth"], "recall": c["tp"] / c["n_truth"] if c["n_truth"] else 0.0}
                           for v, c in vals.items()}
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "micro_precision": pr,
                "micro_recall": rc, "micro_f1": f1, "macro_f1": macro,
                "n_sequences": len(self.per_seq_f1), "strata": strata}


def mixed_scores(enc0, head0, enc1, head1, model, store, seq, device):
    emb = store.get(seq)
    s0_0 = X.plana_scores(enc0, head0, seq, device, prior_weight_override=0.0).cpu().numpy()
    s0_1 = X.plana_scores(enc0, head0, seq, device, prior_weight_override=1.0).cpu().numpy()
    s1_0 = X.plana_scores(enc1, head1, seq, device, prior_weight_override=0.0).cpu().numpy()
    s1_1 = X.plana_scores(enc1, head1, seq, device, prior_weight_override=1.0).cpu().numpy()
    s2_0 = X.r2d_scores(model, seq, emb, device, prior_weight_override=0.0).cpu().numpy()
    s2_1 = X.r2d_scores(model, seq, emb, device, prior_weight_override=1.0).cpu().numpy()
    m0 = 0.7 * (0.5 * s0_0 + 0.5 * s1_0) + 0.3 * s2_0
    m1 = 0.7 * (0.5 * s0_1 + 0.5 * s1_1) + 0.3 * s2_1
    return m0, m1


def decode_weight(m0, m1, w, mask):
    s = m0 + w * (m1 - m0)
    s = np.where(mask, s, -np.inf)
    return [tuple(p) for p in nussinov_map(s, mask)]


def run_phase(records, store, weights, enc0, head0, enc1, head1, model, device, label):
    accums = {w: Accum() for w in weights}
    t0 = time.time()
    n = 0
    for seq, gt, name in records:
        if len(seq) > 1024 or store.get(seq) is None:
            continue
        mask = valid_pair_mask(seq)
        m0, m1 = mixed_scores(enc0, head0, enc1, head1, model, store, seq, device)
        for w in weights:
            pred = decode_weight(m0, m1, w, mask)
            accums[w].add(seq, gt, pred, mask, name)
        n += 1
        if n % 200 == 0:
            print(f"[{label}] {n} ({n/(time.time()-t0):.1f} seq/s)", flush=True)
    return {w: accums[w].summary() for w in weights}, accums


def paired_ci(acc_a, acc_b, seed=20261127, n_boot=10000):
    fa = dict(acc_a.per_seq_f1); fb = dict(acc_b.per_seq_f1)
    names = sorted(set(fa) & set(fb))
    delta = np.array([fa[n] - fb[n] for n in names])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(names), size=(n_boot, len(names)))
    boots = delta[idx].mean(axis=1)
    return {"n_paired": len(names), "mean_delta": float(delta.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", default="0,0.35,0.7017,1.0,1.5,2.0,3.0,4.0")
    ap.add_argument("--phase", choices=["select", "eval", "both"], default="both")
    ap.add_argument("--selected-weight", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE_ABORT"); return 2
    device = "cuda"
    weights = [float(w) for w in args.weights.split(",")]
    enc0, head0 = X.load_plana(str(CK["plana"]), device)
    enc1, head1 = X.load_plana(str(CK["plana2"]), device)
    model = X.load_r2d(str(CK["r2d"]), device)
    trained_pw = float(head0.prior_weight.detach().cpu())
    print("cuda_mem_GB=%.2f trained_prior_weight=%.4f" % (torch.cuda.memory_allocated()/1e9, trained_pw), flush=True)
    report = {"schema_version": 1, "trained_prior_weight": trained_pw,
              "baseline_weight": BASELINE_WEIGHT, "device": "cuda",
              "gpu_name": torch.cuda.get_device_name(0),
              "protocol": "select_on_VL0_project_labels_then_heldout_official_panel"}

    if args.phase in ("select", "both"):
        vl0 = []
        with open(D / "ss_data/jsonl/bprna_vl0.jsonl") as fh:
            for line in fh:
                r = json.loads(line)
                vl0.append((str(r["seq"]).upper().replace("T", "U"),
                            [tuple(p) for p in r["pairs"]], r.get("name", "")))
        if args.limit:
            vl0 = vl0[:args.limit]
        store = X.EmbeddingStore.from_dir(str(D / "embeddings/rinalmo-giga"), split="bprna_vl0")
        sel, _ = run_phase(vl0, store, weights, enc0, head0, enc1, head1, model, device, "VL0")
        best = max(weights, key=lambda w: sel[w]["micro_f1"])
        report["vl0_selection"] = {"weights": weights,
                                   "curve": {str(w): sel[w] for w in weights},
                                   "selected_weight": best,
                                   "selected_micro_f1": sel[best]["micro_f1"]}
        print("VL0_SELECTED_WEIGHT=%.4f micro_f1=%.4f" % (best, sel[best]["micro_f1"]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        selected = best
    else:
        selected = args.selected_weight if args.selected_weight is not None else BASELINE_WEIGHT

    if args.phase in ("eval", "both"):
        official = {}
        with gzip.open(OFFICIAL, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                official[r["name"]] = (str(r["seq"]).upper().replace("T", "U"),
                                       [tuple(p) for p in r["pairs"]])
        records = [(seq, gt, name) for name, (seq, gt) in official.items()]
        if args.limit:
            records = records[:args.limit]
        store = X.EmbeddingStore.from_dir(str(D / "embeddings/rinalmo-giga"), split="bprna_new")
        eval_weights = sorted({selected, BASELINE_WEIGHT})
        ev, accums = run_phase(records, store, eval_weights, enc0, head0, enc1, head1, model, device, "PANEL")
        report["official_panel_heldout"] = {
            "n_sequences": len(records), "selected_weight": selected,
            "baseline_weight": BASELINE_WEIGHT,
            "selected": ev[selected], "baseline": ev[BASELINE_WEIGHT],
            "micro_f1_delta_selected_minus_baseline": ev[selected]["micro_f1"] - ev[BASELINE_WEIGHT]["micro_f1"],
            "paired_macro_f1_ci": paired_ci(accums[selected], accums[BASELINE_WEIGHT])}
        print("PANEL selected_w=%.4f F1=%.4f baseline_w=%.4f F1=%.4f delta=%.4f" % (
            selected, ev[selected]["micro_f1"], BASELINE_WEIGHT, ev[BASELINE_WEIGHT]["micro_f1"],
            ev[selected]["micro_f1"] - ev[BASELINE_WEIGHT]["micro_f1"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print("SWEEP_DONE ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())