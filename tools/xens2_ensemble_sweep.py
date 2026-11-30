#!/usr/bin/env python3
"""xens2 ensemble-expansion experiment: more plana/r2d seeds, select config on VL0, held-out official.

xens2 uses plana s0+s1 + r2d s0. Additional trained seeds exist (plana s2/s3, r2d s1/s2).
Averaging more seeds may raise F1. Select the ensemble configuration on VL0 dev, then evaluate
the selected config on the official bpRNA-new 5388 panel vs the xens2 baseline with paired CI.
CUDA required; no CPU fallback. Descriptive comparison, not test-set model selection.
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
PLANA = {s: W / f"weights_20261013/ckpts/plana_giga_tr1c_{s}_step20000.pt" for s in ("s0", "s1", "s2", "s3")}
R2D = {s: D / f"ckpts_1014/rinalmo_r2dtr1c_b4_{s}_step20000.pt" for s in ("s0", "s1", "s2")}
CANONICAL = {"AU", "UA", "GC", "CG"}
WOBBLE = {"GU", "UG"}


def chemistry(seq, i, j):
    p = seq[i] + seq[j]
    return "canonical" if p in CANONICAL else "wobble" if p in WOBBLE else "noncanonical"


class Accum:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.per_seq = []
        self.strata = {}

    def add(self, seq, gt, pred, mask, name):
        gt = set(gt); pred = set(pred)
        pm = PairLevelMetrics.from_pairs(sorted(pred), sorted(gt), L=len(seq), mask=mask)
        self.tp += pm.tp; self.fp += pm.fp; self.fn += pm.fn
        self.per_seq.append((name, pm.f1))
        for (i, j) in gt:
            hit = (i, j) in pred
            iso = (i + 1, j - 1) not in gt
            for key, val in (("stacking", "isolated" if iso else "stacked"),
                             ("chemistry", chemistry(seq, i, j))):
                c = self.strata.setdefault(key, {}).setdefault(val, {"n_truth": 0, "tp": 0})
                c["n_truth"] += 1; c["tp"] += int(hit)

    def summary(self):
        pr = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        rc = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        macro = float(np.mean([f for _, f in self.per_seq])) if self.per_seq else 0.0
        strat = {k: {v: {"n_truth": c["n_truth"], "recall": c["tp"] / c["n_truth"] if c["n_truth"] else 0.0}
                     for v, c in vals.items()} for k, vals in self.strata.items()}
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn, "micro_precision": pr,
                "micro_recall": rc, "micro_f1": f1, "macro_f1": macro,
                "n_sequences": len(self.per_seq), "strata": strat}


def paired_ci(a, b, seed=20261127, n_boot=10000):
    fa = dict(a.per_seq); fb = dict(b.per_seq)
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
    ap.add_argument("--phase", choices=["select", "eval", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE_ABORT"); return 2
    device = "cuda"
    # Load all four plana seeds + three r2d seeds once.
    plana = {s: X.load_plana(str(p), device) for s, p in PLANA.items()}
    r2d = {s: X.load_r2d(str(p), device) for s, p in R2D.items()}
    print("cuda_mem_GB=%.2f" % (torch.cuda.memory_allocated() / 1e9), flush=True)

    # Configurations: (plana_seeds, r2d_seeds, w_plana). Baseline = xens2 (s0+s1, r2d s0, w0.7).
    configs = {
        "xens2_baseline": (["s0", "s1"], ["s0"], 0.7),
        "plana4_r2d1_w07": (["s0", "s1", "s2", "s3"], ["s0"], 0.7),
        "plana4_r2d3_w07": (["s0", "s1", "s2", "s3"], ["s0", "s1", "s2"], 0.7),
        "plana4_r2d3_w05": (["s0", "s1", "s2", "s3"], ["s0", "s1", "s2"], 0.5),
        "plana2_r2d3_w07": (["s0", "s1"], ["s0", "s1", "s2"], 0.7),
    }

    def scores_for(cfg, seq, store):
        ps, rs, w = cfg
        emb = store.get(seq)
        sp = np.mean([X.plana_scores(plana[s][0], plana[s][1], seq, device).cpu().numpy() for s in ps], axis=0)
        sr = np.mean([X.r2d_scores(r2d[s], seq, emb, device).cpu().numpy() for s in rs], axis=0)
        return w * sp + (1 - w) * sr

    def run(records, store, label):
        accums = {k: Accum() for k in configs}
        t0 = time.time(); n = 0
        for seq, gt, name in records:
            if len(seq) > 1024 or store.get(seq) is None:
                continue
            mask = valid_pair_mask(seq)
            for k, cfg in configs.items():
                s = scores_for(cfg, seq, store)
                s = np.where(mask, s, -np.inf)
                accums[k].add(seq, gt, nussinov_map(s, mask), mask, name)
            n += 1
            if n % 200 == 0:
                print(f"[{label}] {n} ({n/(time.time()-t0):.1f} seq/s)", flush=True)
        return {k: accums[k].summary() for k in configs}, accums

    report = {"schema_version": 1, "device": "cuda", "gpu_name": torch.cuda.get_device_name(0),
              "protocol": "select_ensemble_config_on_VL0_then_heldout_official_panel",
              "configs": {k: {"plana": v[0], "r2d": v[1], "w_plana": v[2]} for k, v in configs.items()}}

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
        sel, _ = run(vl0, store, "VL0")
        best = max(configs, key=lambda k: sel[k]["micro_f1"])
        report["vl0_selection"] = {"curve": sel, "selected_config": best,
                                   "selected_micro_f1": sel[best]["micro_f1"],
                                   "baseline_micro_f1": sel["xens2_baseline"]["micro_f1"]}
        print("VL0_SELECTED=%s F1=%.4f (baseline %.4f)" % (best, sel[best]["micro_f1"], sel["xens2_baseline"]["micro_f1"]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        selected = best
    else:
        selected = "plana4_r2d3_w07"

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
        # Evaluate only selected + baseline to limit compute.
        eval_cfgs = {k: configs[k] for k in {selected, "xens2_baseline"}}
        accums = {k: Accum() for k in eval_cfgs}
        t0 = time.time(); n = 0
        for seq, gt, name in records:
            if len(seq) > 1024 or store.get(seq) is None:
                continue
            mask = valid_pair_mask(seq)
            for k, cfg in eval_cfgs.items():
                s = scores_for(cfg, seq, store)
                s = np.where(mask, s, -np.inf)
                accums[k].add(seq, gt, nussinov_map(s, mask), mask, name)
            n += 1
            if n % 500 == 0:
                print(f"[PANEL] {n} ({n/(time.time()-t0):.1f} seq/s)", flush=True)
        ev = {k: accums[k].summary() for k in eval_cfgs}
        report["official_panel_heldout"] = {
            "n_sequences": n, "selected_config": selected,
            "selected": ev[selected], "baseline": ev["xens2_baseline"],
            "micro_f1_delta": ev[selected]["micro_f1"] - ev["xens2_baseline"]["micro_f1"],
            "paired_macro_f1_ci": paired_ci(accums[selected], accums["xens2_baseline"])}
        print("PANEL %s F1=%.4f vs baseline %.4f delta=%.4f" % (
            selected, ev[selected]["micro_f1"], ev["xens2_baseline"]["micro_f1"],
            ev[selected]["micro_f1"] - ev["xens2_baseline"]["micro_f1"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print("ENSEMBLE_SWEEP_DONE ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())