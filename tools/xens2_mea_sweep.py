#!/usr/bin/env python3
"""xens2 ensemble + MEA decoder sweep on official bpRNA-new 5388 (vs nussinov baseline).

xens2 currently decodes with nussinov_map (low recall). MEA decode of the inside-outside
marginals can raise recall. Select MEA gamma on VL0 dev, then held-out eval on the official
panel against the nussinov baseline with paired CI. CUDA required; no CPU fallback.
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
from rnajepa.harness import nussinov_map, valid_pair_mask, inside_outside  # noqa: E402
from eval.ss.metrics import PairLevelMetrics  # noqa: E402
pd_spec = importlib.util.spec_from_file_location("pair_decode_common", REPO / "tools/pair_decode_common.py")
PD = importlib.util.module_from_spec(pd_spec)
pd_spec.loader.exec_module(PD)

D = Path("/root/rna_jepa_data")
W = Path("/teams/HoulabData_1788502323/liucunyu/rna_jev_data")
OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
CK = {"plana": W / "weights_20261013/ckpts/plana_giga_tr1c_s0_step20000.pt",
      "plana2": W / "weights_20261013/ckpts/plana_giga_tr1c_s1_step20000.pt",
      "r2d": D / "ckpts_1014/rinalmo_r2dtr1c_b4_s0_step20000.pt"}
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


def ensemble_scores(enc0, head0, enc1, head1, model, store, seq, device):
    emb = store.get(seq)
    s0 = X.plana_scores(enc0, head0, seq, device).cpu().numpy()
    s1 = X.plana_scores(enc1, head1, seq, device).cpu().numpy()
    s2 = X.r2d_scores(model, seq, emb, device).cpu().numpy()
    return 0.7 * (0.5 * s0 + 0.5 * s1) + 0.3 * s2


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
    ap.add_argument("--gammas", default="1,2,4,6,8,10,16")
    ap.add_argument("--phase", choices=["select", "eval", "both"], default="both")
    ap.add_argument("--selected-gamma", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE_ABORT"); return 2
    device = "cuda"
    gammas = [float(g) for g in args.gammas.split(",")]
    enc0, head0 = X.load_plana(str(CK["plana"]), device)
    enc1, head1 = X.load_plana(str(CK["plana2"]), device)
    model = X.load_r2d(str(CK["r2d"]), device)
    print("cuda_mem_GB=%.2f" % (torch.cuda.memory_allocated() / 1e9), flush=True)
    report = {"schema_version": 1, "device": "cuda", "gpu_name": torch.cuda.get_device_name(0),
              "protocol": "select_MEA_gamma_on_VL0_then_heldout_official_panel"}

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
        accums = {g: Accum() for g in gammas}
        nus = Accum()
        t0 = time.time(); n = 0
        for seq, gt, name in vl0:
            if len(seq) > 1024 or store.get(seq) is None:
                continue
            mask = valid_pair_mask(seq)
            s = ensemble_scores(enc0, head0, enc1, head1, model, store, seq, device)
            s = np.where(mask, s, -np.inf)
            _, p_hat = inside_outside(s, mask)
            for g in gammas:
                accums[g].add(seq, gt, PD.decode_mea(p_hat, mask, g), mask, name)
            nus.add(seq, gt, nussinov_map(s, mask), mask, name)
            n += 1
            if n % 50 == 0:
                print(f"[VL0] {n} ({n/(time.time()-t0):.1f} seq/s)", flush=True)
        curve = {str(g): accums[g].summary() for g in gammas}
        best = max(gammas, key=lambda g: curve[str(g)]["micro_f1"])
        report["vl0_selection"] = {"gammas": gammas, "curve": curve,
                                   "nussinov_baseline": nus.summary(),
                                   "selected_gamma": best, "selected_micro_f1": curve[str(best)]["micro_f1"]}
        print("VL0_SELECTED_GAMMA=%.1f F1=%.4f (nussinov %.4f)" % (best, curve[str(best)]["micro_f1"], nus.summary()["micro_f1"]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        selected = best
    else:
        selected = args.selected_gamma if args.selected_gamma is not None else 6.0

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
        mea = Accum(); nus = Accum()
        t0 = time.time(); n = 0
        for seq, gt, name in records:
            if len(seq) > 1024 or store.get(seq) is None:
                continue
            mask = valid_pair_mask(seq)
            s = ensemble_scores(enc0, head0, enc1, head1, model, store, seq, device)
            s = np.where(mask, s, -np.inf)
            _, p_hat = inside_outside(s, mask)
            mea.add(seq, gt, PD.decode_mea(p_hat, mask, selected), mask, name)
            nus.add(seq, gt, nussinov_map(s, mask), mask, name)
            n += 1
            if n % 500 == 0:
                print(f"[PANEL] {n} ({n/(time.time()-t0):.1f} seq/s)", flush=True)
        report["official_panel_heldout"] = {
            "n_sequences": n, "selected_gamma": selected,
            "mea": mea.summary(), "nussinov": nus.summary(),
            "micro_f1_delta_mea_minus_nussinov": mea.summary()["micro_f1"] - nus.summary()["micro_f1"],
            "paired_macro_f1_ci": paired_ci(mea, nus)}
        print("PANEL MEA(g=%.1f) F1=%.4f vs nussinov F1=%.4f delta=%.4f" % (
            selected, mea.summary()["micro_f1"], nus.summary()["micro_f1"],
            mea.summary()["micro_f1"] - nus.summary()["micro_f1"]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print("MEA_SWEEP_DONE ->", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())