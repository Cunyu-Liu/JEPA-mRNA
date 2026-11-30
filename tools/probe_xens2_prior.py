#!/usr/bin/env python3
"""GPU memory probe + prior-weight override smoke test for xens2 (no training).

Loads the three frozen xens2 members on CUDA, reports allocated memory, and verifies
that prior_weight_override actually changes the decoded structure on a few VL0 seqs.
Refuses to run if CUDA is unavailable (no silent CPU fallback).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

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
CK = {
    "plana": W / "weights_20261013/ckpts/plana_giga_tr1c_s0_step20000.pt",
    "plana2": W / "weights_20261013/ckpts/plana_giga_tr1c_s1_step20000.pt",
    "r2d": D / "ckpts_1014/rinalmo_r2dtr1c_b4_s0_step20000.pt",
}


def main() -> int:
    if not torch.cuda.is_available():
        print("CUDA_UNAVAILABLE_ABORT")
        return 2
    device = "cuda"
    enc0, head0 = X.load_plana(str(CK["plana"]), device)
    enc1, head1 = X.load_plana(str(CK["plana2"]), device)
    model = X.load_r2d(str(CK["r2d"]), device)
    torch.cuda.synchronize()
    print("cuda_memory_allocated_GB=%.3f" % (torch.cuda.memory_allocated() / 1e9))
    print("cuda_memory_reserved_GB=%.3f" % (torch.cuda.memory_reserved() / 1e9))
    print("trained_prior_weight_plana0=%.4f" % float(head0.prior_weight.detach().cpu()))
    store = X.EmbeddingStore.from_dir(str(D / "embeddings/rinalmo-giga"), split="bprna_vl0")
    records = []
    with open(D / "ss_data/jsonl/bprna_vl0.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            records.append((str(r["seq"]).upper().replace("T", "U"),
                            [tuple(p) for p in r["pairs"]], r.get("name", "")))
    for seq, gt, name in records[:3]:
        if len(seq) > 1024 or store.get(seq) is None:
            continue
        emb = store.get(seq)
        mask = valid_pair_mask(seq)

        def mixed(w):
            s0 = X.plana_scores(enc0, head0, seq, device, prior_weight_override=w).cpu().numpy()
            s1 = X.plana_scores(enc1, head1, seq, device, prior_weight_override=w).cpu().numpy()
            s2 = X.r2d_scores(model, seq, emb, device, prior_weight_override=w).cpu().numpy()
            return 0.7 * (0.5 * s0 + 0.5 * s1) + 0.3 * s2

        m0, m1, m05 = mixed(0.0), mixed(1.0), mixed(0.5)
        valid = mask & np.isfinite(m0) & np.isfinite(m1) & np.isfinite(m05)
        affine_err = float(np.max(np.abs(m05[valid] - 0.5 * (m0[valid] + m1[valid])))) if valid.any() else float("nan")
        results = {}
        for w in (1.0, 2.0):
            s = m0 + w * (m1 - m0)
            s = np.where(mask, s, -np.inf)
            pred = [tuple(p) for p in nussinov_map(s, mask)]
            pm = PairLevelMetrics.from_pairs(pred, gt, L=len(seq), mask=mask)
            results[w] = (pm.f1, len(pred))
        print("seq=%s L=%d affine_err=%.2e w1.0_f1=%.4f_npred=%d w2.0_f1=%.4f_npred=%d changed=%s" % (
            name[:30], len(seq), affine_err, results[1.0][0], results[1.0][1],
            results[2.0][0], results[2.0][1], results[1.0] != results[2.0]))
    print("PROBE_DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())