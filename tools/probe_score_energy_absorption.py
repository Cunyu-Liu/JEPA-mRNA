#!/usr/bin/env python3
"""Positive absorption probe: does the deep head's pair score already encode BPfold energy?

H_absorb predicts that the trained nonlinear head's pair score reflects BPfold motif
energy (which the linear embedding readout lacks), so adding energy explicitly gives no
marginal structure gain. We compare, on the locked confirm families:

  s_emb  : E0 embedding-only full-rank linear readout pair score (no energy term)
  s_deep : E2 no_prior deep head raw pair score (pre-calibration, no physical prior)

For each score s we fit OLS  s ~ 1 + energy_outer + energy_inner + truth  and report the
energy coefficients and the partial R^2 of energy given truth (how much score variance
energy explains beyond the structure label). Pearson r(s, energy_dim) is also reported.
Absorption is supported when s_deep's energy partial R^2 substantially exceeds s_emb's.

Read-only: consumes the E0 result coefficients, the saved projection, and the E2 no_prior
checkpoint; writes a fresh JSON. CUDA required for the deep-head forward.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from family_motif_probe import BPfoldEnergyTable, TABLE, position_features
from family_embedding_motif_probe import load_rows, read_embeddings, read_json
from family_full_embedding_turner_probe import block_features
from train_family_resnet_prior_swap import build_models
from rnajepa.encoder import BASE_TO_INDEX, UNK_INDEX


def load_projection(path, embeddings):
    z = np.load(path)
    mean = torch.as_tensor(z["train_mean"], dtype=torch.float64)
    transform = torch.as_tensor(z["train_transform"], dtype=torch.float64)
    out = {}
    for seq, arr in embeddings.items():
        h = torch.as_tensor(arr, dtype=torch.float64)
        out[seq] = ((h - mean) @ transform).float().numpy()
    return out


def partial_r2_energy(scores, energy, truth):
    n = len(scores)
    X_full = np.column_stack([np.ones(n), energy, truth.astype(np.float64)])
    X_red = np.column_stack([np.ones(n), truth.astype(np.float64)])
    beta, *_ = np.linalg.lstsq(X_full, scores, rcond=None)
    rss_full = float(np.sum((scores - X_full @ beta) ** 2))
    beta_r, *_ = np.linalg.lstsq(X_red, scores, rcond=None)
    rss_red = float(np.sum((scores - X_red @ beta_r) ** 2))
    tss = float(np.sum((scores - scores.mean()) ** 2))
    return {"energy_outer_coef": float(beta[1]), "energy_inner_coef": float(beta[2]),
            "truth_coef": float(beta[3]),
            "partial_r2_energy_given_truth": (rss_red - rss_full) / rss_red if rss_red > 0 else 0.0,
            "full_r2": 1.0 - rss_full / tss if tss > 0 else 0.0}


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / denom) if denom > 0 else 0.0


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--e0-result", type=Path, required=True)
    ap.add_argument("--projection", type=Path, required=True)
    ap.add_argument("--confirmation", type=Path, required=True)
    ap.add_argument("--heads-dir", type=Path, required=True, help="E2 seed0 directory")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    with gzip.open(args.e0_result, "rt") as f:
        e0 = json.load(f)
    p_emb = np.array(e0["fit"]["embedding"]["coefs"], dtype=np.float64)
    hold = read_json(args.confirmation)
    rows = load_rows({"confirm": hold["hold"]})["confirm"]
    embeddings = read_embeddings(rows)
    projected = load_projection(args.projection, embeddings)
    table = BPfoldEnergyTable(TABLE)

    convergence = json.loads((args.heads_dir / "convergence.json").read_text())
    state = torch.load(args.heads_dir / "no_prior.pt", map_location="cpu", weights_only=False)
    if state["epoch"] != convergence["best_epoch"]["no_prior"]:
        raise ValueError("checkpoint epoch disagrees with convergence record")
    model = build_models(("no_prior",), "e2", None)["no_prior"].cuda().eval()
    model.load_state_dict(state["state_dict"])

    S_emb, S_deep, E, Y = [], [], [], []
    for r in rows:
        seq = r["seq"]
        L = len(seq)
        x = position_features(seq, r["source_row_index"], table)
        i, j = x["i"], x["j"]
        h = torch.as_tensor(projected[seq], dtype=torch.float32)
        hi = torch.as_tensor(i, dtype=torch.long)
        hj = torch.as_tensor(j, dtype=torch.long)
        base = block_features(h, hi, hj).double().numpy()
        group = x["group"]
        s_emb = p_emb[group] + base @ p_emb[36:]
        hh = torch.as_tensor(embeddings[seq], device="cuda", dtype=torch.float32).unsqueeze(0)
        ids = torch.tensor([[BASE_TO_INDEX.get(c, UNK_INDEX) for c in seq]], device="cuda")
        lens = torch.tensor([L], device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model.head(hh, ids, lengths=lens, calibrate=False, include_types=False).scores
        s_deep = raw[0].float().cpu().numpy()[i, j].astype(np.float64)
        truth = np.array([(int(a), int(b)) in r["truth"] for a, b in zip(i, j)], dtype=bool)
        S_emb.append(s_emb)
        S_deep.append(s_deep)
        E.append(x["aligned"].astype(np.float64))
        Y.append(truth)
    S_emb = np.concatenate(S_emb)
    S_deep = np.concatenate(S_deep)
    E = np.concatenate(E)
    Y = np.concatenate(Y)
    report = {
        "protocol": "positive_absorption_probe_score_energy_partial_r2",
        "n_pairs": int(len(Y)), "n_families": len(rows),
        "n_positive": int(Y.sum()),
        "heads_dir": str(args.heads_dir), "no_prior_epoch": state["epoch"],
        "s_emb": {**partial_r2_energy(S_emb, E, Y),
                  "pearson_outer": pearson(S_emb, E[:, 0]),
                  "pearson_inner": pearson(S_emb, E[:, 1])},
        "s_deep": {**partial_r2_energy(S_deep, E, Y),
                   "pearson_outer": pearson(S_deep, E[:, 0]),
                   "pearson_inner": pearson(S_deep, E[:, 1])},
        "gpu": torch.cuda.get_device_name(0),
    }
    report["absorption_supported"] = bool(
        report["s_deep"]["partial_r2_energy_given_truth"]
        > report["s_emb"]["partial_r2_energy_given_truth"] + 0.02)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()