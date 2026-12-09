#!/usr/bin/env python3
"""Matched-panel probe-capacity gradient for the BPfold energy complementarity effect.

Capacity-driven redundancy predicts that the measured feature complementarity shrinks as
the readout capacity grows. We assemble three capacity levels on the SAME 192 development
families (the probe dev split):

  16-dim truncated linear readout   (family_motif_probe_20261204/embedding.json.gz)
  1280-dim full-rank linear readout (full_embedding_motif_probe_20261204/result.json.gz)
  deep ResNet decision head         (E1 no-prior head, development_pairs restricted to dev192)

The deep-head per-family F1 is recomputed on the dev192 subset and bootstrapped with the
probe convention (seed 20261204, 10000 paired family resamples) so all three levels share
the same panel and interval method. Read-only; writes a fresh JSON and an optional figure.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

SEED = 20261204
BOOTSTRAP = 10000


def load(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def paired(candidate, control):
    keys = sorted(candidate)
    diff = np.array([candidate[k] - control[k] for k in keys])
    rng = np.random.default_rng(SEED)
    boots = diff[rng.integers(len(diff), size=(BOOTSTRAP, len(diff)))].mean(axis=1)
    return {"delta_macro": float(diff.mean()),
            "ci95": np.percentile(boots, [2.5, 97.5]).tolist(), "n_families": len(keys)}


def family_means(per_seq, families):
    groups = defaultdict(list)
    for d in per_seq.values():
        if d["family"] in families:
            groups[d["family"]].append(d["f1"])
    return {k: float(np.mean(v)) for k, v in groups.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()
    root = args.data_root
    probe = load(root / "family_motif_probe_20261204/probe.json.gz")
    dev_families = set(probe["dev"])
    trunc = load(root / "family_motif_probe_20261204/embedding.json.gz")
    full = load(root / "full_embedding_motif_probe_20261204/result.json.gz")
    deep = load(root / "utilization_mechanism_20261209/e1_seed0/development_pairs.json.gz")

    deep_means = {arm: family_means(deep[arm], dev_families) for arm in ("no_energy", "aligned", "shuffled")}
    levels = [
        {"capacity": "16-dim truncated linear", "components": 16,
         "aligned_minus_embedding": trunc["dev"]["paired"]["embedding"],
         "aligned_minus_shuffled": trunc["dev"]["paired"]["shuffled"],
         "source": "family_motif_probe_20261204/embedding.json.gz"},
        {"capacity": "1280-dim full-rank linear", "components": 1280,
         "aligned_minus_embedding": full["dev"]["paired"]["embedding"],
         "aligned_minus_shuffled": full["dev"]["paired"]["shuffled"],
         "source": "full_embedding_motif_probe_20261204/result.json.gz"},
        {"capacity": "deep ResNet head (no prior)", "components": None,
         "aligned_minus_embedding": paired(deep_means["aligned"], deep_means["no_energy"]),
         "aligned_minus_shuffled": paired(deep_means["aligned"], deep_means["shuffled"]),
         "source": "utilization_mechanism_20261209/e1_seed0/development_pairs.json.gz (dev192 subset)"},
    ]
    report = {"protocol": "matched_dev192_probe_capacity_gradient",
              "panel": "probe dev split, 192 families", "n_families": len(dev_families),
              "bootstrap_seed": SEED, "bootstrap_resamples": BOOTSTRAP,
              "levels": levels,
              "monotone_decrease_aligned_minus_embedding": bool(
                  levels[0]["aligned_minus_embedding"]["delta_macro"]
                  > levels[1]["aligned_minus_embedding"]["delta_macro"]
                  > levels[2]["aligned_minus_embedding"]["delta_macro"])}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = ["16-dim\nlinear", "1280-dim\nlinear", "deep ResNet\nhead"]
        emb = [l["aligned_minus_embedding"]["delta_macro"] for l in levels]
        shuf = [l["aligned_minus_shuffled"]["delta_macro"] for l in levels]
        emb_ci = np.array([l["aligned_minus_embedding"]["ci95"] for l in levels])
        shuf_ci = np.array([l["aligned_minus_shuffled"]["ci95"] for l in levels])
        x = np.arange(3)
        fig, ax = plt.subplots(figsize=(4.2, 3.2))
        ax.errorbar(x - 0.08, emb, yerr=[emb - emb_ci[:, 0], emb_ci[:, 1] - emb],
                    fmt="o-", color="#2166ac", capsize=3, label="aligned − embedding")
        ax.errorbar(x + 0.08, shuf, yerr=[shuf - shuf_ci[:, 0], shuf_ci[:, 1] - shuf],
                    fmt="s--", color="#b2182b", capsize=3, label="aligned − shuffled")
        ax.axhline(0.02, color="grey", lw=0.8, ls=":")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Δ family-mean F1 (dev192)")
        ax.set_title("Probe-capacity gradient of energy complementarity")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(args.figure, dpi=300)
        fig.savefig(args.figure.with_suffix(".pdf"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()