#!/usr/bin/env python3
"""Plot frozen bpRNA-new label agreement from the audit JSON (no model inference)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output_stem", type=Path)
    args = ap.parse_args()
    report = json.loads(args.source.read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    styles = {"xens2": ("xens2 (3 checkpoints)", "#17667D", "o"),
              "bpfold_replay": ("BPfold replay (6 checkpoints)", "#A54A22", "s")}
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.25), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.subplots_adjust(left=.18, right=.97, top=.78, bottom=.25, wspace=.83)
    for i, ax in enumerate(axes):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E1E3E4", lw=.65)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.tick_params(axis="x", length=3, color="#8B959A")
        ax.spines["bottom"].set_color("#AAB1B5")
        ax.set_xlim(-.015, 1.035)
        ax.set_xticks(np.arange(0, 1.01, .25), ["0", "0.25", "0.50", "0.75", "1"])
        ax.set_ylim(-.52, 1.52)
        ax.text(-.08, 1.13, "ab"[i], transform=ax.transAxes, weight="bold", size=13)
    ref_keys = ["project_labels", "official_labels"]
    agreement = ["shared", "official_only"]
    cells = report["label_partition"]
    axes[0].set_yticks([1, 0], ["Historical\nmodel-derived", "Official\nreference"])
    axes[1].set_yticks([1, 0], [f"Shared\n{cells['shared']['n_pairs']:,} pairs", f"Official only\n{cells['official_only']['n_pairs']:,} pairs"])
    axes[0].set_xlabel("Micro pair F1")
    axes[1].set_xlabel("Fraction of reference pairs recovered")
    for ai, keys in enumerate([ref_keys, agreement]):
        for y, key in zip([1, 0], keys):
            vals = []
            for model, (_, col, marker) in styles.items():
                val = report["systems"][model][key]["micro_f1"] if ai == 0 else cells[key][model] / cells[key]["n_pairs"]
                vals.append(val)
                axes[ai].scatter(val, y, marker=marker, s=37, color=col, zorder=3)
                axes[ai].annotate(f"{val:.3f}", (val,y), xytext=(0,10 if model=="bpfold_replay" else -17),
                                  textcoords="offset points", ha="center", fontsize=8, color=col)
            axes[ai].plot(vals, [y,y], color="#AEBABE", lw=1.5, zorder=1)
    handles = [Line2D([],[],marker=m, color=c, lw=0, label=n, markersize=6) for n,c,m in styles.values()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.985), ncol=2, frameon=False, columnspacing=2.2)
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.output_stem.with_suffix("." + ext), dpi=360, bbox_inches="tight", pad_inches=.12, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
