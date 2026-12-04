#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_3": "#8BCF8B",
    "neutral": "#CFCECE",
    "red_strong": "#B64342",
}


def load(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load(args.result)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 15,
        "axes.linewidth": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})

    methods = ["full_readout_embedding", "full_readout_shuffled", "full_readout_aligned",
               "contrafold_mea", "eternafold_mea", "rnafold_mfe", "bpfold_six", "mxfold2_trainsetab"]
    labels = ["Embedding", "Shuffled", "Aligned", "CONTRAfold", "EternaFold",
              "ViennaRNA", "BPfold×6", "MXfold2"]
    values = [data["panels"]["primary"]["pairs"]["methods"][method]["family_group_mean"]
              for method in methods]
    colors = [PALETTE["neutral"], PALETTE["neutral"], PALETTE["blue_main"],
              PALETTE["red_strong"], PALETTE["red_strong"], PALETTE["red_strong"],
              PALETTE["red_strong"], PALETTE["red_strong"]]
    y = np.arange(len(methods))
    bars = axes[0].barh(y, values, color=colors, edgecolor="black", linewidth=1.1)
    for bar, value in zip(bars, values):
        axes[0].text(value + 0.008, bar.get_y() + bar.get_height() / 2,
                     f"{value:.3f}", va="center", fontsize=11)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 0.82)
    axes[0].set_xlabel("Group-mean pair F1")
    axes[0].set_title("Primary temporal PDB panel (46 chains / 33 groups)", fontsize=15, pad=12)
    axes[0].grid(axis="x", alpha=0.25)

    panels = ["primary", "sensitivity"]
    controls = ["full_readout_embedding", "full_readout_shuffled"]
    control_labels = ["vs embedding-only", "vs shuffled"]
    x = np.arange(len(panels))
    width = 0.34
    for j, (control, label) in enumerate(zip(controls, control_labels)):
        means = [data["panels"][panel]["pairs"]["paired"][control]["delta_macro"] for panel in panels]
        lower = [data["panels"][panel]["pairs"]["paired"][control]["ci95"][0] for panel in panels]
        upper = [data["panels"][panel]["pairs"]["paired"][control]["ci95"][1] for panel in panels]
        yerr = np.array([np.array(means) - np.array(lower), np.array(upper) - np.array(means)])
        bars = axes[1].bar(x + (j - 0.5) * width, means, width, yerr=yerr, capsize=4,
                           color=PALETTE["blue_main"] if j == 0 else PALETTE["green_3"],
                           edgecolor="black", linewidth=1.1, label=label)
        for bar, value in zip(bars, means):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                         f"{value:.3f}", ha="center", va="bottom", fontsize=11)
    axes[1].axhline(0.02, color=PALETTE["red_strong"], linestyle="--", linewidth=1.6,
                    label="Registered threshold")
    axes[1].set_xticks(x, ["Primary\n33 groups", "Sensitivity\n67 groups"])
    axes[1].set_ylim(0, 0.17)
    axes[1].set_ylabel("Aligned − control Δ group-mean F1")
    axes[1].set_title("Paired placement effects", fontsize=15, pad=12)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper right", fontsize=11)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg", "png"):
        path = args.out.with_suffix("." + suffix)
        if suffix == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
