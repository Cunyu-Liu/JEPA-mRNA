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
    "neutral": "#CFCECE",
    "red_strong": "#B64342",
}


def load(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = load(args.comparison)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 16,
        "axes.linewidth": 2.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    controls = ["embedding", "shuffled"]
    labels = ["Embedding-only", "Shuffled energy"]
    width = 0.34
    x = np.arange(len(controls))

    for ax, split, title in zip(axes, ["dev", "confirm"],
                                ["Development: 192 families", "Confirmation: 154 families"]):
        for j, source in enumerate(["probe16", "full"]):
            values = [data["paired"][split][source][c]["delta_macro"] for c in controls]
            lower = [data["paired"][split][source][c]["ci95"][0] for c in controls]
            upper = [data["paired"][split][source][c]["ci95"][1] for c in controls]
            yerr = np.array([np.array(values) - np.array(lower), np.array(upper) - np.array(values)])
            bars = ax.bar(x + (j - 0.5) * width, values, width, yerr=yerr, capsize=4,
                          color=PALETTE["neutral"] if source == "probe16" else PALETTE["blue_main"],
                          edgecolor="black", linewidth=1.2,
                          label="16-component" if source == "probe16" else "Full-rank 1,280-d",
                          hatch="//" if source == "probe16" else None)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.006,
                        f"{value:.3f}", ha="center", va="bottom", fontsize=12)
        ax.axhline(0.02, color=PALETTE["red_strong"], linestyle="--", linewidth=1.8,
                   label="Registered threshold")
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=16, pad=12)
        ax.set_ylim(0, 0.14)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="both", which="major", labelsize=13)

    axes[0].set_ylabel("Aligned − control Δ macro-F1", fontsize=16)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02),
               fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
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
