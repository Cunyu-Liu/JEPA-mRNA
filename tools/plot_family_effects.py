#!/usr/bin/env python3
"""Plot family-paired F1 differences using stored full-precision bootstrap intervals."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def read(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    pilot = read(args.records / "family_probe.json.gz")
    confirm = read(args.records / "family_confirmation.json.gz")
    rich = read(args.records / "family_embedding.json.gz")
    panels = [
        ("A   Chemistry and span", [pilot, confirm], "geometry"),
        ("B   Frozen RiNALMo readout", [rich["dev"], rich["confirm"]], "embedding"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
    fig, axs = plt.subplots(1, 2, figsize=(8.1, 3.38), sharey=True, sharex=True)
    fig.subplots_adjust(left=.18, right=.98, bottom=.34, top=.79, wspace=.25)
    controls = [("No energy", "#17667D", "o", .11), ("Shuffled energy", "#A54A22", "s", -.11)]
    all_intervals = [v["ci95"] for _, sets, _ in panels for d in sets for v in d["paired"].values()]
    lower = min(-.015, min(ci[0] for ci in all_intervals) - .006)
    upper = max(.107, max(ci[1] for ci in all_intervals) + .006)
    for ax, (title, sets, base) in zip(axs, panels):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11, pad=14)
        ax.axvline(0, color="#465661", lw=.85)
        ax.axvline(.02, color="#849197", ls=":", lw=1.2)
        for idx, data in enumerate(sets):
            for ctl, (_, color, marker, offset) in zip((base, "shuffled"), controls):
                result = data["paired"][ctl]
                value, (lo, hi) = result["delta_macro"], result["ci95"]
                ax.errorbar(value, 1-idx+offset, xerr=[[value-lo], [hi-value]],
                            fmt=marker, color=color, elinewidth=1.5, capsize=3, ms=5, zorder=3)
        ax.set_xlim(lower, upper)
        ax.set_ylim(-.47,1.47)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E4E9EA", lw=.6)
        ax.set_xlabel("Aligned − control (family-mean F1)")
        ax.tick_params(axis="y", length=0)
        ax.set_yticks([1,0], ["First group\n192 families", "Remaining group\n154 families"])
    handles = [Line2D([0],[0], color=c, marker=m, lw=1.5, label=n) for n,c,m,_ in controls]
    handles.append(Line2D([0],[0], color="#849197", ls=":", lw=1.2, label="Registered effect threshold (+0.02)"))
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(.53,.008), frameon=False, fontsize=8.3,
               title="Bars show paired 95% bootstrap intervals", title_fontsize=8.3)
    for ext in ("pdf","png"):
        fig.savefig(args.output_stem.with_suffix("." + ext), dpi=260)
    plt.close(fig)


if __name__ == "__main__":
    main()
