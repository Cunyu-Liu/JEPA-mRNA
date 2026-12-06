#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle


PALETTE = {
    "complement": ("#DDF3DE", ""),
    "redundant": ("#CFCECE", ".."),
    "fail": ("#E9A6A1", "\\\\"),
    "fail_or_inconclusive": ("#F6CFCB", "//"),
    "inconclusive_design_underpowered": ("#9A4D8E", "xx"),
}
LABELS = {
    "complement": "Complement",
    "redundant": "Redundant",
    "fail": "Fail",
    "fail_or_inconclusive": "Fail / inconclusive",
    "inconclusive_design_underpowered": "Design-underpowered",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("交接文档/records/feature_audit_atlas.json"))
    parser.add_argument("--out-prefix", type=Path, default=Path("交接文档/records/feature_audit_atlas"))
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    rows = data["rows"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.linewidth": 1.2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    ax.set_xlim(0, 4)
    ax.set_ylim(0, len(rows) + 1)
    ax.axis("off")
    headers = ["Feature", "Task", "Verdict", "Effect / reason"]
    widths = [1.05, 1.05, 1.05, 1.85]
    x = 0
    for header, width in zip(headers, widths):
        ax.add_patch(Rectangle((x, len(rows)), width, 1, facecolor="#0F4D92", edgecolor="white", linewidth=1.5))
        ax.text(x + 0.04, len(rows) + 0.5, header, va="center", ha="left", color="white", fontsize=12, fontweight="bold")
        x += width
    for index, row in enumerate(rows):
        y = len(rows) - index - 1
        values = [row["feature"], row["task"], LABELS[row["verdict"]], row["effect"]]
        x = 0
        for column, (value, width) in enumerate(zip(values, widths)):
            facecolor = "white"
            hatch = ""
            text_color = "black"
            if column == 2:
                facecolor, hatch = PALETTE[row["verdict"]]
                text_color = "white" if row["verdict"] == "inconclusive_design_underpowered" else "black"
            ax.add_patch(Rectangle((x, y), width, 1, facecolor=facecolor, edgecolor="#444444", linewidth=0.8, hatch=hatch))
            ax.text(x + 0.04, y + 0.5, value, va="center", ha="left", color=text_color, fontsize=10.2, wrap=True)
            x += width
    handles = [Patch(facecolor=color, edgecolor="#444444", hatch=hatch, label=LABELS[verdict]) for verdict, (color, hatch) in PALETTE.items()]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(args.out_prefix.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
