#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text())
    pooled = {}
    for arm in ("embedding", "aligned", "shuffled"):
        records = [fold["arms"][arm]["record"] for fold in result["folds"].values()]
        tp = sum(record["tp"] for record in records)
        fp = sum(record["fp"] for record in records)
        fn = sum(record["fn"] for record in records)
        pooled[arm] = {
            "tp": tp, "fp": fp, "fn": fn,
            "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "macro_f1": float(np.mean([record["f1"] for record in records])),
        }
    if pooled != result["pooled"]:
        raise ValueError("pooled metrics do not match saved fold records")
    for key, candidate, control in (("aligned_minus_embedding", "aligned", "embedding"),
                                     ("aligned_minus_shuffled", "aligned", "shuffled")):
        delta = np.asarray([
            result["folds"][name]["arms"][candidate]["record"]["f1"]
            - result["folds"][name]["arms"][control]["record"]["f1"]
            for name in sorted(result["folds"])
        ])
        if abs(float(delta.mean()) - result["effects"][key]["delta_macro"]) > 1e-12:
            raise ValueError(f"effect mismatch: {key}")
    output = {"verified": True, "pooled": pooled, "effects": result["effects"], "verdict": result["verdict"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
