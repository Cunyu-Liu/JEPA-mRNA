#!/usr/bin/env python3
"""Evaluate saved motif-probe coefficients on the remaining eligible TR1c dev families."""
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from family_motif_probe import BPfoldEnergyTable, TABLE, DATA, META, compare, cuda, evaluate, features, pick


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    start = time.monotonic()
    with gzip.open(args.fit, "rt") as f:
        fit = json.load(f)
    with gzip.open(META, "rt") as f:
        rows = [json.loads(l) for l in f]
    with DATA.open() as f:
        source = [json.loads(l) for l in f]
    used = set(fit["train"].values()) | set(fit["dev"].values())
    used_clusters = {r["cluster_id"] for r in rows if r["sequence_id"] in used}
    used_families = fit["train"].keys() | fit["dev"].keys()
    eligible = [r for r in rows if r["family_assignment"] == "dev" and
                r["family_id"] not in used_families and r["cluster_id"] not in used_clusters]
    count = len({r["family_id"] for r in eligible})
    hold = pick(eligible, count, np.random.default_rng(20261205))
    for row in hold:
        original = source[row["source_row_index"]]
        if row["name"] != original["name"] or row["length"] != len(original["seq"]):
            raise ValueError("reference and family records differ")
        row["seq"] = original["seq"].upper().replace("T", "U")
        row["truth"] = {tuple(p) for p in original["pairs"]}
    t = BPfoldEnergyTable(TABLE)
    x = [features(row, t) for row in hold]
    arms = {name: evaluate(cuda(model["coefs"]), hold, x, name) for name, model in fit["arms"].items()}
    paired = {control: compare(arms["aligned"], arms[control]) for control in ("geometry", "shuffled")}
    result = {"fit": str(args.fit), "protocol": "remaining_family_confirmation_frozen_no_refit",
              "seed_selection": 20261205, "device": "cuda", "gpu": torch.cuda.get_device_name(0),
              "hold": {row["family_id"]: row["sequence_id"] for row in hold}, "arms": arms, "paired": paired,
              "passed": all(v["delta_macro"] >= .02 and v["ci95"][0] > 0 for v in paired.values()),
              "duration_seconds": time.monotonic()-start}
    with gzip.open(args.out, "wt") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
    print(json.dumps({"families":len(hold), "paired":paired, "passed":result["passed"]}), flush=True)


if __name__ == "__main__":
    main()
