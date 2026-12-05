#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from protein_ss_audit import (
    ARMS,
    evaluate,
    load_split,
    make_features,
    paired_bootstrap,
    pooled_paired_bootstrap,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--shuffle-seed", type=int, default=20261205)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    rows = load_split(args.embeddings, args.split)
    report = {"protocol": "protein_external_readout_evaluation", "split": args.split,
              "run": str(args.run), "seed": args.seed, "shuffle_seed": args.shuffle_seed,
              "n_proteins": len(rows), "arms": {}}
    records = {}
    scores = {}
    for arm in ARMS:
        features = make_features(rows, arm, args.shuffle_seed)
        model = nn.Linear(features[0].shape[1], 3).cuda()
        state = torch.load(args.run / f"{arm}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        result = evaluate(model, features, rows)
        records[arm] = result["per_protein"]
        scores[arm] = {row["id"]: row["accuracy"] for row in result["per_protein"]}
        report["arms"][arm] = {"test_q3": result["q3"], "test_pooled_q3": result["pooled_q3"],
                               "test_n_residues": result["n_residues"],
                               "test_per_protein": result["per_protein"]}
    report["paired"] = {
        "no_moment": paired_bootstrap(scores["aligned"], scores["no_moment"], args.seed),
        "shuffled": paired_bootstrap(scores["aligned"], scores["shuffled"], args.seed),
    }
    report["paired_pooled"] = {
        "no_moment": pooled_paired_bootstrap(records["aligned"], records["no_moment"], args.seed),
        "shuffled": pooled_paired_bootstrap(records["aligned"], records["shuffled"], args.seed),
    }
    report["passed"] = all(value["delta"] >= 0.005 and value["ci95"][0] > 0
                           for value in report["paired"].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"split": args.split,
                      "q3": {arm: report["arms"][arm]["test_q3"] for arm in ARMS},
                      "paired": report["paired"], "paired_pooled": report["paired_pooled"]}, indent=2))


if __name__ == "__main__":
    main()
