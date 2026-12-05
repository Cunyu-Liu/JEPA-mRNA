#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--clusters", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line]
    by_id = {row["id"]: row for row in rows}
    member_to_rep = {}
    for line in args.clusters.read_text().splitlines():
        rep, member = line.split("\t")[:2]
        member_to_rep[member] = rep
    if set(member_to_rep) != set(by_id):
        raise ValueError("cluster membership differs from sequence ids")
    clusters = defaultdict(list)
    for member, rep in member_to_rep.items():
        clusters[rep].append(member)
    items = list(clusters.items())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(items)
    targets = {"train": 0.8, "dev": 0.1, "test": 0.1}
    residues = {key: 0 for key in targets}
    counts = {key: 0 for key in targets}
    assignment = {}
    for rep, members in items:
        cluster_residues = sum(by_id[member]["length"] for member in members)
        split = min(targets, key=lambda key: residues[key] / targets[key])
        for member in members:
            assignment[member] = split
        residues[split] += cluster_residues
        counts[split] += len(members)
    with args.out.open("w") as stream:
        for row in rows:
            stream.write(json.dumps({**row, "split": assignment[row["id"]],
                                     "cluster": member_to_rep[row["id"]]},
                                    separators=(",", ":")) + "\n")
    summary = {"seed": args.seed, "targets": targets, "n_clusters": len(clusters),
               "counts": counts, "residues": residues,
               "tmd_residues": {split: sum(sum(row["labels"]) for row in rows
                                           if assignment[row["id"]] == split)
                                for split in targets},
               "num_tmds": {split: sum(row["num_tmds"] for row in rows
                                       if assignment[row["id"]] == split)
                            for split in targets}}
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
