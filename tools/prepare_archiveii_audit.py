#!/usr/bin/env python3
"""Prepare ArchiveII for the cross-dataset BPfold complementarity audit.

Loads the clean nested-truth ArchiveII jsonl, clusters sequences by char-5-gram TF-IDF
cosine similarity (top-20 neighbor union, UnionFind; same method as the membrane topology
audit), and writes a cluster-disjoint train/dev/confirm split plus a full rows file and a
provenance manifest. No labels are used for clustering or splitting. Pre-registration:
交接文档/docs/plans/2026-12-10-archiveii-cross-dataset-audit.md.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

SPLIT_SEED = 20261210


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ngram", type=int, default=5)
    ap.add_argument("--neighbors", type=int, default=20)
    ap.add_argument("--similarity", type=float, default=0.5)
    ap.add_argument("--train-frac", type=float, default=0.70)
    ap.add_argument("--dev-frac", type=float, default=0.15)
    ap.add_argument("--max-length", type=int, default=0, help="if >0, keep only sequences with length <= this bound")
    args = ap.parse_args()
    raw = [json.loads(line) for line in args.input.read_text().splitlines() if line]
    if args.max_length > 0:
        raw = [r for r in raw if len(r["seq"]) <= args.max_length]
    rows = []
    for idx, r in enumerate(raw):
        seq = r["seq"].upper().replace("T", "U")
        rows.append({"source_row_index": idx, "sequence_id": r["name"], "name": r["name"],
                     "seq": seq, "length": len(seq), "pairs": r["pairs"],
                     "truth": {tuple(p) for p in r["pairs"]}})
    sequences = [r["seq"] for r in rows]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(args.ngram, args.ngram),
                          lowercase=False, sublinear_tf=True, dtype=np.float32)
    matrix = vec.fit_transform(sequences)
    nn = NearestNeighbors(n_neighbors=min(args.neighbors + 1, len(rows)), metric="cosine",
                          algorithm="brute", n_jobs=-1).fit(matrix)
    dist, ind = nn.kneighbors(matrix)
    sim = 1.0 - dist
    uf = UnionFind(len(rows))
    edges = 0
    for i in range(len(rows)):
        for j, s in zip(ind[i, 1:], sim[i, 1:]):
            if s >= args.similarity:
                uf.union(i, int(j))
                edges += 1
    clusters = defaultdict(list)
    for i, r in enumerate(rows):
        clusters[uf.find(i)].append(i)
    ordered = sorted(clusters.values(), key=lambda m: (-len(m), min(m)))
    cluster_of = {}
    for ci, members in enumerate(ordered):
        rep = rows[min(members)]["sequence_id"]
        for i in members:
            cluster_of[i] = f"arch2_cl{ci:05d}"
            rows[i]["family_id"] = cluster_of[i]
    # Cluster-disjoint split: shuffle clusters, deal by CLUSTER count (70/15/15) so each
    # evaluation bucket has enough independent clusters for the paired bootstrap.
    rng = np.random.default_rng(SPLIT_SEED)
    order = rng.permutation(len(ordered))
    n_clusters = len(ordered)
    train_target = args.train_frac * n_clusters
    dev_target = args.dev_frac * n_clusters
    split = {"train": [], "dev": [], "confirm": []}
    counts = {"train": 0, "dev": 0, "confirm": 0}
    cluster_counts = {"train": 0, "dev": 0, "confirm": 0}
    bucket_of_cluster = {}
    for ci in order:
        members = ordered[ci]
        if cluster_counts["train"] < train_target:
            bucket = "train"
        elif cluster_counts["dev"] < dev_target:
            bucket = "dev"
        else:
            bucket = "confirm"
        cluster_counts[bucket] += 1
        fam = rows[min(members)]["family_id"]
        bucket_of_cluster[fam] = bucket
        split[bucket].append(fam)
        counts[bucket] += len(members)
    # Zero-crossing assertions (clusters and sequences).
    fam = {k: set(v) for k, v in split.items()}
    seq_by_bucket = {k: set() for k in split}
    for r in rows:
        seq_by_bucket[bucket_of_cluster[r["family_id"]]].add(r["sequence_id"])
    for a, b in (("train", "dev"), ("train", "confirm"), ("dev", "confirm")):
        assert not (fam[a] & fam[b]), f"cluster overlap {a}/{b}"
        assert not (seq_by_bucket[a] & seq_by_bucket[b]), f"sequence overlap {a}/{b}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "archiveii_rows.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: (sorted(v) if isinstance(v, set) else v)
                                for k, v in r.items() if k != "truth"}, allow_nan=False) + "\n")
    (args.out_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")
    nearest = sim[:, 1]
    provenance = {"input": str(args.input), "n_sequences": len(rows),
                  "max_length_bound": args.max_length if args.max_length > 0 else None,
                  "ngram": args.ngram, "neighbors": args.neighbors, "similarity": args.similarity,
                  "split_seed": SPLIT_SEED, "n_clusters": len(ordered), "n_edges": edges,
                  "cluster_sizes": dict(Counter(len(m) for m in ordered)),
                  "split_sequence_counts": counts,
                  "split_cluster_counts": cluster_counts,
                  "nearest_similarity_quantiles": np.quantile(nearest, [0, .1, .25, .5, .75, .9, .99, 1]).tolist(),
                  "zero_cluster_crossing": True, "zero_sequence_crossing": True,
                  "label_used_for_clustering_or_split": False}
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()