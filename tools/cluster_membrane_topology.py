#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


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
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--ngram", type=int, default=5)
    parser.add_argument("--neighbors", type=int, default=20)
    parser.add_argument("--similarity", type=float, default=0.5)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line]
    ids = [row["id"] for row in rows]
    sequences = [row["seq"] for row in rows]
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(args.ngram, args.ngram),
                                 lowercase=False, sublinear_tf=True, dtype=np.float32)
    matrix = vectorizer.fit_transform(sequences)
    model = NearestNeighbors(n_neighbors=min(args.neighbors + 1, len(rows)), metric="cosine",
                             algorithm="brute", n_jobs=-1)
    model.fit(matrix)
    distances, indices = model.kneighbors(matrix)
    similarities = 1.0 - distances
    uf = UnionFind(len(rows))
    edges = 0
    for i in range(len(rows)):
        for j, similarity in zip(indices[i, 1:], similarities[i, 1:]):
            if similarity >= args.similarity:
                uf.union(i, int(j))
                edges += 1
    groups = {}
    for i, ident in enumerate(ids):
        groups.setdefault(uf.find(i), []).append(ident)
    ordered = sorted(groups.values(), key=lambda members: (-len(members), min(members)))
    rep_to_members = {min(members): sorted(members) for members in ordered}
    with args.out.open("w") as stream:
        for rep, members in rep_to_members.items():
            for member in members:
                stream.write(f"{rep}\t{member}\n")
    nearest = similarities[:, 1]
    summary = {"n_sequences": len(rows), "ngram": args.ngram, "similarity": args.similarity,
               "neighbors": args.neighbors, "n_clusters": len(ordered), "n_edges": edges,
               "cluster_sizes": dict(Counter(len(members) for members in ordered)),
               "nearest_similarity_quantiles": np.quantile(nearest, [0, .1, .25, .5, .75, .9, .99, 1]).tolist(),
               "vocabulary": len(vectorizer.vocabulary_), "matrix_nnz": int(matrix.nnz)}
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
