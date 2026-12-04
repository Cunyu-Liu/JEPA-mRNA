#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch

from family_embedding_motif_probe import read_embeddings
from family_full_embedding_motif_probe import DIM, WIDTH, arm_features
from family_motif_probe import BPfoldEnergyTable, TABLE, features


ARMS = ("embedding", "aligned", "shuffled")


def load_rows(path):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    for row in rows:
        row["truth"] = {tuple(pair) for pair in row["pairs"]}
    return rows


def score_cohort(rows, embeddings, mean, transform, table, coefs, block=4096):
    output = {arm: {} for arm in ARMS}
    for index, row in enumerate(rows, 1):
        h = torch.as_tensor(embeddings[row["seq"]], dtype=torch.float64, device="cuda")
        h = ((h - mean) @ transform).float()
        item = features(row, table)
        group = torch.as_tensor(item["group"], device="cuda", dtype=torch.long)
        i = torch.as_tensor(item["i"], device="cuda", dtype=torch.long)
        j = torch.as_tensor(item["j"], device="cuda", dtype=torch.long)
        energy = {
            "aligned": torch.as_tensor(item["aligned"], device="cuda", dtype=torch.float64),
            "shuffled": torch.as_tensor(item["shuffled"], device="cuda", dtype=torch.float64),
        }
        rec = {"h": h, "i": i, "j": j, **energy}
        for arm in ARMS:
            p = coefs[arm]
            chunks = []
            for lo in range(0, group.numel(), block):
                hi = min(lo + block, group.numel())
                x = arm_features(rec, h, lo, hi, arm)
                chunks.append(p[group[lo:hi]] + x @ p[36:])
            output[arm][row["sequence_id"]] = torch.cat(chunks).cpu().numpy()
        if index % 500 == 0:
            print("scored", index, "of", len(rows), flush=True)
    return output


def save_scores(path, rows, scores):
    ids = [row["sequence_id"] for row in rows]
    arrays = {}
    for arm in ARMS:
        chunks = [scores[arm][ident] for ident in ids]
        offsets = np.cumsum([0] + [len(chunk) for chunk in chunks], dtype=np.int64)
        arrays[arm + "_values"] = np.concatenate(chunks)
        arrays[arm + "_offsets"] = offsets
    arrays["ids"] = np.asarray(ids)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    with gzip.open(args.result, "rt") as stream:
        result = json.load(stream)
    with np.load(args.projection) as projection:
        mean = torch.as_tensor(projection["train_mean"], device="cuda", dtype=torch.float64)
        transform = torch.as_tensor(projection["train_transform"], device="cuda", dtype=torch.float64)
    coefs = {arm: torch.as_tensor(result["fit"][arm]["coefs"], device="cuda", dtype=torch.float64)
             for arm in ARMS}
    rows = load_rows(args.cohort)
    embeddings = read_embeddings(rows)
    table = BPfoldEnergyTable(TABLE)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    scores = score_cohort(rows, embeddings, mean, transform, table, coefs, args.block)
    save_scores(args.out, rows, scores)
    print(json.dumps({"out": str(args.out), "n_sequences": len(rows),
                      "n_candidates": {arm: int(sum(len(v) for v in scores[arm].values())) for arm in ARMS},
                      "duration_seconds": time.monotonic() - started,
                      "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}), flush=True)


if __name__ == "__main__":
    main()
