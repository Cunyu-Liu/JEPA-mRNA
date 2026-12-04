#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from family_embedding_motif_probe import read_embeddings
from family_full_embedding_motif_probe import arm_features
from family_motif_probe import BPfoldEnergyTable, TABLE, nussinov_map, position_features, valid_pair_mask


ARMS = ("embedding", "aligned", "shuffled")


def decode(seq, score, mask):
    return sorted(nussinov_map(np.where(mask, score, -np.inf), mask))


def save(out, method, values, inputs, identity):
    tmp = out / (method + ".json.gz.tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump({"method": method, "inputs": str(inputs), "identity": identity,
                   "n": len(values), "pairs": values}, stream, separators=(",", ":"))
    tmp.replace(out / (method + ".json.gz"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--projection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--block", type=int, default=4096)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    with args.inputs.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if any(set(row) != {"name", "seq", "length"} or len(row["seq"]) != row["length"] for row in rows):
        raise ValueError("requires sequence-only locked inputs")
    embedded = read_embeddings(rows, args.shard)
    with gzip.open(args.result, "rt") as stream:
        result = json.load(stream)
    with np.load(args.projection) as projection:
        mean = torch.as_tensor(projection["train_mean"], device="cuda", dtype=torch.float64)
        transform = torch.as_tensor(projection["train_transform"], device="cuda", dtype=torch.float64)
    coefs = {arm: torch.as_tensor(result["fit"][arm]["coefs"], device="cuda", dtype=torch.float64)
             for arm in ARMS}
    table = BPfoldEnergyTable(TABLE)
    values = {arm: {} for arm in ARMS}
    for row in rows:
        seq, ident = row["seq"], row["name"]
        h = torch.as_tensor(embedded[seq], device="cuda", dtype=torch.float64)
        h = ((h - mean) @ transform).float()
        item = position_features(seq, int(ident.split("_")[-1]), table)
        group = torch.as_tensor(item["group"], device="cuda", dtype=torch.long)
        i = torch.as_tensor(item["i"], device="cuda", dtype=torch.long)
        j = torch.as_tensor(item["j"], device="cuda", dtype=torch.long)
        rec = {"h": h, "i": i, "j": j,
               "aligned": torch.as_tensor(item["aligned"], device="cuda", dtype=torch.float64),
               "shuffled": torch.as_tensor(item["shuffled"], device="cuda", dtype=torch.float64)}
        mask = valid_pair_mask(seq)
        if group.numel() == 0:
            for arm in ARMS:
                values[arm][ident] = []
            continue
        for arm in ARMS:
            p = coefs[arm]
            chunks = []
            for lo in range(0, group.numel(), args.block):
                hi = min(lo + args.block, group.numel())
                x = arm_features(rec, h, lo, hi, arm)
                chunks.append(p[group[lo:hi]] + x @ p[36:])
            score = torch.cat(chunks).cpu().numpy()
            square = np.full((len(seq), len(seq)), -np.inf)
            square[item["i"], item["j"]] = score
            values[arm][ident] = decode(seq, square, mask)
    args.out.mkdir(parents=True, exist_ok=True)
    identity = {"device": torch.cuda.get_device_name(0), "result": str(args.result),
                "projection": str(args.projection), "shard": str(args.shard)}
    for arm in ARMS:
        save(args.out, "full_readout_" + arm, values[arm], args.inputs, identity)
    print(json.dumps({"n": len(rows), "methods": ["full_readout_" + arm for arm in ARMS]}), flush=True)


if __name__ == "__main__":
    main()
