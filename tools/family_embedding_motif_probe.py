#!/usr/bin/env python3
"""Test incremental positional motif energy conditional on frozen RiNALMo embeddings."""
import argparse
import gzip
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from family_motif_probe import (
    BPfoldEnergyTable, DATA, META, PENALTY, TABLE, TOL, compare, evaluate, features, fit
)

SHARD = Path("/root/rna_jepa_data/embeddings/rinalmo-giga/bprna_tr1c.shard0of1.npz")
COMPONENTS = 16


def read_json(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def load_rows(splits):
    with gzip.open(META, "rt") as stream:
        metadata = {r["sequence_id"]: r for r in map(json.loads, stream)}
    with DATA.open() as stream:
        source = list(map(json.loads, stream))
    cohorts = {}
    for name, families in splits.items():
        rows = []
        for family, ident in families.items():
            row = metadata[ident].copy()
            original = source[row["source_row_index"]]
            if (row["family_id"], row["name"], row["length"]) != (family, original["name"], len(original["seq"])):
                raise ValueError(f"family metadata do not identify the same sequence: {ident}")
            row["seq"] = original["seq"].upper().replace("T", "U")
            row["truth"] = {tuple(pair) for pair in original["pairs"]}
            rows.append(row)
        cohorts[name] = rows
    return cohorts


def read_embeddings(rows, shard=SHARD):
    # Read only the registered molecules from the packed 13 GB residue array.
    wanted = {r["seq"] for r in rows}
    with np.load(shard, allow_pickle=True) as data:
        seqs, offsets = data["seqs"], data["offsets"]
    values = {}
    with zipfile.ZipFile(shard) as z, z.open("h.npy") as raw:
        version = np.lib.format.read_magic(raw)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[version]
        shape, fortran, dtype = reader(raw)
        if fortran or shape[1] != 1280:
            raise ValueError(f"unexpected embedding dimensions or ordering: {shape}")
        start = raw.tell()
        stride = shape[1] * dtype.itemsize
        for seq, lo, hi in zip(seqs, offsets[:-1], offsets[1:]):
            seq = str(seq)
            if seq in wanted:
                if hi - lo != len(seq):
                    raise ValueError("residue offset does not agree with sequence length")
                raw.seek(start + int(lo) * stride)
                arr = np.frombuffer(raw.read((int(hi) - int(lo)) * stride), dtype=dtype)
                values[seq] = arr.reshape(len(seq), shape[1]).copy()
    if values.keys() != wanted:
        raise ValueError(f"missing {len(wanted - values.keys())} frozen embeddings")
    return values


def project(train, embeddings):
    train_residues = torch.as_tensor(np.concatenate([embeddings[r["seq"]] for r in train]),
                                     dtype=torch.float64, device="cuda")
    mean = train_residues.mean(dim=0)
    train_residues -= mean
    cov = train_residues.T @ train_residues / (len(train_residues) - 1)
    eigenvalues, axes = torch.linalg.eigh(cov)
    scale = eigenvalues[-COMPONENTS:].sqrt()
    transform = axes[:, -COMPONENTS:] / scale
    explained = float(eigenvalues[-COMPONENTS:].sum() / eigenvalues.sum())
    projected = {}
    for seq, arr in embeddings.items():
        h = torch.as_tensor(arr, dtype=torch.float64, device="cuda")
        projected[seq] = ((h - mean) @ transform).float().cpu().numpy()
    return projected, mean.cpu().numpy(), transform.cpu().numpy(), explained


def pair_features(rows, projected, table):
    result = []
    for row in rows:
        item = features(row, table)
        h = projected[row["seq"]]
        left, right = h[item["i"]], h[item["j"]]
        base = np.concatenate([left * right, np.abs(left - right)], axis=1)
        item["embedding"] = base
        for arm in ("aligned", "shuffled"):
            item[arm] = np.concatenate((base, item[arm]), axis=1)
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    started = time.monotonic()
    pilot, hold = read_json(args.fit), read_json(args.confirmation)
    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    rows = load_rows(splits)
    embeddings = read_embeddings([r for cohort in rows.values() for r in cohort])
    projected, mean, transform, explained = project(rows["train"], embeddings)
    del embeddings
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pca_file = args.out.with_name("family_embedding_projection.npz")
    np.savez_compressed(pca_file, train_mean=mean, train_transform=transform)
    table = BPfoldEnergyTable(TABLE)
    x = {key: pair_features(mols, projected, table) for key, mols in rows.items()}
    output = {"protocol": "conditional_frozen_RiNALMo_matched_readout",
              "data": str(DATA), "embedding_shard": str(SHARD), "family_panel": str(META),
              "projected_variance_fraction": explained, "components": COMPONENTS,
              "projection": str(pca_file), "l2": PENALTY, "gradient_tolerance": TOL,
              "gpu": torch.cuda.get_device_name(0), "device": "cuda", "splits": splits,
              "fit": {}, "dev": {}, "confirm": {}}
    for arm in ("embedding", "aligned", "shuffled"):
        params, details = fit(x["train"], arm)
        output["fit"][arm] = details
        for name in ("dev", "confirm"):
            output[name][arm] = evaluate(params, rows[name], x[name], arm)
    for name in ("dev", "confirm"):
        measures = output[name]
        paired = {arm: compare(measures["aligned"], measures[arm]) for arm in ("embedding", "shuffled")}
        measures["paired"] = paired
        measures["passed"] = all(e["delta_macro"] >= .02 and e["ci95"][0] > 0 for e in paired.values())
    output["duration_seconds"] = time.monotonic() - started
    output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    with gzip.open(args.out, "wt") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps({name: output[name]["paired"] for name in ("dev", "confirm")}), flush=True)


if __name__ == "__main__":
    main()
