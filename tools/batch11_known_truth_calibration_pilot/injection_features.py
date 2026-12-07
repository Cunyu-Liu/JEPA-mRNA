"""Task 1: known-truth injection features for audit-protocol calibration.

Four categories, each a 2-column position-dependent feature with an aligned and
a stratified-shuffled arm. S/H are declared, hashed, label-derived control
instruments (the "known truth" being injected); R/Z are provably label-free.
S/H/Z are residualized against the train embedding span so any S/H gain is
genuinely beyond the linear representation; R is deliberately left in-span.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

import common
from common import SEED, BLOCK, base_blocks, candidate_frame

CATEGORIES = ("S", "R", "H", "Z")
SIGMA = 0.1
RIDGE = 1e-6
R_W_SEED = SEED + 777
Z_NOISE_OFFSET = 100000
EXPECTED_VERDICT = {"S": "complement", "R": "redundant", "H": "harmful", "Z": "null"}
ORTHOGONALIZE = {"S": True, "R": False, "H": True, "Z": True}
LABEL_DERIVED = {"S": True, "R": False, "H": True, "Z": False}


def _observed(row, i, j):
    return np.fromiter(((int(a), int(b)) in row["truth"] for a, b in zip(i, j)),
                       dtype=np.float64, count=len(i))


def _noise(n, source_row_index, offset=0):
    rng = np.random.default_rng(SEED + source_row_index + offset)
    return rng.standard_normal((n, 2))


def make_raw_fn(category, w_matrix=None):
    def raw_fn(row, i, j, group, h, cohort):
        n = len(i)
        if category == "S":
            y = _observed(row, i, j)
            return np.column_stack((y, y)) + SIGMA * _noise(n, row["source_row_index"])
        if category == "H":
            y = _observed(row, i, j)
            if cohort != "train":
                y = 1.0 - y
            return np.column_stack((y, y)) + SIGMA * _noise(n, row["source_row_index"])
        if category == "Z":
            return _noise(n, row["source_row_index"], Z_NOISE_OFFSET)
        if category == "R":
            base = np.concatenate([blk for _, _, blk in base_blocks(h, i, j)], axis=0)
            return base @ w_matrix
        raise ValueError(category)
    return raw_fn


def redundancy_matrix(dim, seed=R_W_SEED):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((2 * dim, 2)) / np.sqrt(2 * dim)).astype(np.float64)


def _array_hash(arr):
    a = np.ascontiguousarray(arr)
    return hashlib.sha256(a.tobytes() + json.dumps(a.shape).encode()).hexdigest()


def construct(category, rows_by_cohort, projected, table, block=BLOCK):
    """Build aligned/shuffled features for every cohort; freeze a construction hash."""
    if category not in CATEGORIES:
        raise ValueError(category)
    dim = projected[rows_by_cohort["train"][0]["seq"]].shape[1]
    w_matrix = redundancy_matrix(dim) if category == "R" else None
    raw_fn = make_raw_fn(category, w_matrix)
    orth = ORTHOGONALIZE[category]
    beta, mean, std = common.fit_residualizer(
        rows_by_cohort["train"], projected, table, raw_fn,
        ridge=RIDGE, block=block, orthogonalize=orth)
    feats = {}
    for cohort, rows in rows_by_cohort.items():
        feats[cohort] = common.apply_residualizer(
            rows, projected, table, raw_fn, beta, mean, std,
            orthogonalize=orth, cohort=cohort, block=block)
    manifest = {
        "category": category,
        "sigma": SIGMA, "ridge": RIDGE, "orthogonalize": orth,
        "label_derived_control": LABEL_DERIVED[category],
        "r_w_seed": R_W_SEED if category == "R" else None,
        "z_noise_offset": Z_NOISE_OFFSET if category == "Z" else None,
        "beta_sha256": _array_hash(beta), "mean": mean.tolist(), "std": std.tolist(),
        "splits": {c: {r["family_id"]: r["sequence_id"] for r in rows}
                   for c, rows in rows_by_cohort.items()},
        "features_sha256": {
            c: [_array_hash(f["aligned"]) + ":" + _array_hash(f["shuffled"]) for f in feats[c]]
            for c in feats},
        "source_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
    }
    construction_sha256 = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, allow_nan=False).encode()).hexdigest()
    manifest["construction_sha256"] = construction_sha256
    return feats, manifest


def rebuild_manifest(category, rows_by_cohort, projected, table, block=BLOCK):
    """Independent reconstruction used by the readback to verify the frozen hash."""
    _, manifest = construct(category, rows_by_cohort, projected, table, block)
    return manifest