"""Shared glue for batch11: reuse the frozen full-dimensional solver, candidate
space, decoding and family bootstrap without rewriting scientific logic.

Only feature construction, embedding orthogonalization (block-wise normal
equations), batch orchestration and verdict/recovery helpers are new here.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import torch

import _compat
_compat.bootstrap()

import family_full_embedding_motif_probe as full
from family_motif_probe import (
    BPfoldEnergyTable, EDGES, PENALTY, SEED, TABLE, TOL, TYPES, compare, position_features,
)
from family_embedding_motif_probe import SHARD, load_rows, read_embeddings, read_json
from rnajepa.harness import valid_pair_mask
from scientific_feature_audit import classify_effects, stratified_permutation, sha256_file

DIM = full.DIM
WIDTH = full.WIDTH
BLOCK = full.BLOCK
ARMS = ("embedding", "aligned", "shuffled")


def solver_objective_scale():
    # OBJECTIVE_SCALE is a pure LBFGS engineering rescaling present only in the local
    # intermediate mirror of family_full_embedding_motif_probe; the remote final version
    # does not define it. Read the live module attribute and record None when absent;
    # never fabricate a default. The scientific protocol (seed/L2/TOL/solve/decode/bootstrap)
    # is identical across versions and does not depend on this field.
    return getattr(full, "OBJECTIVE_SCALE", None)


def solver_module_attributes():
    """Audit the actual solver-module exports this pilot depends on.

    Records presence/value at runtime; absent attributes are reported as None/False,
    never fabricated. Used in provenance so a version mismatch is visible.
    """
    names = ("OBJECTIVE_SCALE", "arm_checkpoint_path", "write_arm_checkpoint",
             "read_arm_checkpoint", "project", "save_projection", "require_cuda",
             "fit_full", "evaluate_full", "block_features", "assign_weights",
             "objective", "arm_features", "DIM", "WIDTH", "COMPONENTS", "BLOCK")
    audit = {}
    for name in names:
        present = hasattr(full, name)
        value = getattr(full, name, None)
        if name in ("OBJECTIVE_SCALE", "DIM", "WIDTH", "COMPONENTS", "BLOCK"):
            audit[name] = {"present": present, "value": value}
        else:
            audit[name] = {"present": present}
    return audit


def write_arm_checkpoint(path, payload):
    """Pilot-local minimal atomic checkpoint writer.

    The remote final solver module does not export write_arm_checkpoint (the local
    intermediate mirror does). This reproduces the registered schema and atomic write
    exactly without depending on the solver module version and without modifying the
    official solver. objective_scale is included only when the live module defines it.
    """
    path = Path(path)
    record = {"seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL}
    scale = solver_objective_scale()
    if scale is not None:
        record["objective_scale"] = scale
    record.update(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def read_arm_checkpoint(path, arm):
    """Pilot-local checkpoint reader with the registered resume validation semantics."""
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    expected = {"arm": arm, "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL}
    scale = solver_objective_scale()
    if scale is not None:
        expected["objective_scale"] = scale
    for key, value in expected.items():
        if record.get(key) != value:
            raise RuntimeError(f"checkpoint mismatch for {key} in {path}: "
                               f"expected {value!r}, got {record.get(key)!r}")
    return record


def candidate_frame(row, table):
    """Reuse the frozen candidate space (directed type x span bin) exactly."""
    item = position_features(row["seq"], row["source_row_index"], table)
    i, j, group = item["i"], item["j"], item["group"]
    observed = np.fromiter(((int(a), int(b)) in row["truth"] for a, b in zip(i, j)),
                           dtype=np.bool_, count=len(i))
    return i, j, group, observed


def base_blocks(h, i, j, block=BLOCK):
    """Yield float64 embedding pair-feature blocks, reusing full.block_features."""
    ht = torch.as_tensor(h, dtype=torch.float32)
    it = torch.as_tensor(i, dtype=torch.long)
    jt = torch.as_tensor(j, dtype=torch.long)
    for lo in range(0, len(i), block):
        hi = min(lo + block, len(i))
        yield lo, hi, full.block_features(ht, it[lo:hi], jt[lo:hi]).numpy()


def prepare_items(rows, projected, table, feats, device="cuda"):
    """Mirror full.prepare but inject the supplied 2-column aligned/shuffled features."""
    items = []
    for row, feat in zip(rows, feats):
        i, j, group, observed = candidate_frame(row, table)
        items.append({
            "group": torch.as_tensor(group, dtype=torch.long, device=device),
            "observed": torch.as_tensor(observed, dtype=torch.float64, device=device),
            "i": torch.as_tensor(i, dtype=torch.long, device=device),
            "j": torch.as_tensor(j, dtype=torch.long, device=device),
            "aligned": torch.as_tensor(feat["aligned"], dtype=torch.float64, device=device),
            "shuffled": torch.as_tensor(feat["shuffled"], dtype=torch.float64, device=device),
            "h": torch.as_tensor(projected[row["seq"]], dtype=torch.float32),
        })
    return items


def fit_arm(items, arm, block=BLOCK):
    return full.fit_full(items, arm, block)


def evaluate_arm(p, rows, items, arm, block=BLOCK):
    return full.evaluate_full(p, rows, items, arm, block)


def shuffled_from_aligned(aligned, group, source_row_index):
    """Reuse the official stratified permutation; matches position_features exactly."""
    perm = stratified_permutation(np.arange(len(group)), group, SEED + source_row_index)
    return aligned[perm]


def fit_residualizer(train_rows, projected, table, raw_fn, ridge=1e-6, block=BLOCK,
                     orthogonalize=True):
    """Train-only least-squares projection of raw features onto the embedding span.

    Accumulates normal equations block-wise in float64 (no full design matrix).
    Returns (beta, resid_mean, resid_std) so the same projection/z-score applies
    to every cohort. raw_fn(row, i, j, group, h, cohort) -> (n,2) float64.
    When orthogonalize=False (linear-redundancy control) beta is zero and only
    the train raw mean/std are estimated.
    """
    d = 2 * projected[train_rows[0]["seq"]].shape[1]
    beta = np.zeros((d, 2), dtype=np.float64)
    if orthogonalize:
        G = np.zeros((d, d), dtype=np.float64)
        b = np.zeros((d, 2), dtype=np.float64)
        for row in train_rows:
            i, j, group, _ = candidate_frame(row, table)
            h = projected[row["seq"]]
            raw = np.asarray(raw_fn(row, i, j, group, h, "train"), dtype=np.float64)
            for lo, hi, base in base_blocks(h, i, j, block):
                G += base.T @ base
                b += base.T @ raw[lo:hi]
        beta = np.linalg.solve(G + ridge * np.eye(d), b)
    total = 0
    s1 = np.zeros(2, dtype=np.float64)
    s2 = np.zeros(2, dtype=np.float64)
    for row in train_rows:
        i, j, group, _ = candidate_frame(row, table)
        h = projected[row["seq"]]
        raw = np.asarray(raw_fn(row, i, j, group, h, "train"), dtype=np.float64)
        for lo, hi, base in base_blocks(h, i, j, block):
            resid = raw[lo:hi] - base @ beta
            total += resid.shape[0]
            s1 += resid.sum(axis=0)
            s2 += (resid ** 2).sum(axis=0)
    mean = s1 / total
    var = np.maximum(s2 / total - mean ** 2, 1e-12)
    std = np.sqrt(var)
    return beta, mean, std


def apply_residualizer(rows, projected, table, raw_fn, beta, mean, std,
                       orthogonalize=True, cohort="dev", block=BLOCK):
    feats = []
    for row in rows:
        i, j, group, _ = candidate_frame(row, table)
        h = projected[row["seq"]]
        raw = np.asarray(raw_fn(row, i, j, group, h, cohort), dtype=np.float64)
        out = np.empty_like(raw)
        for lo, hi, base in base_blocks(h, i, j, block):
            resid = raw[lo:hi] - base @ beta if orthogonalize else raw[lo:hi]
            out[lo:hi] = (resid - mean) / std
        aligned = out.astype(np.float32)
        shuffled = shuffled_from_aligned(aligned, group, row["source_row_index"])
        feats.append({"aligned": aligned, "shuffled": shuffled})
    return feats


def effects_two_controls(aligned_measure, embedding_measure, shuffled_measure):
    return {
        "embedding": _effect(compare(aligned_measure, embedding_measure)),
        "shuffled": _effect(compare(aligned_measure, shuffled_measure)),
    }


def effects_single_control(candidate_measure, control_measure):
    return {"embedding": _effect(compare(candidate_measure, control_measure))}


def _effect(cmp_result):
    return {"delta": cmp_result["delta_macro"], "ci95": cmp_result["ci95"],
            "n_families": cmp_result["n_families"]}


def verdict(effects, minimum_effect):
    return classify_effects(effects, minimum_effect)


def per_family_delta(candidate_measure, control_measure):
    keys = sorted(candidate_measure["per_family"])
    return {k: candidate_measure["per_family"][k]["f1"] - control_measure["per_family"][k]["f1"]
            for k in keys}


def spearman_with_family_ci(x_by_family, y_by_family, seed=SEED, draws=10000):
    """Spearman rho across families with a family-resampled percentile CI."""
    from scipy.stats import spearmanr
    keys = sorted(x_by_family)
    x = np.array([x_by_family[k] for k in keys], dtype=np.float64)
    y = np.array([y_by_family[k] for k in keys], dtype=np.float64)
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    boots = []
    n = len(keys)
    for _ in range(draws):
        idx = rng.integers(n, size=n)
        if np.ptp(x[idx]) == 0 or np.ptp(y[idx]) == 0:
            continue
        boots.append(spearmanr(x[idx], y[idx]).statistic)
    ci = np.quantile(boots, [0.025, 0.975]).tolist() if boots else [float("nan"), float("nan")]
    return {"rho": rho, "ci95": ci, "n_families": n}