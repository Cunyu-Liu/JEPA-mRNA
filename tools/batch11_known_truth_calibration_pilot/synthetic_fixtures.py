"""Synthetic small-data fixtures for CPU tests ONLY. Not scientific conclusions.

The frozen full-rank whitening is degenerate when residues < DIM, so tests run
the reused solver at a reduced embedding dimension (well-conditioned). This
changes no scientific logic: candidate space, objective, decoding, bootstrap and
verdict rules are the imported official implementations.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import numpy as np

import common
import family_full_embedding_motif_probe as full
from family_motif_probe import BPfoldEnergyTable, TABLE
from rnajepa.harness import valid_pair_mask

HERE = Path(__file__).resolve().parent
MIRROR_TABLE = HERE.parent / "batch10_frozen_transfer" / "remote_mirror" / "key.energy"
BASES = "ACGU"


def resolve_table():
    """Portable key.energy resolution for the test fixture only.

    Prefer the local batch10 mirror; otherwise fall back to the registered
    family_motif_probe.TABLE (the remote server path). If neither exists, raise
    loudly -- never silently fabricate a table. The science runner is unchanged
    and keeps using its own --table / common.TABLE default.
    """
    for candidate in (MIRROR_TABLE, Path(TABLE)):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "key.energy not found for synthetic fixture: tried local mirror "
        f"{MIRROR_TABLE} and registered family_motif_probe.TABLE {Path(TABLE)}; "
        "provide one of these (the remote registered path exists on the compute server)")


@contextmanager
def reduced_dim(dim):
    old = (full.DIM, full.WIDTH, full.COMPONENTS)
    full.DIM, full.WIDTH, full.COMPONENTS = dim, 2 * dim, dim
    try:
        yield
    finally:
        full.DIM, full.WIDTH, full.COMPONENTS = old


def _random_seq(rng, length):
    return "".join(rng.choice(list(BASES), size=length))


def _plant_truth(seq, max_pairs=3):
    mask = valid_pair_mask(seq)
    ii, jj = np.nonzero(np.triu(mask, 1))
    chosen, used = [], set()
    for a, b in zip(ii.tolist(), jj.tolist()):
        if b - a < 4 or a in used or b in used:
            continue
        if any(a < c < b < d or c < a < d < b for c, d in chosen):
            continue
        chosen.append((a, b))
        used.update((a, b))
        if len(chosen) >= max_pairs:
            break
    return set(chosen)


def make_panel(dim=16, seed=1, n_train=6, n_dev=4, n_confirm=4, length=24,
               signal_strength=1.0):
    """Synthetic panel. Embeddings carry a mild planted pairing signal so the
    reused official LBFGS (max_iter=1 outer loop + OBJECTIVE_SCALE) converges on
    small data; pure-noise embeddings make that outer pattern stall (a known
    small-data numerical quirk of the frozen solver, not a glue bug). The signal
    makes this a mechanical orchestration fixture, NOT a scientific conclusion.
    """
    rng = np.random.default_rng(seed)
    table = BPfoldEnergyTable(resolve_table())
    rows = []
    for k in range(n_train + n_dev + n_confirm):
        seq = _random_seq(rng, length)
        rows.append({"seq": seq, "truth": _plant_truth(seq), "source_row_index": k,
                     "family_id": f"FAM{k:03d}", "sequence_id": f"SEQ{k:03d}",
                     "name": f"synthetic{k}", "length": length, "cluster_id": f"CLU{k:03d}"})
    train = rows[:n_train]
    dev = rows[n_train:n_train + n_dev]
    confirm = rows[n_train + n_dev:]
    rows_by_cohort = {"train": train, "dev": dev, "confirm": confirm}
    direction = rng.standard_normal(dim)
    direction /= np.linalg.norm(direction)
    embeddings = {}
    for r in rows:
        paired = np.zeros(length)
        for a, b in r["truth"]:
            paired[a] = 1.0
            paired[b] = 1.0
        e = rng.standard_normal((length, dim)) * 0.3 + signal_strength * np.outer(paired, direction)
        embeddings[r["seq"]] = e.astype(np.float32)
    projected, mean, transform, eigenvalues, explained = full.project(train, embeddings, device="cpu")
    return {"rows_by_cohort": rows_by_cohort, "projected": projected, "table": table,
            "dim": dim, "explained": explained}