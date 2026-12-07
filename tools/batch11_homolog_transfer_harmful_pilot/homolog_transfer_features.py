"""Task 2: homologous transfer of per-position pairing propensity (harmful positive control).

For each query RNA the highest-scoring donor is selected from the 384 train family
representatives (train rows use leave-one-out to avoid self-label leakage). The donor's
binary paired/unpaired annotation is mapped onto query native positions through a global
sequence alignment (Bio.Align.PairwiseAligner, scoring parameters copied from
batch8/build_dms_pdb_panel.py). Unmapped query positions receive the donor's global paired
fraction. Query labels are never used: the construction is non-circular by design.

Pair features (2 columns, preregistered): [t_i * t_j, (t_i + t_j) / 2].
"""
import _bootstrap  # noqa: F401

import numpy as np
import torch

import scientific_feature_audit as audit
from _common import SEED, feature_sha256

ALIGN_PARAMS = {"match_score": 2.0, "mismatch_score": -1.0,
                "open_gap_score": -5.0, "extend_gap_score": -1.0}


def make_aligner():
    try:
        from Bio.Align import PairwiseAligner
    except ImportError as error:
        raise RuntimeError("BIOPYTHON_UNAVAILABLE_ABORT: install biopython on the compute host; "
                           "no silent fallback is allowed") from error
    aligner = PairwiseAligner()
    for key, value in ALIGN_PARAMS.items():
        setattr(aligner, key, value)
    return aligner


def alignment_mapping(query_seq, donor_seq, aligner):
    alignment = aligner.align(query_seq, donor_seq)[0]
    coords = alignment.coordinates
    mapping, matches, columns, aligned_query = {}, 0, 0, 0
    for k in range(coords.shape[1] - 1):
        q0, q1 = int(coords[0, k]), int(coords[0, k + 1])
        d0, d1 = int(coords[1, k]), int(coords[1, k + 1])
        dq, dd = q1 - q0, d1 - d0
        columns += max(dq, dd)
        if dq and dd:
            if dq != dd:
                raise RuntimeError("unexpected non-diagonal alignment block")
            for off in range(dq):
                mapping[q0 + off] = d0 + off
                matches += int(query_seq[q0 + off] == donor_seq[d0 + off])
            aligned_query += dq
    identity = matches / columns if columns else 0.0
    coverage = aligned_query / len(query_seq) if query_seq else 0.0
    return mapping, identity, coverage


def select_donor(query_row, pool, aligner, exclude_self):
    best_key, best_donor = None, None
    for donor in pool:
        if exclude_self and donor["sequence_id"] == query_row["sequence_id"]:
            continue
        score = float(aligner.score(query_row["seq"], donor["seq"]))
        key = (-score, donor["sequence_id"])
        if best_key is None or key < best_key:
            best_key, best_donor = key, donor
    if best_donor is None:
        raise ValueError("empty donor pool")
    if best_donor["family_id"] == query_row["family_id"]:
        raise RuntimeError(f"SPLIT_VIOLATION donor and query share family "
                           f"{query_row['family_id']} ({query_row['sequence_id']})")
    mapping, identity, coverage = alignment_mapping(query_row["seq"], best_donor["seq"], aligner)
    record = {"query_sequence_id": query_row["sequence_id"],
              "query_family_id": query_row["family_id"],
              "donor_sequence_id": best_donor["sequence_id"],
              "donor_family_id": best_donor["family_id"],
              "score": -best_key[0], "identity": identity, "coverage": coverage,
              "same_family": False, "donor_pool_size": len(pool) - int(exclude_self)}
    return best_donor, mapping, record


def donor_propensity(donor_row):
    values = np.zeros(donor_row["length"], dtype=np.float64)
    for a, b in donor_row["truth"]:
        values[a] = 1.0
        values[b] = 1.0
    return values, float(values.mean())


def transfer_vector(mapping, donor_values, donor_rho, length):
    values = np.full(length, donor_rho, dtype=np.float64)
    for query_pos, donor_pos in mapping.items():
        values[query_pos] = donor_values[donor_pos]
    return values


def pair_transfer_features(values, i, j):
    return np.column_stack((values[i] * values[j], 0.5 * (values[i] + values[j])))


def build_cohort_features(rows, pool, items, aligner, exclude_self, cohort):
    out, donors, hashes = [], [], {}
    for row, rec in zip(rows, items):
        donor, mapping, record = select_donor(row, pool, aligner, exclude_self)
        record["cohort"] = cohort
        donor_values, donor_rho = donor_propensity(donor)
        values = transfer_vector(mapping, donor_values, donor_rho, row["length"])
        i = rec["i"].detach().cpu().numpy()
        j = rec["j"].detach().cpu().numpy()
        aligned = pair_transfer_features(values, i, j)
        group = rec["group"].detach().cpu().numpy()
        shuffled = audit.stratified_permutation(aligned, group, SEED + int(row["source_row_index"]))
        new = dict(rec)
        new["aligned"] = torch.as_tensor(aligned, dtype=torch.float64, device=rec["group"].device)
        new["shuffled"] = torch.as_tensor(shuffled, dtype=torch.float64, device=rec["group"].device)
        out.append(new)
        donors.append(record)
        hashes[row["sequence_id"]] = {"aligned_sha256": feature_sha256(aligned),
                                      "shuffled_sha256": feature_sha256(shuffled)}
    return out, donors, hashes


def _ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    for k in range(1, len(values) + 1):
        if k == len(values) or sorted_values[k] != sorted_values[start]:
            ranks[order[start:k]] = 0.5 * (start + k - 1) + 1.0
            start = k
    return ranks


def spearman(first, second):
    r1, r2 = _ranks(first), _ranks(second)
    if len(r1) < 2 or r1.std() == 0 or r2.std() == 0:
        return 0.0
    return float(np.corrcoef(r1, r2)[0, 1])


def identity_stratification(per_family_delta, identities, seed=SEED, draws=10000):
    """Preregistered P3: median split (ties by family_id) + Spearman with family bootstrap CI."""
    keys = sorted(per_family_delta, key=lambda k: (identities[k], k))
    delta = np.array([per_family_delta[k] for k in keys])
    ident = np.array([identities[k] for k in keys])
    half = len(keys) // 2
    low, high = delta[:half], delta[half:]
    rho = spearman(ident, delta)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(draws):
        take = rng.integers(len(keys), size=len(keys))
        boots.append(spearman(ident[take], delta[take]))
    ci = np.quantile(boots, [0.025, 0.975]).tolist()
    return {"n_families": len(keys), "median_split_low_n": half,
            "median_split_high_n": len(keys) - half,
            "delta_low_identity_half": float(low.mean()),
            "delta_high_identity_half": float(high.mean()),
            "spearman_rho": rho, "spearman_ci95": ci,
            "low_identity_keys": keys[:half], "high_identity_keys": keys[half:]}