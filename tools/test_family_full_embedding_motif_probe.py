"""Focused tests for family_full_embedding_motif_probe (numerics run on CPU; CUDA gate tested via monkeypatch)."""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import family_full_embedding_motif_probe as M
import family_motif_probe as legacy


class Normalized(dict):
    def __missing__(self, key):
        value = 0.5 + (zlib.crc32(key.encode()) % 1000) / 1000.0
        self[key] = value
        return value


class StubTable:
    def __init__(self):
        self.normalized = Normalized()


def synthetic_panel():
    table = StubTable()
    seqs = ["GGGAAACCCUUUGGGAAACCCUUU", "AAAGGGCCCUUUAAAGGGCCCUUUAA", "GGCAAUGGCCUUGGCAAUGGCCUU"]
    rows, embeddings = [], {}
    rng = np.random.default_rng(M.SEED)
    for index, seq in enumerate(seqs):
        i, j = np.nonzero(np.triu(legacy.valid_pair_mask(seq), k=1))
        truth = {tuple(pair) for pair in np.stack([i, j], axis=1)[::3]}
        rows.append({"seq": seq, "source_row_index": index, "family_id": f"fam{index}",
                     "sequence_id": f"seq{index}", "length": len(seq), "truth": truth})
        embeddings[seq] = rng.normal(size=(len(seq), M.DIM)).astype(np.float32)
    return rows, embeddings, table


def prepared(device="cpu"):
    rows, embeddings, table = synthetic_panel()
    items = M.prepare(rows, embeddings, table, device=device)
    M.assign_weights(items)
    return rows, items


def materialize(items, arm):
    group = torch.cat([r["group"] for r in items])
    y = torch.cat([r["observed"] for r in items])
    w = torch.cat([r["weight"] for r in items])
    xs = []
    for r in items:
        base = M.block_features(r["h"], r["i"], r["j"])
        xs.append(base if arm == "embedding" else torch.cat((base, r[arm]), dim=1))
    return group, y, w, torch.cat(xs)


def random_p(items, arm):
    width = M.WIDTH + (0 if arm == "embedding" else 2)
    return torch.randn(36 + width, dtype=torch.float64) * 0.01


@pytest.mark.parametrize("arm", M.ARMS)
def test_block_prod_diff_bitwise_matches_materialized(arm):
    _, items = prepared()
    for rec in items:
        h, i, j = rec["h"], rec["i"].numpy(), rec["j"].numpy()
        assert h.dtype == torch.float32
        left, right = h.numpy()[i], h.numpy()[j]
        # Reference forms product / absolute difference in float32, then promotes to float64.
        reference = np.concatenate([left * right, np.abs(left - right)], axis=1).astype(np.float64)
        full = M.block_features(h, rec["i"], rec["j"])
        assert full.dtype == torch.float64
        assert torch.equal(full, torch.as_tensor(reference))
        chunks = [M.block_features(h, rec["i"][lo:lo + 7], rec["j"][lo:lo + 7])
                  for lo in range(0, rec["i"].numel(), 7)]
        assert torch.equal(torch.cat(chunks), full)
        x = M.arm_features(rec, h, 0, rec["i"].numel(), arm)
        assert x.dtype == torch.float64
        assert x.shape[1] == M.WIDTH + (0 if arm == "embedding" else 2)
        assert torch.equal(x[:, :M.WIDTH], full)


@pytest.mark.parametrize("arm", M.ARMS)
def test_single_block_logits_grad_match_materialized(arm):
    _, items = prepared()
    p = random_p(items, arm).requires_grad_(True)
    group, y, w, x = materialize(items, arm)
    logits = p[group] + x @ p[36:]
    loss = F.binary_cross_entropy_with_logits(logits, y, weight=w, reduction="sum")
    loss = loss + (M.PENALTY / 2) * p.square().sum()
    loss.backward()
    start = 0
    for rec in items:
        block_logits = p[rec["group"]] + M.arm_features(rec, rec["h"], 0, rec["i"].numel(), arm) @ p[36:]
        assert torch.equal(block_logits, logits[start:start + rec["group"].numel()])
        start += rec["group"].numel()
    single_loss, single_grad = M.objective(p.detach(), items, arm, block=10 ** 9)
    torch.testing.assert_close(single_loss, loss.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(single_grad, p.grad, rtol=1e-10, atol=1e-12)
    blocked_loss, blocked_grad = M.objective(p.detach(), items, arm, block=7)
    torch.testing.assert_close(blocked_loss, single_loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(blocked_grad, single_grad, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("arm", M.ARMS)
def test_analytic_grad_matches_manual_bce_gradient(arm):
    _, items = prepared()
    p = random_p(items, arm)
    group, y, w, x = materialize(items, arm)
    logits = p[group] + x @ p[36:]
    delta = w * (torch.sigmoid(logits) - y)
    manual = torch.zeros_like(p)
    manual[:36].index_add_(0, group, delta)
    manual[36:] = x.T @ delta
    manual += M.PENALTY * p
    _, analytic = M.objective(p, items, arm, block=10 ** 9)
    torch.testing.assert_close(analytic, manual, rtol=1e-10, atol=1e-12)
    manual_loss = (w * F.binary_cross_entropy_with_logits(logits, y, reduction="none")).sum()
    manual_loss = manual_loss + (M.PENALTY / 2) * p.square().sum()
    loss, _ = M.objective(p, items, arm, block=10 ** 9)
    torch.testing.assert_close(loss, manual_loss, rtol=1e-12, atol=1e-12)


def test_energy_arms_reuse_legacy_features():
    assert M.features is legacy.features
    rows, embeddings, table = synthetic_panel()
    items = M.prepare(rows, embeddings, table, device="cpu")
    for row, rec in zip(rows, items):
        reference = legacy.features(row, table)
        assert torch.equal(rec["group"], torch.as_tensor(reference["group"]))
        assert torch.equal(rec["observed"], torch.as_tensor(reference["observed"], dtype=torch.float64))
        assert torch.equal(rec["aligned"], torch.as_tensor(reference["aligned"], dtype=torch.float64))
        assert torch.equal(rec["shuffled"], torch.as_tensor(reference["shuffled"], dtype=torch.float64))
        assert not np.array_equal(reference["aligned"], reference["shuffled"])


def test_bootstrap_reuses_compare():
    assert M.compare is legacy.compare
    candidate = {"per_family": {f"f{k}": {"f1": 0.5 + 0.01 * k} for k in range(12)}}
    control = {"per_family": {f"f{k}": {"f1": 0.4 + 0.005 * k} for k in range(12)}}
    assert M.compare(candidate, control) == legacy.compare(candidate, control)


def test_fit_and_evaluate_block_invariance():
    rows, items = prepared()
    params_a, detail_a = M.fit_full(items, "aligned", block=7)
    params_b, detail_b = M.fit_full(items, "aligned", block=10 ** 9)
    assert detail_a["stop_reason"] == "full_objective_gradient_below_tolerance"
    assert detail_a["history"][-1]["gradient_max_abs"] < M.TOL
    torch.testing.assert_close(params_a, params_b, rtol=1e-8, atol=1e-10)
    measure_a = M.evaluate_full(params_a, rows, items, "aligned", block=7)
    measure_b = M.evaluate_full(params_b, rows, items, "aligned", block=10 ** 9)
    for key in ("tp", "fp", "fn"):
        assert measure_a[key] == measure_b[key]
    assert measure_a["macro_f1"] == pytest.approx(measure_b["macro_f1"], abs=1e-12)


def test_cuda_missing_aborts_with_exact_message(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match=r"^CUDA_UNAVAILABLE_ABORT$"):
        M.require_cuda()
    monkeypatch.setattr(sys, "argv", ["probe", "--fit", "/nonexistent-fit",
                                      "--confirmation", "/nonexistent-confirm",
                                      "--out", "/nonexistent-out"])
    with pytest.raises(RuntimeError, match=r"^CUDA_UNAVAILABLE_ABORT$"):
        M.main()


@pytest.fixture(scope="module")
def whitened():
    # Well-conditioned synthetic panel with more residues than dimensions so the full-rank
    # covariance is positive definite and sqrt-eigenvalue whitening is numerically stable.
    rng = np.random.default_rng(M.SEED)
    train_arr = rng.normal(size=(2 * M.DIM, M.DIM)).astype(np.float32)
    hold_arr = rng.normal(size=(64, M.DIM)).astype(np.float32)
    train = [{"seq": "train"}]
    embeddings = {"train": train_arr, "hold": hold_arr}
    projected, mean, transform, eigenvalues, explained = M.project(train, embeddings, device="cpu")
    return {"train_arr": train_arr, "hold_arr": hold_arr, "projected": projected,
            "mean": mean, "transform": transform, "eigenvalues": eigenvalues,
            "explained": explained}


def test_full_rank_projection_shape_dtype_no_truncation(whitened):
    assert M.COMPONENTS == M.DIM == 1280
    assert whitened["transform"].shape == (1280, 1280)
    assert whitened["mean"].shape == (1280,)
    # Keeping every component explains all variance: nothing is truncated.
    assert whitened["explained"] == pytest.approx(1.0, abs=1e-12)
    for key, arr in (("train", whitened["train_arr"]), ("hold", whitened["hold_arr"])):
        proj = whitened["projected"][key]
        assert proj.dtype == np.float32
        assert proj.shape == (arr.shape[0], M.DIM)


def test_train_eigenvalues_full_spectrum_nonnegative(whitened):
    eigenvalues = whitened["eigenvalues"]
    assert eigenvalues.shape == (1280,)
    assert np.isfinite(eigenvalues).all()
    # Covariance eigenvalues are nonnegative; this well-conditioned panel is positive definite.
    assert (eigenvalues >= 0).all()
    assert (eigenvalues > 0).all()
    # torch.linalg.eigh returns ascending order, matching the [-COMPONENTS:] full-rank slice.
    assert (np.diff(eigenvalues) >= 0).all()


def test_projection_npz_fields_complete(tmp_path, whitened):
    path = tmp_path / "family_full_embedding_projection.npz"
    M.save_projection(path, whitened["mean"], whitened["transform"], whitened["eigenvalues"])
    with np.load(path) as data:
        assert set(data.files) == {"train_mean", "train_transform", "train_eigenvalues"}
        assert data["train_mean"].shape == (1280,)
        assert data["train_transform"].shape == (1280, 1280)
        assert data["train_eigenvalues"].shape == (1280,)
        np.testing.assert_array_equal(data["train_mean"], whitened["mean"])
        np.testing.assert_array_equal(data["train_transform"], whitened["transform"])
        np.testing.assert_array_equal(data["train_eigenvalues"], whitened["eigenvalues"])


def test_whitened_train_covariance_near_identity(whitened):
    z = whitened["projected"]["train"].astype(np.float64)
    np.testing.assert_allclose(z.mean(axis=0), 0.0, atol=1e-5)
    cov = np.cov(z, rowvar=False, ddof=1)
    # sqrt-eigenvalue whitening gives unit per-dimension variance and no correlation.
    np.testing.assert_allclose(np.diag(cov), 1.0, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(cov, np.eye(M.DIM), atol=1e-4)


def test_projection_matches_legacy_centering_and_sqrt_whitening(whitened):
    # Independent reference: same training-mean centering and sqrt-eigenvalue scaling as the
    # old 16-dim protocol, but with all 1280 components (no truncation, no per-dim std norm).
    x = torch.as_tensor(whitened["train_arr"], dtype=torch.float64)
    ref_mean = x.mean(dim=0)
    xc = x - ref_mean
    cov = xc.T @ xc / (len(x) - 1)
    eigenvalues, axes = torch.linalg.eigh(cov)
    ref_transform = axes / eigenvalues.sqrt()
    np.testing.assert_allclose(whitened["mean"], ref_mean.numpy(), rtol=0, atol=0)
    np.testing.assert_allclose(whitened["eigenvalues"], eigenvalues.numpy(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(whitened["transform"], ref_transform.numpy(), rtol=1e-12, atol=1e-14)
    ref_proj = ((x - ref_mean) @ ref_transform).float().numpy()
    np.testing.assert_array_equal(whitened["projected"]["train"], ref_proj)


def test_prepare_stores_projected_float32_embeddings():
    rows, embeddings, table = synthetic_panel()
    items = M.prepare(rows, embeddings, table, device="cpu")
    for row, rec in zip(rows, items):
        assert rec["h"].dtype == torch.float32
        np.testing.assert_array_equal(rec["h"].numpy(), embeddings[row["seq"]])
        x = M.block_features(rec["h"], rec["i"], rec["j"])
        assert x.dtype == torch.float64
        assert x.shape == (rec["i"].numel(), M.WIDTH)


@pytest.mark.parametrize("arm", M.ARMS)
def test_fit_parameter_count_matches_schema(arm):
    _, items = prepared()
    params, details = M.fit_full(items, arm, block=10 ** 9)
    expected = 36 + M.WIDTH + (0 if arm == "embedding" else 2)
    assert params.numel() == expected
    assert len(details["coefs"]) == expected


def test_candidate_count_matches_group_sizes():
    rows, items = prepared()
    n_candidates = sum(rec["group"].numel() for rec in items)
    assert n_candidates == sum(rec["i"].numel() for rec in items)
    for row, rec in zip(rows, items):
        expected = int(np.count_nonzero(np.triu(legacy.valid_pair_mask(row["seq"]), k=1)))
        assert rec["group"].numel() == expected


def _split_measures(embedding_delta, shuffled_delta):
    base = {f"f{k}": 0.5 + 0.01 * k for k in range(12)}
    aligned = {"per_family": {k: {"f1": v} for k, v in base.items()}}
    embedding = {"per_family": {k: {"f1": v - embedding_delta} for k, v in base.items()}}
    shuffled = {"per_family": {k: {"f1": v - shuffled_delta} for k, v in base.items()}}
    return {"aligned": aligned, "embedding": embedding, "shuffled": shuffled}


def test_add_paired_verdicts_top_level_conjunction():
    output = {"dev": _split_measures(0.05, 0.05), "confirm": _split_measures(0.05, 0.05)}
    M.add_paired_verdicts(output)
    assert set(output["dev"]["paired"]) == {"embedding", "shuffled"}
    assert output["dev"]["paired"]["embedding"] == legacy.compare(output["dev"]["aligned"], output["dev"]["embedding"])
    assert output["dev"]["passed"] is True
    assert output["confirm"]["passed"] is True
    assert output["passed"] is True

    # confirm fails one comparison -> top-level passed is False even though dev passes.
    output = {"dev": _split_measures(0.05, 0.05), "confirm": _split_measures(0.05, 0.01)}
    M.add_paired_verdicts(output)
    assert output["dev"]["passed"] is True
    assert output["confirm"]["passed"] is False
    assert output["passed"] is False

    # dev fails the shuffled comparison -> top-level passed is False even though confirm passes.
    output = {"dev": _split_measures(0.05, 0.01), "confirm": _split_measures(0.05, 0.05)}
    M.add_paired_verdicts(output)
    assert output["dev"]["passed"] is False
    assert output["confirm"]["passed"] is True
    assert output["passed"] is False


def test_bootstrap_reuses_legacy_compare_seed():
    assert M.SEED == 20261204
    assert M.compare is legacy.compare