"""CPU synthetic tests for task 1 injection features. Not scientific conclusions."""
import numpy as np
import pytest

import common
import injection_features as inj
from family_motif_probe import position_features


def _feats(panel, category):
    return inj.construct(category, panel["rows_by_cohort"], panel["projected"], panel["table"])


@pytest.mark.parametrize("category", inj.CATEGORIES)
def test_shapes_finite_and_two_columns(panel, category):
    feats, manifest = _feats(panel, category)
    for cohort, rows in panel["rows_by_cohort"].items():
        assert len(feats[cohort]) == len(rows)
        for f in feats[cohort]:
            assert f["aligned"].shape[1] == 2
            assert f["aligned"].shape == f["shuffled"].shape
            assert np.isfinite(f["aligned"]).all()
            assert np.isfinite(f["shuffled"]).all()
    assert len(manifest["construction_sha256"]) == 64


@pytest.mark.parametrize("category", inj.CATEGORIES)
def test_shuffled_preserves_strata_marginals(panel, category):
    feats, _ = _feats(panel, category)
    for cohort, rows in panel["rows_by_cohort"].items():
        for row, f in zip(rows, feats[cohort]):
            i, j, group, _ = common.candidate_frame(row, panel["table"])
            for g in np.unique(group):
                loc = group == g
                np.testing.assert_array_equal(
                    np.sort(f["aligned"][loc], axis=0), np.sort(f["shuffled"][loc], axis=0))


@pytest.mark.parametrize("category", inj.CATEGORIES)
def test_construction_deterministic_and_hashed(panel, category):
    f1, m1 = _feats(panel, category)
    f2, m2 = _feats(panel, category)
    assert m1["construction_sha256"] == m2["construction_sha256"]
    for cohort in f1:
        for a, b in zip(f1[cohort], f2[cohort]):
            np.testing.assert_array_equal(a["aligned"], b["aligned"])
            np.testing.assert_array_equal(a["shuffled"], b["shuffled"])


def test_hash_changes_with_sigma(panel):
    _, m1 = _feats(panel, "S")
    old = inj.SIGMA
    inj.SIGMA = old + 0.5
    try:
        _, m2 = _feats(panel, "S")
    finally:
        inj.SIGMA = old
    assert m1["construction_sha256"] != m2["construction_sha256"]


@pytest.mark.parametrize("category", ["R", "Z"])
def test_label_free_categories_invariant_to_query_label_permutation(panel, category):
    f1, _ = _feats(panel, category)
    saved = {c: [set(r["truth"]) for r in rows] for c, rows in panel["rows_by_cohort"].items()}
    for rows in panel["rows_by_cohort"].values():
        for row in rows:
            i, j, group, _ = common.candidate_frame(row, panel["table"])
            row["truth"] = row["truth"] ^ {(int(i[0]), int(j[0]))}
    f2, _ = _feats(panel, category)
    for cohort in f1:
        for a, b in zip(f1[cohort], f2[cohort]):
            np.testing.assert_array_equal(a["aligned"], b["aligned"])
    for c in saved:
        for row, truth in zip(panel["rows_by_cohort"][c], saved[c]):
            row["truth"] = truth


@pytest.mark.parametrize("category", ["S", "H"])
def test_label_derived_controls_depend_on_labels(panel, category):
    f1, m1 = _feats(panel, category)
    assert m1["label_derived_control"] is True
    for rows in panel["rows_by_cohort"].values():
        for row in rows:
            i, j, group, _ = common.candidate_frame(row, panel["table"])
            row["truth"] = row["truth"] ^ {(int(i[0]), int(j[0]))}
    f2, _ = _feats(panel, category)
    changed = any(not np.array_equal(a["aligned"], b["aligned"])
                  for cohort in f1 for a, b in zip(f1[cohort], f2[cohort]))
    assert changed


def test_orthogonalization_removes_in_span_signal(panel):
    # R raw = base @ W lies in the embedding span; residualizing it must vanish.
    dim = panel["dim"]
    w = inj.redundancy_matrix(dim)
    raw_fn = inj.make_raw_fn("R", w)
    beta, mean, std = common.fit_residualizer(
        panel["rows_by_cohort"]["train"], panel["projected"], panel["table"],
        raw_fn, orthogonalize=True)
    assert np.max(std) < 1e-5  # var floor 1e-12 -> std floor 1e-6; raw scale is O(1)


def test_shuffled_convention_matches_frozen_position_features(panel):
    row = panel["rows_by_cohort"]["train"][0]
    pf = position_features(row["seq"], row["source_row_index"], panel["table"])
    ours = common.shuffled_from_aligned(pf["aligned"], pf["group"], row["source_row_index"])
    np.testing.assert_array_equal(ours, pf["shuffled"])


def test_resolve_table_portable(tmp_path, monkeypatch):
    import synthetic_fixtures as sf
    mirror = tmp_path / "mirror_key.energy"
    registered = tmp_path / "registered_key.energy"
    # prefer the local mirror when present
    mirror.write_text("# fixture\n")
    registered.write_text("# fixture\n")
    monkeypatch.setattr(sf, "MIRROR_TABLE", mirror)
    monkeypatch.setattr(sf, "TABLE", registered)
    assert sf.resolve_table() == mirror
    # fall back to the registered path when the mirror is absent
    mirror.unlink()
    assert sf.resolve_table() == registered
    # neither present -> loud error, never a silent fabricate
    registered.unlink()
    with pytest.raises(FileNotFoundError):
        sf.resolve_table()