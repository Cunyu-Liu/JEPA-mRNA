"""CPU synthetic tests for the batch11 homologous-transfer pilot (mechanics only, never science).

Run:
  PYTHONDONTWRITEBYTECODE=1 /Users/liucunyu/anaconda3/bin/python3.13 -m pytest \
    .gap_work/batch11_homolog_transfer_harmful_pilot/test_batch11.py -q
"""
import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _bootstrap  # noqa: F401,E402
import family_full_embedding_motif_probe as full  # noqa: E402
import family_motif_probe as probe  # noqa: E402
import scientific_feature_audit as audit  # noqa: E402
import homolog_transfer_features as ht  # noqa: E402
import run_homolog_transfer as rht  # noqa: E402
import readback_batch11 as rb  # noqa: E402
import _common  # noqa: E402
from make_smoke_fixtures import build_fixture, TABLE  # noqa: E402


def runner_args(splits_path, embeddings_path, out_dir, resume=False):
    return argparse.Namespace(
        fit=None, confirmation=None, shard=None,
        splits_json=splits_path, embeddings_npz=embeddings_path,
        no_projection=True, device="cpu", block=full.BLOCK, table=TABLE,
        resume=resume, out_dir=out_dir)


@pytest.fixture(scope="session")
def fixture_paths(tmp_path_factory):
    return build_fixture(tmp_path_factory.mktemp("fixture"))


@pytest.fixture(scope="session")
def cohorts(fixture_paths):
    splits_path, embeddings_path = fixture_paths
    args = runner_args(splits_path, embeddings_path, None)
    splits, rows, embeddings, info = _common.load_override(args)
    table = full.BPfoldEnergyTable(TABLE)
    items = {key: full.prepare(mols, embeddings, table, device="cpu")
             for key, mols in rows.items()}
    return splits, rows, items


def test_solver_reuse_identity():
    assert rht.full is full
    assert rht.full.fit_full is full.fit_full
    assert rht.full.evaluate_full is full.evaluate_full
    assert rht.probe.compare is probe.compare
    assert ht.audit.stratified_permutation is audit.stratified_permutation


def test_objective_scale_version_compatibility(tmp_path, monkeypatch):
    # The remote final solver lacks OBJECTIVE_SCALE (local intermediate mirror has it).
    # Manifest must record the actual value or null; fabrication must be rejected.
    base = {"seed": 20261204, "l2": 0.001, "gradient_tolerance": 1e-7}
    assert _common.solver_objective_scale() == getattr(full, "OBJECTIVE_SCALE", None)
    monkeypatch.delattr(full, "OBJECTIVE_SCALE", raising=False)
    assert _common.solver_objective_scale() is None
    absent_ok = rb.Checks()
    rb.check_protocol(absent_ok, {**base, "objective_scale": None})
    assert absent_ok.passed
    fabricated = rb.Checks()
    rb.check_protocol(fabricated, {**base, "objective_scale": 1e4})
    assert not fabricated.passed
    checkpoint = tmp_path / "fake.arm-aligned.json.gz"
    record = {"arm": "aligned", "seed": 20261204, "l2": 0.001, "gradient_tolerance": 1e-7,
              "fit": {"coefs": [0.0] * (36 + 2562),
                      "stop_reason": "full_objective_gradient_below_tolerance"}}
    with gzip.open(checkpoint, "wt") as stream:
        json.dump(record, stream)
    final_version = rb.Checks()
    rb.check_checkpoint(final_version, checkpoint, "aligned", 2562, expected_scale=None)
    assert final_version.passed


def test_fixture_source_priority_and_synthetic_fallback(tmp_path, monkeypatch):
    import make_smoke_fixtures as msf
    # Local gz present (this machine): highest priority.
    if msf.LOCAL_SOURCE.is_file():
        label, rows = msf.read_source()
        assert label == "local_source_supervision_gz" and len(rows) > 0
    # Remote plain jsonl branch.
    synthetic = msf.synthetic_rows(14)
    remote_file = tmp_path / "fit.jsonl"
    remote_file.write_text("".join(json.dumps(r) + "\n" for r in synthetic))
    monkeypatch.setattr(msf, "LOCAL_SOURCE", tmp_path / "absent.gz")
    monkeypatch.setattr(msf, "REMOTE_SOURCE", remote_file)
    label, rows = msf.read_source()
    assert label == "remote_family_supervised_heads_fit_jsonl" and len(rows) == 14
    # Neither source present: explicit synthetic fallback, never silent.
    monkeypatch.setattr(msf, "REMOTE_SOURCE", tmp_path / "absent.jsonl")
    label, chosen = msf.pick_rows()
    assert label == "synthetic_fallback" and len(chosen) == 14
    for row in chosen:
        assert set(row["seq"]) <= set("ACGU")
        assert msf.MIN_LEN <= len(row["seq"]) <= msf.MAX_LEN and row["pairs"]
    assert all(r["name"].startswith("SYN_SMOKE_") for r in chosen)


def test_fixture_table_unavailable_is_loud(tmp_path, monkeypatch):
    import make_smoke_fixtures as msf
    import family_motif_probe as probe_module
    monkeypatch.setattr(msf, "LOCAL_TABLE", tmp_path / "absent.energy")
    monkeypatch.setattr(probe_module, "TABLE", tmp_path / "absent_server.energy")
    with pytest.raises(RuntimeError, match="KEY_ENERGY_TABLE_UNAVAILABLE"):
        msf.resolve_table()


def test_checkpoint_compat_schema_and_version_independence(tmp_path, monkeypatch):
    # Runner must use the pilot-local checkpoint helpers, not solver-module attributes
    # (the remote final solver lacks arm_checkpoint_path/write/read_arm_checkpoint).
    assert rht.arm_checkpoint_path is _common.arm_checkpoint_path
    assert rht.write_arm_checkpoint is _common.write_arm_checkpoint
    assert rht.read_arm_checkpoint is _common.read_arm_checkpoint
    payload = {"arm": "aligned",
               "fit": {"coefs": [0.0] * (36 + 2562),
                       "stop_reason": "full_objective_gradient_below_tolerance"},
               "feature_hashes": {"x": "y"}}
    path = _common.arm_checkpoint_path(tmp_path / "result.json.gz", "aligned")
    assert path.name == "result.json.gz.arm-aligned.json.gz"
    _common.write_arm_checkpoint(path, payload)
    assert not path.with_name(path.name + ".tmp").exists()
    record = _common.read_arm_checkpoint(path, "aligned")
    assert record["arm"] == "aligned" and record["seed"] == 20261204
    assert record["l2"] == 0.001 and record["gradient_tolerance"] == 1e-7
    # Schema identical to the intermediate mirror's own writer when it exists.
    if hasattr(full, "write_arm_checkpoint"):
        reference = tmp_path / "reference.json.gz"
        full.write_arm_checkpoint(reference, payload)
        assert rb.read_json_gz(reference) == record
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        _common.read_arm_checkpoint(path, "shuffled")
    # Remote final version: no OBJECTIVE_SCALE -> field omitted, never fabricated.
    monkeypatch.delattr(full, "OBJECTIVE_SCALE", raising=False)
    final_path = tmp_path / "final.json.gz"
    _common.write_arm_checkpoint(final_path, payload)
    final_record = _common.read_arm_checkpoint(final_path, "aligned")
    assert "objective_scale" not in final_record
    checks = rb.Checks()
    rb.check_checkpoint(checks, final_path, "aligned", 2562, expected_scale=None)
    assert checks.passed


def _donor_row(seq, pairs, ident, family):
    return {"sequence_id": ident, "family_id": family, "name": ident, "seq": seq,
            "length": len(seq), "truth": {tuple(p) for p in pairs}, "source_row_index": 0}


def test_donor_selection_picks_designed_homolog():
    aligner = ht.make_aligner()
    base = "ACGUAGCAUCGGAUCCGAUACGGAUCAAGGCU"
    query_seq = base[:5] + ("A" if base[5] != "A" else "C") + base[6:]
    query = _donor_row(query_seq, [(0, 31)], "query", "FAM_Q")
    pool = [_donor_row("GGGGCCCCAAAACCCCGGGGAAAACCCCUUUU", [(0, 31)], "far", "FAM_A"),
            _donor_row(base, [(1, 30)], "homolog", "FAM_B"),
            _donor_row("AAAAAACCCCCCUUUUUUGGGGGGAAAAAACCCC", [(2, 29)], "far2", "FAM_C")]
    donor, mapping, record = ht.select_donor(query, pool, aligner, exclude_self=False)
    assert donor["sequence_id"] == "homolog"
    assert record["coverage"] == 1.0
    assert record["identity"] == pytest.approx((len(base) - 1) / len(base))
    assert mapping[5] == 5


def test_exact_copy_transfer_and_pair_features():
    aligner = ht.make_aligner()
    seq = "GCGAAAUUCGCGAAAUUCGCGAAAUUCGCG"
    pairs = [(0, 29), (1, 28), (2, 27)]
    donor = _donor_row(seq, pairs, "donor", "FAM_D")
    query = _donor_row(seq, [], "query", "FAM_Q")
    picked, mapping, record = ht.select_donor(query, [donor], aligner, exclude_self=False)
    assert record["identity"] == 1.0 and record["coverage"] == 1.0
    values, rho = ht.donor_propensity(donor)
    assert rho == pytest.approx(6 / len(seq))
    transferred = ht.transfer_vector(mapping, values, rho, len(seq))
    np.testing.assert_array_equal(transferred, values)
    i, j = np.array([0, 1, 5]), np.array([29, 28, 27])
    features = ht.pair_transfer_features(transferred, i, j)
    np.testing.assert_allclose(features[0], [1.0, 1.0])
    np.testing.assert_allclose(features[2], [0.0, 0.5])


def test_train_leave_one_out_and_empty_pool():
    aligner = ht.make_aligner()
    seq = "ACGUACGUACGUACGUACGUACGUACGUACGU"
    row = _donor_row(seq, [(0, 31)], "self", "FAM_S")
    with pytest.raises(ValueError):
        ht.select_donor(row, [row], aligner, exclude_self=True)
    other = _donor_row(seq[::-1], [(1, 30)], "other", "FAM_O")
    donor, _, _ = ht.select_donor(row, [row, other], aligner, exclude_self=True)
    assert donor["sequence_id"] == "other"


def test_same_family_is_split_violation():
    aligner = ht.make_aligner()
    seq = "ACGUACGUACGUACGUACGUACGUACGUACGU"
    row = _donor_row(seq, [(0, 31)], "query", "FAM_SAME")
    donor = _donor_row(seq, [(1, 30)], "donor", "FAM_SAME")
    with pytest.raises(RuntimeError, match="SPLIT_VIOLATION"):
        ht.select_donor(row, [donor], aligner, exclude_self=False)


def test_query_labels_never_enter_features(cohorts):
    _, rows, items = cohorts
    aligner = ht.make_aligner()
    original, _, hashes_a = ht.build_cohort_features(
        rows["confirm"], rows["train"], items["confirm"], aligner, False, "confirm")
    mutated = []
    for row in rows["confirm"]:
        clone = dict(row)
        clone["truth"] = set()
        mutated.append(clone)
    _, _, hashes_b = ht.build_cohort_features(
        mutated, rows["train"], items["confirm"], aligner, False, "confirm")
    assert hashes_a == hashes_b


def test_shuffle_preserves_stratum_multisets(cohorts):
    _, rows, items = cohorts
    aligner = ht.make_aligner()
    built, _, _ = ht.build_cohort_features(
        rows["confirm"], rows["train"], items["confirm"], aligner, False, "confirm")
    for rec, new in zip(items["confirm"], built):
        group = rec["group"].numpy()
        aligned = new["aligned"].numpy()
        shuffled = new["shuffled"].numpy()
        for stratum in np.unique(group):
            take = np.flatnonzero(group == stratum)
            np.testing.assert_array_equal(np.sort(aligned[take], axis=0),
                                          np.sort(shuffled[take], axis=0))
        assert not np.array_equal(aligned, shuffled)


def test_spearman_matches_scipy():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(3)
    for _ in range(5):
        first = rng.integers(0, 5, size=40).astype(float)
        second = rng.normal(size=40)
        assert ht.spearman(first, second) == pytest.approx(spearmanr(first, second).statistic, abs=1e-12)


def test_readback_rho_matches_independent_algorithm():
    rng = np.random.default_rng(9)
    for _ in range(5):
        first = rng.integers(0, 4, size=30).astype(float)
        second = rng.normal(size=30)
        assert ht.spearman(first, second) == pytest.approx(rb.rho_recompute(first, second), abs=1e-12)


def test_readback_bootstrap_matches_legacy_compare():
    rng = np.random.default_rng(5)
    families = {f"F{i:03d}": {"f1": float(rng.uniform())} for i in range(23)}
    other = {k: {"f1": float(rng.uniform())} for k in families}
    legacy = probe.compare({"per_family": families}, {"per_family": other})
    independent = rb.paired_recompute({"per_family": families}, {"per_family": other})
    assert legacy["delta_macro"] == pytest.approx(independent["delta_macro"], abs=1e-12)
    np.testing.assert_allclose(legacy["ci95"], independent["ci95"], atol=1e-9)


@pytest.fixture(scope="session")
def homolog_run(fixture_paths, tmp_path_factory):
    splits_path, embeddings_path = fixture_paths
    out_dir = tmp_path_factory.mktemp("homolog_run")
    args = runner_args(splits_path, embeddings_path, out_dir)
    output = rht.run_transfer(args)
    return out_dir, args, output


def test_homolog_end_to_end_schema(homolog_run):
    out_dir, args, output = homolog_run
    assert output["protocol"] == "batch11_homolog_transfer_harmful_positive_control"
    assert set(output["predictions"]) == {"P1_train_apparent_complement",
                                          "P2_confirm_harmful_primary",
                                          "P3_harm_increases_as_identity_drops",
                                          "P4_shuffle_relieves_harm"}
    assert output["verdict"] in ("harmful_positive_control_confirmed",
                                 "no_harmful_signal_at_observed_identities",
                                 "harmful_signal_P4_not_met")
    donors = output["donors"]
    assert len(donors) == 14
    assert all(d["same_family"] is False for d in donors)
    train_ids = set(output["splits"]["train"].values())
    assert all(d["donor_sequence_id"] in train_ids for d in donors)
    assert all(d["donor_sequence_id"] != d["query_sequence_id"] for d in donors)
    assert (out_dir / "donor_table.jsonl").exists()
    for arm in ("embedding", "aligned", "shuffled"):
        assert output["fit"][arm]["stop_reason"] == "full_objective_gradient_below_tolerance"


def test_homolog_readback(homolog_run, fixture_paths):
    out_dir, _, _ = homolog_run
    args = argparse.Namespace(splits_json=fixture_paths[0], fit=None, confirmation=None)
    checks = rb.readback_homolog(out_dir, args, {})
    report = checks.report()
    assert report["verified"], [c for c in report["checks"] if not c["ok"]]


def test_homolog_resume_reuses_checkpoints(homolog_run, fixture_paths, tmp_path):
    out_dir, _, output = homolog_run
    copied = tmp_path / "resumed"
    shutil.copytree(out_dir, copied)
    args = runner_args(fixture_paths[0], fixture_paths[1], copied, resume=True)
    again = rht.run_transfer(args)
    assert again["verdict"] == output["verdict"]
    assert again["resumed_arms"] == ["embedding", "aligned", "shuffled"]
    assert again["predictions"]["P2_confirm_harmful_primary"] == \
        output["predictions"]["P2_confirm_harmful_primary"]


def test_homolog_readback_rejects_tampering(homolog_run, fixture_paths, tmp_path):
    out_dir, _, _ = homolog_run
    tampered = tmp_path / "tampered_homolog"
    shutil.copytree(out_dir, tampered)
    result = rb.read_json_gz(tampered / "result.json.gz")
    result["predictions"]["P2_confirm_harmful_primary"]["delta_macro"] -= 0.5
    with gzip.open(tampered / "result.json.gz", "wt") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
    args = argparse.Namespace(splits_json=fixture_paths[0], fit=None, confirmation=None)
    checks = rb.readback_homolog(tampered, args, {})
    assert not checks.passed