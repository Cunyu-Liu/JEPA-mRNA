"""Synthetic tests for compare_full_vs_16d_probe (CPU only; no fitting module is imported)."""
from __future__ import annotations

import ast
import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import compare_full_vs_16d_probe as C

ARMS = ("embedding", "aligned", "shuffled")
CONTROLS = ("embedding", "shuffled")
TRAIN_FAMILIES = ("RFt0", "RFt1")
DEV_FAMILIES = ("RFd0", "RFd1", "RFd2", "RFd3")
CONFIRM_FAMILIES = ("RFc0", "RFc1", "RFc2")


def sid(family):
    return f"bprna_tr1c:syn#{family}"


def measure_from_counts(counts):
    per_family, totals = {}, [0, 0, 0]
    for family, (t, f, n) in counts.items():
        f1 = 2 * t / (2 * t + f + n) if (t + f + n) else 1.0
        per_family[family] = {"id": sid(family), "tp": t, "fp": f, "fn": n,
                              "f1": f1, "pred_pairs": []}
        totals[0] += t
        totals[1] += f
        totals[2] += n
    tp, fp, fn = totals
    return {"tp": tp, "fp": fp, "fn": fn,
            "micro_precision": tp / max(1, tp + fp), "micro_recall": tp / max(1, tp + fn),
            "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "macro_f1": float(np.mean([r["f1"] for r in per_family.values()])),
            "per_family": per_family}


def reference_paired(aligned, control):
    keys = sorted(aligned["per_family"])
    diff = np.array([aligned["per_family"][k]["f1"] - control["per_family"][k]["f1"]
                     for k in keys])
    rng = np.random.default_rng(20261204)
    boots = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
    return {"delta_macro": float(diff.mean()),
            "ci95": np.percentile(boots, [2.5, 97.5]).tolist(), "n_families": len(keys)}


def default_counts():
    dev_controls = {
        "embedding": {"RFd0": (6, 4, 4), "RFd1": (6, 4, 4),
                      "RFd2": (5, 5, 5), "RFd3": (7, 3, 3)},
        "shuffled": {"RFd0": (5, 5, 5), "RFd1": (4, 6, 6),
                     "RFd2": (5, 5, 5), "RFd3": (6, 4, 4)},
    }
    confirm_controls = {
        "embedding": {"RFc0": (6, 4, 4), "RFc1": (5, 5, 5), "RFc2": (6, 4, 4)},
        "shuffled": {"RFc0": (5, 5, 5), "RFc1": (4, 6, 6), "RFc2": (5, 5, 5)},
    }
    probe16 = {
        "dev": {"aligned": {"RFd0": (9, 1, 1), "RFd1": (8, 2, 2),
                            "RFd2": (7, 3, 3), "RFd3": (10, 0, 0)}, **dev_controls},
        "confirm": {"aligned": {"RFc0": (9, 1, 1), "RFc1": (8, 2, 2),
                                "RFc2": (9, 1, 1)}, **confirm_controls},
    }
    full = {
        "dev": {"aligned": {"RFd0": (10, 0, 0), "RFd1": (9, 1, 1),
                            "RFd2": (8, 2, 2), "RFd3": (10, 0, 0)},
                **copy.deepcopy(dev_controls)},
        "confirm": {"aligned": {"RFc0": (10, 0, 0), "RFc1": (9, 1, 1),
                                "RFc2": (10, 0, 0)},
                    **copy.deepcopy(confirm_controls)},
    }
    return {"full": full, "probe16": probe16}


def build_result(counts, components):
    splits = {"train": {f: sid(f) for f in TRAIN_FAMILIES},
              "dev": {f: sid(f) for f in DEV_FAMILIES},
              "confirm": {f: sid(f) for f in CONFIRM_FAMILIES}}
    result = {"protocol": "synthetic", "components": components, "splits": splits,
              "dev": {}, "confirm": {}}
    if components == 1280:
        result["embedding_dim"] = 1280
    for split in ("dev", "confirm"):
        measures = {arm: measure_from_counts(counts[split][arm]) for arm in ARMS}
        measures["paired"] = {c: reference_paired(measures["aligned"], measures[c])
                              for c in CONTROLS}
        measures["passed"] = all(e["delta_macro"] >= 0.02 and e["ci95"][0] > 0
                                 for e in measures["paired"].values())
        result[split] = measures
    result["passed"] = bool(result["dev"]["passed"] and result["confirm"]["passed"])
    return result


def build_fixture(counts=None):
    counts = default_counts() if counts is None else counts
    return {"full": build_result(counts["full"], 1280),
            "probe16": build_result(counts["probe16"], 16)}


def run_compare(fixture):
    return C.compare_results(fixture["full"], fixture["probe16"])


def write_fixture(tmp_path, fixture):
    paths = {"full": tmp_path / "full.json.gz", "probe16": tmp_path / "probe16.json.gz"}
    for key, obj in fixture.items():
        with gzip.open(paths[key], "wt") as stream:
            json.dump(obj, stream)
    return paths


def run_cli(paths, out=None):
    command = [sys.executable, str(HERE / "compare_full_vs_16d_probe.py"),
               "--full", str(paths["full"]), "--probe16", str(paths["probe16"])]
    if out is not None:
        command += ["--out", str(out)]
    return subprocess.run(command, capture_output=True, text=True)


def test_consistent_splits_and_passing_verdicts():
    fixture = build_fixture()
    report = run_compare(fixture)
    assert report["errors"] == []
    assert report["splits_match"] is True
    assert all(rep["match"] for rep in report["splits"].values())
    assert report["splits"]["train"]["n_families_full"] == 2
    assert report["passed"] is True
    assert report["verdicts"]["full"]["passed"] is True
    assert report["verdicts"]["probe16"]["passed"] is True


def test_metrics_extraction_matches_stored_values():
    fixture = build_fixture()
    report = run_compare(fixture)
    for split in ("dev", "confirm"):
        for arm in ARMS:
            for label in ("full", "probe16"):
                stored = fixture[label][split][arm]
                got = report["metrics"][split][arm][label]
                for key in ("macro_f1", "micro_f1", "micro_precision", "micro_recall",
                            "tp", "fp", "fn"):
                    assert got[key] == stored[key]
                change = report["metrics"][split][arm]["change"]
                assert change["macro_f1"] == pytest.approx(
                    fixture["full"][split][arm]["macro_f1"]
                    - fixture["probe16"][split][arm]["macro_f1"])
                assert change["tp"] == (fixture["full"][split][arm]["tp"]
                                        - fixture["probe16"][split][arm]["tp"])


def test_paired_recomputation_matches_reference_and_effect_change():
    fixture = build_fixture()
    report = run_compare(fixture)
    for split in ("dev", "confirm"):
        for control in CONTROLS:
            for label in ("full", "probe16"):
                reference = reference_paired(fixture[label][split]["aligned"],
                                             fixture[label][split][control])
                got = report["paired"][split][label][control]
                assert got["delta_macro"] == pytest.approx(reference["delta_macro"], abs=1e-12)
                assert got["ci95"] == pytest.approx(reference["ci95"], abs=1e-12)
                assert got["n_families"] == reference["n_families"]
                assert got["passed"] is True
            effect = report["effect_change"][split][control]
            full_delta = report["paired"][split]["full"][control]["delta_macro"]
            probe_delta = report["paired"][split]["probe16"][control]["delta_macro"]
            assert effect["delta_macro_change"] == pytest.approx(full_delta - probe_delta)
            assert effect["delta_macro_full"] == pytest.approx(full_delta)
            assert effect["delta_macro_probe16"] == pytest.approx(probe_delta)
            # Full-rank aligned arm is strictly better here, controls unchanged.
            assert effect["delta_macro_change"] > 0
            assert effect["aligned_macro_full"] > effect["aligned_macro_probe16"]
            assert effect["control_macro_full"] == effect["control_macro_probe16"]


def test_split_id_mismatch_fails_and_skips_paired():
    fixture = build_fixture()
    fixture["full"]["splits"]["dev"]["RFd0"] = "other_sequence"
    report = run_compare(fixture)
    assert report["splits_match"] is False
    assert report["splits"]["dev"]["match"] is False
    assert report["splits"]["dev"]["id_mismatches"] == ["RFd0"]
    assert report["splits"]["confirm"]["match"] is True
    assert report["paired"]["dev"] is None
    assert report["effect_change"]["dev"] is None
    assert report["passed"] is False
    assert any("splits.dev differ" in e for e in report["errors"])


def test_split_missing_family_fails():
    fixture = build_fixture()
    del fixture["probe16"]["splits"]["confirm"]["RFc2"]
    report = run_compare(fixture)
    assert report["splits"]["confirm"]["missing_in_probe16"] == ["RFc2"]
    assert report["splits_match"] is False
    assert report["passed"] is False
    assert any("splits.confirm differ" in e for e in report["errors"])


def test_train_split_mismatch_also_fails():
    fixture = build_fixture()
    fixture["full"]["splits"]["train"]["RFt1"] = "other_sequence"
    report = run_compare(fixture)
    assert report["splits"]["train"]["match"] is False
    assert report["splits_match"] is False
    assert report["passed"] is False
    # Eval splits still comparable when only train differs.
    assert report["paired"]["dev"] is not None


@pytest.mark.parametrize("tamper,fragment", [
    (lambda f: f["full"]["dev"]["aligned"].__setitem__("macro_f1", 0.99), "macro_f1"),
    (lambda f: f["probe16"]["confirm"]["shuffled"].__setitem__("micro_f1", 0.99), "micro_f1"),
    (lambda f: f["full"]["dev"]["embedding"].__setitem__("tp", 999), "aggregate tp"),
    (lambda f: f["full"]["dev"]["aligned"]["per_family"]["RFd0"].__setitem__("f1", 0.5),
     "f1 inconsistent"),
    (lambda f: f["probe16"]["dev"]["paired"]["embedding"].__setitem__("delta_macro", 0.99),
     "delta_macro"),
    (lambda f: f["full"]["confirm"]["paired"]["shuffled"]["ci95"].__setitem__(0, -0.5),
     "ci95"),
    (lambda f: f["full"]["dev"].__setitem__("passed", False), "stored passed"),
    (lambda f: f["probe16"].__setitem__("passed", False), "top-level passed"),
    (lambda f: f["full"]["dev"]["aligned"]["per_family"]["RFd0"].__setitem__("id", "wrong"),
     "id differs"),
    (lambda f: f["probe16"]["dev"]["aligned"]["per_family"].pop("RFd3"), "per_family keys"),
])
def test_tampered_numbers_are_flagged(tamper, fragment):
    fixture = build_fixture()
    tamper(fixture)
    report = run_compare(fixture)
    assert report["passed"] is False
    assert any(fragment in e for e in report["errors"])


def test_failing_effect_verdict_is_consistent_but_not_passed():
    counts = default_counts()
    # Full-rank aligned collapses onto the embedding control on confirm: delta 0, CI spans 0.
    counts["full"]["confirm"]["aligned"] = copy.deepcopy(counts["full"]["confirm"]["embedding"])
    fixture = build_fixture(counts)
    assert fixture["full"]["passed"] is False
    report = run_compare(fixture)
    assert report["errors"] == []
    assert report["splits_match"] is True
    assert report["verdicts"]["full"]["confirm"] is False
    assert report["verdicts"]["full"]["dev"] is True
    assert report["passed"] is False
    effect = report["effect_change"]["confirm"]["embedding"]
    assert effect["delta_macro_full"] == pytest.approx(0.0)
    assert effect["passed_full"] is False


def test_legacy_probe16_without_top_level_passed_is_derived():
    fixture = build_fixture()
    del fixture["probe16"]["passed"]  # legacy 16-component schema has no top-level field
    report = run_compare(fixture)
    assert report["errors"] == []
    assert report["verdicts"]["probe16"]["top_level_passed_present"] is False
    assert report["verdicts"]["probe16"]["passed"] is True
    assert report["verdicts"]["full"]["top_level_passed_present"] is True
    assert report["passed"] is True


def test_legacy_probe16_derived_failing_verdict():
    counts = default_counts()
    counts["probe16"]["confirm"]["aligned"] = copy.deepcopy(
        counts["probe16"]["confirm"]["shuffled"])
    fixture = build_fixture(counts)
    del fixture["probe16"]["passed"]
    report = run_compare(fixture)
    assert report["errors"] == []
    assert report["verdicts"]["probe16"]["passed"] is False
    assert report["passed"] is False


def test_verdict_threshold_boundaries():
    assert C.verdict({"delta_macro": 0.02, "ci95": [0.001, 0.1]}) is True
    assert C.verdict({"delta_macro": 0.0199, "ci95": [0.001, 0.1]}) is False
    assert C.verdict({"delta_macro": 0.05, "ci95": [0.0, 0.1]}) is False
    assert C.verdict({"delta_macro": 0.05, "ci95": [-0.01, 0.1]}) is False


def test_bootstrap_matches_legacy_compare():
    mirror = HERE.parent / ".round57_work" / "remote_code" / "src"
    if mirror.is_dir() and str(mirror) not in sys.path:
        sys.path.insert(0, str(mirror))
    try:
        import family_motif_probe as legacy
    except ImportError:
        pytest.skip("legacy family_motif_probe unavailable")
    rng = np.random.default_rng(7)
    keys = [f"f{k}" for k in range(9)]
    aligned = {k: float(rng.random()) for k in keys}
    control = {k: float(rng.random()) for k in keys}
    reference = legacy.compare({"per_family": {k: {"f1": v} for k, v in aligned.items()}},
                               {"per_family": {k: {"f1": v} for k, v in control.items()}})
    assert C.paired_bootstrap({"per_family": {k: {"f1": v} for k, v in aligned.items()}},
                              {"per_family": {k: {"f1": v} for k, v in control.items()}}) == reference


def test_empty_truth_and_prediction_score_one():
    measure = measure_from_counts({"RFx0": (0, 0, 0), "RFx1": (0, 3, 2)})
    assert measure["per_family"]["RFx0"]["f1"] == 1.0
    assert measure["per_family"]["RFx1"]["f1"] == 0.0
    assert measure["macro_f1"] == 0.5


def test_comparison_does_not_import_fitting_implementation():
    tree = ast.parse((HERE / "compare_full_vs_16d_probe.py").read_text())
    banned = ("family_full_embedding_motif_probe", "family_motif_probe",
              "family_embedding_motif_probe", "torch", "rnajepa")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith(banned) for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or not node.module.startswith(banned)
    assert not hasattr(C, "fit_full")
    assert not hasattr(C, "objective")


def test_cli_passed_exit_zero_and_out_file(tmp_path):
    paths = write_fixture(tmp_path, build_fixture())
    out = tmp_path / "report.json.gz"
    proc = run_cli(paths, out=out)
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["passed"] is True
    assert report["errors"] == []
    with gzip.open(out, "rt") as stream:
        assert json.load(stream) == report


def test_cli_failing_verdict_exit_one(tmp_path):
    counts = default_counts()
    counts["full"]["confirm"]["aligned"] = copy.deepcopy(counts["full"]["confirm"]["embedding"])
    paths = write_fixture(tmp_path, build_fixture(counts))
    proc = run_cli(paths)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["passed"] is False
    assert report["errors"] == []


def test_cli_split_mismatch_exit_one(tmp_path):
    fixture = build_fixture()
    fixture["full"]["splits"]["dev"]["RFd0"] = "other_sequence"
    paths = write_fixture(tmp_path, fixture)
    proc = run_cli(paths)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["splits_match"] is False


def test_cli_missing_input_exit_one(tmp_path):
    paths = write_fixture(tmp_path, build_fixture())
    paths["full"].unlink()
    proc = run_cli(paths)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["passed"] is False
    assert any("input read failed" in e for e in report["errors"])


def test_plain_json_inputs_supported(tmp_path):
    fixture = build_fixture()
    paths = {}
    for key, obj in fixture.items():
        paths[key] = tmp_path / f"{key}.json"
        paths[key].write_text(json.dumps(obj))
    proc = run_cli(paths)
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["passed"] is True