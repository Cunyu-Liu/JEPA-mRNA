"""CPU synthetic end-to-end tests for the task 1 runner + independent readback.

These exercise orchestration/recovery logic on synthetic small data. They are
NOT scientific conclusions about RNA or about the real audit's calibration.
"""
import json

import numpy as np

import calibration_runner as cr
import common
import injection_features as inj
import readback_calibration as rb
from scientific_feature_audit import classify_effects


def test_end_to_end_calibration_and_independent_readback(panel, tmp_path):
    out = tmp_path / "cal"
    result = cr.run_calibration(panel["rows_by_cohort"], panel["projected"], panel["table"],
                                out, device="cpu", synthetic=True)
    for name in ("construction_manifest.json", "spec.json", "metrics.json", "verdict.json",
                 "provenance.json", "calibration_summary.json", "result.json.gz",
                 "arm-embedding.json.gz"):
        assert (out / name).exists(), name
    summary = result["summary"]
    assert summary["synthetic"] is True
    assert 0.0 <= summary["verdict_recovery_accuracy"] <= 1.0
    assert summary["n_recovery_cells"] == 8
    assert "stop_positive_control_failed" in summary
    assert "stop_false_complement_exceeded" in summary
    for category in inj.CATEGORIES:
        assert (out / f"arm-{category}-aligned.json.gz").exists()
        assert (out / f"arm-{category}-shuffled.json.gz").exists()
        for cohort in ("dev", "confirm"):
            assert result["cells"][category][cohort]["verdict"] in (
                "complement", "redundant", "harmful", "inconclusive")
    ok = rb.verify(out, panel["rows_by_cohort"], panel["projected"], panel["table"])
    assert ok is True
    report = json.loads((out / "independent_readback.json").read_text())
    assert report["verified"] and report["n_failed"] == 0


def test_readback_detects_tampered_verdict(panel, tmp_path):
    out = tmp_path / "cal"
    cr.run_calibration(panel["rows_by_cohort"], panel["projected"], panel["table"],
                       out, device="cpu", synthetic=True)
    import gzip
    with gzip.open(out / "result.json.gz", "rt") as stream:
        result = json.load(stream)
    result["cells"]["S"]["dev"]["verdict"] = "redundant"  # tamper
    with gzip.open(out / "result.json.gz", "wt") as stream:
        json.dump(result, stream, allow_nan=False)
    ok = rb.verify(out, panel["rows_by_cohort"], panel["projected"], panel["table"])
    assert ok is False


def test_verdict_and_recovery_logic():
    complement = {"embedding": {"delta": 0.08, "ci95": [0.05, 0.11]},
                  "shuffled": {"delta": 0.07, "ci95": [0.04, 0.10]}}
    redundant = {"embedding": {"delta": 0.001, "ci95": [-0.01, 0.012]},
                 "shuffled": {"delta": -0.002, "ci95": [-0.013, 0.009]}}
    harmful = {"embedding": {"delta": -0.05, "ci95": [-0.06, -0.04]},
               "shuffled": {"delta": 0.02, "ci95": [0.01, 0.03]}}
    assert classify_effects(complement, 0.04) == "complement"
    assert classify_effects(redundant, 0.04) == "redundant"
    assert classify_effects(harmful, 0.04) == "harmful"
    assert cr._matches("null", "redundant") and cr._matches("null", "inconclusive")
    assert not cr._matches("null", "complement")
    assert cr._matches("complement", "complement")
    mixed = {"embedding": {"delta": 0.08, "ci95": [0.05, 0.11]},
             "shuffled": {"delta": -0.05, "ci95": [-0.07, -0.03]}}
    assert cr._hardened_classify(mixed, 0.04) == "mixed"