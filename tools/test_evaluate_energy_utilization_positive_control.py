import json

import pytest

from evaluate_energy_utilization_positive_control import (
    build_adjudication,
    mechanism_summary,
)


def positive_control(author=0.634, contra=0.6297, verdict="PASS_AUTHOR_RELEASE_REPRODUCED_AND_REPLAY_DISTINCT"):
    return {
        "verdict": verdict,
        "systems": {
            "bpfold_author_release": {"registry_match": True, "metrics": {"micro_f1": author}},
            "contrafold_mea": {"registry_match": True, "metrics": {"micro_f1": contra}},
        },
    }


def failing_gate():
    return {
        "seed": 0,
        "passed": False,
        "paired": {
            "no_energy": {"n_families": 346, "delta_macro": -0.004, "ci95": [-0.008, -0.0001]},
            "shuffled": {"n_families": 346, "delta_macro": 0.007, "ci95": [0.002, 0.013]},
        },
    }


def stratum(p1=False, p2=True):
    return {
        "predictions": {
            "P1_stem_interior_gt_other": {"passed": p1, "delta": -0.025, "ci95": [-0.081, 0.028]},
            "P2_wobble_gt_canonical": {"passed": p2, "delta": 0.108, "ci95": [0.0046, 0.228]},
        }
    }


def test_mechanism_summary_marks_below_threshold():
    summary = mechanism_summary("joint_training", failing_gate())
    assert summary["all_controls_below_threshold"] is True
    assert summary["effects"]["no_energy"]["meets_minimum_effect"] is False
    assert summary["effects"]["shuffled"]["meets_minimum_effect"] is False


def test_mechanism_summary_marks_passing_effect():
    gate = {
        "seed": 0,
        "passed": True,
        "paired": {
            "no_energy": {"n_families": 346, "delta_macro": 0.03, "ci95": [0.01, 0.05]},
            "shuffled": {"n_families": 346, "delta_macro": 0.025, "ci95": [0.005, 0.045]},
        },
    }
    summary = mechanism_summary("joint_training", gate)
    assert summary["all_controls_below_threshold"] is False
    assert summary["effects"]["no_energy"]["meets_minimum_effect"] is True


def test_build_adjudication_positive_control_and_architecture_specific_failure():
    result = build_adjudication(positive_control(), {"joint": failing_gate()}, stratum())
    assert result["verdict"] == "PASS_POSITIVE_CONTROL_AND_ARCHITECTURE_SPECIFIC_FAILURE"
    assert result["positive_control"]["passed"] is True
    assert result["utilization"]["all_controls_below_threshold"] is True
    assert result["preregistered_stratum_predictions"]["P1_failed"] is True
    assert result["preregistered_stratum_predictions"]["P2_passed"] is True


def test_build_adjudication_blocks_when_positive_control_fails():
    result = build_adjudication(positive_control(author=0.60), {"joint": failing_gate()}, stratum())
    assert result["verdict"] == "BLOCKED_IMPLEMENTATION_OR_ASSET"


def test_build_adjudication_opens_method_gate_when_utilization_passes():
    gate = {
        "seed": 0,
        "passed": True,
        "paired": {
            "no_energy": {"n_families": 346, "delta_macro": 0.03, "ci95": [0.01, 0.05]},
            "shuffled": {"n_families": 346, "delta_macro": 0.025, "ci95": [0.005, 0.045]},
        },
    }
    result = build_adjudication(positive_control(), {"joint": gate}, stratum())
    assert result["verdict"] == "METHOD_GATE_OPEN"


def test_build_adjudication_requires_p2_interval_positive():
    result = build_adjudication(positive_control(), {"joint": failing_gate()}, stratum(p2=True))
    assert result["preregistered_stratum_predictions"]["P2_passed"] is True
    result = build_adjudication(positive_control(), {"joint": failing_gate()}, stratum(p2=False))
    assert result["preregistered_stratum_predictions"]["P2_passed"] is False
