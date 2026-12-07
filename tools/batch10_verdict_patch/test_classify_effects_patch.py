import importlib.util
import json
import sys
from pathlib import Path

import pytest

import scientific_feature_audit as patched

HERE = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location(
    "original_sfa", HERE / "fixtures" / "original_scientific_feature_audit_pre_patch.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def test_patched_module_is_the_one_under_test():
    assert patched.RULE_VERSION == "sfca-classify-2026-12-07-patch1"
    assert Path(patched.__file__).resolve() in (
        HERE / "scientific_feature_audit.py", HERE.parent / "scientific_feature_audit.py")
    assert not hasattr(original, "RULE_VERSION")


def test_counterexample_ci_reaching_minus_delta_is_not_redundant():
    effects = {
        "no": {"delta": -0.0095, "ci95": [-0.02, 0.001]},
        "shuffle": {"delta": 0.0005, "ci95": [-0.01, 0.011]},
    }
    assert original.classify_effects(effects, 0.02) == "redundant"
    assert patched.classify_effects(effects, 0.02) != "redundant"
    assert patched.classify_effects(effects, 0.02) == "inconclusive"
    single = {"no": {"delta": 0.0, "ci95": [-0.02, 0.001]}}
    assert patched.classify_effects(single, 0.02) != "redundant"


def test_redundant_lower_guard_boundary():
    inside = {"no": {"delta": -0.005, "ci95": [-0.0199, 0.001]}}
    assert patched.classify_effects(inside, 0.02) == "redundant"
    at_boundary = {"no": {"delta": -0.005, "ci95": [-0.02, 0.001]}}
    assert patched.classify_effects(at_boundary, 0.02) == "inconclusive"
    beyond = {"no": {"delta": -0.005, "ci95": [-0.0201, 0.001]}}
    assert patched.classify_effects(beyond, 0.02) == "inconclusive"


def test_redundant_still_requires_straddling_zero():
    positive_only = {"no": {"delta": 0.0005, "ci95": [0.00005, 0.0009]},
                     "shuffle": {"delta": 0.0003, "ci95": [-0.0002, 0.0008]}}
    assert original.classify_effects(positive_only, 0.005) == "inconclusive"
    assert patched.classify_effects(positive_only, 0.005) == "inconclusive"


def test_mixed_effects_are_not_complement_and_not_harmful():
    mixed = {
        "no": {"delta": 0.05, "ci95": [0.03, 0.07]},
        "shuffle": {"delta": -0.05, "ci95": [-0.07, -0.03]},
    }
    assert original.classify_effects(mixed, 0.02) == "harmful"
    assert patched.classify_effects(mixed, 0.02) == "mixed"
    reversed_order = dict(reversed(list(mixed.items())))
    assert patched.classify_effects(reversed_order, 0.02) == "mixed"


def test_sign_only_gain_does_not_override_harm():
    effects = {
        "no": {"delta": -0.03, "ci95": [-0.04, -0.02]},
        "shuffle": {"delta": 0.02, "ci95": [0.01, 0.03]},
    }
    assert patched.classify_effects(effects, 0.02) == "harmful"
    assert original.classify_effects(effects, 0.02) == "harmful"


def test_complement_requires_ci_lower_bound_at_threshold():
    point_only = {"no": {"delta": 0.03, "ci95": [0.001, 0.06]}}
    assert original.classify_effects(point_only, 0.02) == "complement"
    assert patched.classify_effects(point_only, 0.02) != "complement"
    assert patched.classify_effects(point_only, 0.02) == "inconclusive"
    one_weak_arm = {
        "no": {"delta": 0.05, "ci95": [0.03, 0.07]},
        "shuffle": {"delta": 0.03, "ci95": [0.001, 0.06]},
    }
    assert patched.classify_effects(one_weak_arm, 0.02) != "complement"
    established = {
        "no": {"delta": 0.05, "ci95": [0.02, 0.07]},
        "shuffle": {"delta": 0.04, "ci95": [0.025, 0.06]},
    }
    assert patched.classify_effects(established, 0.02) == "complement"


def test_empty_effects_and_zero_threshold_edges():
    assert patched.classify_effects({}, 0.02) == "inconclusive"
    zero_delta = {"no": {"delta": 0.01, "ci95": [0.001, 0.02]}}
    assert patched.classify_effects(zero_delta, 0.0) == original.classify_effects(zero_delta, 0.0)


def test_rna_protein_membrane_headline_verdicts_unchanged():
    rna = {
        "representation_only": {"delta": 0.09787880469202406, "ci95": [0.057992890570853654, 0.14074047939497555]},
        "shuffled": {"delta": 0.08674191638214171, "ci95": [0.049157053035243405, 0.1293732307779973]},
    }
    protein = {
        "no_moment": {"delta": 0.00022733098090758824, "ci95": [-0.000631129894058133, 0.0010133578859905007]},
        "shuffled": {"delta": 0.00019247120919082812, "ci95": [-0.0006337689463006931, 0.0010829276493678729]},
    }
    membrane = {
        "no_moment": {"delta": 0.00040822654416232195, "ci95": [-0.0005489629807058584, 0.0013609312154806911]},
        "shuffled": {"delta": 0.0003688271044134923, "ci95": [-0.0005980937376110625, 0.0014627810749331715]},
    }
    assert patched.classify_effects(rna, 0.02) == "complement"
    assert patched.classify_effects(protein, 0.005) == "redundant"
    assert patched.classify_effects(membrane, 0.01) == "redundant"


INTENDED_CHANGES = {
    "external/CASP13/pooled_residue/0.005": ("redundant", "inconclusive"),
    "external/CASP13/pooled_residue/0.006": ("redundant", "inconclusive"),
}


def test_all_recorded_verdicts_regression():
    fixture = json.loads((HERE / "fixtures" / "recorded_verdicts.json").read_text())
    assert fixture["n_entries"] == len(fixture["entries"]) >= 85
    seen_changes = {}
    for entry in fixture["entries"]:
        new = patched.classify_effects(entry["effects"], entry["threshold"])
        old = original.classify_effects(entry["effects"], entry["threshold"])
        assert old == entry["expected_original"], entry["id"]
        if entry["id"] in INTENDED_CHANGES:
            expected_old, expected_new = INTENDED_CHANGES[entry["id"]]
            assert old == expected_old, entry["id"]
            assert new == expected_new, entry["id"]
            seen_changes[entry["id"]] = (old, new)
        else:
            assert new == entry["expected_original"], f"{entry['id']}: {new} != {entry['expected_original']}"
    assert seen_changes == INTENDED_CHANGES


def test_intended_casp13_change_is_the_bug_itself():
    fixture = json.loads((HERE / "fixtures" / "recorded_verdicts.json").read_text())
    for entry in fixture["entries"]:
        if entry["id"] in INTENDED_CHANGES:
            for value in entry["effects"].values():
                assert value["ci95"][0] <= -entry["threshold"]


def test_original_formal_suite_passes_against_patched_module():
    assert "scientific_feature_audit" in sys.modules
    assert Path(sys.modules["scientific_feature_audit"].__file__).resolve() in (
        HERE / "scientific_feature_audit.py", HERE.parent / "scientific_feature_audit.py")
    suite_spec = importlib.util.spec_from_file_location(
        "original_formal_suite", HERE.parent / "test_scientific_feature_audit.py")
    suite = importlib.util.module_from_spec(suite_spec)
    suite_spec.loader.exec_module(suite)
    suite.test_stratified_permutation_preserves_strata_and_is_deterministic()
    suite.test_paired_bootstrap_is_deterministic()
    suite.test_classify_effects()