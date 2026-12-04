import numpy as np

from scientific_feature_audit import classify_effects, paired_bootstrap, stratified_permutation


def test_stratified_permutation_preserves_strata_and_is_deterministic():
    values = np.arange(12)
    strata = np.repeat(["a", "b", "c"], 4)
    first = stratified_permutation(values, strata, 7)
    second = stratified_permutation(values, strata, 7)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, values)
    for stratum in np.unique(strata):
        mask = strata == stratum
        np.testing.assert_array_equal(np.sort(first[mask]), np.sort(values[mask]))


def test_paired_bootstrap_is_deterministic():
    candidate = {"a": 0.8, "b": 0.7, "c": 0.9}
    control = {"a": 0.7, "b": 0.7, "c": 0.8}
    first = paired_bootstrap(candidate, control, 11, draws=1000)
    second = paired_bootstrap(candidate, control, 11, draws=1000)
    assert first == second
    assert first["n"] == 3


def test_classify_effects():
    complement = {
        "no": {"delta": 0.08, "ci95": [0.05, 0.11]},
        "shuffle": {"delta": 0.07, "ci95": [0.04, 0.10]},
    }
    redundant = {
        "no": {"delta": 0.001, "ci95": [-0.01, 0.012]},
        "shuffle": {"delta": -0.002, "ci95": [-0.013, 0.009]},
    }
    harmful = {
        "no": {"delta": -0.03, "ci95": [-0.04, -0.02]},
        "shuffle": {"delta": 0.02, "ci95": [0.01, 0.03]},
    }
    inconclusive = {"no": {"delta": 0.01, "ci95": [-0.001, 0.021]}}
    assert classify_effects(complement, 0.02) == "complement"
    assert classify_effects(redundant, 0.02) == "redundant"
    assert classify_effects(harmful, 0.02) == "harmful"
    assert classify_effects(inconclusive, 0.02) == "inconclusive"
