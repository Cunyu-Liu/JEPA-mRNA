from analyze_earlier_stratum_prediction import contrast, paired


def test_paired_is_deterministic():
    candidate = {"a": 0.8, "b": 0.7, "c": 0.9}
    control = {"a": 0.7, "b": 0.7, "c": 0.8}
    first = paired(candidate, control, draws=1000)
    second = paired(candidate, control, draws=1000)
    assert first == second
    assert first["n_groups"] == 3


def test_contrast_is_deterministic_and_signed():
    first = {"a": 0.8, "b": 0.7}
    second = {"a": 0.7, "b": 0.7}
    result = contrast(first, second, draws=1000)
    assert result["delta"] > 0
    assert result["n_groups"] == 2
    assert contrast(first, second, draws=1000) == result
