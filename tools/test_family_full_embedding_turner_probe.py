import numpy as np

from family_full_embedding_turner_probe import turner_features


def row():
    return {
        "seq": "GGGAAAUCCAUUUAAACCC",
        "truth": {(0, 19), (1, 18), (2, 17)},
        "source_row_index": 7,
    }


def test_turner_features_are_finite_and_shuffled_preserves_strata():
    result = turner_features(row())
    assert result["aligned"].shape[1] == 2
    assert np.isfinite(result["aligned"]).all()
    assert result["aligned"].shape == result["shuffled"].shape
    for group in np.unique(result["group"]):
        locations = result["group"] == group
        np.testing.assert_array_equal(
            np.sort(result["aligned"][locations], axis=0),
            np.sort(result["shuffled"][locations], axis=0),
        )


def test_turner_features_are_deterministic():
    first = turner_features(row())
    second = turner_features(row())
    np.testing.assert_array_equal(first["aligned"], second["aligned"])
    np.testing.assert_array_equal(first["shuffled"], second["shuffled"])
