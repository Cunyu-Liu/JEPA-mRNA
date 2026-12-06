import numpy as np

from family_full_embedding_dms_probe import dms_vectors, pair_features


def test_dms_vectors_impute_missing_and_flag():
    row = {"reactivity": [1.0, None, 3.0]}
    vectors = dms_vectors(row)
    np.testing.assert_allclose(vectors[:, 0], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(vectors[:, 1], [0.0, 1.0, 0.0])


def test_pair_features_shape_and_values():
    vectors = np.asarray([[1.0, 0.0], [3.0, 1.0]])
    features = pair_features(vectors, np.asarray([0]), np.asarray([1]))
    assert features.shape == (1, 6)
    np.testing.assert_allclose(features[0], [1.0, 3.0, 3.0, 2.0, 0.0, 1.0])
