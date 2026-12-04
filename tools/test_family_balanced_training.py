from train_family_resnet_energy_family_balanced import family_weights


def test_family_weights_sum_to_one_and_equalize_families():
    rows = [{"family_id": "a"}, {"family_id": "a"}, {"family_id": "b"}]
    weights = family_weights(rows)
    assert abs(sum(weights) - 1.0) < 1e-12
    assert abs(sum(weights[:2]) - weights[2]) < 1e-12


def test_family_weights_are_positive():
    rows = [{"family_id": "a"}, {"family_id": "b"}, {"family_id": "b"}, {"family_id": "b"}]
    assert all(weight > 0 for weight in family_weights(rows))
