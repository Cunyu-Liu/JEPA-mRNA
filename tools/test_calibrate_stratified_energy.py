import numpy as np
import torch

from calibrate_stratified_energy import contrast, design, pair_kind, parameter_width


def test_pair_kind_marks_canonical_and_wobble():
    sequence = "AUGCGU"
    kinds = pair_kind(sequence, np.asarray([0, 1, 2]), np.asarray([1, 4, 3]))
    np.testing.assert_array_equal(kinds, [0.0, 1.0, 0.0])


def test_design_shapes_and_stratified_values():
    features = torch.tensor([[0.5, 1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    kinds = torch.tensor([1.0], dtype=torch.float64)
    assert design(features, kinds, "no_energy").shape == (1, 2)
    assert design(features, kinds, "global_aligned").shape == (1, 4)
    stratified = design(features, kinds, "stratified_aligned")
    assert stratified.shape == (1, 6)
    assert stratified[0, 2:].tolist() == [0.0, 0.0, 1.0, 2.0]


def test_parameter_widths():
    assert parameter_width("no_energy") == 2
    assert parameter_width("global_aligned") == 4
    assert parameter_width("stratified_shuffled") == 6


def test_contrast_is_deterministic_and_signed():
    first = {"a": 0.8, "b": 0.7}
    second = {"a": 0.7, "b": 0.7}
    result = contrast(first, second, draws=1000)
    assert result["delta"] > 0
    assert result["n_families"] == 2
    assert contrast(first, second, draws=1000) == result
