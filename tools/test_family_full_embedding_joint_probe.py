import numpy as np
import torch

from family_full_embedding_joint_probe import (
    ARMS, ARM_WIDTH, ARM_COLUMNS, arm_features, prepare
)
from family_motif_probe import BPfoldEnergyTable, TABLE


def row():
    return {
        "seq": "GGGAAAUCCAUUUAAACCC",
        "truth": {(0, 19), (1, 18), (2, 17)},
        "source_row_index": 7,
        "length": 19,
        "family_id": "fam_test",
        "sequence_id": "seq_test",
    }


def test_prepare_candidate_sets_agree_and_features_finite():
    table = BPfoldEnergyTable(TABLE)
    embeddings = {row()["seq"]: np.zeros((19, 1280), dtype=np.float32)}
    rec = prepare([row()], embeddings, table, device="cpu")[0]
    assert rec["turner"].shape[1] == 2
    assert rec["bpfold_aligned"].shape[1] == 2
    assert rec["bpfold_shuffled"].shape[1] == 2
    for name in ("turner", "bpfold_aligned", "bpfold_shuffled"):
        assert torch.isfinite(rec[name]).all()
    for group in torch.unique(rec["group"]):
        locations = rec["group"] == group
        np.testing.assert_array_equal(
            np.sort(rec["bpfold_aligned"][locations].numpy(), axis=0),
            np.sort(rec["bpfold_shuffled"][locations].numpy(), axis=0))


def test_prepare_is_deterministic():
    table = BPfoldEnergyTable(TABLE)
    embeddings = {row()["seq"]: np.zeros((19, 1280), dtype=np.float32)}
    first = prepare([row()], embeddings, table, device="cpu")[0]
    second = prepare([row()], embeddings, table, device="cpu")[0]
    for name in ("turner", "bpfold_aligned", "bpfold_shuffled"):
        np.testing.assert_array_equal(first[name].numpy(), second[name].numpy())


def test_arm_features_widths_and_column_identity():
    table = BPfoldEnergyTable(TABLE)
    embeddings = {row()["seq"]: np.zeros((19, 1280), dtype=np.float32)}
    rec = prepare([row()], embeddings, table, device="cpu")[0]
    h = rec["h"]
    n = rec["group"].numel()
    for arm in ARMS:
        x = arm_features(rec, h, 0, n, arm)
        assert x.shape == (n, 2560 + ARM_WIDTH[arm])
        offset = 2560
        for name in ARM_COLUMNS[arm]:
            np.testing.assert_array_equal(
                x[:, offset:offset + 2].numpy(), rec[name].numpy())
            offset += 2
    joint = arm_features(rec, h, 0, n, "joint")
    shuffled = arm_features(rec, h, 0, n, "joint_shuffled")
    np.testing.assert_array_equal(joint[:, :2562].numpy(), shuffled[:, :2562].numpy())
    assert not np.array_equal(joint[:, 2562:].numpy(), shuffled[:, 2562:].numpy())