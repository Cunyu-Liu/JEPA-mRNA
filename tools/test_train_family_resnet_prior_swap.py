import numpy as np
import torch

from family_motif_probe import BPfoldEnergyTable, TABLE, features
from rnajepa.encoder import BASE_TO_INDEX
from train_family_resnet_prior_swap import (
    CachedBPfoldInput, PriorHead, maps_from_candidates
)


def row():
    return {
        "seq": "GGGAAAUCCAUUUAAACCCGGGAAAUCC",
        "truth": {(0, 27), (1, 26), (2, 25)},
        "source_row_index": 7,
        "length": 28,
        "family_id": "fam_test",
        "sequence_id": "seq_test",
    }


def test_maps_from_candidates_match_native_table_maps():
    table = BPfoldEnergyTable(TABLE)
    r = row()
    item = features(r, table)
    maps = maps_from_candidates(r, item)
    native = table.maps(r["seq"]).permute(1, 2, 0).numpy()
    np.testing.assert_array_equal(maps["aligned"].numpy(), native)
    assert maps["aligned"].shape == (28, 28, 2)
    np.testing.assert_array_equal(maps["aligned"].numpy(),
                                  maps["aligned"].numpy().transpose(1, 0, 2))
    np.testing.assert_array_equal(maps["shuffled"].numpy(),
                                  maps["shuffled"].numpy().transpose(1, 0, 2))
    assert not np.array_equal(maps["aligned"].numpy(), maps["shuffled"].numpy())
    np.testing.assert_array_equal(np.sort(maps["aligned"].numpy().reshape(-1, 2), axis=0),
                                  np.sort(maps["shuffled"].numpy().reshape(-1, 2), axis=0))


def _inputs(seq):
    torch.manual_seed(0)
    n = len(seq)
    h = torch.randn(1, n, 1280)
    ids = torch.tensor([[BASE_TO_INDEX[c] for c in seq]])
    lens = torch.tensor([n])
    return h, ids, lens


def test_zero_init_bpfold_prior_equals_no_prior_and_turner_differs():
    r = row()
    table = BPfoldEnergyTable(TABLE)
    maps = maps_from_candidates(r, features(r, table))
    cache = {r["seq"]: maps["aligned"]}
    h, ids, lens = _inputs(r["seq"])
    no_prior = PriorHead(use_turner_prior=False).eval()
    bpfold = PriorHead(use_turner_prior=False, motif_input=CachedBPfoldInput(cache)).eval()
    bpfold.head.load_state_dict(no_prior.head.state_dict(), strict=False)
    turner = PriorHead(use_turner_prior=True).eval()
    turner.head.load_state_dict(no_prior.head.state_dict(), strict=False)
    with torch.no_grad():
        s0 = no_prior(h, ids, lens, seqs=[r["seq"]])
        s1 = bpfold(h, ids, lens, seqs=[r["seq"]])
        s2 = turner(h, ids, lens, seqs=[r["seq"]])
    np.testing.assert_array_equal(s0.numpy(), s1.numpy())
    assert not np.array_equal(s0.numpy(), s2.numpy())


def test_bpfold_prior_is_injected_before_calibration():
    r = row()
    table = BPfoldEnergyTable(TABLE)
    maps = maps_from_candidates(r, features(r, table))
    cache = {r["seq"]: maps["aligned"]}
    h, ids, lens = _inputs(r["seq"])
    no_prior = PriorHead(use_turner_prior=False).eval()
    bpfold = PriorHead(use_turner_prior=False, motif_input=CachedBPfoldInput(cache)).eval()
    bpfold.head.load_state_dict(no_prior.head.state_dict(), strict=False)
    with torch.no_grad():
        bpfold.head.motif_input.direct_projection.weight.fill_(0.5)
        no_prior.head.calibration.log_temperature.fill_(float(np.log(2.0)))
        bpfold.head.calibration.log_temperature.fill_(float(np.log(2.0)))
        raw = no_prior.head(h, ids, lengths=lens, calibrate=False,
                            include_types=False).scores
        pre = bpfold(h, ids, lens, seqs=[r["seq"]])
    motif = maps["aligned"].unsqueeze(0)
    with torch.no_grad():
        direct = bpfold.head.motif_input(motif).squeeze(-1)
    finite = torch.isfinite(raw)
    expected_pre = (raw + direct) / 2.0
    post = raw / 2.0 + direct
    assert torch.allclose(pre[finite], expected_pre[finite], atol=1e-5)
    assert not torch.allclose(pre[finite], post[finite], atol=1e-5)