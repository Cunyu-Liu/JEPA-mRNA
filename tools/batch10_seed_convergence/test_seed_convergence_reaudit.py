"""CPU tests for the seed-1/2 natural-convergence re-audit entry and summarizer.

GPU-only rnajepa submodules are stubbed when absent so the reused trainer module
can be imported on a CPU-only machine; no test instantiates a model or trains.
"""
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)


def _install_stubs():
    try:
        import rnajepa.bpfold_motif  # noqa: F401
        import rnajepa.harness  # noqa: F401
        import rnajepa.decision_head  # noqa: F401
        import rnajepa.encoder  # noqa: F401
        return
    except Exception:
        pass

    def _unavailable(*args, **kwargs):
        raise RuntimeError("stub: GPU-only routine is not available in CPU tests")

    pkg = types.ModuleType("rnajepa")
    pkg.__path__ = []
    bpfold = types.ModuleType("rnajepa.bpfold_motif")

    class BPfoldEnergyTable:
        def __init__(self, *args, **kwargs):
            _unavailable()

    bpfold.BPfoldEnergyTable = BPfoldEnergyTable
    bpfold.motif_keys = _unavailable
    harness = types.ModuleType("rnajepa.harness")
    harness.valid_pair_mask = _unavailable
    harness.nussinov_map = _unavailable
    decision = types.ModuleType("rnajepa.decision_head")

    class FlatDecisionHead:
        def __init__(self, *args, **kwargs):
            _unavailable()

    decision.FlatDecisionHead = FlatDecisionHead
    encoder = types.ModuleType("rnajepa.encoder")
    encoder.BASE_TO_INDEX = {"A": 0, "C": 1, "G": 2, "U": 3}
    encoder.UNK_INDEX = 4
    for name, mod in (("rnajepa", pkg), ("rnajepa.bpfold_motif", bpfold),
                      ("rnajepa.harness", harness), ("rnajepa.decision_head", decision),
                      ("rnajepa.encoder", encoder)):
        sys.modules[name] = mod
    pkg.bpfold_motif, pkg.harness, pkg.decision_head, pkg.encoder = bpfold, harness, decision, encoder


_install_stubs()

import train_family_resnet_energy as trainer
import run_seed_convergence_reaudit as wrapper
import summarize_seed_convergence as summarizer

_LOCAL_SEED0 = HERE.parent / "full_head_results" / "resnet_seed0"
REAL_SEED0 = _LOCAL_SEED0 if (_LOCAL_SEED0 / "convergence.json").exists() else trainer.ROOT / "resnet_seed0"


def make_prereg(root):
    return {
        "trial": trainer.TRIAL,
        "arms": list(trainer.ARMS),
        "patience": trainer.PATIENCE,
        "min_delta": trainer.MIN_DELTA,
        "optimizer": {"name": "AdamW", "lr": 1e-4, "weight_decay": 0.001},
        "init_rule": "torch.manual_seed(seed); prototype deepcopy per arm",
        "epoch_shuffle_seed_rule": "20261206 + 100000*seed + epoch",
        "step_cap": None,
        "convergence_rule": "patience on family-mean early_stop loss; per-arm first minimum",
        "data_sha256": {k: wrapper.sha256_file(Path(root) / f"{k}.jsonl") for k in wrapper.COHORTS},
        "trainer_source_sha256": wrapper.sha256_file(trainer.__file__),
        "effect_threshold": 0.02,
        "cross_seed_criteria": {"robust_positive": "delta>=0.02 and ci95[0]>0 in every seed"},
    }


def write_cohorts(root, rows=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rows = rows or [{"sequence_id": "s1", "family_id": "f1", "seq": "ACGUACGU", "pairs": [[0, 7]]}]
    for cohort in wrapper.COHORTS:
        (root / f"{cohort}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return root


def build_convergence(seed, losses_by_arm, trial=trainer.TRIAL):
    """Independent fixture builder (does not call the code under test)."""
    n = len(next(iter(losses_by_arm.values())))
    history = []
    best_epoch, best_loss, stale, reference = {}, {}, {}, {}
    for arm, losses in losses_by_arm.items():
        assert len(losses) == n
        stale[arm], reference[arm] = 0, None
        best_epoch[arm] = int(np.argmin(losses)) + 1
        best_loss[arm] = float(min(losses))
    for i in range(n):
        event = {"epoch": i + 1, "family_validation_loss": {}, "stale": {}}
        for arm, losses in losses_by_arm.items():
            v = losses[i]
            event["family_validation_loss"][arm] = v
            if reference[arm] is None or v < reference[arm] - trainer.MIN_DELTA:
                stale[arm], reference[arm] = 0, v
            else:
                stale[arm] += 1
            event["stale"][arm] = stale[arm]
        history.append(event)
    return {"status": "all_arms_converged", "trial": trial, "seed": seed,
            "best_epoch": best_epoch, "best_loss": best_loss, "history": history}


def build_gate(seed, family_means, deltas, n_families=10):
    arms = {arm: {"family_mean": family_means[arm], "micro_f1": family_means[arm] - 0.03,
                  "n_families": n_families, "n_sequences": 40} for arm in trainer.ARMS}
    paired = {control: {"n_families": n_families, "delta_macro": delta, "ci95": ci}
              for control, (delta, ci) in deltas.items()}
    return {"seed": seed, "arms": arms, "paired": paired,
            "passed": all(d >= 0.02 and ci[0] > 0 for d, ci in deltas.values())}


SEED0_LOSSES = {"no_energy": [0.32, 0.42, 0.43, 0.59, 0.72, 0.39],
                "aligned": [0.31, 0.41, 0.44, 0.57, 0.66, 0.38],
                "shuffled": [0.30, 0.37, 0.46, 0.58, 0.64, 0.38]}
SEED1_LOSSES = {"no_energy": [0.40, 0.30, 0.35, 0.36, 0.37, 0.38, 0.39],
                "aligned": [0.39, 0.29, 0.34, 0.35, 0.36, 0.37, 0.38],
                "shuffled": [0.38, 0.28, 0.33, 0.34, 0.35, 0.36, 0.37]}


def write_seed_dir(root, seed, conv, gate, manifest=None):
    out = Path(root) / f"resnet_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "convergence.json").write_text(json.dumps(conv))
    (out / "development_gate.json").write_text(json.dumps(gate))
    if manifest is not None:
        (out / "reaudit_manifest.json").write_text(json.dumps(manifest))
    return out


# --- seed identity and misuse refusal -----------------------------------------

def test_preflight_rejects_seed_zero_and_unregistered_seeds(tmp_path):
    root = write_cohorts(tmp_path)
    prereg = make_prereg(root)
    with pytest.raises(wrapper.GuardError, match="seed 0 is protected"):
        wrapper.preflight(0, root, prereg)
    with pytest.raises(wrapper.GuardError):
        wrapper.preflight(3, root, prereg)


def test_preflight_rejects_completed_or_inconsistent_output(tmp_path):
    root = write_cohorts(tmp_path)
    prereg = make_prereg(root)
    out = root / "resnet_seed1"
    out.mkdir()
    (out / "convergence.json").write_text("{}")
    with pytest.raises(wrapper.GuardError, match="already reports convergence"):
        wrapper.preflight(1, root, prereg)
    (out / "convergence.json").unlink()
    (out / "aligned.pt").write_bytes(b"x")
    with pytest.raises(wrapper.GuardError, match="without convergence"):
        wrapper.preflight(1, root, prereg)


def test_preflight_accepts_fresh_and_resume_and_records_identity(tmp_path):
    root = write_cohorts(tmp_path)
    prereg = make_prereg(root)
    out, manifest = wrapper.preflight(1, root, prereg)
    assert out == root / "resnet_seed1"
    assert manifest["seed"] == 1 and manifest["step_cap"] is None
    assert manifest["patience"] == 5 and manifest["resume_allowed"] is False
    assert manifest["data_sha256"] == prereg["data_sha256"]
    assert manifest["epoch_shuffle_seed_example"] == 20261206 + 100000 + 1
    out.mkdir()
    (out / "resume.pt").write_bytes(b"x")
    _, manifest2 = wrapper.preflight(1, root, prereg)
    assert manifest2["resume_allowed"] is True
    wrapper.atomic_json(out / "reaudit_manifest.json", manifest2)
    _, manifest3 = wrapper.preflight(1, root, prereg)
    assert manifest3["seed"] == 1
    bad = dict(manifest2, seed=2)
    wrapper.atomic_json(out / "reaudit_manifest.json", bad)
    with pytest.raises(wrapper.GuardError, match="resume identity"):
        wrapper.preflight(1, root, prereg)


def test_preflight_rejects_data_and_contract_drift(tmp_path, monkeypatch):
    root = write_cohorts(tmp_path)
    prereg = make_prereg(root)
    with (root / "fit.jsonl").open("a") as stream:
        stream.write(json.dumps({"sequence_id": "extra"}) + "\n")
    with pytest.raises(wrapper.GuardError, match="frozen data"):
        wrapper.preflight(1, root, prereg)
    root = write_cohorts(tmp_path / "fresh")
    prereg = make_prereg(root)
    monkeypatch.setattr(trainer, "PATIENCE", 4)
    with pytest.raises(wrapper.GuardError, match="PATIENCE drifted"):
        wrapper.preflight(1, root, prereg)
    monkeypatch.setattr(trainer, "PATIENCE", 5)
    bad = dict(prereg, trainer_source_sha256="0" * 64)
    with pytest.raises(wrapper.GuardError, match="source hash"):
        wrapper.preflight(1, root, bad)


def test_trainer_contract_pins_no_step_cap_and_shuffle_rule():
    source = Path(trainer.__file__).read_text()
    base = json.loads((HERE / "preregistration.json").read_text())
    wrapper.check_trainer_contract(source, base)
    with pytest.raises(wrapper.GuardError, match="step-cap token"):
        wrapper.check_trainer_contract(source + "\nmax_steps=100\n", base)
    with pytest.raises(wrapper.GuardError, match="patience-driven"):
        wrapper.check_trainer_contract(source.replace(wrapper.PATIENCE_LOOP_SOURCE, "while True:"), base)
    with pytest.raises(wrapper.GuardError, match="shuffle rule"):
        wrapper.check_trainer_contract(source.replace(wrapper.SHUFFLE_RULE_SOURCE, "0"), base)


def test_epoch_shuffle_seed_formula():
    assert wrapper.epoch_shuffle_seed(1, 1) == 20361207
    assert wrapper.epoch_shuffle_seed(2, 3) == 20461209
    assert wrapper.SHUFFLE_RULE_SOURCE in Path(trainer.__file__).read_text()


# --- data order ----------------------------------------------------------------

def fixture_rows():
    rows = []
    for length, count in ((20, 24), (30, 16)):
        for k in range(count):
            rows.append({"sequence_id": f"L{length}_{k}", "family_id": f"f{k % 3}",
                         "seq": "A" * length, "pairs": []})
    return rows


def make_data(tmp_path, monkeypatch, rows):
    root = tmp_path / "data"
    root.mkdir()
    (root / "fit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(trainer, "ROOT", root)
    monkeypatch.setattr(trainer, "read_embeddings",
                        lambda rs: {r["seq"]: np.zeros((len(r["seq"]), 1280), np.float32) for r in rs})
    monkeypatch.setattr(trainer, "BPfoldEnergyTable", lambda path: object())
    return trainer.Data(("fit",))


def batch_ids(batches):
    return [[r["sequence_id"] for r in batch] for batch in batches]


def test_data_order_deterministic_per_seed_and_same_content_across_seeds(tmp_path, monkeypatch):
    rows = fixture_rows()
    data = make_data(tmp_path, monkeypatch, rows)
    fit = data.rows["fit"]
    a = batch_ids(data.batches(fit, wrapper.epoch_shuffle_seed(1, 1)))
    b = batch_ids(data.batches(fit, wrapper.epoch_shuffle_seed(1, 1)))
    c = batch_ids(data.batches(fit, wrapper.epoch_shuffle_seed(2, 1)))
    assert a == b
    assert a != c
    # The trainer shuffles within each length bucket before chunking, so batch
    # composition may differ across seeds; the data itself must not.
    assert sorted(map(len, a)) == sorted(map(len, c))
    assert sorted(x for batch in a for x in batch) == sorted(r["sequence_id"] for r in rows)
    assert sorted(x for batch in c for x in batch) == sorted(r["sequence_id"] for r in rows)
    assert all(len({len(r["seq"]) for r in batch}) == 1 for batch in data.batches(fit, 7))


def test_data_order_unshuffled_is_length_bucketed(tmp_path, monkeypatch):
    data = make_data(tmp_path, monkeypatch, fixture_rows())
    batches = data.batches(data.rows["fit"], None)
    lengths = [len(batch[0]["seq"]) for batch in batches]
    assert lengths == sorted(lengths)


# --- convergence fields ----------------------------------------------------------

def test_verify_convergence_accepts_real_seed0_and_synthetic():
    if not (REAL_SEED0 / "convergence.json").exists():
        pytest.skip("real seed-0 artifacts are not available on this machine")
    prereg = json.loads((HERE / "preregistration.json").read_text())
    conv = json.loads((REAL_SEED0 / "convergence.json").read_text())
    checks = wrapper.verify_convergence(conv, 0, prereg)
    assert checks["aligned"]["best_epoch"] == 1 and checks["aligned"]["final_stale"] == 5
    synth = build_convergence(1, SEED1_LOSSES)
    checks = wrapper.verify_convergence(synth, 1, prereg)
    assert checks["no_energy"]["best_epoch"] == 2 and checks["no_energy"]["n_epochs"] == 7


def test_verify_convergence_rejects_tampered_fields():
    prereg = json.loads((HERE / "preregistration.json").read_text())
    good = build_convergence(1, SEED0_LOSSES)
    bad = json.loads(json.dumps(good)); bad["best_epoch"]["aligned"] = 3
    with pytest.raises(wrapper.GuardError, match="best_epoch"):
        wrapper.verify_convergence(bad, 1, prereg)
    bad = json.loads(json.dumps(good)); bad["best_loss"]["aligned"] = 0.01
    with pytest.raises(wrapper.GuardError, match="best_loss"):
        wrapper.verify_convergence(bad, 1, prereg)
    bad = json.loads(json.dumps(good)); bad["status"] = "stopped_early"
    with pytest.raises(wrapper.GuardError, match="status"):
        wrapper.verify_convergence(bad, 1, prereg)
    bad = json.loads(json.dumps(good)); bad["seed"] = 2
    with pytest.raises(wrapper.GuardError, match="identity"):
        wrapper.verify_convergence(bad, 1, prereg)
    bad = json.loads(json.dumps(good)); bad["history"][-1]["stale"]["aligned"] = 0
    with pytest.raises(wrapper.GuardError, match="stale trajectory"):
        wrapper.verify_convergence(bad, 1, prereg)
    bad = json.loads(json.dumps(good)); bad["history"] = bad["history"][:-1]
    with pytest.raises(wrapper.GuardError, match="not naturally converged"):
        wrapper.verify_convergence(bad, 1, prereg)
    bad = json.loads(json.dumps(good)); bad["history"][2]["epoch"] = 9
    with pytest.raises(wrapper.GuardError, match="contiguous"):
        wrapper.verify_convergence(bad, 1, prereg)


def test_verify_arm_checkpoint_identity(tmp_path):
    prereg = json.loads((HERE / "preregistration.json").read_text())
    conv = build_convergence(1, SEED0_LOSSES)
    for arm in trainer.ARMS:
        torch.save({"trial": trainer.TRIAL, "seed": 1, "arm": arm,
                    "epoch": conv["best_epoch"][arm], "state_dict": {"w": torch.zeros(1)}},
                   tmp_path / f"{arm}.pt")
    checks = wrapper.verify_arm_checkpoints(tmp_path, 1, conv, prereg)
    assert checks["aligned"]["epoch"] == 1
    torch.save({"trial": trainer.TRIAL, "seed": 0, "arm": "aligned",
                "epoch": 1, "state_dict": {"w": torch.zeros(1)}}, tmp_path / "aligned.pt")
    with pytest.raises(wrapper.GuardError, match="identity"):
        wrapper.verify_arm_checkpoints(tmp_path, 1, conv, prereg)
    torch.save({"trial": trainer.TRIAL, "seed": 1, "arm": "aligned",
                "epoch": 4, "state_dict": {"w": torch.zeros(1)}}, tmp_path / "aligned.pt")
    with pytest.raises(wrapper.GuardError, match="identity"):
        wrapper.verify_arm_checkpoints(tmp_path, 1, conv, prereg)


# --- summarizer invariants ---------------------------------------------------------

def make_three_seed_root(tmp_path, deltas_by_seed):
    root = tmp_path / "panel"
    write_cohorts(root)
    prereg = make_prereg(root)
    losses = {0: SEED0_LOSSES, 1: SEED1_LOSSES, 2: SEED0_LOSSES}
    for seed in (0, 1, 2):
        conv = build_convergence(seed, losses[seed])
        means = {"no_energy": 0.55, "aligned": 0.55 + deltas_by_seed[seed][0][0],
                 "shuffled": 0.55 - deltas_by_seed[seed][1][0]}
        gate = build_gate(seed, means, {"no_energy": deltas_by_seed[seed][0],
                                        "shuffled": deltas_by_seed[seed][1]})
        manifest = None if seed == 0 else {
            "seed": seed, "data_sha256": prereg["data_sha256"],
            "trainer_source_sha256": prereg["trainer_source_sha256"], "step_cap": None}
        write_seed_dir(root, seed, conv, gate, manifest)
    return root, prereg


def test_summary_robust_positive_and_invariants(tmp_path):
    deltas = {s: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04])) for s in (0, 1, 2)}
    root, prereg = make_three_seed_root(tmp_path, deltas)
    summary = summarizer.build_summary(root, [0, 1, 2], prereg)
    assert summary["cross_seed"]["aligned-no_energy"]["verdict"] == "robust_positive"
    assert summary["cross_seed"]["aligned-shuffled"]["verdict"] == "robust_positive"
    assert summary["best_epoch_by_arm"]["aligned"] == [1, 2, 1]
    assert summary["all_seeds_all_arms_best_epoch_one"] is False
    assert summary["data_identity"]["seeds_without_manifest_pre_existing"] == [0]
    seed1 = summary["per_seed"][1]
    assert seed1["best_epoch"]["aligned"] == 2
    assert seed1["arms"]["aligned"]["family_mean"] == pytest.approx(0.58)
    assert seed1["paired"]["aligned-no_energy"]["delta_macro"] == 0.03
    assert len(seed1["validation_history"]) == 7
    out = tmp_path / "summary_out"
    matched = summarizer.write_summary(out, summary)
    assert all(matched.values())
    reread = json.loads((out / "summary.json").read_text())
    assert reread["cross_seed"] == summary["cross_seed"]
    assert json.loads((out / "readback.json").read_text())["matched"] == matched


def test_summary_direction_unstable_and_subthreshold(tmp_path):
    deltas = {0: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04])),
              1: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04])),
              2: ((-0.01, [-0.03, 0.01]), (0.025, [0.005, 0.04]))}
    root, prereg = make_three_seed_root(tmp_path, deltas)
    summary = summarizer.build_summary(root, [0, 1, 2], prereg)
    assert summary["cross_seed"]["aligned-no_energy"]["verdict"] == "direction_unstable"
    assert summary["cross_seed"]["aligned-shuffled"]["verdict"] == "robust_positive"
    deltas = {s: ((0.005, [-0.001, 0.01]), (0.004, [-0.002, 0.009])) for s in (0, 1, 2)}
    root, prereg = make_three_seed_root(tmp_path / "weak", deltas)
    summary = summarizer.build_summary(root, [0, 1, 2], prereg)
    assert summary["cross_seed"]["aligned-no_energy"]["verdict"] == "direction_stable_subthreshold"
    assert summary["cross_seed"]["aligned-no_energy"]["n_seeds_ci95_excludes_zero_positive"] == 0


def test_summary_robust_negative():
    entries = [{"seed": s, "delta_macro": -0.03, "ci95": [-0.05, -0.01]} for s in (0, 1, 2)]
    assert summarizer.direction_verdict(entries, 0.02)["verdict"] == "robust_negative"


def test_summary_single_seed_is_not_a_stability_claim(tmp_path):
    deltas = {0: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04]))}
    root, prereg = make_three_seed_root(tmp_path, {**deltas, 1: deltas[0], 2: deltas[0]})
    summary = summarizer.build_summary(root, [0], prereg)
    assert summary["cross_seed"]["aligned-no_energy"]["verdict"] == "insufficient_seeds"


def test_summary_refuses_missing_or_nonconverged_or_mismatched_seed(tmp_path):
    deltas = {s: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04])) for s in (0, 1, 2)}
    root, prereg = make_three_seed_root(tmp_path, deltas)
    (root / "resnet_seed1" / "convergence.json").unlink()
    with pytest.raises(FileNotFoundError):
        summarizer.build_summary(root, [0, 1, 2], prereg)
    root, prereg = make_three_seed_root(tmp_path / "b", deltas)
    conv = json.loads((root / "resnet_seed2" / "convergence.json").read_text())
    conv["status"] = "interrupted"
    (root / "resnet_seed2" / "convergence.json").write_text(json.dumps(conv))
    with pytest.raises(wrapper.GuardError, match="status"):
        summarizer.build_summary(root, [0, 1, 2], prereg)
    root, prereg = make_three_seed_root(tmp_path / "c", deltas)
    gate = json.loads((root / "resnet_seed1" / "development_gate.json").read_text())
    gate["seed"] = 7
    (root / "resnet_seed1" / "development_gate.json").write_text(json.dumps(gate))
    with pytest.raises(wrapper.GuardError, match="seed"):
        summarizer.build_summary(root, [0, 1, 2], prereg)


def test_summary_refuses_denominator_mismatch_and_manifest_drift(tmp_path):
    deltas = {s: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04])) for s in (0, 1, 2)}
    root, prereg = make_three_seed_root(tmp_path, deltas)
    gate = json.loads((root / "resnet_seed1" / "development_gate.json").read_text())
    gate["arms"]["aligned"]["n_families"] = 9
    (root / "resnet_seed1" / "development_gate.json").write_text(json.dumps(gate))
    with pytest.raises(wrapper.GuardError, match="denominator"):
        summarizer.build_summary(root, [0, 1, 2], prereg)
    root, prereg = make_three_seed_root(tmp_path / "d", deltas)
    manifest = json.loads((root / "resnet_seed2" / "reaudit_manifest.json").read_text())
    manifest["data_sha256"]["fit"] = "0" * 64
    (root / "resnet_seed2" / "reaudit_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(wrapper.GuardError, match="data hashes"):
        summarizer.build_summary(root, [0, 1, 2], prereg)


def test_summary_refuses_overwrite_and_leaves_seed_dirs_untouched(tmp_path):
    deltas = {s: ((0.03, [0.01, 0.05]), (0.025, [0.005, 0.04])) for s in (0, 1, 2)}
    root, prereg = make_three_seed_root(tmp_path, deltas)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    summary = summarizer.build_summary(root, [0, 1, 2], prereg)
    out = tmp_path / "out"
    summarizer.write_summary(out, summary)
    with pytest.raises(wrapper.GuardError, match="not empty"):
        summarizer.write_summary(out, summary)
    after = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert before == after


def test_real_seed0_regression():
    if not (REAL_SEED0 / "convergence.json").exists():
        pytest.skip("real seed-0 artifacts are not available on this machine")
    prereg = json.loads((HERE / "preregistration.json").read_text())
    entry = summarizer.summarize_seed(REAL_SEED0, 0, prereg)
    assert entry["best_epoch"] == {"no_energy": 1, "aligned": 1, "shuffled": 1}
    assert entry["development_gate_passed"] is False
    assert entry["paired"]["aligned-no_energy"]["delta_macro"] == pytest.approx(-0.00403628258902808)
    assert entry["paired"]["aligned-shuffled"]["delta_macro"] == pytest.approx(0.007225922874507759)
    assert entry["arms"]["no_energy"]["family_mean"] == pytest.approx(0.5532686990987631)
    assert entry["arms"]["no_energy"]["n_families"] == 346