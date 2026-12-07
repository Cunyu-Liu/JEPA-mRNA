"""CPU tests for the diagnostic frozen-transfer evaluator and its readback.

Synthetic fixtures exercise identity, coverage, masking, double-empty F1,
paired bootstrap and refusal paths; one module-scoped end-to-end run uses the
real EnergyHead architecture with random weights on a tiny locked panel.
"""
import gzip
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _compat
_compat.bootstrap()

import diagnose_frozen_transfer as D
from train_family_resnet_energy import ARMS, TRIAL, EnergyHead
from family_motif_probe import TABLE
from score_temporal_frozen import summarize
from evaluate_family_resnet_energy import paired_result

SEED = 0
SEQS = {"pdbA_1": "GGGAAACCC", "pdbB_2": "GGGGAAAACCCC", "pdbC_3": "GGGAAAACCC"}
ENERGY_TABLE = HERE / "remote_mirror" / "key.energy"
if not ENERGY_TABLE.exists():
    ENERGY_TABLE = TABLE


def _panel(tmp_path):
    root = tmp_path / "panel"
    root.mkdir()
    inputs, reference = {}, {}
    truth = {"pdbA_1": [(1, 8), (2, 7)], "pdbB_2": [(1, 11), (2, 10), (3, 9)], "pdbC_3": []}
    observed = {"pdbA_1": [1, 2, 3, 4, 5, 6, 7, 8], "pdbB_2": list(range(12)),
                "pdbC_3": list(range(10))}
    for role, names in (("primary", ["pdbA_1", "pdbB_2"]),
                        ("sensitivity", ["pdbA_1", "pdbB_2", "pdbC_3"])):
        ins, refs = [], []
        for k, name in enumerate(names, 1):
            seq = SEQS[name]
            ins.append({"name": name, "seq": seq, "length": len(seq)})
            refs.append({"name": name, "seq": seq, "length": len(seq), "group": f"{role}_{k:03d}",
                         "observed": observed[name], "pairs": truth[name],
                         "raw_chemical_pairs": truth[name]})
        (root / f"{role}_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ins))
        (root / f"{role}_reference.jsonl").write_text("".join(json.dumps(r) + "\n" for r in refs))
        inputs[role] = root / f"{role}_inputs.jsonl"
        reference[role] = root / f"{role}_reference.jsonl"
    lock = {"panels": {role: {"inputs": str(inputs[role]), "reference": str(reference[role])}
                       for role in ("primary", "sensitivity")}}
    (root / "panel_lock.json").write_text(json.dumps(lock))
    return root, lock


def _shard(path):
    names = list(SEQS)
    arrays = [np.random.default_rng(7 + k).normal(size=(len(SEQS[s]), 1280)).astype(np.float32)
              for k, s in enumerate(names)]
    offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
    np.savez(path, seqs=np.array([SEQS[s] for s in names]), offsets=offsets, h=np.concatenate(arrays))


def _heads(tmp_path, passed=False, arm_identity=("family_resnet_energy_r1", 0)):
    heads = tmp_path / "heads" / f"resnet_seed{SEED}"
    heads.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(3)
    for arm in ARMS:
        model = EnergyHead()
        torch.save({"trial": arm_identity[0], "seed": arm_identity[1], "arm": arm,
                    "state_dict": model.state_dict(), "epoch": 1}, heads / (arm + ".pt"))
    (heads / "convergence.json").write_text(json.dumps(
        {"status": "all_arms_converged", "best_epoch": {a: 1 for a in ARMS}}))
    (heads / "development_gate.json").write_text(json.dumps(
        {"seed": SEED, "passed": passed, "paired": {"no_moment": {"delta": 0.0}}}))
    return heads.parent


def _baselines(pred_root, sen_path):
    ids = [json.loads(l)["name"] for l in sen_path.open()]
    pred_root.mkdir(parents=True, exist_ok=True)
    for name in D.BASELINES:
        pairs = {i: [] for i in ids}
        with gzip.open(pred_root / (name + ".json.gz"), "wt") as f:
            json.dump({"method": name, "inputs": str(sen_path), "identity": {}, "n": len(ids),
                       "pairs": pairs}, f)


def _run_cli(tmp_path, extra=(), expect_ok=True):
    panel, lock = _panel(tmp_path)
    heads_root = _heads(tmp_path)
    pred_root = tmp_path / "frozen_predictions"
    pred_root.mkdir(exist_ok=True)
    _shard(pred_root / D.SHARD_NAME)
    _baselines(pred_root, panel / "sensitivity_inputs.jsonl")
    out = tmp_path / "diagnostic_run"
    cmd = [sys.executable, str(HERE / "diagnose_frozen_transfer.py"),
           "--panel-root", str(panel), "--predictions-root", str(pred_root),
           "--heads-root", str(heads_root), "--seed", str(SEED), "--out", str(out),
           "--device", "cpu", "--energy-table", str(ENERGY_TABLE), *extra]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if expect_ok:
        assert proc.returncode == 0, proc.stderr[-3000:]
    return proc, out, panel, pred_root, heads_root


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("frozen_transfer")
    proc, out, panel, pred_root, heads_root = _run_cli(
        tmp, extra=("--diagnostic-failed-dev-gate",))
    return {"out": out, "panel": panel, "pred_root": pred_root, "heads_root": heads_root,
            "report": json.load(gzip.open(out / "diagnostic_frozen_transfer_report.json.gz", "rt")),
            "manifest": json.loads((out / "manifest.json").read_text())}


def test_refuses_failed_gate_without_flag(tmp_path):
    proc, out, *_ = _run_cli(tmp_path, expect_ok=False)
    assert proc.returncode != 0
    assert "--diagnostic-failed-dev-gate" in proc.stderr
    assert not out.exists()


def test_diagnostic_fact_recorded_and_gate_untouched(run):
    report, manifest = run["report"], run["manifest"]
    gate_path = run["heads_root"] / f"resnet_seed{SEED}" / "development_gate.json"
    assert report["diagnostic_failed_dev_gate"] is True
    assert report["development_gate"]["passed"] is False
    assert report["status"] == "diagnostic_frozen_transfer_not_a_gate"
    assert manifest["diagnostic_flag_supplied"] is True
    import hashlib
    assert hashlib.sha256(gate_path.read_bytes()).hexdigest() == manifest["gate_sha256"]


def test_checkpoint_identity_refused(tmp_path):
    _heads(tmp_path, arm_identity=("wrong_trial", 0))
    with pytest.raises(ValueError, match="incorrect ensemble member"):
        D.load_heads(tmp_path / "heads" / f"resnet_seed{SEED}", SEED, torch.device("cpu"))
    _heads(tmp_path, arm_identity=(TRIAL, 99))
    with pytest.raises(ValueError, match="incorrect ensemble member"):
        D.load_heads(tmp_path / "heads" / f"resnet_seed{SEED}", SEED, torch.device("cpu"))


def test_coverage_denominator(run):
    ids = {json.loads(l)["name"] for l in (run["panel"] / "sensitivity_inputs.jsonl").open()}
    good = {i: [] for i in ids}
    D.validate_coverage({"m": good}, ids, "arms")
    missing = {i: [] for i in ids if i != "pdbC_3"}
    with pytest.raises(ValueError, match="coverage"):
        D.validate_coverage({"m": missing}, ids, "arms")
    extra = {**good, "intruder_9": []}
    with pytest.raises(ValueError, match="coverage"):
        D.validate_coverage({"m": extra}, ids, "arms")
    for arm in ARMS:
        record = json.load(gzip.open(run["out"] / "predictions" / f"resnet_s{SEED}_{arm}.json.gz", "rt"))
        assert set(record["pairs"]) == ids
        assert record["n"] == len(ids)


def test_mask_and_invalid_pairs():
    rows = [{"name": "x_1", "seq": "GGGAAACCC", "length": 9, "group": "g",
             "observed": [1, 2, 3, 4, 5, 6, 7, 8], "pairs": [(1, 8), (2, 7)]}]
    preds = {"x_1": [(0, 8), (1, 8), (2, 7)]}
    s = summarize(rows, preds, "pairs")
    assert s["per_sequence"]["x_1"]["masked_prediction_count"] == 1
    assert (s["tp"], s["fp"], s["fn"]) == (2, 0, 0)
    assert s["micro_f1"] == 1.0
    with pytest.raises(ValueError, match="invalid predicted pairs"):
        summarize(rows, {"x_1": [(8, 1)]}, "pairs")
    with pytest.raises(ValueError, match="invalid predicted pairs"):
        summarize(rows, {"x_1": [(1, 9)]}, "pairs")
    with pytest.raises(ValueError, match="invalid predicted pairs"):
        summarize(rows, {"x_1": [(1, 8), (1, 8)]}, "pairs")


def test_double_empty_f1():
    rows = [{"name": "e_1", "seq": "GGGAAACCC", "length": 9, "group": "g", "observed": list(range(9)),
             "pairs": []},
            {"name": "e_2", "seq": "GGGAAACCC", "length": 9, "group": "g", "observed": list(range(9)),
             "pairs": []}]
    s = summarize(rows, {"e_1": [], "e_2": [(1, 8)]}, "pairs")
    assert s["per_sequence"]["e_1"]["f1"] == 1.0
    assert s["per_sequence"]["e_2"]["f1"] == 0.0
    assert s["empty_references"] == 2 and s["empty_correct"] == 1


def test_paired_ci_deterministic_and_signed():
    cand = {"a": 0.8, "b": 0.7, "c": 0.9}
    ctrl = {"a": 0.6, "b": 0.5, "c": 0.7}
    first = paired_result(cand, ctrl)
    assert first == paired_result(cand, ctrl)
    assert first["n_families"] == 3
    assert first["delta_macro"] == pytest.approx(0.2)
    assert first["ci95"][0] > 0
    reversed_ci = paired_result(ctrl, cand)
    assert reversed_ci["ci95"][1] < 0


def test_report_paired_matches_recomputation(run):
    report = run["report"]
    rows = [json.loads(l) for l in (run["panel"] / "primary_reference.jsonl").open()]
    preds = {}
    for arm in ARMS:
        record = json.load(gzip.open(run["out"] / "predictions" / f"resnet_s{SEED}_{arm}.json.gz", "rt"))
        preds[f"resnet_s{SEED}_{arm}"] = record["pairs"]
    scores = {k: summarize(rows, v, "pairs") for k, v in preds.items()}
    stored = report["panels"]["primary"]["pairs"]["paired"][f"resnet_s{SEED}_aligned"]["vs"]
    for control in (f"resnet_s{SEED}_no_energy", f"resnet_s{SEED}_shuffled"):
        expected = paired_result(scores[f"resnet_s{SEED}_aligned"]["group_f1"], scores[control]["group_f1"])
        expected["n_groups"] = expected.pop("n_families")
        assert stored[control] == expected


def test_baseline_identity_refused(tmp_path):
    panel, _ = _panel(tmp_path)
    pred_root = tmp_path / "frozen_predictions"
    sen = panel / "sensitivity_inputs.jsonl"
    _baselines(pred_root, sen)
    ids = {json.loads(l)["name"] for l in sen.open()}
    D.load_baselines(pred_root, sen, ids)
    path = pred_root / (D.BASELINES[0] + ".json.gz")
    record = json.load(gzip.open(path, "rt"))
    record["method"] = "someone_else"
    with gzip.open(path, "wt") as f:
        json.dump(record, f)
    with pytest.raises(ValueError, match="identity"):
        D.load_baselines(pred_root, sen, ids)


def test_readback_verifies_and_detects_tamper(run, tmp_path):
    cmd = [sys.executable, str(HERE / "readback_frozen_transfer.py"),
           "--run-dir", str(run["out"]), "--panel-root", str(run["panel"]),
           "--predictions-root", str(run["pred_root"]), "--heads-root", str(run["heads_root"]),
           "--seed", str(SEED)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    readback = json.loads((run["out"] / "independent_readback.json").read_text())
    assert readback["status"] == "verified" and readback["n_failed"] == 0
    victim = run["out"] / "predictions" / f"resnet_s{SEED}_aligned.json.gz"
    record = json.load(gzip.open(victim, "rt"))
    name = sorted(record["pairs"])[0]
    record["pairs"][name] = record["pairs"][name] + [[0, 1]]
    with gzip.open(victim, "wt") as f:
        json.dump(record, f)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0
    readback = json.loads((run["out"] / "independent_readback.json").read_text())
    assert readback["status"] == "failed"
    assert any(not c["ok"] and "sha256" in c["check"] for c in readback["checks"])