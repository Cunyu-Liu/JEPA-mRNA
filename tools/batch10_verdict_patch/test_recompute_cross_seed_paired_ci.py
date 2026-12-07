import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import recompute_cross_seed_paired_ci as tool
from protein_ss_audit import paired_bootstrap as protein_paired
from protein_ss_audit import pooled_paired_bootstrap as protein_pooled
from membrane_topology_audit import paired_bootstrap as membrane_paired
from membrane_topology_audit import pooled_paired_bootstrap as membrane_pooled
from membrane_topology_audit import metrics_from_confusion

HERE = Path(__file__).resolve().parent
ARMS = ("no_moment", "aligned", "shuffled")
CONTRASTS = ("no_moment", "shuffled")


def _protein_records(seed, lengths, flips):
    truth_rng = np.random.default_rng(4242)
    rng = np.random.default_rng(seed)
    records = {arm: [] for arm in ARMS}
    for i, (ident, n) in enumerate(lengths.items()):
        truth = truth_rng.integers(0, 3, size=n)
        for arm in ARMS:
            pred = truth.copy()
            flip_positions = rng.choice(n, size=flips[arm][i], replace=False)
            pred[flip_positions] = (pred[flip_positions] + 1) % 3
            records[arm].append({"id": ident, "accuracy": float(np.mean(pred == truth)),
                                 "n": n, "pred": pred.tolist(), "truth": truth.tolist()})
    return records


def make_protein_run(seed, flip_scale=1):
    lengths = {"p1": 5, "p2": 7, "p3": 6, "p4": 8, "p5": 9,
               "p6": 10, "p7": 11, "p8": 12, "p9": 13, "p10": 14}
    flips = {"no_moment": [1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
             "aligned": [0, 1, 1, 1, 0, 1, 1, 1, 0, 1],
             "shuffled": [1, 1 + flip_scale, 2, 2, 1, 1 + flip_scale, 2, 2, 1, 1 + flip_scale]}
    records = _protein_records(seed, lengths, flips)
    scores = {arm: {row["id"]: row["accuracy"] for row in records[arm]} for arm in ARMS}
    return {"protocol": "synthetic_protein", "seed": seed, "minimum_effect": 0.005,
            "arms": {arm: {"test_per_protein": records[arm]} for arm in ARMS},
            "paired": {c: protein_paired(scores["aligned"], scores[c], seed) for c in CONTRASTS},
            "paired_pooled": {c: protein_pooled(records["aligned"], records[c], seed) for c in CONTRASTS}}


def _membrane_records(seed, lengths, flips):
    truth_rng = np.random.default_rng(4242)
    rng = np.random.default_rng(seed)
    records = {arm: [] for arm in ARMS}
    for i, (ident, n) in enumerate(lengths.items()):
        truth = truth_rng.integers(0, 2, size=n)
        for arm in ARMS:
            pred = truth.copy()
            flip_positions = rng.choice(n, size=flips[arm][i], replace=False)
            pred[flip_positions] = 1 - pred[flip_positions]
            counts = {"tp": int(np.sum((pred == 1) & (truth == 1))),
                      "tn": int(np.sum((pred == 0) & (truth == 0))),
                      "fp": int(np.sum((pred == 1) & (truth == 0))),
                      "fn": int(np.sum((pred == 0) & (truth == 1)))}
            records[arm].append({"id": ident, "n": n, "counts": counts,
                                 **metrics_from_confusion(counts),
                                 "pred": pred.tolist(), "truth": truth.tolist()})
    return records


def make_membrane_run(seed, flip_scale=1):
    lengths = {"m1": 12, "m2": 15, "m3": 9, "m4": 14, "m5": 10, "m6": 16}
    flips = {"no_moment": [2, 3, 1, 2, 2, 3], "aligned": [1, 1, 1, 1, 1, 1],
             "shuffled": [2, 2 + flip_scale, 2, 2, 2, 2 + flip_scale]}
    records = _membrane_records(seed, lengths, flips)
    return {"protocol": "synthetic_membrane", "seed": seed, "minimum_effect": 0.01,
            "arms": {arm: {"test_per_protein": records[arm]} for arm in ARMS},
            "paired": {c: membrane_paired(records["aligned"], records[c], seed) for c in CONTRASTS},
            "paired_pooled": {c: membrane_pooled(records["aligned"], records[c], seed) for c in CONTRASTS}}


def _calibers(runs, task, seed=777, draws=2000):
    ids, tables = tool.extract_entities(runs, task)
    diffs = tool.difference_tables(ids, tables, task)
    return ids, tool.compute_calibers(diffs, task, seed, draws)


@pytest.mark.parametrize("task,maker", [("protein", make_protein_run), ("membrane", make_membrane_run)])
def test_readback_verifies_original_per_seed_statistics(task, maker):
    runs = [maker(101), maker(202, flip_scale=2)]
    readback = tool.readback_verify(runs, task)
    assert readback["verified"], readback["errors"]


@pytest.mark.parametrize("task,maker", [("protein", make_protein_run), ("membrane", make_membrane_run)])
def test_entity_mean_point_equals_mean_of_seed_deltas(task, maker):
    runs = [maker(101), maker(202, flip_scale=2), maker(303, flip_scale=3)]
    _, calibers = _calibers(runs, task)
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        for contrast in CONTRASTS:
            if task == "membrane" and metric == "pooled_residue":
                # pooled macro-F1 is nonlinear: the entity-mean estimand is the
                # macro-F1 of seed-averaged counts, not the mean of per-seed
                # pooled deltas; covered by a dedicated test below.
                continue
            expected = float(np.mean([run[key][contrast]["delta"] for run in runs]))
            got = calibers["entity_mean_then_bootstrap"][metric][contrast]["delta"]
            assert abs(got - expected) < 1e-12, (task, metric, contrast)


@pytest.mark.parametrize("task,maker", [("protein", make_protein_run), ("membrane", make_membrane_run)])
def test_pooled_caliber_points_and_ci_sanity(task, maker):
    runs = [maker(101), maker(202, flip_scale=2)]
    ids, calibers = _calibers(runs, task)
    pooled = calibers["pooled_then_bootstrap"]
    assert pooled["per_protein"]["no_moment"]["n_pairs"] == len(ids) * len(runs)
    for metric in ("per_protein", "pooled_residue"):
        for contrast in CONTRASTS:
            entry = pooled[metric][contrast]
            assert entry["ci95"][0] < entry["ci95"][1]
    per_protein_mean = float(np.mean([run["paired"]["no_moment"]["delta"] for run in runs]))
    assert abs(pooled["per_protein"]["no_moment"]["delta"] - per_protein_mean) < 1e-12
    if task == "protein":
        pooled_mean = float(np.mean([run["paired_pooled"]["no_moment"]["delta"] for run in runs]))
        assert abs(pooled["pooled_residue"]["no_moment"]["delta"] - pooled_mean) < 1e-12
    else:
        keys = ("tp", "tn", "fp", "fn")
        aligned_sum = np.zeros(4)
        control_sum = np.zeros(4)
        for run in runs:
            for arm, target in (("aligned", aligned_sum), ("no_moment", control_sum)):
                for record in run["arms"][arm]["test_per_protein"]:
                    target += np.array([record["counts"][k] for k in keys])
        expected = metrics_from_confusion(dict(zip(keys, aligned_sum)))["macro_f1"] - \
            metrics_from_confusion(dict(zip(keys, control_sum)))["macro_f1"]
        assert abs(pooled["pooled_residue"]["no_moment"]["delta"] - expected) < 1e-12


def test_membrane_entity_mean_pooled_uses_seed_averaged_counts():
    runs = [make_membrane_run(101), make_membrane_run(202, flip_scale=2)]
    ids, tables = tool.extract_entities(runs, "membrane")
    aligned = np.array([[[tables[s]["aligned"][ident]["record"]["counts"][k]
                          for k in ("tp", "tn", "fp", "fn")] for ident in ids]
                        for s in range(len(runs))], dtype=np.float64).mean(axis=0)
    control = np.array([[[tables[s]["no_moment"][ident]["record"]["counts"][k]
                          for k in ("tp", "tn", "fp", "fn")] for ident in ids]
                        for s in range(len(runs))], dtype=np.float64).mean(axis=0)
    expected = metrics_from_confusion(dict(zip(("tp", "tn", "fp", "fn"), aligned.sum(axis=0))))["macro_f1"] - \
        metrics_from_confusion(dict(zip(("tp", "tn", "fp", "fn"), control.sum(axis=0))))["macro_f1"]
    _, calibers = _calibers(runs, "membrane")
    got = calibers["entity_mean_then_bootstrap"]["pooled_residue"]["no_moment"]["delta"]
    assert abs(got - expected) < 1e-12


@pytest.mark.parametrize("task,maker", [("protein", make_protein_run), ("membrane", make_membrane_run)])
def test_bootstrap_determinism_and_seed_sensitivity(task, maker):
    runs = [maker(101), maker(202, flip_scale=2)]
    _, first = _calibers(runs, task, seed=777)
    _, second = _calibers(runs, task, seed=777)
    _, other = _calibers(runs, task, seed=778)
    assert first == second
    assert first["entity_mean_then_bootstrap"]["per_protein"]["no_moment"]["ci95"] != \
        other["entity_mean_then_bootstrap"]["per_protein"]["no_moment"]["ci95"]


def test_envelope_reproduces_recorded_minmax_rule():
    runs = [make_protein_run(101), make_protein_run(202, flip_scale=2)]
    envelope = tool.envelope_reference(runs)
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        for contrast in CONTRASTS:
            effects = [run[key][contrast] for run in runs]
            assert envelope[metric][contrast]["ci95"] == [
                min(e["ci95"][0] for e in effects), max(e["ci95"][1] for e in effects)]
            assert abs(envelope[metric][contrast]["delta"] -
                       float(np.mean([e["delta"] for e in effects]))) < 1e-12


def test_rejects_duplicate_seeds_and_single_seed(tmp_path):
    run = make_protein_run(101)
    with pytest.raises(ValueError, match="duplicate seeds"):
        tool.load_runs([_write(tmp_path / "a.json", run), _write(tmp_path / "b.json", run)])
    with pytest.raises(ValueError, match="at least two"):
        tool.load_runs([_write(tmp_path / "a.json", run)])


def _write(path, payload):
    path.write_text(json.dumps(payload))
    return path


def test_rejects_entity_set_mismatch():
    runs = [make_protein_run(101), make_protein_run(202)]
    runs[1]["arms"]["aligned"]["test_per_protein"].pop()
    with pytest.raises(ValueError, match="entity id set differs"):
        tool.extract_entities(runs, "protein")


def test_rejects_truth_mismatch_across_seeds():
    runs = [make_protein_run(101), make_protein_run(202)]
    record = runs[1]["arms"]["shuffled"]["test_per_protein"][0]
    record["truth"][0] = (record["truth"][0] + 1) % 3
    record["accuracy"] = float(np.mean(np.array(record["pred"]) == np.array(record["truth"])))
    with pytest.raises(ValueError, match="truth differs"):
        tool.extract_entities(runs, "protein")


def test_rejects_accuracy_inconsistent_with_predictions():
    runs = [make_protein_run(101), make_protein_run(202)]
    runs[0]["arms"]["aligned"]["test_per_protein"][0]["accuracy"] += 0.1
    with pytest.raises(ValueError, match="stored accuracy differs"):
        tool.extract_entities(runs, "protein")


def test_readback_rejects_tampered_recorded_statistics():
    runs = [make_protein_run(101), make_protein_run(202)]
    runs[0]["paired"]["no_moment"]["delta"] += 0.01
    readback = tool.readback_verify(runs, "protein")
    assert not readback["verified"]
    assert any("delta differs" in message for message in readback["errors"])


def test_cli_end_to_end_and_inputs_untouched(tmp_path):
    runs = [make_protein_run(101), make_protein_run(202, flip_scale=2)]
    paths = [_write(tmp_path / f"seed{run['seed']}.json", run) for run in runs]
    before = {path: path.read_bytes() for path in paths}
    out = tmp_path / "out" / "recheck.json"
    proc = subprocess.run([sys.executable, str(HERE / "recompute_cross_seed_paired_ci.py"),
                           "--task", "protein", "--runs", *[str(p) for p in paths],
                           "--out", str(out), "--bootstrap-seed", "777", "--draws", "2000"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out.read_text())
    assert payload["readback_verification"]["verified"]
    assert payload["n_entities"] == 10
    assert payload["seeds"] == [101, 202]
    assert payload["classify_rule_version"] == "sfca-classify-2026-12-07-patch1"
    for metric in ("per_protein", "pooled_residue"):
        for contrast in CONTRASTS:
            assert "verdict" in payload["entity_mean_then_bootstrap"][metric][contrast]
            assert "verdict" in payload["pooled_then_bootstrap"][metric][contrast]
        assert "joint_verdict" in payload["entity_mean_then_bootstrap"][metric]
        assert "joint_verdict" in payload["pooled_then_bootstrap"][metric]
    assert payload["inputs"][0]["sha256"] == tool.sha256_file(paths[0])
    for path in paths:
        assert path.read_bytes() == before[path]


def test_cli_aborts_on_readback_failure(tmp_path):
    runs = [make_protein_run(101), make_protein_run(202)]
    runs[0]["paired_pooled"]["shuffled"]["ci95"][0] -= 0.5
    paths = [_write(tmp_path / f"seed{run['seed']}.json", run) for run in runs]
    out = tmp_path / "out.json"
    proc = subprocess.run([sys.executable, str(HERE / "recompute_cross_seed_paired_ci.py"),
                           "--task", "protein", "--runs", *[str(p) for p in paths],
                           "--out", str(out)], capture_output=True, text=True, timeout=300)
    assert proc.returncode != 0
    assert "READBACK_VERIFICATION_FAILED" in proc.stderr + proc.stdout
    assert not out.exists()