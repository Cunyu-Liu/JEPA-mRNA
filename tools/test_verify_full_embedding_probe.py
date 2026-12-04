"""Synthetic tests for verify_full_embedding_probe (CPU only; the fitting implementation is never imported)."""
from __future__ import annotations

import ast
import copy
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_full_embedding_probe as V

CHEM = {"AU", "UA", "GC", "CG", "GU", "UG"}
ARMS = ("embedding", "aligned", "shuffled")


def legal_pairs(seq):
    return [(i, j) for i in range(len(seq)) for j in range(i + 4, len(seq))
            if seq[i] + seq[j] in CHEM]


def nested_matching(seq):
    chosen, used = [], set()
    for i, j in legal_pairs(seq):
        if i in used or j in used:
            continue
        if any(a < i < b < j or i < a < j < b for a, b in chosen):
            continue
        chosen.append((i, j))
        used.update((i, j))
    return chosen


def family_specs():
    long_seq = "GGGAAACCCUUUGGGAAACCCUUU"
    return [
        {"split": "train", "family": "RFt0", "seq": "GGGGAAAACCCC",
         "truth": {(0, 11), (1, 10), (2, 9), (3, 8)}},
        {"split": "train", "family": "RFt1", "seq": long_seq,
         "truth": set(nested_matching(long_seq)[::2])},
        {"split": "dev", "family": "RFd0", "seq": "GGGGAAAACCCC",
         "truth": {(0, 11), (1, 10), (2, 9)},
         "pred": {"embedding": {(0, 11), (1, 10), (3, 8)},
                  "aligned": {(0, 11), (1, 10), (2, 9)},
                  "shuffled": {(0, 11), (3, 8)}}},
        {"split": "dev", "family": "RFd1", "seq": "GGGAAACCC",
         "truth": {(0, 8), (2, 6)},
         "pred": {"embedding": {(0, 8)}, "aligned": {(0, 8), (2, 6)}, "shuffled": {(1, 7)}}},
        {"split": "dev", "family": "RFd2", "seq": "UUUU", "truth": set(),
         "pred": {arm: set() for arm in ARMS}},
        {"split": "dev", "family": "RFd3", "seq": "GGGAAACCC",
         "truth": {(0, 8), (1, 7)},
         "pred": {"embedding": {(0, 8)}, "aligned": {(0, 8), (1, 7)}, "shuffled": {(2, 6)}}},
        {"split": "confirm", "family": "RFc0", "seq": "CCCGAAAGGG",
         "truth": {(0, 9), (1, 8)},
         "pred": {"embedding": {(0, 9)}, "aligned": {(0, 9), (1, 8)}, "shuffled": {(0, 9), (2, 7)}}},
        {"split": "confirm", "family": "RFc1", "seq": "GGGGAAAAUUUU",
         "truth": {(0, 11)},
         "pred": {"embedding": set(), "aligned": {(0, 11)}, "shuffled": {(1, 10)}}},
    ]


def reference_measure(specs, arm):
    per_family = {}
    tp = fp = fn = 0
    for spec in specs:
        truth, pred = spec["truth"], spec["pred"][arm]
        t, f, n = len(pred & truth), len(pred - truth), len(truth - pred)
        f1 = 2 * t / (2 * t + f + n) if (pred or truth) else 1.0
        per_family[spec["family"]] = {"id": spec["sid"], "tp": t, "fp": f, "fn": n,
                                      "f1": f1, "pred_pairs": sorted(pred)}
        tp += t
        fp += f
        fn += n
    f1s = [r["f1"] for r in per_family.values()]
    return {"tp": tp, "fp": fp, "fn": fn,
            "micro_precision": tp / max(1, tp + fp), "micro_recall": tp / max(1, tp + fn),
            "micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "macro_f1": sum(f1s) / len(f1s), "per_family": per_family}


def reference_paired(aligned, control):
    keys = sorted(aligned["per_family"])
    diff = np.array([aligned["per_family"][k]["f1"] - control["per_family"][k]["f1"] for k in keys])
    rng = np.random.default_rng(20261204)
    boots = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(axis=1)
    return {"delta_macro": float(diff.mean()), "ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
            "n_families": len(keys)}


def build_fixture(specs=None):
    specs = copy.deepcopy(family_specs() if specs is None else specs)
    source, panel = [], []
    splits = {"train": {}, "dev": {}, "confirm": {}}
    for index, spec in enumerate(specs):
        spec["sid"] = f"bprna_tr1c:row{index:06d}:syn#{index}"
        source.append({"name": f"tr1c_{index}", "seq": spec["seq"], "pairs": sorted(spec["truth"])})
        panel.append({"sequence_id": spec["sid"], "family_id": spec["family"],
                      "name": f"tr1c_{index}", "length": len(spec["seq"]),
                      "source_row_index": index, "cluster_id": index,
                      "family_assignment": "train" if spec["split"] == "train" else "dev"})
        splits[spec["split"]][spec["family"]] = spec["sid"]
    pilot = {"train": dict(splits["train"]), "dev": dict(splits["dev"])}
    hold = {"hold": dict(splits["confirm"])}
    by_split = {name: [s for s in specs if s["split"] == name] for name in splits}
    candidates = {name: sum(len(legal_pairs(s["seq"])) for s in cohort)
                  for name, cohort in by_split.items()}
    positives = sum(len(s["truth"]) for s in by_split["train"])
    negatives = candidates["train"] - positives
    n_parameters = {arm: 36 + 2560 + (0 if arm == "embedding" else 2) for arm in ARMS}
    result = {"protocol": "synthetic", "seed": 20261204, "gradient_tolerance": 1e-7, "l2": 0.001,
              "embedding_dim": 1280, "feature_width": 2560, "components": 1280,
              "splits": splits, "n_candidates": candidates, "n_parameters": n_parameters,
              "fit": {}, "dev": {}, "confirm": {}}
    for arm in ARMS:
        result["fit"][arm] = {"coefs": [0.0] * n_parameters[arm],
                              "history": [{"loss": 10.0, "gradient_max_abs": 1.0},
                                          {"loss": 1.0, "gradient_max_abs": 5e-8}],
                              "n_positive": positives, "n_negative": negatives,
                              "stop_reason": "full_objective_gradient_below_tolerance"}
    for name in ("dev", "confirm"):
        measures = {arm: reference_measure(by_split[name], arm) for arm in ARMS}
        measures["paired"] = {c: reference_paired(measures["aligned"], measures[c])
                              for c in ("embedding", "shuffled")}
        measures["passed"] = all(e["delta_macro"] >= 0.02 and e["ci95"][0] > 0
                                 for e in measures["paired"].values())
        result[name] = measures
    result["passed"] = bool(result["dev"]["passed"] and result["confirm"]["passed"])
    expected = {"families": {name: len(cohort) for name, cohort in splits.items()},
                "train_candidates": candidates["train"],
                "n_positive": positives, "n_negative": negatives}
    return {"result": result, "pilot": pilot, "hold": hold, "source": source,
            "panel": panel, "expected": expected, "specs": specs}


def run_verify(fixture):
    return V.verify(fixture["result"], fixture["pilot"], fixture["hold"],
                    fixture["source"], fixture["panel"], expected=fixture["expected"])


def write_fixture(tmp_path, fixture):
    paths = {"result": tmp_path / "result.json.gz", "fit": tmp_path / "fit.json.gz",
             "confirmation": tmp_path / "confirmation.json.gz",
             "data": tmp_path / "tr1c.jsonl", "panel": tmp_path / "panel.jsonl.gz",
             "expected": tmp_path / "expected.json"}
    paths["expected"].write_text(json.dumps(fixture["expected"]))
    for key, obj in (("result", fixture["result"]), ("fit", fixture["pilot"]),
                     ("confirmation", fixture["hold"])):
        with gzip.open(paths[key], "wt") as stream:
            json.dump(obj, stream)
    with paths["data"].open("w") as stream:
        for row in fixture["source"]:
            stream.write(json.dumps(row) + "\n")
    with gzip.open(paths["panel"], "wt") as stream:
        for row in fixture["panel"]:
            stream.write(json.dumps(row) + "\n")
    return paths


def run_cli(paths, with_expected=True):
    command = [sys.executable, str(HERE / "verify_full_embedding_probe.py"),
               "--result", str(paths["result"]), "--fit", str(paths["fit"]),
               "--confirmation", str(paths["confirmation"]),
               "--data", str(paths["data"]), "--panel", str(paths["panel"])]
    if with_expected:
        command += ["--expected", str(paths["expected"])]
    return subprocess.run(command, capture_output=True, text=True)


def test_consistent_synthetic_result_verifies():
    fixture = build_fixture()
    report = run_verify(fixture)
    assert report["verified"] is True
    assert report["passed"] is True
    assert report["families"] == {"train": 2, "dev": 4, "confirm": 2}
    assert report["train_candidates"] == fixture["expected"]["train_candidates"]
    assert report["n_positive"] == fixture["expected"]["n_positive"]
    assert report["n_negative"] == fixture["expected"]["n_negative"]
    assert report["max_final_gradient"] < 1e-7
    assert report["n_parameters"] == {"embedding": 2596, "aligned": 2598, "shuffled": 2598}
    # Empty truth and empty prediction score 1.0; empty prediction with nonempty truth scores 0.
    assert fixture["result"]["dev"]["aligned"]["per_family"]["RFd2"]["f1"] == 1.0
    assert fixture["result"]["confirm"]["embedding"]["per_family"]["RFc1"]["f1"] == 0.0


def test_candidate_pairs_match_brute_force():
    for seq in ("GGGGAAAACCCC", "GGGAAACCCUUUGGGAAACCCUUU", "UUUU", "GAAAAU", "CCCGAAAGGG"):
        assert V.candidate_pairs(seq) == legal_pairs(seq)


def test_structure_errors_branches():
    seq = "GGGGAAAACCCC"
    assert V.structure_errors([(0, 11), (1, 10)], seq) == []
    assert any("illegal chemistry" in e for e in V.structure_errors([(0, 1)], seq))
    assert any("minimum hairpin loop" in e for e in V.structure_errors([(0, 3)], "GAAC"))
    assert any("shared" in e for e in V.structure_errors([(0, 11), (0, 8)], seq))
    assert any("crossing" in e for e in V.structure_errors([(0, 8), (2, 11)], seq))
    assert any("not sorted" in e for e in V.structure_errors([(1, 10), (0, 11)], seq))
    assert any("out of range" in e for e in V.structure_errors([(0, 12)], seq))
    assert any("malformed" in e for e in V.structure_errors([[0]], seq))
    assert any("non-integer" in e for e in V.structure_errors([[0.0, 11]], seq))


def _tamper_illegal_chemistry(f):
    f["result"]["dev"]["embedding"]["per_family"]["RFd0"]["pred_pairs"] = [[0, 1], [1, 10], [3, 8]]


def _tamper_shared_endpoint(f):
    f["result"]["dev"]["embedding"]["per_family"]["RFd0"]["pred_pairs"] = [[0, 11], [1, 10], [0, 8]]


def _tamper_crossing(f):
    f["result"]["dev"]["embedding"]["per_family"]["RFd0"]["pred_pairs"] = [[0, 8], [2, 11]]


def _tamper_unsorted(f):
    f["result"]["dev"]["embedding"]["per_family"]["RFd0"]["pred_pairs"] = [[3, 8], [0, 11], [1, 10]]


def _tamper_tp(f):
    f["result"]["dev"]["aligned"]["per_family"]["RFd0"]["tp"] += 1


def _tamper_f1(f):
    f["result"]["dev"]["aligned"]["per_family"]["RFd0"]["f1"] += 0.01


def _tamper_macro(f):
    f["result"]["confirm"]["shuffled"]["macro_f1"] += 0.01


def _tamper_micro(f):
    f["result"]["dev"]["embedding"]["micro_f1"] += 0.01


def _tamper_delta(f):
    f["result"]["dev"]["paired"]["embedding"]["delta_macro"] += 0.01


def _tamper_ci(f):
    f["result"]["confirm"]["paired"]["shuffled"]["ci95"][0] -= 0.01


def _tamper_split_passed(f):
    f["result"]["dev"]["passed"] = False


def _tamper_top_passed(f):
    f["result"]["passed"] = False


def _tamper_coefs(f):
    f["result"]["fit"]["aligned"]["coefs"].pop()


def _tamper_n_parameters(f):
    f["result"]["n_parameters"]["aligned"] = 2596


def _tamper_gradient_boundary(f):
    f["result"]["fit"]["shuffled"]["history"][-1]["gradient_max_abs"] = 1e-7


def _tamper_n_candidates(f):
    f["result"]["n_candidates"]["train"] += 1


def _tamper_n_positive(f):
    f["result"]["fit"]["embedding"]["n_positive"] += 1


def _tamper_n_negative(f):
    f["result"]["fit"]["aligned"]["n_negative"] -= 1


def _tamper_splits(f):
    f["result"]["splits"]["dev"]["RFd0"] = "other"


def _tamper_id(f):
    f["result"]["dev"]["aligned"]["per_family"]["RFd0"]["id"] = "other"


def _tamper_missing_family(f):
    del f["result"]["dev"]["aligned"]["per_family"]["RFd2"]


def _tamper_stop_reason(f):
    f["result"]["fit"]["aligned"]["stop_reason"] = "stalled"


def _tamper_panel_identity(f):
    f["panel"][2]["name"] = "wrong_name"


def _tamper_source_truth(f):
    f["source"][2]["pairs"] = [[0, 11]]


@pytest.mark.parametrize("tamper,fragment", [
    (_tamper_illegal_chemistry, "illegal chemistry"),
    (_tamper_shared_endpoint, "shared"),
    (_tamper_crossing, "crossing"),
    (_tamper_unsorted, "not sorted"),
    (_tamper_tp, "tp/fp/fn"),
    (_tamper_f1, "f1"),
    (_tamper_macro, "macro_f1"),
    (_tamper_micro, "micro_f1"),
    (_tamper_delta, "delta_macro"),
    (_tamper_ci, "ci95"),
    (_tamper_split_passed, "dev passed"),
    (_tamper_top_passed, "top-level passed"),
    (_tamper_coefs, "coefficient count"),
    (_tamper_n_parameters, "n_parameters"),
    (_tamper_gradient_boundary, "final gradient"),
    (_tamper_n_candidates, "n_candidates"),
    (_tamper_n_positive, "n_positive"),
    (_tamper_n_negative, "n_negative"),
    (_tamper_splits, "splits differ"),
    (_tamper_id, "id"),
    (_tamper_missing_family, "per_family keys"),
    (_tamper_stop_reason, "stop_reason"),
    (_tamper_panel_identity, "truth reconstruction failed"),
    (_tamper_source_truth, "tp/fp/fn"),
])
def test_tampered_result_fails(tamper, fragment):
    fixture = build_fixture()
    tamper(fixture)
    report = run_verify(fixture)
    assert report["verified"] is False
    assert any(fragment in error for error in report["errors"])


def test_source_sequence_normalization_upper_and_t_to_u():
    fixture = build_fixture()
    index = {spec["family"]: i for i, spec in enumerate(fixture["specs"])}
    fixture["source"][index["RFd2"]]["seq"] = "TTTT"  # -> UUUU, still no legal candidates
    fixture["source"][index["RFc1"]]["seq"] = "GGGGAAAATTTT"  # -> GGGGAAAAUUUU, wobble pairs stay legal
    assert run_verify(fixture)["verified"] is True


def test_consistent_failing_verdict_is_still_verified():
    specs = family_specs()
    for spec in specs:
        if spec["split"] == "confirm":
            spec["pred"]["shuffled"] = set(spec["pred"]["aligned"])
    fixture = build_fixture(specs)
    assert fixture["result"]["passed"] is False
    report = run_verify(fixture)
    assert report["verified"] is True
    assert report["passed"] is False


def test_default_expected_counts_reject_synthetic_panel():
    fixture = build_fixture()
    report = V.verify(fixture["result"], fixture["pilot"], fixture["hold"],
                      fixture["source"], fixture["panel"])
    assert report["verified"] is False
    assert any("family count" in error for error in report["errors"])


def test_bootstrap_matches_legacy_compare():
    mirror = HERE.parent / ".round57_work" / "remote_code" / "src"
    if mirror.is_dir() and str(mirror) not in sys.path:
        sys.path.insert(0, str(mirror))
    try:
        import family_motif_probe as legacy
    except ImportError:
        pytest.skip("legacy family_motif_probe unavailable")
    rng = np.random.default_rng(7)
    keys = [f"f{k}" for k in range(9)]
    aligned = {k: float(rng.random()) for k in keys}
    control = {k: float(rng.random()) for k in keys}
    reference = legacy.compare({"per_family": {k: {"f1": v} for k, v in aligned.items()}},
                               {"per_family": {k: {"f1": v} for k, v in control.items()}})
    assert V.bootstrap_paired(aligned, control) == reference


def test_verifier_does_not_import_fitting_implementation():
    tree = ast.parse((HERE / "verify_full_embedding_probe.py").read_text())
    banned = ("family_full_embedding_motif_probe", "family_motif_probe")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith(banned) for alias in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module is None or not node.module.startswith(banned)
    assert not hasattr(V, "objective")
    assert not hasattr(V, "evaluate")


def test_cli_success_exit_zero(tmp_path):
    paths = write_fixture(tmp_path, build_fixture())
    proc = run_cli(paths)
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["verified"] is True
    assert report["passed"] is True


def test_cli_tampered_exit_nonzero(tmp_path):
    fixture = build_fixture()
    fixture["result"]["passed"] = False
    paths = write_fixture(tmp_path, fixture)
    proc = run_cli(paths)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["verified"] is False
    assert any("top-level passed" in error for error in report["errors"])


def test_cli_missing_result_exit_nonzero(tmp_path):
    paths = write_fixture(tmp_path, build_fixture())
    paths["result"].unlink()
    proc = run_cli(paths)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["verified"] is False


def test_cli_default_protocol_counts_reject_synthetic_panel(tmp_path):
    paths = write_fixture(tmp_path, build_fixture())
    proc = run_cli(paths, with_expected=False)
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["verified"] is False
    assert any("1282359" in error for error in report["errors"])