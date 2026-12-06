import gzip
import json

import pytest

from audit_bpfold_positive_control import (
    SYSTEM_IDS,
    build_audit,
    load_ensemble_pairs,
    load_labels,
    load_prediction_pairs,
    max_metric_difference,
    normalize_pairs,
    score_predictions,
    sequence_metrics,
)


def test_normalize_pairs_sorts_deduplicates_and_rejects_invalid():
    assert normalize_pairs([[3, 1], [2, 5]]) == [(1, 3), (2, 5)]
    with pytest.raises(ValueError):
        normalize_pairs([[1, 1]])
    with pytest.raises(ValueError):
        normalize_pairs([[1, 2], [2, 1]])
    with pytest.raises(ValueError):
        normalize_pairs([[1, 9]], sequence_length=5)


def test_sequence_metrics_empty_and_nonempty():
    assert sequence_metrics(set(), set())["f1"] == 1.0
    metrics = sequence_metrics({(0, 3), (1, 2)}, {(0, 3), (2, 4)})
    assert metrics["tp"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["f1"] == 0.5


def test_load_labels_and_jsonl_predictions(tmp_path):
    labels_path = tmp_path / "labels.jsonl"
    labels_path.write_text(
        json.dumps({"name": "a", "seq": "AUGC", "pairs": [[0, 3]]}) + "\n"
        + json.dumps({"name": "b", "seq": "AAAA", "pairs": []}) + "\n"
    )
    predictions_path = tmp_path / "pred.jsonl"
    predictions_path.write_text(
        json.dumps({"name": "a", "pairs": [[0, 3]]}) + "\n"
        + json.dumps({"name": "b", "pairs": []}) + "\n"
    )
    labels = load_labels(labels_path)
    predictions = load_prediction_pairs(predictions_path)
    scored = score_predictions(labels, predictions)
    assert scored["status"] == "PASS_FULL_COVERAGE"
    assert scored["metrics"]["micro_f1"] == 1.0
    assert scored["metrics"]["macro_f1"] == 1.0


def test_load_prediction_pairs_supports_per_sequence_and_pairs_map(tmp_path):
    per_sequence = tmp_path / "per_sequence.json"
    per_sequence.write_text(json.dumps({"per_sequence": [{"name": "a", "pred_pairs": [[0, 3]]}]}))
    assert load_prediction_pairs(per_sequence) == {"a": [(0, 3)]}

    pairs_map = tmp_path / "pairs.json"
    pairs_map.write_text(json.dumps({"a": [[0, 3]], "b": []}))
    assert load_prediction_pairs(pairs_map) == {"a": [(0, 3)], "b": []}


def test_load_ensemble_pairs_requires_config(tmp_path):
    path = tmp_path / "ensemble.json.gz"
    with gzip.open(path, "wt") as stream:
        json.dump({"selected": {"a": [[0, 3]]}}, stream)
    assert load_ensemble_pairs(path, "selected") == {"a": [(0, 3)]}
    with pytest.raises(KeyError):
        load_ensemble_pairs(path, "missing")


def test_score_predictions_marks_partial_coverage():
    labels = {
        "a": {"sequence": "AUGC", "pairs": {(0, 3)}},
        "b": {"sequence": "AAAA", "pairs": set()},
    }
    scored = score_predictions(labels, {"a": [(0, 3)]})
    assert scored["status"] == "PARTIAL_COVERAGE_NOT_RANKED"
    assert scored["missing_names"] == ["b"]
    assert scored["coverage"] == 0.5


def test_score_predictions_allows_extra_records_with_full_label_coverage():
    labels = {
        "a": {"sequence": "AUGC", "pairs": {(0, 3)}},
        "b": {"sequence": "AAAA", "pairs": set()},
    }
    scored = score_predictions(labels, {"a": [(0, 3)], "b": [], "extra": []})
    assert scored["status"] == "PASS_FULL_COVERAGE"
    assert scored["missing_names"] == []
    assert scored["extra_names"] == ["extra"]
    assert scored["coverage"] == 1.0


def test_max_metric_difference():
    observed = {"n_scored": 2, "tp": 1, "fp": 1, "fn": 1,
                "micro_precision": 0.5, "micro_recall": 0.5, "micro_f1": 0.5,
                "macro_precision": 0.5, "macro_recall": 0.5, "macro_f1": 0.5}
    expected = dict(observed)
    expected["micro_f1"] = 0.75
    assert max_metric_difference(observed, expected) == pytest.approx(0.25)


def test_max_metric_difference_accepts_partial_ensemble_summary():
    observed = {"micro_f1": 0.5, "macro_f1": 0.4, "tp": 3}
    expected = {"micro_f1": 0.6, "macro_f1": 0.4, "n_sequences": 2}
    assert max_metric_difference(observed, expected) == pytest.approx(0.1)


def test_build_audit_marks_author_and_replay_distinct(tmp_path):
    labels = {
        "a": {"sequence": "AUGC", "pairs": {(0, 3)}},
        "b": {"sequence": "AAAA", "pairs": set()},
    }
    prediction_files = {}
    rows = []
    specs = [
        ("bpfold_author_release", "author_release", {"a": [[0, 3]], "b": []}),
        ("bpfold_project_replay", "project_replay", {"a": [[0, 3]], "b": []}),
        ("contrafold_mea", "project_replay", {"a": [[0, 3]], "b": []}),
        ("xens2_three_member", "registered_frozen_prediction", {"a": [], "b": []}),
    ]
    for system_id, origin, pairs in specs:
        path = tmp_path / f"{system_id}.json"
        path.write_text(json.dumps(pairs))
        prediction_files[system_id] = path
        scored = score_predictions(labels, {name: normalize_pairs(value) for name, value in pairs.items()})
        rows.append({
            "prediction_id": SYSTEM_IDS[system_id],
            "asset_id": system_id,
            "prediction_origin": origin,
            "model_form": "test",
            "path": str(path),
            "sha256": __import__("hashlib").sha256(path.read_bytes()).hexdigest(),
            "metrics": scored["metrics"],
        })
    registry = {"label_panel": {"dataset_id": "test"}, "metric_contract": {}, "rows": rows}
    ensemble_pairs = {"a": [(0, 3)], "b": []}
    ensemble_scored = score_predictions(labels, ensemble_pairs)
    summary = {"official_panel_heldout": {"selected": ensemble_scored["metrics"]}}
    audit = build_audit(registry, labels, ensemble_pairs, summary, "selected")
    assert audit["systems"]["bpfold_author_release"]["registry_match"] is True
    assert audit["systems"]["bpfold_project_replay"]["registry_match"] is True
    assert audit["comparisons"]["bpfold_replay_minus_author_micro_f1"] == 0.0
    assert audit["verdict"] == "FAIL_POSITIVE_CONTROL_AUDIT"
