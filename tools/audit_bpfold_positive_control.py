#!/usr/bin/env python3
import argparse
import gzip
import hashlib
import json
from datetime import date
from pathlib import Path


SCHEMA_VERSION = "bprna.bpfold_positive_control_audit.v1"
SYSTEM_IDS = {
    "bpfold_author_release": "bpfold_official_release/bprna_new_official_reference",
    "bpfold_project_replay": "bpfold/bprna_new",
    "contrafold_mea": "contrafold/bprna_new",
    "xens2_three_member": "xens2/bprna_new",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize_pairs(pairs, sequence_length=None):
    normalized = []
    seen = set()
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"invalid pair: {pair!r}")
        i, j = int(pair[0]), int(pair[1])
        if i == j:
            raise ValueError(f"self pair: {pair!r}")
        if i > j:
            i, j = j, i
        if i < 0 or (sequence_length is not None and j >= sequence_length):
            raise ValueError(f"out-of-range pair: {pair!r}")
        key = (i, j)
        if key in seen:
            raise ValueError(f"duplicate pair: {pair!r}")
        seen.add(key)
        normalized.append(key)
    return normalized


def load_labels(path):
    records = load_jsonl(path)
    labels = {}
    for record in records:
        name = record["name"]
        if name in labels:
            raise ValueError(f"duplicate label name: {name}")
        sequence = record["seq"].upper().replace("T", "U")
        labels[name] = {
            "sequence": sequence,
            "pairs": set(normalize_pairs(record["pairs"], len(sequence))),
        }
    return labels


def _records_from_json(data):
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("per_sequence"), list):
        return data["per_sequence"]
    raise ValueError("unsupported prediction JSON structure")


def load_prediction_pairs(path):
    path = Path(path)
    if path.suffix == ".jsonl" or path.suffix == ".gz":
        records = load_jsonl(path)
        return {record["name"]: normalize_pairs(record["pairs"]) for record in records}
    data = load_json(path)
    if isinstance(data, dict) and "per_sequence" in data:
        records = _records_from_json(data)
        return {
            record["name"]: normalize_pairs(record.get("pred_pairs", record.get("pairs", [])))
            for record in records
        }
    if isinstance(data, dict) and all(isinstance(value, list) for value in data.values()):
        return {name: normalize_pairs(pairs) for name, pairs in data.items()}
    raise ValueError(f"unsupported prediction file: {path}")


def load_ensemble_pairs(path, config):
    data = load_json(path)
    if config not in data:
        raise KeyError(f"ensemble config not found: {config}")
    return {name: normalize_pairs(pairs) for name, pairs in data[config].items()}


def sequence_metrics(truth, prediction):
    tp = len(truth & prediction)
    fp = len(prediction - truth)
    fn = len(truth - prediction)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    if not truth and not prediction:
        f1 = 1.0
        precision = 1.0
        recall = 1.0
    else:
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_predictions(labels, predictions):
    label_names = set(labels)
    prediction_names = set(predictions)
    common = sorted(label_names & prediction_names)
    missing = sorted(label_names - prediction_names)
    extra = sorted(prediction_names - label_names)

    per_sequence = {}
    totals = {"tp": 0, "fp": 0, "fn": 0}
    for name in common:
        truth = labels[name]["pairs"]
        prediction = set(predictions[name])
        if any(j >= len(labels[name]["sequence"]) for _, j in prediction):
            raise ValueError(f"prediction outside sequence: {name}")
        metrics = sequence_metrics(truth, prediction)
        per_sequence[name] = metrics
        for key in totals:
            totals[key] += metrics[key]

    tp, fp, fn = totals["tp"], totals["fp"], totals["fn"]
    micro_precision = tp / (tp + fp) if tp + fp else 0.0
    micro_recall = tp / (tp + fn) if tp + fn else 0.0
    micro_f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    macro = {
        key: sum(row[key] for row in per_sequence.values()) / len(per_sequence)
        if per_sequence else 0.0
        for key in ("precision", "recall", "f1")
    }
    return {
        "n_panel": len(label_names),
        "n_prediction_records": len(prediction_names),
        "n_scored": len(common),
        "coverage": len(common) / len(label_names) if label_names else 0.0,
        "missing_count": len(missing),
        "missing_names": missing,
        "extra_count": len(extra),
        "extra_names": extra,
        "status": "PASS_FULL_COVERAGE" if not missing else "PARTIAL_COVERAGE_NOT_RANKED",
        "metrics": {
            "n_scored": len(common),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "micro_precision": micro_precision,
            "micro_recall": micro_recall,
            "micro_f1": micro_f1,
            "macro_precision": macro["precision"],
            "macro_recall": macro["recall"],
            "macro_f1": macro["f1"],
        },
    }


def max_metric_difference(observed, expected):
    keys = (
        "n_scored", "tp", "fp", "fn", "micro_precision", "micro_recall",
        "micro_f1", "macro_precision", "macro_recall", "macro_f1",
    )
    comparable = [key for key in keys if key in expected]
    if "micro_f1" not in comparable or "macro_f1" not in comparable:
        raise ValueError("expected metrics must include micro_f1 and macro_f1")
    return max(abs(float(observed[key]) - float(expected[key])) for key in comparable)


def registry_system(registry, prediction_id):
    matches = [row for row in registry["rows"] if row.get("prediction_id") == prediction_id]
    if len(matches) != 1:
        raise ValueError(f"expected one registry row for {prediction_id}, found {len(matches)}")
    return matches[0]


def audit_system(system_id, row, predictions, labels):
    scored = score_predictions(labels, predictions)
    expected = row["metrics"]
    difference = max_metric_difference(scored["metrics"], expected)
    return {
        "system_id": system_id,
        "prediction_id": row["prediction_id"],
        "asset_id": row.get("asset_id"),
        "prediction_origin": row.get("prediction_origin"),
        "model_form": row.get("model_form"),
        "path": row["path"],
        "sha256": sha256_file(row["path"]),
        "registry_sha256": row.get("sha256"),
        "sha256_match": sha256_file(row["path"]) == row.get("sha256"),
        "coverage": scored["coverage"],
        "status": scored["status"],
        "metrics": scored["metrics"],
        "registry_metrics": expected,
        "max_abs_metric_difference": difference,
        "registry_match": difference <= 1e-12,
        "missing_names": scored["missing_names"],
        "extra_names": scored["extra_names"],
    }


def build_audit(registry, labels, ensemble_pairs, ensemble_summary, ensemble_config):
    rows = {key: registry_system(registry, prediction_id) for key, prediction_id in SYSTEM_IDS.items()}
    systems = {}
    for system_id, row in rows.items():
        systems[system_id] = audit_system(system_id, row, load_prediction_pairs(row["path"]), labels)

    ensemble_expected = ensemble_summary["official_panel_heldout"]["selected"]
    ensemble_scored = score_predictions(labels, ensemble_pairs)
    ensemble_difference = max_metric_difference(ensemble_scored["metrics"], ensemble_expected)
    systems["xens2_seven_member"] = {
        "system_id": "xens2_seven_member",
        "prediction_id": f"ensemble/{ensemble_config}",
        "asset_id": ensemble_config,
        "prediction_origin": "project_ensemble",
        "model_form": "seven_checkpoint_ensemble",
        "path": None,
        "sha256": None,
        "registry_sha256": None,
        "sha256_match": None,
        "coverage": ensemble_scored["coverage"],
        "status": ensemble_scored["status"],
        "metrics": ensemble_scored["metrics"],
        "registry_metrics": ensemble_expected,
        "max_abs_metric_difference": ensemble_difference,
        "registry_match": ensemble_difference <= 1e-12,
        "missing_names": ensemble_scored["missing_names"],
        "extra_names": ensemble_scored["extra_names"],
    }

    author = systems["bpfold_author_release"]
    replay = systems["bpfold_project_replay"]
    contra = systems["contrafold_mea"]
    seven = systems["xens2_seven_member"]
    author_replay_delta = replay["metrics"]["micro_f1"] - author["metrics"]["micro_f1"]
    all_registry_match = all(system["registry_match"] for system in systems.values())
    all_full_coverage = all(system["status"] == "PASS_FULL_COVERAGE" for system in systems.values())
    all_hashes_match = all(system["sha256_match"] is not False for system in systems.values())
    passed = all_registry_match and all_full_coverage and all_hashes_match and author_replay_delta > 0.10

    return {
        "schema_version": SCHEMA_VERSION,
        "date": str(date.today()),
        "label_panel": {
            "dataset_id": registry["label_panel"]["dataset_id"],
            "n_sequences": len(labels),
            "metric_contract": registry["metric_contract"],
        },
        "systems": systems,
        "comparisons": {
            "bpfold_replay_minus_author_micro_f1": author_replay_delta,
            "bpfold_author_minus_contrafold_micro_f1": author["metrics"]["micro_f1"] - contra["metrics"]["micro_f1"],
            "xens2_seven_minus_author_micro_f1": seven["metrics"]["micro_f1"] - author["metrics"]["micro_f1"],
        },
        "verdict": "PASS_AUTHOR_RELEASE_REPRODUCED_AND_REPLAY_DISTINCT" if passed else "FAIL_POSITIVE_CONTROL_AUDIT",
        "main_table_policy": {
            "bpfold_author_release": "eligible as BPfold author-release baseline",
            "bpfold_project_replay": "must remain a separate project-replay row; identity not equated with author release",
            "contrafold_mea": "eligible as reproduced baseline",
            "xens2_seven_member": "eligible as current project ensemble",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--ensemble-pairs", type=Path, required=True)
    parser.add_argument("--ensemble-summary", type=Path, required=True)
    parser.add_argument("--ensemble-config", default="plana4_r2d3_w07")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    registry = load_json(args.registry)
    labels = load_labels(args.labels)
    ensemble_pairs = load_ensemble_pairs(args.ensemble_pairs, args.ensemble_config)
    ensemble_summary = load_json(args.ensemble_summary)
    audit = build_audit(registry, labels, ensemble_pairs, ensemble_summary, args.ensemble_config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps({"verdict": audit["verdict"], "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
