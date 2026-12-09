#!/usr/bin/env python3
"""Independent readback of an E1/E2 prior-swap frozen temporal transfer run.

Reloads saved predictions, references and report in a fresh process, recomputes every
summarize/paired_result value from scratch with the reused official implementations,
and verifies file identities against the manifest. Writes independent_readback.json
into the run directory and exits non-zero on any mismatch. Read-only with respect to
the gate, the panel and the heads.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "batch10_frozen_transfer"))
import _compat
_compat.bootstrap()

from train_family_resnet_prior_swap import MODE_ARMS
from score_temporal_frozen import summarize
from evaluate_family_resnet_energy import paired_result
from scientific_feature_audit import sha256_file
from transfer_prior_swap_temporal import (
    BASELINES, CANDIDATE, CONTROLS, RULE_DELTA, SHARD_NAME,
    load_inputs, load_reference, resolve
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--panel-root", type=Path, required=True)
    ap.add_argument("--predictions-root", type=Path, required=True)
    ap.add_argument("--heads-root", type=Path, required=True)
    ap.add_argument("--mode", required=True, choices=sorted(MODE_ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", choices=("best", "final"), default="best")
    args = ap.parse_args()
    run = args.run_dir.resolve()
    panel_root, pred_root = args.panel_root.resolve(), args.predictions_root.resolve()
    heads_dir = (args.heads_root / f"{args.mode}_seed{args.seed}").resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    with gzip.open(run / "prior_swap_temporal_report.json.gz", "rt") as f:
        report = json.load(f)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    check("mode_recorded", manifest["mode"] == args.mode == report["mode"])
    check("weights_source_recorded",
          manifest["weights_source"] == args.weights == report["weights_source"])
    gate_path = heads_dir / "development_gate.json"
    gate_sha = hashlib.sha256(gate_path.read_bytes()).hexdigest()
    gate = json.loads(gate_path.read_text())
    check("gate_unchanged", gate_sha == manifest["gate_sha256"] == report["development_gate"]["sha256"], gate_sha)
    check("gate_fact_recorded", report["diagnostic_failed_dev_gate"] == (not gate["passed"])
          and report["development_gate"]["passed"] == gate["passed"])
    check("diagnostic_status", report["status"] == "diagnostic_frozen_transfer_not_a_gate")
    lock = json.loads((panel_root / "panel_lock.json").read_text())
    sen_path = resolve(lock["panels"]["sensitivity"]["inputs"], panel_root)
    sen_rows = load_inputs(sen_path)
    ids = {r["name"] for r in sen_rows}
    pri_rows = load_inputs(resolve(lock["panels"]["primary"]["inputs"], panel_root))
    check("primary_subset", {r["name"] for r in pri_rows} <= ids)
    shard = pred_root / SHARD_NAME
    check("shard_identity", sha256_file(shard) == manifest["files"].get(str(shard)))
    suffix = "_final" if args.weights == "final" else ""
    arms = MODE_ARMS[args.mode]
    preds = {}
    for arm in arms:
        method = f"{args.mode}_s{args.seed}{suffix}_{arm}"
        path = run / "predictions" / (method + ".json.gz")
        check("prediction_sha256:" + method, sha256_file(path) == manifest["prediction_sha256"][method])
        with gzip.open(path, "rt") as f:
            record = json.load(f)
        check("prediction_identity:" + method,
              record["method"] == method and Path(record["inputs"]).name == sen_path.name
              and record["identity"]["seed"] == args.seed and record["identity"]["arm"] == arm
              and record["identity"]["weights_source"] == args.weights
              and record["n"] == len(ids))
        check("prediction_coverage:" + method, set(record["pairs"]) == ids)
        preds[method] = record["pairs"]
    for name in BASELINES:
        path = pred_root / (name + ".json.gz")
        check("baseline_sha256:" + name, sha256_file(path) == manifest["prediction_sha256"][name])
        with gzip.open(path, "rt") as f:
            record = json.load(f)
        check("baseline_identity:" + name,
              record["method"] == name and set(record["pairs"]) == ids
              and Path(record["inputs"]).name == sen_path.name)
        preds[name] = record["pairs"]
    candidate = f"{args.mode}_s{args.seed}{suffix}_{CANDIDATE[args.mode]}"
    controls = [f"{args.mode}_s{args.seed}{suffix}_{arm}" for arm in CONTROLS[args.mode]]
    extra = [f"{args.mode}_s{args.seed}{suffix}_turner"] if args.mode == "e2" else []
    for panel, spec in lock["panels"].items():
        rows = load_reference(resolve(spec["reference"], panel_root),
                              load_inputs(resolve(spec["inputs"], panel_root)))
        for ref in ("pairs", "raw_chemical_pairs"):
            stored = report["panels"][panel][ref]
            scores = {key: summarize(rows, values, ref) for key, values in preds.items()}
            check(f"summarize_recompute:{panel}:{ref}", scores == stored["methods"])
            comparisons = {key: paired_result(scores[candidate]["group_f1"], scores[key]["group_f1"])
                           for key in controls + extra + list(BASELINES)}
            for c in comparisons.values():
                c["n_groups"] = c.pop("n_families")
            check(f"paired_recompute:{panel}:{ref}", comparisons == stored["paired"][candidate]["vs"])
            rule = all(comparisons[k]["delta_macro"] >= RULE_DELTA and comparisons[k]["ci95"][0] > 0
                       for k in controls)
            check(f"rule_flag:{panel}:{ref}", rule == stored["paired"][candidate]["diagnostic_rule_met"])
    failed = [c for c in checks if not c["ok"]]
    payload = {"status": "verified" if not failed else "failed", "n_checks": len(checks),
               "n_failed": len(failed), "checks": checks,
               "run_dir": str(run), "mode": args.mode, "weights_source": args.weights,
               "gate_sha256": gate_sha}
    (run / "independent_readback.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": payload["status"], "n_checks": len(checks), "n_failed": len(failed),
                      "failed": [c["check"] for c in failed]}), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()