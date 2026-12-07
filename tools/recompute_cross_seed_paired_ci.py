#!/usr/bin/env python3
"""Recompute protein/membrane cross-seed envelope ci95 as entity-paired bootstrap CIs.

The recorded multiseed summaries combine per-seed paired-bootstrap CIs with a
min(lower)/max(upper) envelope. That envelope is not a confidence interval of any
single estimand. This tool reads the original per-seed results.json files
(read-only), verifies them against the original bootstrap implementations, and
reports two preregistered aggregations, both resampling whole entities:

  entity_mean_then_bootstrap (primary):
      average each entity's paired difference across seeds first, then
      bootstrap over entities. Estimand: mean over entities of the
      seed-averaged effect. Within-entity cross-seed dependence is removed
      before resampling.

  pooled_then_bootstrap (secondary):
      pool all (entity, seed) paired differences first, then bootstrap over
      the pooled pairs. Estimand: grand mean over all entity-seed
      observations. This treats seed replicates of one entity as independent
      and is anti-conservative when seeds are correlated; report alongside,
      never instead of, the primary caliber.

For the pooled_residue metric the same two calibers are applied to per-entity
residue contributions (protein: correct-count difference / seed total;
membrane: per-entity confusion counts, with pooled macro-F1 recomputed inside
every bootstrap draw exactly as in membrane_topology_audit.py).

Original predictions and recorded JSON files are never modified.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
for _candidate in (SCRIPT_DIR.parent, SCRIPT_DIR):
    _entry = str(_candidate)
    if _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)

import scientific_feature_audit as sfa
from protein_ss_audit import paired_bootstrap as protein_paired_bootstrap
from protein_ss_audit import pooled_paired_bootstrap as protein_pooled_bootstrap
from membrane_topology_audit import paired_bootstrap as membrane_paired_bootstrap
from membrane_topology_audit import pooled_paired_bootstrap as membrane_pooled_bootstrap
from membrane_topology_audit import metrics_from_confusion

ARMS = ("no_moment", "aligned", "shuffled")
CONTRASTS = ("no_moment", "shuffled")
COUNT_KEYS = ("tp", "tn", "fp", "fn")
METRICS = ("per_protein", "pooled_residue")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_runs(paths):
    if len(paths) < 2:
        raise ValueError("need at least two per-seed results to recompute a cross-seed CI")
    runs = [json.loads(path.read_text()) for path in paths]
    seeds = [run["seed"] for run in runs]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in inputs: {seeds}")
    return runs


def _check_record(record, arm, task):
    pred, truth = np.asarray(record["pred"]), np.asarray(record["truth"])
    if len(pred) != len(truth) or len(pred) != record["n"]:
        raise ValueError(f"{arm}/{record['id']}: length mismatch")
    if task == "protein":
        accuracy = float(np.mean(pred == truth))
        if abs(accuracy - record["accuracy"]) > 1e-12:
            raise ValueError(f"{arm}/{record['id']}: stored accuracy differs from pred/truth")
    else:
        counts = {"tp": int(np.sum((pred == 1) & (truth == 1))),
                  "tn": int(np.sum((pred == 0) & (truth == 0))),
                  "fp": int(np.sum((pred == 1) & (truth == 0))),
                  "fn": int(np.sum((pred == 0) & (truth == 1)))}
        if counts != record["counts"]:
            raise ValueError(f"{arm}/{record['id']}: stored counts differ from pred/truth")
        ba = metrics_from_confusion(counts)["balanced_accuracy"]
        if abs(ba - record["balanced_accuracy"]) > 1e-12:
            raise ValueError(f"{arm}/{record['id']}: stored balanced_accuracy differs")
    return pred, truth


def extract_entities(runs, task):
    """Return per-seed per-arm entity tables after identity/consistency checks."""
    tables = []
    reference_ids = None
    reference_truth = None
    reference_n = None
    for run in runs:
        per_arm = {}
        for arm in ARMS:
            records = run["arms"][arm]["test_per_protein"]
            entities = {}
            for record in records:
                pred, truth = _check_record(record, arm, task)
                if record["id"] in entities:
                    raise ValueError(f"seed {run['seed']} {arm}: duplicate id {record['id']}")
                entities[record["id"]] = {"pred": pred, "truth": truth, "n": record["n"],
                                          "record": record}
            ids = sorted(entities)
            if reference_ids is None:
                reference_ids = ids
                reference_truth = {ident: entities[ident]["truth"] for ident in ids}
                reference_n = {ident: entities[ident]["n"] for ident in ids}
            else:
                if ids != reference_ids:
                    raise ValueError(f"seed {run['seed']} {arm}: entity id set differs across seeds/arms")
                for ident in ids:
                    if not np.array_equal(entities[ident]["truth"], reference_truth[ident]):
                        raise ValueError(f"seed {run['seed']} {arm}/{ident}: truth differs across seeds/arms")
                    if entities[ident]["n"] != reference_n[ident]:
                        raise ValueError(f"seed {run['seed']} {arm}/{ident}: n differs across seeds/arms")
            per_arm[arm] = entities
        tables.append(per_arm)
    return reference_ids, tables


def readback_verify(runs, task):
    """Recompute per-seed paired/paired_pooled with the original implementations."""
    errors = []
    per_seed = []
    for run in runs:
        records = {arm: run["arms"][arm]["test_per_protein"] for arm in ARMS}
        if task == "protein":
            scores = {arm: {row["id"]: row["accuracy"] for row in records[arm]} for arm in ARMS}
            paired_fn, pooled_fn = protein_paired_bootstrap, protein_pooled_bootstrap
        else:
            scores = records
            paired_fn, pooled_fn = membrane_paired_bootstrap, membrane_pooled_bootstrap
        recomputed = {contrast: paired_fn(scores["aligned"], scores[contrast], run["seed"])
                      for contrast in CONTRASTS}
        recomputed_pooled = {contrast: pooled_fn(records["aligned"], records[contrast], run["seed"])
                             for contrast in CONTRASTS}
        seed_errors = []
        for metric, values in (("paired", recomputed), ("paired_pooled", recomputed_pooled)):
            for contrast, value in values.items():
                stored = run[metric][contrast]
                if abs(value["delta"] - stored["delta"]) > 1e-12:
                    seed_errors.append(f"{metric}/{contrast}: delta differs")
                if not np.allclose(value["ci95"], stored["ci95"], rtol=0, atol=1e-12):
                    seed_errors.append(f"{metric}/{contrast}: ci95 differs")
        per_seed.append({"seed": run["seed"], "errors": seed_errors})
        errors.extend(f"seed {run['seed']}: {message}" for message in seed_errors)
    return {"verified": not errors, "per_seed": per_seed, "errors": errors}


def difference_tables(ids, tables, task):
    """Build per-contrast arrays indexed [seed, entity].

    per_protein: metric difference per entity.
    pooled_residue protein: per-entity contribution to the pooled difference.
    pooled_residue membrane: per-entity confusion counts for aligned/control.
    """
    out = {}
    for contrast in CONTRASTS:
        per_protein = np.empty((len(tables), len(ids)), dtype=np.float64)
        if task == "protein":
            pooled = np.empty((len(tables), len(ids)), dtype=np.float64)
        else:
            pooled_aligned = np.empty((len(tables), len(ids), 4), dtype=np.float64)
            pooled_control = np.empty((len(tables), len(ids), 4), dtype=np.float64)
        for s, per_arm in enumerate(tables):
            aligned, control = per_arm["aligned"], per_arm[contrast]
            total = sum(aligned[ident]["n"] for ident in ids)
            for e, ident in enumerate(ids):
                a, c = aligned[ident], control[ident]
                if task == "protein":
                    per_protein[s, e] = float(np.mean(a["pred"] == a["truth"])) - \
                        float(np.mean(c["pred"] == c["truth"]))
                    pooled[s, e] = (int(np.sum(a["pred"] == a["truth"])) -
                                    int(np.sum(c["pred"] == c["truth"]))) / total
                else:
                    per_protein[s, e] = a["record"]["balanced_accuracy"] - c["record"]["balanced_accuracy"]
                    pooled_aligned[s, e] = [a["record"]["counts"][key] for key in COUNT_KEYS]
                    pooled_control[s, e] = [c["record"]["counts"][key] for key in COUNT_KEYS]
        if task == "protein":
            out[contrast] = {"per_protein": per_protein, "pooled_residue": pooled}
        else:
            out[contrast] = {"per_protein": per_protein,
                             "pooled_residue": (pooled_aligned, pooled_control)}
    return out


def _ci(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def _membrane_pooled_diff(aligned_counts, control_counts):
    a = dict(zip(COUNT_KEYS, aligned_counts))
    c = dict(zip(COUNT_KEYS, control_counts))
    return metrics_from_confusion(a)["macro_f1"] - metrics_from_confusion(c)["macro_f1"]


def _rng(bootstrap_seed, metric_index, contrast_index, caliber_index):
    return np.random.default_rng([bootstrap_seed, metric_index, contrast_index, caliber_index])


def compute_calibers(diffs, task, bootstrap_seed, draws):
    output = {"entity_mean_then_bootstrap": {}, "pooled_then_bootstrap": {}}
    for m, metric in enumerate(METRICS):
        entity_mean = {}
        pooled = {}
        for c, contrast in enumerate(CONTRASTS):
            data = diffs[contrast][metric]
            if metric == "per_protein":
                seed_entity = data
                entity_averaged = seed_entity.mean(axis=0)
                rng = _rng(bootstrap_seed, m, c, 0)
                draws_a = rng.choice(entity_averaged, (draws, len(entity_averaged)), replace=True).mean(axis=1)
                entity_mean[contrast] = {"n_entities": len(entity_averaged),
                                         "delta": float(entity_averaged.mean()), "ci95": _ci(draws_a)}
                flat = seed_entity.reshape(-1)
                rng = _rng(bootstrap_seed, m, c, 1)
                draws_b = rng.choice(flat, (draws, len(flat)), replace=True).mean(axis=1)
                pooled[contrast] = {"n_pairs": len(flat), "delta": float(flat.mean()), "ci95": _ci(draws_b)}
            elif task == "protein":
                seed_entity = data
                n_seeds = seed_entity.shape[0]
                entity_averaged = seed_entity.mean(axis=0)
                rng = _rng(bootstrap_seed, m, c, 0)
                draws_a = rng.choice(entity_averaged, (draws, len(entity_averaged)), replace=True).sum(axis=1)
                entity_mean[contrast] = {"n_entities": len(entity_averaged),
                                         "delta": float(entity_averaged.sum()), "ci95": _ci(draws_a)}
                flat = seed_entity.reshape(-1)
                rng = _rng(bootstrap_seed, m, c, 1)
                draws_b = rng.choice(flat, (draws, len(flat)), replace=True).sum(axis=1) / n_seeds
                pooled[contrast] = {"n_pairs": len(flat), "delta": float(flat.sum() / n_seeds),
                                    "ci95": _ci(draws_b)}
            else:
                aligned, control = data
                n_seeds, n_entities = aligned.shape[0], aligned.shape[1]
                aligned_averaged = aligned.mean(axis=0)
                control_averaged = control.mean(axis=0)
                point_a = _membrane_pooled_diff(aligned_averaged.sum(axis=0), control_averaged.sum(axis=0))
                rng = _rng(bootstrap_seed, m, c, 0)
                indices = rng.integers(n_entities, size=(draws, n_entities))
                values_a = np.array([
                    _membrane_pooled_diff(aligned_averaged[idx].sum(axis=0), control_averaged[idx].sum(axis=0))
                    for idx in indices])
                entity_mean[contrast] = {"n_entities": n_entities, "delta": float(point_a), "ci95": _ci(values_a)}
                aligned_flat = aligned.reshape(-1, 4)
                control_flat = control.reshape(-1, 4)
                point_b = _membrane_pooled_diff(aligned_flat.sum(axis=0), control_flat.sum(axis=0))
                rng = _rng(bootstrap_seed, m, c, 1)
                indices = rng.integers(len(aligned_flat), size=(draws, len(aligned_flat)))
                values_b = np.array([
                    _membrane_pooled_diff(aligned_flat[idx].sum(axis=0), control_flat[idx].sum(axis=0))
                    for idx in indices])
                pooled[contrast] = {"n_pairs": len(aligned_flat), "delta": float(point_b), "ci95": _ci(values_b)}
        output["entity_mean_then_bootstrap"][metric] = entity_mean
        output["pooled_then_bootstrap"][metric] = pooled
    return output


def envelope_reference(runs):
    reference = {}
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        reference[metric] = {}
        for contrast in CONTRASTS:
            effects = [run[key][contrast] for run in runs]
            reference[metric][contrast] = {
                "delta": float(np.mean([effect["delta"] for effect in effects])),
                "ci95": [float(min(effect["ci95"][0] for effect in effects)),
                         float(max(effect["ci95"][1] for effect in effects))],
            }
    return reference


def add_verdicts(block, minimum_effect):
    for metric in METRICS:
        for contrast in CONTRASTS:
            entry = block[metric][contrast]
            entry["verdict"] = sfa.classify_effects(
                {contrast: {"delta": entry["delta"], "ci95": entry["ci95"]}}, minimum_effect)
        block[metric]["joint_verdict"] = sfa.classify_effects(
            {contrast: {"delta": block[metric][contrast]["delta"],
                        "ci95": block[metric][contrast]["ci95"]} for contrast in CONTRASTS},
            minimum_effect)
    return block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("protein", "membrane"), required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=20261207)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--minimum-effect", type=float, default=None)
    args = parser.parse_args()

    hashes_before = {str(path): sha256_file(path) for path in args.runs}
    runs = load_runs(args.runs)
    minimum_effect = args.minimum_effect
    if minimum_effect is None:
        minimum_effect = 0.005 if args.task == "protein" else runs[0]["minimum_effect"]
    ids, tables = extract_entities(runs, args.task)
    readback = readback_verify(runs, args.task)
    if not readback["verified"]:
        raise SystemExit("READBACK_VERIFICATION_FAILED: " + json.dumps(readback["errors"]))
    diffs = difference_tables(ids, tables, args.task)
    calibers = compute_calibers(diffs, args.task, args.bootstrap_seed, args.draws)
    envelope = envelope_reference(runs)
    for block in (envelope, calibers["entity_mean_then_bootstrap"], calibers["pooled_then_bootstrap"]):
        add_verdicts(block, minimum_effect)
    hashes_after = {str(path): sha256_file(path) for path in args.runs}
    if hashes_before != hashes_after:
        raise SystemExit("INPUT_FILES_MODIFIED_ABORT")
    output = {
        "analysis": "cross_seed_entity_paired_bootstrap_recheck",
        "date": "2026-12-07",
        "task": args.task,
        "classify_rule_version": getattr(sfa, "RULE_VERSION", "original-pre-patch"),
        "minimum_effect": minimum_effect,
        "bootstrap_seed": args.bootstrap_seed,
        "draws": args.draws,
        "seeds": [run["seed"] for run in runs],
        "n_entities": len(ids),
        "inputs": [{"path": str(path), "sha256": hashes_before[str(path)], "seed": run["seed"]}
                   for path, run in zip(args.runs, runs)],
        "readback_verification": readback,
        "envelope_reference_not_a_ci": envelope,
        "entity_mean_then_bootstrap": calibers["entity_mean_then_bootstrap"],
        "pooled_then_bootstrap": calibers["pooled_then_bootstrap"],
        "notes": [
            "envelope_reference reproduces the recorded min/max envelope; it is not a confidence interval",
            "entity_mean_then_bootstrap is the primary caliber: seed-average per entity, then resample entities",
            "pooled_then_bootstrap resamples (entity, seed) pairs as independent; anti-conservative under cross-seed correlation",
            "membrane pooled_residue is nonlinear: entity_mean point is macro-F1 of seed-averaged entity counts; pooled point is macro-F1 of counts summed over all entity-seed rows; neither need equal the mean of per-seed pooled deltas",
            "original per-seed results.json files are read-only inputs; sha256 re-checked after computation",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"verified": readback["verified"], "n_entities": len(ids), "seeds": output["seeds"],
                      "entity_mean_then_bootstrap": calibers["entity_mean_then_bootstrap"],
                      "pooled_then_bootstrap": calibers["pooled_then_bootstrap"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()