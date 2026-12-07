"""Task 1 batch runner: known-truth injection calibration of the audit protocol.

Reuses the frozen full-dimensional solver/decoding/family bootstrap. The
orchestration function `run_calibration` is device-agnostic so CPU synthetic
tests can exercise it; `main` loads the real frozen splits and requires CUDA.
Synthetic runs are labelled and are NOT scientific conclusions.
"""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

import common
import injection_features as inj
from common import ARMS, SEED, PENALTY, TOL, compare, verdict
from scientific_feature_audit import classify_effects, sha256_file, write_json

PROTOCOL = "known_truth_injection_audit_calibration_pilot"
DELTA_PRIMARY = 0.04
DELTA_SENSITIVITY = 0.02
NULL_ARMS = (("Z", "aligned"), ("Z", "shuffled"), ("R", "aligned"),
             ("R", "shuffled"), ("S", "shuffled"), ("H", "shuffled"))


def _hardened_classify(effects, minimum_effect):
    """batch10 pending hardened rule, reported only as sensitivity (not primary)."""
    if not effects:
        return "inconclusive"
    d = {k: float(v["delta"]) for k, v in effects.items()}
    ci = {k: v["ci95"] for k, v in effects.items()}
    if all(d[k] >= minimum_effect and ci[k][0] >= minimum_effect for k in effects):
        return "complement"
    gain = any(d[k] >= minimum_effect and ci[k][0] >= minimum_effect for k in effects)
    harm = any(d[k] <= -minimum_effect and ci[k][1] < 0 for k in effects)
    if gain and harm:
        return "mixed"
    if harm:
        return "harmful"
    if all(ci[k][0] <= 0 <= ci[k][1] and ci[k][1] < minimum_effect
           and ci[k][0] > -minimum_effect for k in effects):
        return "redundant"
    return "inconclusive"


def _matches(expected, observed):
    if expected == "null":
        return observed in ("redundant", "inconclusive")
    return observed == expected


def _checkpoint(out_dir, category, arm):
    return out_dir / f"arm-{category}-{arm}.json.gz"


def run_calibration(rows_by_cohort, projected, table, out_dir, device="cuda",
                    delta=DELTA_PRIMARY, block=common.BLOCK, categories=inj.CATEGORIES,
                    resume=False, synthetic=False, provenance_extra=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows_by_cohort = {c: rows_by_cohort[c] for c in ("train", "dev", "confirm")}

    # 1. Freeze construction hashes BEFORE any fitting.
    constructions, feats = {}, {}
    for category in categories:
        feats[category], constructions[category] = inj.construct(
            category, rows_by_cohort, projected, table, block)
    write_json(out_dir / "construction_manifest.json", constructions)

    # 2. Shared embedding-only baseline (fit once).
    emb_items = common.prepare_items(rows_by_cohort["train"], projected, table,
                                     feats[categories[0]]["train"], device)
    emb_ckpt = out_dir / "arm-embedding.json.gz"
    if resume and emb_ckpt.exists():
        emb_payload = common.read_arm_checkpoint(emb_ckpt, "embedding")
    else:
        p_emb, emb_fit = common.fit_arm(emb_items, "embedding", block)
        emb_payload = {"arm": "embedding", "fit": emb_fit,
                       **{c: common.evaluate_arm(p_emb, rows_by_cohort[c],
                            common.prepare_items(rows_by_cohort[c], projected, table,
                                                 feats[categories[0]][c], device),
                            "embedding", block) for c in ("dev", "confirm")}}
        common.write_arm_checkpoint(emb_ckpt, emb_payload)
    del emb_items
    emb_measures = {c: emb_payload[c] for c in ("dev", "confirm")}

    # 3. Per-category aligned/shuffled fits + evaluations.
    results = {}
    for category in categories:
        results[category] = {}
        items = {c: common.prepare_items(rows_by_cohort[c], projected, table,
                                         feats[category][c], device)
                 for c in ("train", "dev", "confirm")}
        for arm in ("aligned", "shuffled"):
            ckpt = _checkpoint(out_dir, category, arm)
            if resume and ckpt.exists():
                payload = common.read_arm_checkpoint(ckpt, arm)
            else:
                p, fit = common.fit_arm(items["train"], arm, block)
                payload = {"arm": arm, "fit": fit,
                           **{c: common.evaluate_arm(p, rows_by_cohort[c], items[c], arm, block)
                              for c in ("dev", "confirm")}}
                common.write_arm_checkpoint(ckpt, payload)
            results[category][arm] = payload
        del items

    # 4. Verdicts + recovery endpoints.
    cells, summary = {}, {}
    for category in categories:
        cells[category] = {}
        for cohort in ("dev", "confirm"):
            aligned = results[category]["aligned"][cohort]
            shuffled = results[category]["shuffled"][cohort]
            effects = common.effects_two_controls(aligned, emb_measures[cohort], shuffled)
            v = verdict(effects, delta)
            cells[category][cohort] = {
                "effects": effects, "verdict": v,
                "verdict_delta002": verdict(effects, DELTA_SENSITIVITY),
                "verdict_hardened": _hardened_classify(effects, delta),
                "expected": inj.EXPECTED_VERDICT[category],
                "recovered": _matches(inj.EXPECTED_VERDICT[category], v),
                "absolute_macro_f1": {"embedding": emb_measures[cohort]["macro_f1"],
                                      "aligned": aligned["macro_f1"],
                                      "shuffled": shuffled["macro_f1"]},
            }
    recovery_cells = [cells[c][co] for c in categories for co in ("dev", "confirm")]
    verdict_recovery_accuracy = float(np.mean([c["recovered"] for c in recovery_cells]))
    s_complement = all(cells["S"][co]["verdict"] == "complement" for co in ("dev", "confirm")) \
        if "S" in categories else None

    bias = {}
    for category in ("R", "Z"):
        if category in categories:
            bias[category] = {co: cells[category][co]["effects"]["embedding"]["delta"]
                              for co in ("dev", "confirm")}
    sign_recovery = {}
    if "S" in categories:
        sign_recovery["S_positive"] = {co: cells["S"][co]["effects"]["embedding"]["delta"] > 0
                                       for co in ("dev", "confirm")}
    if "H" in categories:
        sign_recovery["H_confirm_negative"] = cells["H"]["confirm"]["effects"]["embedding"]["delta"] < 0

    false_complement = {}
    for d in (delta, DELTA_SENSITIVITY):
        flags = []
        for category, arm in NULL_ARMS:
            if category not in categories:
                continue
            for cohort in ("dev", "confirm"):
                cand = results[category][arm][cohort]
                eff = common.effects_single_control(cand, emb_measures[cohort])
                flags.append(classify_effects(eff, d) == "complement")
        false_complement[f"delta_{d}"] = {
            "n_cells": len(flags), "n_complement": int(sum(flags)),
            "rate": float(np.mean(flags)) if flags else None}

    summary = {
        "protocol": PROTOCOL, "synthetic": synthetic, "delta_primary": delta,
        "verdict_recovery_accuracy": verdict_recovery_accuracy,
        "n_recovery_cells": len(recovery_cells),
        "positive_control_S_complement_both_cohorts": s_complement,
        "effect_size_recovery_bias_known_zero": bias,
        "sign_recovery": sign_recovery,
        "false_complement_rate_null_arms": false_complement,
        "stop_positive_control_failed": (s_complement is False),
        "stop_false_complement_exceeded": (
            false_complement[f"delta_{delta}"]["rate"] is not None
            and false_complement[f"delta_{delta}"]["rate"] > 1.0 / 12.0),
    }

    objective_scale = common.solver_objective_scale()
    output = {
        "protocol": PROTOCOL, "synthetic": synthetic, "seed": SEED, "l2": PENALTY,
        "gradient_tolerance": TOL, "objective_scale": objective_scale,
        "objective_scale_status": ("present" if objective_scale is not None
                                   else "absent_in_live_solver_module_not_fabricated"),
        "embedding_dim": projected[rows_by_cohort["train"][0]["seq"]].shape[1],
        "delta_primary": delta, "delta_sensitivity": DELTA_SENSITIVITY,
        "verdict_rule": "official_classify_effects_9178447c",
        "splits": {c: {r["family_id"]: r["sequence_id"] for r in rows}
                   for c, rows in rows_by_cohort.items()},
        "n_candidates": {c: int(sum(len(f["aligned"]) for f in feats[categories[0]][c]))
                         for c in rows_by_cohort},
        "cells": cells, "summary": summary,
        "embedding_fit": emb_payload["fit"],
        "duration_seconds": time.monotonic() - started,
        "device": device,
    }
    prov = {"python": sys.version.split()[0], "platform": platform.platform(),
            "numpy": np.__version__, "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "seed": SEED, "synthetic": synthetic,
            "import_stubs": common._compat.INSTALLED_STUBS,
            "solver_module_attributes": common.solver_module_attributes(),
            "checkpoint_helpers": "pilot_local_atomic_common_write_read_arm_checkpoint",
            "source_sha256": {p: sha256_file(Path(p)) for p in
                              [__file__, common.__file__, inj.__file__]},
            **(provenance_extra or {})}
    if torch.cuda.is_available():
        prov["gpu"] = torch.cuda.get_device_name(0)
        output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json(out_dir / "spec.json", {
        "name": PROTOCOL, "task": "rna_pair_f1", "representation": "frozen_RiNALMo_full_rank",
        "feature": "known_truth_injection_S_R_H_Z", "permutation_strata": ["molecule", "directed_type", "span_bin"],
        "primary_metric": "macro_f1", "minimum_effect": delta, "bootstrap_unit": "family",
        "external_cohort": None})
    write_json(out_dir / "verdict.json", {c: {co: cells[c][co]["verdict"] for co in cells[c]} for c in cells})
    write_json(out_dir / "metrics.json", output)
    write_json(out_dir / "provenance.json", prov)
    write_json(out_dir / "calibration_summary.json", summary)
    with gzip.open(out_dir / "result.json.gz", "wt") as stream:
        json.dump(output, stream, allow_nan=False, separators=(",", ":"))
    print(json.dumps({"synthetic": synthetic, "verdict_recovery_accuracy": verdict_recovery_accuracy,
                      "positive_control_S_complement": s_complement,
                      "false_complement": false_complement[f"delta_{delta}"]}), flush=True)
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--confirmation", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=Path(common.TABLE))
    ap.add_argument("--block", type=int, default=common.BLOCK)
    ap.add_argument("--delta", type=float, default=DELTA_PRIMARY)
    ap.add_argument("--categories", nargs="+", choices=inj.CATEGORIES, default=list(inj.CATEGORIES))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    common.full.require_cuda()
    pilot, hold = common.read_json(args.fit), common.read_json(args.confirmation)
    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    rows = common.load_rows(splits)
    embeddings = common.read_embeddings([r for cohort in rows.values() for r in cohort])
    projected, mean, transform, eigenvalues, explained = common.full.project(rows["train"], embeddings)
    del embeddings
    args.out.mkdir(parents=True, exist_ok=True)
    common.full.save_projection(args.out / "family_full_embedding_projection.npz",
                                mean, transform, eigenvalues)
    table = common.BPfoldEnergyTable(args.table)
    provenance_extra = {"fit_manifest": str(args.fit), "confirmation_manifest": str(args.confirmation),
                        "fit_sha256": sha256_file(args.fit),
                        "confirmation_sha256": sha256_file(args.confirmation),
                        "table_sha256": sha256_file(args.table),
                        "projected_variance_fraction": explained}
    run_calibration(rows, projected, table, args.out, device="cuda", delta=args.delta,
                    block=args.block, categories=tuple(args.categories), resume=args.resume,
                    synthetic=False, provenance_extra=provenance_extra)


if __name__ == "__main__":
    main()