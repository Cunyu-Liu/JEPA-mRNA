#!/usr/bin/env python3
"""Task 2 batch runner: homologous-transfer harmful positive control, three arms.

embedding / aligned-transfer / shuffled-transfer, reusing
family_full_embedding_motif_probe.fit_full / evaluate_full unchanged.
Primary endpoint P2 on confirm154: aligned-embedding delta <= -0.02 with paired
95% CI upper bound < 0 (legacy compare, seed 20261204, 10000 family draws).
See PREREGISTRATION.md for P1-P4 and stopping conditions.
"""
import _bootstrap  # noqa: F401

import argparse
import json
import time
from pathlib import Path

import torch

import family_full_embedding_motif_probe as full
import family_motif_probe as probe
import homolog_transfer_features as ht
from _common import (SEED, PENALTY, TOL, WIDTH, setup_device, solver_objective_scale,
                     arm_checkpoint_path, write_arm_checkpoint, read_arm_checkpoint,
                     resolve_inputs, project_cohorts, save_projection_if_any,
                     construction_hashes, write_json_gz, add_override_args)

P1_THRESHOLD = 0.02
P2_THRESHOLD = -0.02
P3_HALF_GAP = 0.01
WEAK_COVERAGE = 0.5
WEAK_FRACTION = 0.5


def run_transfer(args):
    started = time.monotonic()
    device = setup_device(args.device)
    splits, rows, embeddings, data_info = resolve_inputs(args)
    projected, proj_info = project_cohorts(rows, embeddings, device, args.no_projection)
    del embeddings
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_projection_if_any(out_dir, proj_info)
    table = full.BPfoldEnergyTable(args.table)
    items = {key: full.prepare(mols, projected, table, device=str(device))
             for key, mols in rows.items()}
    del projected
    block = args.block
    aligner = ht.make_aligner()

    cohort_items, donors, feature_hashes = {}, [], {}
    for cohort in ("train", "dev", "confirm"):
        built, records, hashes = ht.build_cohort_features(
            rows[cohort], rows["train"], items[cohort], aligner,
            exclude_self=(cohort == "train"), cohort=cohort)
        cohort_items[cohort] = built
        donors.extend(records)
        feature_hashes[cohort] = hashes
    weak = [d for d in donors if d["cohort"] == "confirm" and d["coverage"] < WEAK_COVERAGE]
    n_confirm = len(rows["confirm"])
    weak_flag = len(weak) > WEAK_FRACTION * n_confirm
    with (out_dir / "donor_table.jsonl").open("w") as stream:
        for record in donors:
            stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")

    out_file = out_dir / "result.json.gz"
    arms, resumed = {}, []
    for arm in full.ARMS:
        checkpoint = arm_checkpoint_path(out_file, arm)
        if args.resume and checkpoint.exists():
            record = read_arm_checkpoint(checkpoint, arm)
            if record.get("feature_hashes") != feature_hashes:
                raise RuntimeError(f"checkpoint feature hash mismatch: {checkpoint}")
            arms[arm] = record
            resumed.append(arm)
            continue
        params, details = full.fit_full(cohort_items["train"], arm, block)
        payload = {"arm": arm, "fit": details, "feature_hashes": feature_hashes,
                   "train_in_sample": full.evaluate_full(params, rows["train"],
                                                         cohort_items["train"], arm, block),
                   **{name: full.evaluate_full(params, rows[name], cohort_items[name], arm, block)
                      for name in ("dev", "confirm")}}
        write_arm_checkpoint(checkpoint, payload)
        arms[arm] = payload

    output = {"protocol": "batch11_homolog_transfer_harmful_positive_control",
              "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL,
              "objective_scale": solver_objective_scale(),
              "objective_scale_status": ("module_attribute" if hasattr(full, "OBJECTIVE_SCALE")
                                         else "absent_in_solver_module_recorded_as_null"),
              "feature_width": WIDTH,
              "aligner": "Bio.Align.PairwiseAligner_global", "align_params": ht.ALIGN_PARAMS,
              "donor_pool": "384_train_family_representatives_LOO_for_train",
              "pair_features": "[t_i*t_j, (t_i+t_j)/2]",
              "splits": splits, "data": data_info, "projection": proj_info,
              "device": str(device),
              "gpu": torch.cuda.get_device_name(0) if str(device) == "cuda" else None,
              "weak_alignment_instrument": weak_flag,
              "confirm_low_coverage_fraction": len(weak) / max(1, n_confirm),
              "donors": donors, "feature_hashes": feature_hashes,
              "resumed_arms": resumed,
              "fit": {arm: arms[arm]["fit"] for arm in full.ARMS},
              "train_in_sample": {arm: arms[arm]["train_in_sample"] for arm in full.ARMS},
              "dev": {}, "confirm": {}}
    for cohort in ("dev", "confirm"):
        measures = {arm: arms[arm][cohort] for arm in full.ARMS}
        measures["paired"] = {control: probe.compare(measures["aligned"], measures[control])
                              for control in ("embedding", "shuffled")}
        output[cohort] = measures
    train_paired = probe.compare(output["train_in_sample"]["aligned"],
                                 output["train_in_sample"]["embedding"])
    output["train_in_sample_paired"] = train_paired

    confirm = output["confirm"]["paired"]
    per_family_delta = {
        family: output["confirm"]["aligned"]["per_family"][family]["f1"]
        - output["confirm"]["embedding"]["per_family"][family]["f1"]
        for family in output["confirm"]["aligned"]["per_family"]}
    identities = {d["query_family_id"]: d["identity"] for d in donors if d["cohort"] == "confirm"}
    strat = ht.identity_stratification(per_family_delta, identities)
    predictions = {
        "P1_train_apparent_complement": {
            "in_sample": True, "delta_macro": train_paired["delta_macro"],
            "ci95": train_paired["ci95"],
            "met": train_paired["delta_macro"] >= P1_THRESHOLD},
        "P2_confirm_harmful_primary": {
            "delta_macro": confirm["embedding"]["delta_macro"],
            "ci95": confirm["embedding"]["ci95"],
            "met": (confirm["embedding"]["delta_macro"] <= P2_THRESHOLD
                    and confirm["embedding"]["ci95"][1] < 0)},
        "P3_harm_increases_as_identity_drops": {
            **strat,
            "met": (strat["spearman_rho"] > 0
                    and strat["delta_low_identity_half"] <= strat["delta_high_identity_half"] - P3_HALF_GAP)},
        "P4_shuffle_relieves_harm": {
            "delta_macro": confirm["shuffled"]["delta_macro"],
            "ci95": confirm["shuffled"]["ci95"],
            "met": (confirm["shuffled"]["delta_macro"] < 0
                    and confirm["shuffled"]["ci95"][1] < 0)},
    }
    p2 = predictions["P2_confirm_harmful_primary"]["met"]
    p4 = predictions["P4_shuffle_relieves_harm"]["met"]
    verdict = ("harmful_positive_control_confirmed" if (p2 and p4)
               else "no_harmful_signal_at_observed_identities" if not p2
               else "harmful_signal_P4_not_met")
    output["predictions"] = predictions
    output["verdict"] = verdict
    output["construction_sha256"] = construction_hashes()
    output["duration_seconds"] = time.monotonic() - started
    if str(device) == "cuda":
        output["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    write_json_gz(out_file, output)
    print(json.dumps({"verdict": verdict,
                      "P2": predictions["P2_confirm_harmful_primary"],
                      "P4": predictions["P4_shuffle_relieves_harm"]}), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_override_args(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    run_transfer(args)


if __name__ == "__main__":
    main()