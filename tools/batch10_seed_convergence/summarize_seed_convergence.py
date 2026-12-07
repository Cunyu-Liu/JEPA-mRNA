#!/usr/bin/env python3
"""Cross-seed natural-convergence summary for family_resnet_energy_r1 (seeds 0/1/2).

Reads each seed's convergence.json and development_gate.json without modifying
them, verifies convergence invariants, and reports per-seed best epochs,
validation curves, three-arm family-mean/micro F1, the two aligned paired
contrasts, and cross-seed direction stability under the preregistered rule.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train_family_resnet_energy as trainer
from train_family_resnet_energy import ARMS, ROOT
from run_seed_convergence_reaudit import (
    GuardError, atomic_json, load_preregistration, sha256_file, verify_convergence, PREREG_PATH,
)

CONTROLS = ("no_energy", "shuffled")


def summarize_seed(seed_dir, seed, prereg):
    seed_dir = Path(seed_dir)
    conv = json.loads((seed_dir / "convergence.json").read_text())
    checks = verify_convergence(conv, seed, prereg)
    gate = json.loads((seed_dir / "development_gate.json").read_text())
    if gate.get("seed") != seed:
        raise GuardError(f"development_gate.json seed {gate.get('seed')} != {seed}")
    arms = {}
    for arm in ARMS:
        entry = gate["arms"][arm]
        arms[arm] = {"family_mean": entry["family_mean"], "micro_f1": entry["micro_f1"],
                     "n_families": entry["n_families"], "n_sequences": entry["n_sequences"]}
    if len({arms[arm]["n_families"] for arm in ARMS}) != 1:
        raise GuardError(f"seed {seed}: arms disagree on the family denominator")
    if len({arms[arm]["n_sequences"] for arm in ARMS}) != 1:
        raise GuardError(f"seed {seed}: arms disagree on the sequence denominator")
    paired = {}
    for control in CONTROLS:
        entry = gate["paired"][control]
        if entry["n_families"] != arms["aligned"]["n_families"]:
            raise GuardError(f"seed {seed}: paired {control} denominator differs from the arm denominator")
        paired[f"aligned-{control}"] = {"delta_macro": entry["delta_macro"], "ci95": entry["ci95"],
                                        "n_families": entry["n_families"]}
    return {"seed": seed, "status": conv["status"], "best_epoch": conv["best_epoch"],
            "best_loss": conv["best_loss"], "validation_history": conv["history"],
            "convergence_checks": checks, "arms": arms, "paired": paired,
            "development_gate_passed": gate["passed"]}


def direction_verdict(entries, threshold):
    if len(entries) < 2:
        return {"verdict": "insufficient_seeds", "n_seeds": len(entries),
                "n_seeds_ci95_excludes_zero_positive": sum(1 for e in entries if e["ci95"][0] > 0),
                "n_seeds_ci95_excludes_zero_negative": sum(1 for e in entries if e["ci95"][1] < 0),
                "per_seed": entries}
    signs = {1 if e["delta_macro"] > 0 else (-1 if e["delta_macro"] < 0 else 0) for e in entries}
    if all(e["delta_macro"] >= threshold and e["ci95"][0] > 0 for e in entries):
        verdict = "robust_positive"
    elif all(e["delta_macro"] <= -threshold and e["ci95"][1] < 0 for e in entries):
        verdict = "robust_negative"
    elif len(signs) == 1 and 0 not in signs:
        verdict = "direction_stable_subthreshold"
    else:
        verdict = "direction_unstable"
    return {"verdict": verdict,
            "n_seeds": len(entries),
            "n_seeds_ci95_excludes_zero_positive": sum(1 for e in entries if e["ci95"][0] > 0),
            "n_seeds_ci95_excludes_zero_negative": sum(1 for e in entries if e["ci95"][1] < 0),
            "per_seed": entries}


def check_data_identity(root, per_seed, prereg):
    manifests = {}
    for entry in per_seed:
        path = Path(root) / f"resnet_seed{entry['seed']}" / "reaudit_manifest.json"
        if path.exists():
            manifests[entry["seed"]] = json.loads(path.read_text())
    reference = prereg["data_sha256"]
    for seed, manifest in manifests.items():
        if manifest["data_sha256"] != reference:
            raise GuardError(f"seed {seed} manifest data hashes differ from the preregistered frozen data")
        if manifest["trainer_source_sha256"] != prereg["trainer_source_sha256"]:
            raise GuardError(f"seed {seed} manifest trainer source hash differs from the preregistration")
        if manifest["step_cap"] is not None:
            raise GuardError(f"seed {seed} manifest declares a step cap")
    current = sha256_file(trainer.__file__)
    if current != prereg["trainer_source_sha256"]:
        raise GuardError("current trainer source hash differs from the preregistration")
    return {"preregistered_data_sha256": reference,
            "seeds_with_manifest": sorted(manifests),
            "seeds_without_manifest_pre_existing": sorted(e["seed"] for e in per_seed if e["seed"] not in manifests),
            "all_manifests_match_preregistration": True,
            "current_trainer_source_sha256": current}


def build_summary(root, seeds, prereg):
    root = Path(root)
    per_seed = [summarize_seed(root / f"resnet_seed{seed}", seed, prereg) for seed in seeds]
    cross = {}
    for control in CONTROLS:
        contrast = f"aligned-{control}"
        entries = [{"seed": e["seed"], "delta_macro": e["paired"][contrast]["delta_macro"],
                    "ci95": e["paired"][contrast]["ci95"]} for e in per_seed]
        cross[contrast] = direction_verdict(entries, prereg["effect_threshold"])
    pattern = {arm: [e["best_epoch"][arm] for e in per_seed] for arm in ARMS}
    return {"root": str(root), "seeds": list(seeds), "per_seed": per_seed, "cross_seed": cross,
            "best_epoch_by_arm": pattern,
            "all_seeds_all_arms_best_epoch_one": all(v == 1 for values in pattern.values() for v in values),
            "data_identity": check_data_identity(root, per_seed, prereg),
            "criteria": {"effect_threshold": prereg["effect_threshold"],
                         "convergence_rule": prereg["convergence_rule"],
                         "verdict_definitions": prereg["cross_seed_criteria"]}}


def write_summary(out, summary):
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise GuardError(f"output directory {out} is not empty; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "summary.json", summary)
    reread = json.loads((out / "summary.json").read_text())
    matched = {key: reread[key] == summary[key] for key in ("per_seed", "cross_seed", "best_epoch_by_arm", "data_identity")}
    if not all(matched.values()):
        raise GuardError(f"summary readback mismatch: {matched}")
    atomic_json(out / "readback.json", {"matched": matched})
    return matched


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preregistration", type=Path, default=PREREG_PATH)
    args = ap.parse_args()
    prereg = load_preregistration(args.preregistration)
    summary = build_summary(args.root, args.seeds, prereg)
    matched = write_summary(args.out, summary)
    for entry in summary["per_seed"]:
        print(json.dumps({"seed": entry["seed"], "best_epoch": entry["best_epoch"],
                          "family_mean": {arm: entry["arms"][arm]["family_mean"] for arm in ARMS},
                          "micro_f1": {arm: entry["arms"][arm]["micro_f1"] for arm in ARMS},
                          "paired": entry["paired"]}, allow_nan=False), flush=True)
    print(json.dumps({"cross_seed": {k: v["verdict"] for k, v in summary["cross_seed"].items()},
                      "all_seeds_all_arms_best_epoch_one": summary["all_seeds_all_arms_best_epoch_one"],
                      "readback": matched}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()