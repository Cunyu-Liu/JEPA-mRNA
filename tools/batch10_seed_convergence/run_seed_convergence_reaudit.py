#!/usr/bin/env python3
"""Re-runnable natural-convergence entry for seeds 1/2 of family_resnet_energy_r1.

Reuses tools/train_family_resnet_energy.py unchanged (same data, initialization
rule, AdamW, patience, no step cap). This entry only adds identity guards, a
preregistration manifest, and post-training convergence/identity verification.
It never writes into resnet_seed0 and never rewrites the original trainer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import train_family_resnet_energy as trainer

ALLOWED_SEEDS = (1, 2)
COHORTS = ("fit", "early_stop", "development")
PREREG_PATH = HERE / "preregistration.json"
SHUFFLE_RULE_SOURCE = "20261206+100000*args.seed+epoch"
PATIENCE_LOOP_SOURCE = 'while any(state["stale"][k]<PATIENCE for k in ARMS):'
STEP_CAP_TOKENS = ("max_steps", "max_epochs", "step_cap", "MAX_STEPS", "MAX_EPOCHS")


class GuardError(RuntimeError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_preregistration(path=PREREG_PATH):
    return json.loads(Path(path).read_text())


def epoch_shuffle_seed(seed, epoch):
    return 20261206 + 100000 * seed + epoch


def atomic_json(path, item):
    temp = Path(path).with_name(Path(path).name + ".tmp")
    temp.write_text(json.dumps(item, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def check_trainer_contract(source, prereg, module=trainer):
    if module.PATIENCE != prereg["patience"]:
        raise GuardError(f"trainer PATIENCE drifted: {module.PATIENCE} != {prereg['patience']}")
    if module.MIN_DELTA != prereg["min_delta"]:
        raise GuardError(f"trainer MIN_DELTA drifted: {module.MIN_DELTA} != {prereg['min_delta']}")
    if tuple(module.ARMS) != tuple(prereg["arms"]):
        raise GuardError(f"trainer ARMS drifted: {module.ARMS}")
    if module.TRIAL != prereg["trial"]:
        raise GuardError(f"trainer TRIAL drifted: {module.TRIAL}")
    if sha256_file(module.__file__) != prereg["trainer_source_sha256"]:
        raise GuardError("trainer source hash does not match the preregistration")
    if PATIENCE_LOOP_SOURCE not in source:
        raise GuardError("trainer training loop is not patience-driven")
    if SHUFFLE_RULE_SOURCE not in source:
        raise GuardError("trainer epoch shuffle rule drifted from the preregistered formula")
    for token in STEP_CAP_TOKENS:
        if token in source:
            raise GuardError(f"trainer source contains a step-cap token: {token}")


def preflight(seed, root, prereg, module=trainer):
    if seed not in ALLOWED_SEEDS:
        raise GuardError(f"seed {seed} is outside the preregistered re-audit seeds {ALLOWED_SEEDS}; "
                         "seed 0 is protected and must never be rerun or overwritten")
    root = Path(root)
    out = root / f"resnet_seed{seed}"
    if out.exists():
        if (out / "convergence.json").exists():
            raise GuardError(f"{out} already reports convergence; refusing to overwrite a completed seed")
        for arm in module.ARMS:
            if (out / f"{arm}.pt").exists():
                raise GuardError(f"{out} holds arm checkpoints without convergence.json; inspect manually")
    data_hashes = {}
    for cohort in COHORTS:
        path = root / f"{cohort}.jsonl"
        if not path.exists():
            raise GuardError(f"missing registered cohort file: {path}")
        data_hashes[cohort] = sha256_file(path)
        if data_hashes[cohort] != prereg["data_sha256"][cohort]:
            raise GuardError(f"{cohort}.jsonl hash does not match the preregistered frozen data")
    source = Path(module.__file__).read_text()
    check_trainer_contract(source, prereg, module)
    manifest = {
        "stage": "preregistered_before_training",
        "trial": module.TRIAL,
        "seed": seed,
        "output_dir": str(out),
        "arms": list(module.ARMS),
        "patience": module.PATIENCE,
        "min_delta": module.MIN_DELTA,
        "optimizer": prereg["optimizer"],
        "init_rule": prereg["init_rule"],
        "epoch_shuffle_seed_rule": prereg["epoch_shuffle_seed_rule"],
        "epoch_shuffle_seed_example": epoch_shuffle_seed(seed, 1),
        "step_cap": None,
        "convergence_rule": prereg["convergence_rule"],
        "data_sha256": data_hashes,
        "trainer_source_sha256": prereg["trainer_source_sha256"],
        "resume_allowed": (out / "resume.pt").exists(),
    }
    previous = out / "reaudit_manifest.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["seed"] != seed or old["data_sha256"] != data_hashes:
            raise GuardError("existing reaudit manifest disagrees with this resume identity")
    return out, manifest


def recompute_stale(losses, min_delta):
    reference = None
    stale = 0
    trail = []
    for value in losses:
        if reference is None or value < reference - min_delta:
            stale = 0
            reference = value
        else:
            stale += 1
        trail.append(stale)
    return trail


def verify_convergence(conv, seed, prereg):
    arms = tuple(prereg["arms"])
    patience = prereg["patience"]
    if conv.get("status") != "all_arms_converged":
        raise GuardError(f"convergence status is {conv.get('status')!r}, not all_arms_converged")
    if conv.get("trial") != prereg["trial"] or conv.get("seed") != seed:
        raise GuardError("convergence.json trial/seed identity mismatch")
    history = conv.get("history") or []
    if not history:
        raise GuardError("convergence.json has no validation history")
    epochs = [event["epoch"] for event in history]
    if epochs != list(range(1, len(history) + 1)):
        raise GuardError("validation history epochs are not contiguous from 1")
    checks = {}
    for arm in arms:
        losses = [event["family_validation_loss"][arm] for event in history]
        if not all(isinstance(v, (int, float)) and v == v and abs(v) != float("inf") for v in losses):
            raise GuardError(f"nonfinite validation loss for {arm}")
        best_epoch = min(range(len(losses)), key=lambda i: losses[i]) + 1
        if conv["best_epoch"][arm] != best_epoch:
            raise GuardError(f"{arm}: best_epoch {conv['best_epoch'][arm]} != first validation-loss minimum {best_epoch}")
        if conv["best_loss"][arm] != min(losses):
            raise GuardError(f"{arm}: best_loss does not equal the minimum validation loss")
        trail = recompute_stale(losses, prereg["min_delta"])
        recorded = [event["stale"][arm] for event in history]
        if trail != recorded:
            raise GuardError(f"{arm}: recorded stale trajectory disagrees with the patience rule")
        if trail[-1] < patience:
            raise GuardError(f"{arm}: final stale {trail[-1]} < patience {patience}; not naturally converged")
        checks[arm] = {"best_epoch": best_epoch, "best_loss": min(losses),
                       "final_stale": trail[-1], "n_epochs": len(history)}
    return checks


def verify_arm_checkpoints(out, seed, conv, prereg):
    import torch
    checks = {}
    for arm in prereg["arms"]:
        state = torch.load(Path(out) / f"{arm}.pt", map_location="cpu", weights_only=False)
        identity = (state.get("trial"), state.get("seed"), state.get("arm"), state.get("epoch"))
        expected = (prereg["trial"], seed, arm, conv["best_epoch"][arm])
        if identity != expected:
            raise GuardError(f"{arm}.pt identity {identity} != expected {expected}")
        if not state.get("state_dict"):
            raise GuardError(f"{arm}.pt has an empty state_dict")
        checks[arm] = {"trial": state["trial"], "seed": state["seed"], "arm": arm, "epoch": state["epoch"]}
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--skip-development-eval", action="store_true",
                    help="stop after converged training; skip the registered internal development evaluation")
    ap.add_argument("--preregistration", type=Path, default=PREREG_PATH)
    args = ap.parse_args()
    prereg = load_preregistration(args.preregistration)
    out, manifest = preflight(args.seed, trainer.ROOT, prereg)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "reaudit_manifest.json", manifest)
    print(json.dumps(manifest, allow_nan=False), flush=True)
    sys.argv = ["train_family_resnet_energy.py", "--seed", str(args.seed)]
    trainer.main()
    conv = json.loads((out / "convergence.json").read_text())
    checks = verify_convergence(conv, args.seed, prereg)
    arm_checks = verify_arm_checkpoints(out, args.seed, conv, prereg)
    if not args.skip_development_eval:
        import evaluate_family_resnet_energy as evaluator
        evaluator.run(args.seed)
    verification = {"seed": args.seed, "trial": prereg["trial"],
                    "convergence_checks": checks, "arm_checkpoint_identity": arm_checks,
                    "development_eval_executed": not args.skip_development_eval}
    atomic_json(out / "reaudit_verification.json", verification)
    readback = {}
    for name, expected in (("reaudit_manifest.json", manifest),
                           ("reaudit_verification.json", verification),
                           ("convergence.json", conv)):
        reread = json.loads((out / name).read_text())
        readback[name] = reread == expected
    verify_convergence(json.loads((out / "convergence.json").read_text()), args.seed, prereg)
    if not all(readback.values()):
        raise GuardError(f"independent readback mismatch: {readback}")
    atomic_json(out / "reaudit_readback.json", {"seed": args.seed, "matched": readback})
    print(json.dumps({"seed": args.seed, "verified": True,
                      "best_epoch": conv["best_epoch"], "readback": readback}), flush=True)


if __name__ == "__main__":
    main()