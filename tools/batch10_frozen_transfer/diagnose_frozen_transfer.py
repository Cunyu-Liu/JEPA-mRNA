#!/usr/bin/env python3
"""Diagnostic frozen strong-head transfer on the locked temporal PDB panel.

The registered resnet_seed0 development gate failed, so the official
score_temporal_frozen unblinding refuses to run. This tool performs a
clearly-labelled diagnostic transfer instead. It never writes to the gate or
to frozen_predictions, requires --diagnostic-failed-dev-gate whenever the gate
failed, and writes every output to a fresh independent directory. Reused
scientific implementations: EnergyHead/ARMS (train_family_resnet_energy),
decode/save (predict_temporal_neural), summarize (score_temporal_frozen),
paired_result (evaluate_family_resnet_energy).
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

import _compat
STUBS = _compat.bootstrap()

from family_embedding_motif_probe import read_embeddings
from family_motif_probe import BPfoldEnergyTable, TABLE, position_features
from train_family_resnet_energy import ARMS, TRIAL, EnergyHead
from predict_temporal_neural import decode, save
from score_temporal_frozen import summarize
from evaluate_family_resnet_energy import paired_result
from scientific_feature_audit import sha256_file
from rnajepa.encoder import BASE_TO_INDEX, UNK_INDEX

BASELINES = ("full_readout_embedding", "full_readout_aligned", "full_readout_shuffled",
             "contrafold_mea", "eternafold_mea", "mxfold2_trainsetab")
CONTROLS = ("no_energy", "shuffled")
RULE_DELTA = 0.02
SHARD_NAME = "sensitivity_inputs.shard0of1.npz"


def resolve(spec_path, root):
    path = Path(spec_path)
    return path if path.exists() else root / path.name


def load_inputs(path):
    with Path(path).open() as f:
        rows = list(map(json.loads, f))
    if any(set(r) != {"name", "seq", "length"} or len(r["seq"]) != r["length"] for r in rows) \
            or len({r["name"] for r in rows}) != len(rows):
        raise ValueError("requires unique sequence-only inputs: " + str(path))
    for r in rows:
        int(r["name"].split("_")[-1])
    return rows


def load_reference(path, inputs):
    with Path(path).open() as f:
        rows = list(map(json.loads, f))
    by_name = {r["name"]: r for r in inputs}
    if len(rows) != len(inputs) or {r["name"] for r in rows} != set(by_name):
        raise ValueError("reference and input identities disagree: " + str(path))
    for r in rows:
        source = by_name[r["name"]]
        if (r["seq"], r["length"]) != (source["seq"], source["length"]):
            raise ValueError("reference sequence disagrees with locked input: " + r["name"])
    return rows


def load_gate(heads_dir, seed, allow_failed):
    gate_path = heads_dir / "development_gate.json"
    raw = gate_path.read_bytes()
    gate = json.loads(raw)
    if gate.get("seed") != seed:
        raise ValueError("development gate seed identity mismatch")
    if not gate["passed"] and not allow_failed:
        raise ValueError("development gate passed=false; external scoring is refused. "
                         "Re-run with --diagnostic-failed-dev-gate for a diagnostic-only "
                         "frozen transfer; the gate itself is never rewritten.")
    return gate, hashlib.sha256(raw).hexdigest(), gate_path


def load_heads(heads_dir, seed, device):
    convergence = json.loads((heads_dir / "convergence.json").read_text())
    if convergence["status"] != "all_arms_converged":
        raise ValueError("diagnostic transfer requires three converged arms")
    models, epochs = {}, {}
    for arm in ARMS:
        obj = torch.load(heads_dir / (arm + ".pt"), map_location="cpu", weights_only=False)
        if (obj["trial"], obj["seed"], obj["arm"]) != (TRIAL, seed, arm):
            raise ValueError("incorrect ensemble member")
        if obj["epoch"] != convergence["best_epoch"][arm]:
            raise ValueError("checkpoint epoch disagrees with the convergence record")
        model = EnergyHead().to(device).eval()
        model.load_state_dict(obj["state_dict"])
        models[arm] = model
        epochs[arm] = obj["epoch"]
    return models, epochs, convergence


@torch.inference_mode()
def predict(rows, embedded, models, table, device):
    values = {arm: {} for arm in ARMS}
    for r in rows:
        seq, ident = r["seq"], r["name"]
        L = len(seq)
        x = position_features(seq, int(ident.split("_")[-1]), table)
        h = torch.as_tensor(embedded[seq], device=device, dtype=torch.float32).unsqueeze(0)
        ids = torch.tensor([[BASE_TO_INDEX.get(c, UNK_INDEX) for c in seq]], device=device)
        lengths = torch.tensor([L], device=device)
        i, j = (torch.as_tensor(x[key], device=device, dtype=torch.long) for key in ("i", "j"))
        for arm, model in models.items():
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    matrix = model(h, ids, lengths)
            else:
                matrix = model(h, ids, lengths)
            logits = matrix[0, i, j].float()
            if arm != "no_energy":
                logits = logits + torch.as_tensor(x[arm], device=device) @ model.energy
            square = np.full((L, L), -np.inf)
            square[x["i"], x["j"]] = logits.cpu().numpy()
            values[arm][ident] = decode(seq, square)
    return values


def validate_coverage(preds, ids, label):
    for name, values in preds.items():
        if set(values) != set(ids):
            raise ValueError(f"locked coverage mismatch for {label}: {name}")


def load_baselines(pred_root, inputs_path, ids):
    preds = {}
    for name in BASELINES:
        with gzip.open(pred_root / (name + ".json.gz"), "rt") as f:
            record = json.load(f)
        recorded = Path(record["inputs"])
        if record["method"] != name or set(record["pairs"]) != set(ids) \
                or recorded.name != Path(inputs_path).name \
                or (recorded.exists() and recorded != Path(inputs_path)):
            raise ValueError("prediction identity or locked coverage mismatch: " + name)
        preds[name] = record["pairs"]
    return preds


def build_report(lock, panel_root, seed, gate, gate_sha, gate_path, arm_preds, baselines, identity):
    sen_path = resolve(lock["panels"]["sensitivity"]["inputs"], panel_root)
    ids = {r["name"] for r in load_inputs(sen_path)}
    validate_coverage(arm_preds, ids, "arms")
    validate_coverage(baselines, ids, "baselines")
    preds = {**{f"resnet_s{seed}_{arm}": arm_preds[arm] for arm in ARMS}, **baselines}
    candidate = f"resnet_s{seed}_aligned"
    controls = [f"resnet_s{seed}_{arm}" for arm in CONTROLS]
    report = {"status": "diagnostic_frozen_transfer_not_a_gate",
              "diagnostic_failed_dev_gate": not gate["passed"],
              "development_gate": {"path": str(gate_path), "sha256": gate_sha,
                                   "passed": gate["passed"], "paired": gate["paired"]},
              "seed": seed, "registered_rule": {"delta_min": RULE_DELTA, "ci95_lower_excludes_zero": True},
              "panels": {}, "identity": identity, "import_stubs": STUBS}
    for name, spec in lock["panels"].items():
        rows = load_reference(resolve(spec["reference"], panel_root),
                              load_inputs(resolve(spec["inputs"], panel_root)))
        report["panels"][name] = {}
        for ref in ("pairs", "raw_chemical_pairs"):
            scores = {key: summarize(rows, values, ref) for key, values in preds.items()}
            comparisons = {key: paired_result(scores[candidate]["group_f1"], scores[key]["group_f1"])
                           for key in controls + list(BASELINES)}
            for c in comparisons.values():
                c["n_groups"] = c.pop("n_families")
            report["panels"][name][ref] = {
                "methods": scores,
                "paired": {candidate: {"vs": comparisons,
                                       "diagnostic_rule_met": all(
                                           comparisons[k]["delta_macro"] >= RULE_DELTA
                                           and comparisons[k]["ci95"][0] > 0 for k in controls)}}}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel-root", type=Path, required=True)
    ap.add_argument("--predictions-root", type=Path, required=True)
    ap.add_argument("--heads-root", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--energy-table", type=Path, default=TABLE)
    ap.add_argument("--diagnostic-failed-dev-gate", action="store_true")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    device = torch.device(args.device)
    panel_root, pred_root = args.panel_root.resolve(), args.predictions_root.resolve()
    heads_dir = (args.heads_root / f"resnet_seed{args.seed}").resolve()
    out = args.out.resolve()
    if out.is_relative_to(panel_root) or out.is_relative_to(pred_root) or out.is_relative_to(heads_dir):
        raise ValueError("--out must be independent of the locked panel, frozen_predictions and the heads directory")
    if out.exists() and any(out.iterdir()):
        raise ValueError("--out must be a fresh directory; refusing to overwrite existing outputs")
    gate, gate_sha, gate_path = load_gate(heads_dir, args.seed, args.diagnostic_failed_dev_gate)
    lock = json.loads((panel_root / "panel_lock.json").read_text())
    sen_path = resolve(lock["panels"]["sensitivity"]["inputs"], panel_root)
    pri_path = resolve(lock["panels"]["primary"]["inputs"], panel_root)
    sen_rows, pri_rows = load_inputs(sen_path), load_inputs(pri_path)
    sen_ids = {r["name"] for r in sen_rows}
    if not {r["name"] for r in pri_rows} <= sen_ids:
        raise ValueError("primary panel is not a subset of the sensitivity panel")
    models, epochs, convergence = load_heads(heads_dir, args.seed, device)
    shard = pred_root / SHARD_NAME
    embedded = read_embeddings(sen_rows, shard)
    table = BPfoldEnergyTable(args.energy_table)
    arm_preds = predict(sen_rows, embedded, models, table, device)
    baselines = load_baselines(pred_root, sen_path, sen_ids)
    compute_dtype = "bfloat16_autocast" if device.type == "cuda" else "float32"
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor()
    identity = {"device": str(device), "device_name": device_name, "compute_dtype": compute_dtype,
                "torch": torch.__version__, "diagnostic_failed_dev_gate": not gate["passed"],
                "gate_sha256": gate_sha}
    out.mkdir(parents=True, exist_ok=True)
    pred_dir = out / "predictions"
    pred_dir.mkdir()
    prediction_sha = {}
    for arm in ARMS:
        method = f"resnet_s{args.seed}_{arm}"
        member = {**identity, "seed": args.seed, "arm": arm, "epoch": epochs[arm],
                  "checkpoint": str(heads_dir / (arm + ".pt"))}
        save(pred_dir, method, arm_preds[arm], sen_path, member)
        prediction_sha[method] = sha256_file(pred_dir / (method + ".json.gz"))
    for name in BASELINES:
        prediction_sha[name] = sha256_file(pred_root / (name + ".json.gz"))
    report = build_report(lock, panel_root, args.seed, gate, gate_sha, gate_path,
                          arm_preds, baselines, identity)
    manifest = {"analysis": "diagnostic_frozen_transfer", "seed": args.seed,
                "gate_sha256": gate_sha, "gate_passed": gate["passed"],
                "diagnostic_flag_supplied": args.diagnostic_failed_dev_gate,
                "prediction_sha256": prediction_sha,
                "files": {str(p): sha256_file(p) for p in
                          [sen_path, pri_path, shard, args.energy_table,
                           heads_dir / "convergence.json"] +
                          [heads_dir / (a + ".pt") for a in ARMS]},
                "source_modules": {m.__name__: sha256_file(Path(m.__file__)) for m in
                                   (__import__("train_family_resnet_energy"),
                                    __import__("predict_temporal_neural"),
                                    __import__("score_temporal_frozen"),
                                    __import__("evaluate_family_resnet_energy"),
                                    __import__("family_motif_probe"))},
                "import_stubs": STUBS, "identity": identity,
                "convergence_best_epoch": convergence["best_epoch"]}
    tmp = out / "diagnostic_frozen_transfer_report.json.gz.tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(report, f, separators=(",", ":"), allow_nan=False)
    tmp.replace(out / "diagnostic_frozen_transfer_report.json.gz")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    primary = report["panels"]["primary"]["pairs"]
    print(json.dumps({"status": report["status"],
                      "diagnostic_failed_dev_gate": report["diagnostic_failed_dev_gate"],
                      "primary_group_mean": {k: primary["methods"][k]["family_group_mean"]
                                             for k in primary["methods"]},
                      "primary_paired": primary["paired"][f"resnet_s{args.seed}_aligned"]}), flush=True)


if __name__ == "__main__":
    main()