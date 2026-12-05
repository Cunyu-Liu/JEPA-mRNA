#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from protein_ss_audit import ARMS, batch_indices, make_features
from scientific_feature_audit import classify_effects


def load_split(root, split):
    with (root / f"{split}_rows.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    with np.load(root / f"{split}_esm.npz", allow_pickle=False) as data:
        ids = data["ids"].tolist()
        offsets, values = data["offsets"], data["values"]
    embeddings = {ident: values[offsets[i]:offsets[i + 1]] for i, ident in enumerate(ids)}
    output = []
    for row in rows:
        output.append({**row, "embedding": embeddings[row["id"]],
                       "target": np.array(row["labels"], dtype=np.int64)})
    return output


def class_weights(rows):
    counts = np.bincount(np.concatenate([row["target"] for row in rows]), minlength=2)
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32)


def train_arm(train_rows, dev_rows, arm, args, weights):
    torch.manual_seed(args.seed)
    features = make_features(train_rows, arm, args.shuffle_seed)
    dev_features = make_features(dev_rows, arm, args.shuffle_seed)
    model = nn.Linear(features[0].shape[1], 2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    fixed_epochs = args.fixed_epochs if args.fixed_epochs > 0 else args.max_epochs
    best_score, best_state, best_epoch, stale = -np.inf, None, 0, 0
    history = []
    for epoch in range(1, fixed_epochs + 1):
        model.train()
        losses = []
        for indices in batch_indices(len(features), args.batch_proteins, rng):
            x = torch.cat([features[i] for i in indices]).cuda()
            y = torch.cat([torch.from_numpy(train_rows[i]["target"]) for i in indices]).cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y, weight=weights.cuda())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.item()))
        score = evaluate(model, dev_features, dev_rows)["balanced_accuracy"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_balanced_accuracy": score})
        print(arm, history[-1], flush=True)
        if args.fixed_epochs > 0:
            best_score, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif score > best_score + args.min_delta:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if args.fixed_epochs == 0 and stale >= args.patience:
            break
    model.load_state_dict(best_state)
    selection = "fixed_final_epoch" if args.fixed_epochs > 0 else "best_dev_early_stop"
    return model, {"history": history, "best_epoch": best_epoch,
                   "best_dev_balanced_accuracy": best_score, "selection": selection}


def confusion(pred, truth):
    pred, truth = np.asarray(pred), np.asarray(truth)
    return {"tp": int(np.sum((pred == 1) & (truth == 1))),
            "tn": int(np.sum((pred == 0) & (truth == 0))),
            "fp": int(np.sum((pred == 1) & (truth == 0))),
            "fn": int(np.sum((pred == 0) & (truth == 1)))}


def metrics_from_confusion(counts):
    tp, tn, fp, fn = counts["tp"], counts["tn"], counts["fp"], counts["fn"]
    tmd_den, non_tmd_den = tp + fn, tn + fp
    f1_tmd_den, f1_non_tmd_den = 2 * tp + fp + fn, 2 * tn + fp + fn
    return {"balanced_accuracy": 0.5 * (tp / max(1, tmd_den) + tn / max(1, non_tmd_den)),
            "macro_f1": 0.5 * (2 * tp / max(1, f1_tmd_den) + 2 * tn / max(1, f1_non_tmd_den)),
            "tmd_recall": tp / max(1, tmd_den), "non_tmd_recall": tn / max(1, non_tmd_den)}


@torch.inference_mode()
def evaluate(model, features, rows):
    model.eval()
    per_protein = []
    totals = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for row, x in zip(rows, features):
        pred = model(x.cuda()).argmax(dim=1).cpu().numpy()
        counts = confusion(pred, row["target"])
        for key in totals:
            totals[key] += counts[key]
        per_protein.append({"id": row["id"], "n": len(pred), "counts": counts,
                            **metrics_from_confusion(counts),
                            "pred": pred.tolist(), "truth": row["target"].tolist()})
    return {"balanced_accuracy": float(np.mean([row["balanced_accuracy"] for row in per_protein])),
            "macro_f1": float(np.mean([row["macro_f1"] for row in per_protein])),
            "pooled": metrics_from_confusion(totals), "n_residues": int(sum(row["n"] for row in per_protein)),
            "per_protein": per_protein}


def paired_bootstrap(candidate, control, seed, draws=10000):
    candidate = {row["id"]: row for row in candidate}
    control = {row["id"]: row for row in control}
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("candidate and control protein sets differ")
    diff = np.array([candidate[key]["balanced_accuracy"] - control[key]["balanced_accuracy"] for key in keys])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_proteins": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def pooled_paired_bootstrap(candidate, control, seed, draws=10000):
    candidate = {row["id"]: row for row in candidate}
    control = {row["id"]: row for row in control}
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("candidate and control protein sets differ")
    c_counts = np.array([[candidate[key]["counts"][name] for name in ("tp", "tn", "fp", "fn")] for key in keys])
    n_counts = np.array([[control[key]["counts"][name] for name in ("tp", "tn", "fp", "fn")] for key in keys])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(keys), size=(draws, len(keys)))
    c_total = c_counts[indices].sum(axis=1)
    n_total = n_counts[indices].sum(axis=1)
    diff = np.array([metrics_from_confusion(dict(zip(("tp", "tn", "fp", "fn"), c)))["macro_f1"] -
                     metrics_from_confusion(dict(zip(("tp", "tn", "fp", "fn"), n)))["macro_f1"]
                     for c, n in zip(c_total, n_total)])
    point = metrics_from_confusion(dict(zip(("tp", "tn", "fp", "fn"), c_counts.sum(axis=0))))["macro_f1"] - \
        metrics_from_confusion(dict(zip(("tp", "tn", "fp", "fn"), n_counts.sum(axis=0))))["macro_f1"]
    return {"n_proteins": len(keys), "delta": float(point),
            "ci95": np.quantile(diff, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--shuffle-seed", type=int, default=20261205)
    parser.add_argument("--batch-proteins", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--fixed-epochs", type=int, default=11)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--minimum-effect", type=float, default=0.01)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    train_rows = load_split(args.embeddings, "train")
    dev_rows = load_split(args.embeddings, "dev")
    test_rows = load_split(args.embeddings, "test")
    weights = class_weights(train_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"protocol": "membrane_topology_esm_hydrophobic_moment_audit", "seed": args.seed,
              "shuffle_seed": args.shuffle_seed, "fixed_epochs": args.fixed_epochs,
              "minimum_effect": args.minimum_effect, "class_weights": weights.tolist(),
              "train_n": len(train_rows), "dev_n": len(dev_rows), "test_n": len(test_rows), "arms": {}}
    records = {}
    scores = {}
    for arm in ARMS:
        model, fit = train_arm(train_rows, dev_rows, arm, args, weights)
        dev = evaluate(model, make_features(dev_rows, arm, args.shuffle_seed), dev_rows)
        test = evaluate(model, make_features(test_rows, arm, args.shuffle_seed), test_rows)
        records[arm] = test["per_protein"]
        scores[arm] = {row["id"]: row["balanced_accuracy"] for row in test["per_protein"]}
        torch.save(model.state_dict(), args.out / f"{arm}.pt")
        report["arms"][arm] = {"fit": fit, "dev": {k: v for k, v in dev.items() if k != "per_protein"},
                               "test": {k: v for k, v in test.items() if k != "per_protein"},
                               "test_per_protein": test["per_protein"]}
    report["paired"] = {
        "no_moment": paired_bootstrap(records["aligned"], records["no_moment"], args.seed),
        "shuffled": paired_bootstrap(records["aligned"], records["shuffled"], args.seed),
    }
    report["paired_pooled"] = {
        "no_moment": pooled_paired_bootstrap(records["aligned"], records["no_moment"], args.seed),
        "shuffled": pooled_paired_bootstrap(records["aligned"], records["shuffled"], args.seed),
    }
    report["threshold_sensitivity"] = {
        metric: {str(threshold): classify_effects(effects, threshold)
                 for threshold in (0.005, 0.01, 0.015)}
        for metric, effects in (("per_protein", report["paired"]), ("pooled_residue", report["paired_pooled"]))
    }
    report["verdict"] = {
        "per_protein": classify_effects(report["paired"], args.minimum_effect),
        "pooled_residue": classify_effects(report["paired_pooled"], args.minimum_effect),
    }
    report["passed"] = report["verdict"]["per_protein"] == "complement"
    report["duration_seconds"] = time.monotonic() - started
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "verdict": report["verdict"],
                      "paired": report["paired"], "paired_pooled": report["paired_pooled"],
                      "test": {arm: report["arms"][arm]["test"] for arm in ARMS}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
