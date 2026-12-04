#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HYDRO = {
    "A": 0.62, "R": -2.53, "N": -0.78, "D": -0.90, "C": 0.29, "Q": -0.85,
    "E": -0.74, "G": 0.48, "H": -0.40, "I": 1.38, "L": 1.06, "K": -1.50,
    "M": 0.64, "F": 1.19, "P": 0.12, "S": -0.18, "T": -0.05, "W": 0.81,
    "Y": 0.26, "V": 1.08, "X": 0.0,
}
LABEL_TO_ID = {"H": 0, "E": 1, "C": 2}
ARMS = ("no_moment", "aligned", "shuffled")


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
                       "target": np.array([LABEL_TO_ID[value] for value in row["label"]], dtype=np.int64)})
    return output


def moment_features(seq):
    values = np.array([HYDRO[aa] for aa in seq], dtype=np.float64)
    output = np.zeros((len(seq), 3), dtype=np.float32)
    for i in range(len(seq)):
        lo, hi = max(0, i - 5), min(len(seq), i + 6)
        window = values[lo:hi]
        positions = np.arange(lo, hi) - i
        output[i, 0] = window.mean()
        for column, omega in ((1, 3.0), (2, 2.0)):
            angle = 2.0 * np.pi * omega * positions / 11.0
            output[i, column] = np.sqrt(np.mean(window * np.cos(angle)) ** 2 +
                                        np.mean(window * np.sin(angle)) ** 2)
    return output


def shuffled_features(rows, seed):
    output = []
    for index, row in enumerate(rows):
        features = moment_features(row["seq"])
        shuffled = features.copy()
        rng = np.random.default_rng(seed + index)
        for aa in sorted(set(row["seq"])):
            positions = np.array([i for i, value in enumerate(row["seq"]) if value == aa])
            if len(positions) > 1:
                shuffled[positions] = features[rng.permutation(positions)]
        output.append(shuffled)
    return output


def make_features(rows, arm, shuffle_seed):
    shuffled = shuffled_features(rows, shuffle_seed) if arm == "shuffled" else None
    output = []
    for index, row in enumerate(rows):
        emb = torch.from_numpy(row["embedding"].astype(np.float32))
        if arm == "no_moment":
            output.append(emb)
        else:
            moment = torch.from_numpy(moment_features(row["seq"]) if arm == "aligned" else shuffled[index])
            output.append(torch.cat((emb, moment), dim=1))
    return output


def batch_indices(n, batch_size, rng):
    order = rng.permutation(n)
    return [order[i:i + batch_size] for i in range(0, n, batch_size)]


def train_arm(train_rows, dev_rows, arm, args):
    torch.manual_seed(args.seed)
    features = make_features(train_rows, arm, args.shuffle_seed)
    dev_features = make_features(dev_rows, arm, args.shuffle_seed)
    model = nn.Linear(features[0].shape[1], 3).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)
    best_score, best_state, best_epoch, stale = -np.inf, None, 0, 0
    history = []
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        losses = []
        for indices in batch_indices(len(features), args.batch_proteins, rng):
            x = torch.cat([features[i] for i in indices]).cuda()
            y = torch.cat([torch.from_numpy(train_rows[i]["target"]) for i in indices]).cuda()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.item()))
        score = evaluate(model, dev_features, dev_rows)["q3"]
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_q3": score})
        print(arm, history[-1], flush=True)
        if score > best_score + args.min_delta:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    return model, {"history": history, "best_epoch": best_epoch, "best_dev_q3": best_score}


@torch.inference_mode()
def evaluate(model, features, rows):
    model.eval()
    per_protein = []
    for row, x in zip(rows, features):
        pred = model(x.cuda()).argmax(dim=1).cpu().numpy()
        per_protein.append({"id": row["id"], "accuracy": float(np.mean(pred == row["target"])),
                            "n": len(pred), "pred": pred.tolist(), "truth": row["target"].tolist()})
    return {"q3": float(np.mean([row["accuracy"] for row in per_protein])),
            "n_residues": int(sum(row["n"] for row in per_protein)), "per_protein": per_protein}


def paired_bootstrap(candidate, control, seed, draws=10000):
    keys = sorted(candidate)
    diff = np.array([candidate[key] - control[key] for key in keys])
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_proteins": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--shuffle-seed", type=int, default=20261205)
    parser.add_argument("--batch-proteins", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    train_rows = load_split(args.embeddings, "train")
    dev_rows = load_split(args.embeddings, "dev")
    test_rows = load_split(args.embeddings, "test")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"protocol": "protein_ss_esm_hydrophobic_moment_audit", "seed": args.seed,
              "shuffle_seed": args.shuffle_seed, "train_n": len(train_rows),
              "dev_n": len(dev_rows), "test_n": len(test_rows), "arms": {}}
    test_scores = {}
    for arm in ARMS:
        model, fit = train_arm(train_rows, dev_rows, arm, args)
        dev = evaluate(model, make_features(dev_rows, arm, args.shuffle_seed), dev_rows)
        test = evaluate(model, make_features(test_rows, arm, args.shuffle_seed), test_rows)
        test_scores[arm] = {row["id"]: row["accuracy"] for row in test["per_protein"]}
        torch.save(model.state_dict(), args.out / f"{arm}.pt")
        report["arms"][arm] = {"fit": fit, "dev_q3": dev["q3"], "test_q3": test["q3"],
                               "test_n_residues": test["n_residues"], "test_per_protein": test["per_protein"]}
    report["paired"] = {
        "no_moment": paired_bootstrap(test_scores["aligned"], test_scores["no_moment"], args.seed),
        "shuffled": paired_bootstrap(test_scores["aligned"], test_scores["shuffled"], args.seed),
    }
    report["passed"] = all(value["delta"] >= 0.005 and value["ci95"][0] > 0
                           for value in report["paired"].values())
    report["duration_seconds"] = time.monotonic() - started
    (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": report["passed"], "paired": report["paired"],
                      "test_q3": {arm: report["arms"][arm]["test_q3"] for arm in ARMS}}), flush=True)


if __name__ == "__main__":
    main()
