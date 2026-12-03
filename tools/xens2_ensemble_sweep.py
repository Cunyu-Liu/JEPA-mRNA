#!/usr/bin/env python3
"""Evaluate the five frozen xens2 ensembles, selecting once on full VL0.

One CUDA stream scores Plan-A and one scores R2D. Each member visits every
sequence once. Its FP32 scores move to host memory before the next member
loads. The decoder uses the original member order and mixture arithmetic.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path("/home/rna_jev_xens2_dualview_round56")
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "tools"))
spec = importlib.util.spec_from_file_location("xens2_eval", REPO / "tools/xens2_eval.py")
X = importlib.util.module_from_spec(spec)
spec.loader.exec_module(X)
from rnajepa.harness import nussinov_map, valid_pair_mask
from eval.ss.metrics import PairLevelMetrics

D = Path("/root/rna_jepa_data")
W = Path("/teams/HoulabData_1788502323/liucunyu/rna_jev_data")
FOLDNAR = W.parent / "foldnar"
VL0 = D / "ss_data/jsonl/bprna_vl0.jsonl"
OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")
FROZEN = D / "eval_decision/xens2_board_4090/bprna_new.json"
VL0_REFERENCE = FOLDNAR / "prior_weight_sweep_v1/mea_sweep.json"
PLANA = {s: W / f"weights_20261013/ckpts/plana_giga_tr1c_{s}_step20000.pt" for s in ("s0", "s1", "s2", "s3")}
R2D = {s: D / f"ckpts_1014/rinalmo_r2dtr1c_b4_{s}_step20000.pt" for s in ("s0", "s1", "s2")}
BASELINE = "xens2_baseline"
CONFIGS = {
    BASELINE: (["s0", "s1"], ["s0"], 0.7),
    "plana4_r2d1_w07": (["s0", "s1", "s2", "s3"], ["s0"], 0.7),
    "plana4_r2d3_w07": (["s0", "s1", "s2", "s3"], ["s0", "s1", "s2"], 0.7),
    "plana4_r2d3_w05": (["s0", "s1", "s2", "s3"], ["s0", "s1", "s2"], 0.5),
    "plana2_r2d3_w07": (["s0", "s1"], ["s0", "s1", "s2"], 0.7),
}


def stack_position(pairs, i, j):
    n = int((i + 1, j - 1) in pairs) + int((i - 1, j + 1) in pairs)
    return ("isolated", "stem_end", "stem_interior")[n]


class Accum:
    def __init__(self):
        self.tp = self.fp = self.fn = 0
        self.f1 = {}
        self.strata = {}
        self.pairs = {}

    def add(self, name, seq, gt, pred, mask):
        pm = PairLevelMetrics.from_pairs(pred, gt, L=len(seq), mask=mask)
        self.tp += pm.tp
        self.fp += pm.fp
        self.fn += pm.fn
        self.f1[name] = pm.f1
        self.pairs[name] = sorted(pred)
        for i, j in gt:
            code = seq[i] + seq[j]
            chem = "canonical" if code in {"AU", "UA", "GC", "CG"} else "wobble" if code in {"GU", "UG"} else "noncanonical"
            for key, val in (("stacking", stack_position(gt, i, j)), ("chemistry", chem)):
                counts = self.strata.setdefault(key, {}).setdefault(val, {"n_truth": 0, "tp": 0})
                counts["n_truth"] += 1
                counts["tp"] += int((i, j) in pred)

    def summary(self):
        tp, fp, fn = self.tp, self.fp, self.fn
        strata = {group: {name: {**v, "recall": v["tp"] / v["n_truth"]} for name, v in vals.items()}
                  for group, vals in self.strata.items()}
        return {"tp": tp, "fp": fp, "fn": fn, "micro_precision": tp / max(tp + fp, 1),
                "micro_recall": tp / max(tp + fn, 1), "micro_f1": 2 * tp / max(2 * tp + fp + fn, 1),
                "macro_f1": float(np.mean(list(self.f1.values()))), "n_sequences": len(self.f1), "strata": strata}


def paired_ci(a, b, seed=20261127, n_boot=10000):
    if a.f1.keys() != b.f1.keys() or not a.f1:
        raise ValueError("paired sequences differ or are empty")
    delta = np.array([a.f1[n] - b.f1[n] for n in sorted(a.f1)])
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for start in range(0, n_boot, 100):
        stop = min(start + 100, n_boot)
        ix = rng.integers(0, len(delta), size=(stop - start, len(delta)))
        boots[start:stop] = delta[ix].mean(axis=1)
    return {"n_paired": len(delta), "mean_delta": float(delta.mean()), "ci95": np.percentile(boots, [2.5, 97.5]).tolist()}


def read_records(path, expected, limit):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    names = {r["name"] for r in rows}
    if len(rows) != expected or len(names) != expected:
        raise ValueError(f"{path}: {len(rows)} rows, {len(names)} unique names, expected {expected}")
    records = [(r["name"], r["seq"].upper().replace("T", "U"), {tuple(p) for p in r["pairs"]}) for r in rows]
    if any(len(seq) > 1024 for _, seq, _ in records):
        raise ValueError(f"{path} contains an unsupported sequence length")
    return records[:limit] if limit else records


def score_members(family, seeds, records, store, label):
    output = {}
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), torch.inference_mode():
        for seed in seeds:
            start = time.monotonic()
            print(f"[{label}] loading {family} {seed}", flush=True)
            if family == "plana":
                model = X.load_plana(str(PLANA[seed]), "cuda")
            else:
                model = X.load_r2d(str(R2D[seed]), "cuda")
            scores = []
            for _, seq, _ in records:
                if family == "plana":
                    matrix = X.plana_scores(*model, seq, "cuda")
                else:
                    matrix = X.r2d_scores(model, seq, store.get(seq), "cuda")
                if not matrix.is_cuda or matrix.shape != (len(seq), len(seq)):
                    raise ValueError(f"unexpected {family} {seed} device or score shape")
                scores.append(matrix.float().cpu().numpy())
            del matrix, model
            output[seed] = scores
            print(f"[{label}] {family} {seed} scored {len(records)} in {time.monotonic()-start:.1f}s", flush=True)
    return output


def run(records, split, keys):
    sequences = {seq for _, seq, _ in records}
    store = X.EmbeddingStore.from_dir(str(D / "embeddings/rinalmo-giga"), split=split, required_sequences=sequences)
    p_seeds = sorted({s for k in keys for s in CONFIGS[k][0]})
    r_seeds = sorted({s for k in keys for s in CONFIGS[k][1]})
    with ThreadPoolExecutor(max_workers=2) as pool:
        p_task = pool.submit(score_members, "plana", p_seeds, records, None, split)
        r_task = pool.submit(score_members, "r2d", r_seeds, records, store, split)
        p_scores, r_scores = p_task.result(), r_task.result()

    acc = {k: Accum() for k in keys}
    for index, (name, seq, truth) in enumerate(records):
        mask = valid_pair_mask(seq)
        for k, (ps, rs, weight) in ((k, CONFIGS[k]) for k in keys):
            sp = np.mean([p_scores[s][index] for s in ps], axis=0)
            sr = np.mean([r_scores[s][index] for s in rs], axis=0)
            combined = weight * sp + (1 - weight) * sr
            pred = set(nussinov_map(np.where(mask, combined, -np.inf), mask))
            acc[k].add(name, seq, truth, pred, mask)
    return acc


def write_pairs(out, phase, acc):
    dest = out.with_name(f"{out.stem}.{phase}.pairs.json.gz")
    tmp = dest.with_name(dest.name + ".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump({k: a.pairs for k, a in acc.items()}, f, separators=(",", ":"))
    tmp.replace(dest)
    return str(dest)


def save(out, report):
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


def locked_selection(report):
    s = report.get("vl0_selection", {})
    curve = s.get("curve", {})
    if (report.get("schema_version") != 2 or report.get("subset_limit") != 0
            or set(curve) != set(CONFIGS) or any(row.get("n_sequences") != 196 for row in curve.values())):
        raise ValueError("eval requires an existing full VL0 selection from this protocol")
    winner = max(CONFIGS, key=lambda k: curve[k]["micro_f1"])
    if s.get("selected_config") != winner:
        raise ValueError("saved VL0 winner disagrees with its score curve")
    return winner


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--phase", choices=["select", "eval", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="engineering subset only")
    args = ap.parse_args()
    if args.limit < 0 or (args.phase == "eval" and args.limit):
        ap.error("standalone eval requires the complete locked selection")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.phase == "eval":
        report = json.loads(args.out.read_text())
        selected = locked_selection(report)
    else:
        report = {"schema_version": 2, "device": "cuda", "gpu_name": torch.cuda.get_device_name(0),
                  "subset_limit": args.limit, "protocol": "select_by_VL0_micro_then_descriptive_official_reference",
                  "configs": {k: {"plana": p, "r2d": r, "w_plana": w} for k, (p, r, w) in CONFIGS.items()},
                  "checkpoints": {key: {s: str(p) for s, p in group.items()} for key, group in (("plana", PLANA), ("r2d", R2D))}}
        records = read_records(VL0, 196, args.limit)
        acc = run(records, "bprna_vl0", list(CONFIGS))
        curve = {k: a.summary() for k, a in acc.items()}
        if not args.limit:
            reference = json.loads(VL0_REFERENCE.read_text())["vl0_selection"]["nussinov_baseline"]
            if any(curve[BASELINE][k] != reference[k] for k in ("tp", "fp", "fn")):
                raise RuntimeError(f"VL0 baseline counts disagree with {VL0_REFERENCE}: {curve[BASELINE]}")
        selected = max(CONFIGS, key=lambda k: curve[k]["micro_f1"])
        report["vl0_selection"] = {"curve": curve, "selected_config": selected,
                                   "selected_micro_f1": curve[selected]["micro_f1"], "baseline_micro_f1": curve[BASELINE]["micro_f1"],
                                   "pairs_path": write_pairs(args.out, "vl0", acc),
                                   "paired_macro_f1_ci": paired_ci(acc[selected], acc[BASELINE])}
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        save(args.out, report)
        print(f"VL0_SELECTED={selected} micro_f1={curve[selected]['micro_f1']:.8f}", flush=True)
        if args.phase == "select" or args.limit:
            return
        selected = locked_selection(report)

    records = read_records(OFFICIAL, 5388, args.limit)
    frozen = json.loads(FROZEN.read_text())["per_sequence"]
    frozen_pairs = {r["name"]: {tuple(p) for p in r["pred_pairs"]} for r in frozen}
    if not args.limit and (len(frozen) != len(records) or set(frozen_pairs) != {n for n, _, _ in records}):
        raise ValueError("archived baseline records disagree with official reference")
    archived = Accum()
    for name, seq, truth in records:
        archived.add(name, seq, truth, frozen_pairs[name], valid_pair_mask(seq))
    if selected == BASELINE:
        acc = {BASELINE: archived}
    else:
        acc = run(records, "bprna_new", [BASELINE, selected])
    changed = [name for name, pairs in acc[BASELINE].pairs.items() if set(pairs) != frozen_pairs[name]]
    a, b = acc[selected], acc[BASELINE]
    candidate, baseline = a.summary(), b.summary()
    report["official_panel_heldout"] = {"n_sequences": len(records), "selected_config": selected,
                                        "selected": candidate, "baseline": baseline,
                                        "micro_f1_delta": candidate["micro_f1"] - baseline["micro_f1"],
                                        "paired_macro_f1_ci": paired_ci(a, b),
                                        "historical_baseline": archived.summary(),
                                        "historical_baseline_different_ids": changed,
                                        "archived_structure_identity": "mismatch" if changed else "matched",
                                        "paired_macro_vs_historical": paired_ci(a, archived),
                                        "baseline_source": str(FROZEN), "pairs_path": write_pairs(args.out, "official", acc)}
    report["cuda_peak_allocated_bytes"] = max(report.get("cuda_peak_allocated_bytes", 0), torch.cuda.max_memory_allocated())
    save(args.out, report)
    print(f"PANEL {selected} micro_f1={candidate['micro_f1']:.8f} baseline={baseline['micro_f1']:.8f}", flush=True)
    if changed:
        print(f"ARCHIVE_MISMATCH: {len(changed)} baseline structures differ; saved both comparisons", flush=True)


if __name__ == "__main__":
    main()
