#!/usr/bin/env python3
"""Independent readback verification of the full-rank embedding motif probe result.

Rebuilds TR1c truth from the source jsonl and the family panel registry (no import of
family_full_embedding_motif_probe or family_motif_probe), then rechecks every saved
prediction endpoint for legality / uniqueness / nesting, TP/FP/FN, per-family F1,
macro/micro aggregates, the four paired bootstrap contrasts (seed 20261204, 10000
resamples) and the top-level verdict, plus the training candidate count (1,282,359),
positive/negative counts (9,034 / 1,273,325), family counts (384/192/154), final
objective gradients (< 1e-7) and parameter counts (2596 / 2598).

Prints a compact JSON report to stdout. Exit code 0 means the readback verification
succeeded; a non-zero exit means verification failed. The experimental ``passed``
verdict is reported but does not by itself change the exit code: a consistent result
whose contrasts fail the threshold is still a verified readback.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261204
TOL = 1e-7
DIM = 1280
WIDTH = 2 * DIM
ARMS = ("embedding", "aligned", "shuffled")
CONTROLS = ("embedding", "shuffled")
CHEMISTRY = {"AU", "UA", "GC", "CG", "GU", "UG"}
MIN_SPAN = 3  # a pair (i, j) requires j - i > MIN_SPAN
BOOTSTRAP = 10000
DELTA_MIN = 0.02
FLOAT_TOL = 1e-12
EXPECTED = {"families": {"train": 384, "dev": 192, "confirm": 154},
            "train_candidates": 1282359, "n_positive": 9034, "n_negative": 1273325}
DATA = Path("/root/rna_jepa_data/ss_data/jsonl/bprna_tr1c.jsonl")
META = Path("/teams/HoulabData_1788502323/liucunyu/foldnar/model_dev_v1/tr1c_panel_records.jsonl.gz")
DEFAULT_FIT = HERE.parent / "交接文档/records/2026-12-03_bprna_review/family_probe.json.gz"
DEFAULT_CONFIRM = HERE.parent / "交接文档/records/2026-12-03_bprna_review/family_confirmation.json.gz"


def read_json(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def legal_pair(seq, i, j):
    return 0 <= i < j < len(seq) and j - i > MIN_SPAN and seq[i] + seq[j] in CHEMISTRY


def candidate_pairs(seq):
    codes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    table = np.zeros((256, 256), dtype=bool)
    for first, second in CHEMISTRY:
        table[ord(first), ord(second)] = True
    positions = np.arange(len(seq))
    mask = table[codes[:, None], codes[None, :]] & (
        positions[None, :] - positions[:, None] > MIN_SPAN)
    i, j = np.nonzero(np.triu(mask, k=1))
    return list(zip(i.tolist(), j.tolist()))


def structure_errors(pairs, seq):
    """Legality, endpoint uniqueness and nesting (non-crossing) of a predicted structure."""
    errors = []
    n = len(seq)
    endpoints = set()
    cleaned = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            errors.append(f"malformed predicted pair {pair!r}")
            continue
        i, j = pair
        if type(i) is not int or type(j) is not int:
            errors.append(f"non-integer predicted endpoints {pair!r}")
            continue
        if not 0 <= i < j < n:
            errors.append(f"predicted endpoints out of range or unordered: {pair!r}")
            continue
        if j - i <= MIN_SPAN:
            errors.append(f"predicted pair {pair!r} violates the minimum hairpin loop")
        if seq[i] + seq[j] not in CHEMISTRY:
            errors.append(f"predicted pair {pair!r} has illegal chemistry {seq[i] + seq[j]}")
        if i in endpoints or j in endpoints:
            errors.append(f"predicted endpoint shared by more than one pair: {pair!r}")
        endpoints.update((i, j))
        cleaned.append((i, j))
    if cleaned != sorted(cleaned):
        errors.append("pred_pairs are not sorted")
    stack = []
    for i, j in sorted(cleaned):
        while stack and stack[-1][1] < i:
            stack.pop()
        if stack and stack[-1][1] < j:
            errors.append(f"crossing (non-nested) predicted pairs {stack[-1]!r} and {(i, j)!r}")
            break
        stack.append((i, j))
    return errors


def rebuild_rows(splits, panel, source):
    """Reconstruct seq/truth for every registered family directly from the TR1c sources."""
    by_id = {}
    for record in panel:
        ident = record["sequence_id"]
        if ident in by_id:
            raise ValueError(f"duplicate sequence_id in family panel: {ident}")
        by_id[ident] = record
    rows = {}
    for name, families in splits.items():
        cohort = {}
        for family, ident in families.items():
            if ident not in by_id:
                raise ValueError(f"{name}/{family}: sequence_id {ident} absent from family panel")
            record = by_id[ident]
            if record["family_id"] != family:
                raise ValueError(f"{name}/{family}: panel family_id {record['family_id']} disagrees")
            index = record["source_row_index"]
            if not 0 <= index < len(source):
                raise ValueError(f"{name}/{family}: source_row_index {index} out of range")
            original = source[index]
            if (record["name"], record["length"]) != (original["name"], len(original["seq"])):
                raise ValueError(f"{name}/{family}: panel and TR1c source row disagree")
            assignment = "train" if name == "train" else "dev"
            if record.get("family_assignment") != assignment:
                raise ValueError(f"{name}/{family}: family_assignment {record.get('family_assignment')!r} != {assignment!r}")
            seq = original["seq"].upper().replace("T", "U")
            cohort[family] = {"sequence_id": ident, "seq": seq,
                              "truth": {tuple(pair) for pair in original["pairs"]}}
        rows[name] = cohort
    return rows


def bootstrap_paired(aligned_f1, control_f1):
    """Independent reimplementation of the paired family bootstrap (seed 20261204)."""
    keys = sorted(aligned_f1)
    diff = np.array([aligned_f1[k] - control_f1[k] for k in keys])
    rng = np.random.default_rng(SEED)
    boots = diff[rng.integers(len(diff), size=(BOOTSTRAP, len(diff)))].mean(axis=1)
    return {"delta_macro": float(diff.mean()),
            "ci95": np.percentile(boots, [2.5, 97.5]).tolist(), "n_families": len(keys)}


def close(a, b):
    return abs(a - b) <= FLOAT_TOL


def verify(result, pilot, hold, source, panel, expected=None, max_gradient=TOL):
    expected = EXPECTED if expected is None else expected
    errors = []

    def check(ok, message):
        if not ok:
            errors.append(message)
        return ok

    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    check(result.get("splits") == splits, "result splits differ from the pilot/confirmation files")
    for name, families in splits.items():
        check(len(families) == expected["families"][name],
              f"{name} family count {len(families)} != {expected['families'][name]}")
    for a, b in (("train", "dev"), ("train", "confirm"), ("dev", "confirm")):
        check(not (set(splits[a]) & set(splits[b])), f"families overlap between {a} and {b}")
        check(not (set(splits[a].values()) & set(splits[b].values())),
              f"sequence ids overlap between {a} and {b}")
    check(result.get("seed") == SEED, f"seed {result.get('seed')} != {SEED}")
    check(result.get("gradient_tolerance") == max_gradient,
          f"gradient_tolerance {result.get('gradient_tolerance')} != {max_gradient}")
    check(result.get("embedding_dim") == DIM, "embedding_dim != 1280")
    check(result.get("feature_width") == WIDTH, "feature_width != 2560")

    try:
        rows = rebuild_rows(splits, panel, source)
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        errors.append(f"truth reconstruction failed: {exc}")
        return {"verified": False, "error_count": len(errors), "errors": errors}

    candidates = {name: sum(len(candidate_pairs(row["seq"])) for row in cohort.values())
                  for name, cohort in rows.items()}
    for name in splits:
        check(result.get("n_candidates", {}).get(name) == candidates[name],
              f"n_candidates[{name}] {result.get('n_candidates', {}).get(name)} != recomputed {candidates[name]}")
    check(candidates["train"] == expected["train_candidates"],
          f"recomputed train candidates {candidates['train']} != {expected['train_candidates']}")
    n_positive = sum(1 for row in rows["train"].values()
                     for i, j in row["truth"] if legal_pair(row["seq"], i, j))
    n_negative = candidates["train"] - n_positive
    check(n_positive == expected["n_positive"],
          f"recomputed train positives {n_positive} != {expected['n_positive']}")
    check(n_negative == expected["n_negative"],
          f"recomputed train negatives {n_negative} != {expected['n_negative']}")

    check(set(result.get("fit", {})) == set(ARMS), "fit arms differ from embedding/aligned/shuffled")
    final_gradients = {}
    for arm in ARMS:
        details = result.get("fit", {}).get(arm, {})
        n_parameters = 36 + WIDTH + (0 if arm == "embedding" else 2)
        coefs = details.get("coefs", [])
        check(len(coefs) == n_parameters, f"fit[{arm}] coefficient count {len(coefs)} != {n_parameters}")
        check(result.get("n_parameters", {}).get(arm) == n_parameters,
              f"n_parameters[{arm}] != {n_parameters}")
        check(all(np.isfinite(coefs)), f"fit[{arm}] non-finite coefficients")
        history = details.get("history", [])
        check(bool(history), f"fit[{arm}] empty optimization history")
        check(all(np.isfinite(entry.get("loss", np.nan)) and
                  np.isfinite(entry.get("gradient_max_abs", np.nan)) for entry in history),
              f"fit[{arm}] non-finite loss/gradient history")
        if history:
            final = history[-1].get("gradient_max_abs", float("inf"))
            final_gradients[arm] = final
            check(final < max_gradient,
                  f"fit[{arm}] final gradient {final} not < {max_gradient}")
        check(details.get("stop_reason") == "full_objective_gradient_below_tolerance",
              f"fit[{arm}] stop_reason {details.get('stop_reason')!r}")
        check(details.get("n_positive") == n_positive,
              f"fit[{arm}] n_positive {details.get('n_positive')} != recomputed {n_positive}")
        check(details.get("n_negative") == n_negative,
              f"fit[{arm}] n_negative {details.get('n_negative')} != recomputed {n_negative}")

    split_passed, deltas = {}, {}
    for name in ("dev", "confirm"):
        measures = result.get(name, {})
        check(set(measures) >= set(ARMS) | {"paired", "passed"}, f"{name} missing arms/paired/passed")
        families = splits[name]
        f1_by_arm = {}
        for arm in ARMS:
            saved = measures.get(arm, {})
            per_family = saved.get("per_family", {})
            check(set(per_family) == set(families), f"{name}/{arm} per_family keys differ from the split")
            total_tp = total_fp = total_fn = 0
            f1s = []
            f1_by_family = {}
            for family, ident in families.items():
                if family not in per_family:
                    continue
                record, row = per_family[family], rows[name][family]
                check(record.get("id") == ident, f"{name}/{arm}/{family} id {record.get('id')!r} != {ident}")
                pairs = record.get("pred_pairs", [])
                for message in structure_errors(pairs, row["seq"]):
                    errors.append(f"{name}/{arm}/{family}: {message}")
                predicted = {tuple(pair) for pair in pairs
                             if isinstance(pair, (list, tuple)) and len(pair) == 2
                             and all(type(v) is int for v in pair)}
                truth = row["truth"]
                tp = len(predicted & truth)
                fp = len(predicted - truth)
                fn = len(truth - predicted)
                check((record.get("tp"), record.get("fp"), record.get("fn")) == (tp, fp, fn),
                      f"{name}/{arm}/{family} tp/fp/fn {(record.get('tp'), record.get('fp'), record.get('fn'))} != recomputed {(tp, fp, fn)}")
                f1 = 2 * tp / (2 * tp + fp + fn) if (predicted or truth) else 1.0
                check(close(record.get("f1", float("nan")), f1),
                      f"{name}/{arm}/{family} f1 {record.get('f1')} != recomputed {f1}")
                total_tp += tp
                total_fp += fp
                total_fn += fn
                f1s.append(f1)
                f1_by_family[family] = f1
            check((saved.get("tp"), saved.get("fp"), saved.get("fn")) == (total_tp, total_fp, total_fn),
                  f"{name}/{arm} aggregate tp/fp/fn != recomputed {(total_tp, total_fp, total_fn)}")
            check(close(saved.get("micro_precision", float("nan")), total_tp / max(1, total_tp + total_fp)),
                  f"{name}/{arm} micro_precision mismatch")
            check(close(saved.get("micro_recall", float("nan")), total_tp / max(1, total_tp + total_fn)),
                  f"{name}/{arm} micro_recall mismatch")
            check(close(saved.get("micro_f1", float("nan")), 2 * total_tp / max(1, 2 * total_tp + total_fp + total_fn)),
                  f"{name}/{arm} micro_f1 mismatch")
            macro = sum(f1s) / len(f1s) if f1s else float("nan")
            check(close(saved.get("macro_f1", float("nan")), macro),
                  f"{name}/{arm} macro_f1 {saved.get('macro_f1')} != recomputed {macro}")
            f1_by_arm[arm] = f1_by_family
        paired = measures.get("paired", {})
        check(set(paired) == set(CONTROLS), f"{name} paired keys differ from embedding/shuffled")
        recomputed_paired = {}
        for control in CONTROLS:
            if control not in paired or "aligned" not in f1_by_arm or control not in f1_by_arm:
                continue
            reference = bootstrap_paired(f1_by_arm["aligned"], f1_by_arm[control])
            recomputed_paired[control] = reference
            declared = paired[control]
            check(declared.get("n_families") == reference["n_families"],
                  f"{name}/paired/{control} n_families mismatch")
            check(close(declared.get("delta_macro", float("nan")), reference["delta_macro"]),
                  f"{name}/paired/{control} delta_macro {declared.get('delta_macro')} != recomputed {reference['delta_macro']}")
            ci = declared.get("ci95", [])
            check(isinstance(ci, list) and len(ci) == 2 and
                  all(close(a, b) for a, b in zip(ci, reference["ci95"])),
                  f"{name}/paired/{control} ci95 {ci} != recomputed {reference['ci95']}")
        verdict = all(e["delta_macro"] >= DELTA_MIN and e["ci95"][0] > 0
                      for e in recomputed_paired.values()) and len(recomputed_paired) == len(CONTROLS)
        split_passed[name] = verdict
        check(measures.get("passed") == verdict, f"{name} passed {measures.get('passed')} != recomputed {verdict}")
        deltas[name] = {control: {"delta_macro": e["delta_macro"], "ci95": e["ci95"]}
                        for control, e in recomputed_paired.items()}

    top_passed = bool(split_passed.get("dev") and split_passed.get("confirm"))
    check(result.get("passed") == top_passed, f"top-level passed {result.get('passed')} != recomputed {top_passed}")

    if errors:
        return {"verified": False, "error_count": len(errors), "errors": errors[:40]}
    return {"verified": True, "passed": top_passed,
            "families": {name: len(families) for name, families in splits.items()},
            "train_candidates": candidates["train"], "n_positive": n_positive, "n_negative": n_negative,
            "max_final_gradient": max(final_gradients.values()),
            "n_parameters": {arm: 36 + WIDTH + (0 if arm == "embedding" else 2) for arm in ARMS},
            "paired": deltas}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--fit", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--confirmation", type=Path, default=DEFAULT_CONFIRM)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--panel", type=Path, default=META)
    parser.add_argument("--expected", type=Path, default=None,
                        help="optional JSON override of the protocol expected counts (synthetic panels)")
    parser.add_argument("--max-gradient", type=float, default=TOL,
                        help="maximum accepted final gradient; default preserves the 1e-7 contract")
    args = parser.parse_args(argv)
    if not 0 < args.max_gradient <= 2.5e-7:
        parser.error("--max-gradient must be in (0, 2.5e-7]")
    try:
        result, pilot, hold = read_json(args.result), read_json(args.fit), read_json(args.confirmation)
        with args.data.open() as stream:
            source = [json.loads(line) for line in stream]
        with gzip.open(args.panel, "rt") as stream:
            panel = [json.loads(line) for line in stream]
        expected = json.loads(args.expected.read_text()) if args.expected else None
        report = verify(result, pilot, hold, source, panel, expected=expected,
                        max_gradient=args.max_gradient)
    except Exception as exc:
        print(json.dumps({"verified": False, "errors": [f"{type(exc).__name__}: {exc}"]},
                         separators=(",", ":")))
        return 1
    print(json.dumps(report, separators=(",", ":")))
    return 0 if report["verified"] else 1


if __name__ == "__main__":
    sys.exit(main())