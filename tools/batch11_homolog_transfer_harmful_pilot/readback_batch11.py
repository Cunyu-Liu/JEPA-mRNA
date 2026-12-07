#!/usr/bin/env python3
"""Independent readback for the batch11 homologous-transfer harmful pilot output.

Deliberately does NOT import any runner decision function: paired deltas and bootstrap
CIs are recomputed from stored per-family F1 with the registered recipe (seed 20261204,
10000 family draws), P1-P4 and the overall verdict are replayed from the preregistration,
Spearman rho is recomputed with an independent (unique-based) average-rank algorithm,
donor-table integrity and checkpoint identity are rechecked, and construction code hashes
must match the frozen preregistration.json. Any failed check -> exit code 1.
"""
import _bootstrap  # noqa: F401

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

import family_full_embedding_motif_probe as full  # protocol identity only, no runner decision code

HERE = Path(__file__).resolve().parent
BOOTSTRAP_SEED = 20261204
DRAWS = 10000
TOL = 1e-9


def read_json_gz(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paired_recompute(candidate, control):
    keys = sorted(candidate["per_family"])
    if keys != sorted(control["per_family"]):
        raise ValueError("paired family keys differ")
    diff = np.array([candidate["per_family"][k]["f1"] - control["per_family"][k]["f1"]
                     for k in keys])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = diff[rng.integers(len(diff), size=(DRAWS, len(diff)))].mean(axis=1)
    return {"delta_macro": float(diff.mean()),
            "ci95": np.percentile(boots, [2.5, 97.5]).tolist(), "n_families": len(keys)}


def close(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


def avg_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    starts = ends - counts
    return ((starts + ends - 1) / 2.0 + 1.0)[inverse]


def rho_recompute(first, second):
    r1, r2 = avg_ranks(first), avg_ranks(second)
    if len(r1) < 2 or r1.std() == 0 or r2.std() == 0:
        return 0.0
    return float(np.corrcoef(r1, r2)[0, 1])


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})

    @property
    def passed(self):
        return all(item["ok"] for item in self.items)

    def report(self):
        return {"verified": self.passed, "n_checks": len(self.items),
                "n_failed": sum(not item["ok"] for item in self.items), "checks": self.items}


def check_paired(checks, label, stored, candidate, control):
    recomputed = paired_recompute(candidate, control)
    ok = (close(stored["delta_macro"], recomputed["delta_macro"])
          and all(close(a, b) for a, b in zip(stored["ci95"], recomputed["ci95"]))
          and stored["n_families"] == recomputed["n_families"])
    checks.add(f"{label}.paired_recompute", ok,
               f"stored={stored['delta_macro']:.6g} recomputed={recomputed['delta_macro']:.6g}")
    return recomputed


def check_splits(checks, result, args):
    if args.splits_json:
        expected = json.loads(Path(args.splits_json).read_text())["splits"]
    else:
        pilot, hold = read_json_gz(args.fit), read_json_gz(args.confirmation)
        expected = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    checks.add("splits.identity", result["splits"] == expected)


def check_construction(checks, result, prereg):
    frozen = prereg.get("construction_sha256", {})
    for name, digest in result["construction_sha256"].items():
        current = sha256_file(HERE / name)
        checks.add(f"construction.{name}.matches_run", current == digest)
        if frozen:
            checks.add(f"construction.{name}.matches_prereg", frozen.get(name) == digest)


def check_protocol(checks, result):
    checks.add("protocol.seed", result["seed"] == BOOTSTRAP_SEED)
    checks.add("protocol.l2", result["l2"] == 0.001)
    checks.add("protocol.tol", result["gradient_tolerance"] == 1e-7)
    # OBJECTIVE_SCALE exists only in the local intermediate solver mirror; the remote
    # final version lacks it. The manifest must record the actual module value or null.
    expected_scale = getattr(full, "OBJECTIVE_SCALE", None)
    checks.add("protocol.objective_scale", result.get("objective_scale") == expected_scale,
               f"recorded={result.get('objective_scale')} module={expected_scale}")


def check_checkpoint(checks, path, arm, width, extra=None, expected_scale=None):
    record = read_json_gz(path)
    ok = (record.get("arm") == arm and record.get("seed") == BOOTSTRAP_SEED
          and record.get("l2") == 0.001 and record.get("gradient_tolerance") == 1e-7
          and len(record["fit"]["coefs"]) == 36 + width
          and record["fit"]["stop_reason"] == "full_objective_gradient_below_tolerance")
    if "objective_scale" in record:
        ok = ok and expected_scale is not None and record["objective_scale"] == expected_scale
    for key, value in (extra or {}).items():
        ok = ok and record.get(key) == value
    checks.add(f"checkpoint.{Path(path).name}.{arm}", ok)
    return record


def readback_homolog(run_dir, args, prereg):
    checks = Checks()
    result = read_json_gz(run_dir / "result.json.gz")
    checks.add("protocol.name", result["protocol"] == "batch11_homolog_transfer_harmful_positive_control")
    check_protocol(checks, result)
    check_splits(checks, result, args)
    check_construction(checks, result, prereg)
    train_ids = set(result["splits"]["train"].values())
    train_families = set(result["splits"]["train"])
    donors = result["donors"]
    table_rows = [json.loads(line) for line in (run_dir / "donor_table.jsonl").read_text().splitlines()]
    checks.add("donors.table_matches_result", table_rows == donors)
    checks.add("donors.count", len(donors) == sum(len(v) for v in result["splits"].values()))
    for record in donors:
        ident = record["query_sequence_id"]
        checks.add(f"donor.{ident}.in_train_pool", record["donor_sequence_id"] in train_ids)
        checks.add(f"donor.{ident}.not_self", record["donor_sequence_id"] != ident)
        checks.add(f"donor.{ident}.family_disjoint",
                   record["donor_family_id"] in train_families
                   and record["donor_family_id"] != record["query_family_id"]
                   and record["same_family"] is False)
        checks.add(f"donor.{ident}.ranges",
                   0.0 <= record["identity"] <= 1.0 and 0.0 <= record["coverage"] <= 1.0)
    for arm in ("embedding", "aligned", "shuffled"):
        cp = check_checkpoint(checks, run_dir / f"result.json.gz.arm-{arm}.json.gz", arm,
                              result["feature_width"] + (0 if arm == "embedding" else 2),
                              extra={"feature_hashes": result["feature_hashes"]},
                              expected_scale=getattr(full, "OBJECTIVE_SCALE", None))
        for cohort in ("dev", "confirm"):
            stored = result[cohort][arm]
            checks.add(f"{cohort}.{arm}.checkpoint_matches_result",
                       (stored["tp"], stored["fp"], stored["fn"]) ==
                       (cp[cohort]["tp"], cp[cohort]["fp"], cp[cohort]["fn"]))
    for cohort in ("dev", "confirm"):
        for control in ("embedding", "shuffled"):
            check_paired(checks, f"{cohort}.vs_{control}", result[cohort]["paired"][control],
                         result[cohort]["aligned"], result[cohort][control])
    predictions = result["predictions"]
    train_paired = paired_recompute(result["train_in_sample"]["aligned"],
                                    result["train_in_sample"]["embedding"])
    checks.add("P1.recompute", close(train_paired["delta_macro"],
                                     predictions["P1_train_apparent_complement"]["delta_macro"]))
    checks.add("P1.rule", predictions["P1_train_apparent_complement"]["met"] ==
               (train_paired["delta_macro"] >= 0.02))
    confirm_emb = paired_recompute(result["confirm"]["aligned"], result["confirm"]["embedding"])
    p2 = predictions["P2_confirm_harmful_primary"]
    checks.add("P2.recompute", close(confirm_emb["delta_macro"], p2["delta_macro"])
               and all(close(a, b) for a, b in zip(confirm_emb["ci95"], p2["ci95"])))
    checks.add("P2.rule", p2["met"] == (confirm_emb["delta_macro"] <= -0.02
                                        and confirm_emb["ci95"][1] < 0))
    confirm_shuf = paired_recompute(result["confirm"]["aligned"], result["confirm"]["shuffled"])
    p4 = predictions["P4_shuffle_relieves_harm"]
    checks.add("P4.recompute", close(confirm_shuf["delta_macro"], p4["delta_macro"])
               and all(close(a, b) for a, b in zip(confirm_shuf["ci95"], p4["ci95"])))
    checks.add("P4.rule", p4["met"] == (confirm_shuf["delta_macro"] < 0
                                        and confirm_shuf["ci95"][1] < 0))
    per_family_delta = {f: result["confirm"]["aligned"]["per_family"][f]["f1"]
                        - result["confirm"]["embedding"]["per_family"][f]["f1"]
                        for f in result["confirm"]["aligned"]["per_family"]}
    identities = {d["query_family_id"]: d["identity"] for d in donors if d["cohort"] == "confirm"}
    keys = sorted(per_family_delta, key=lambda k: (identities[k], k))
    delta = np.array([per_family_delta[k] for k in keys])
    ident = np.array([identities[k] for k in keys])
    half = len(keys) // 2
    p3 = predictions["P3_harm_increases_as_identity_drops"]
    rho = rho_recompute(ident, delta)
    checks.add("P3.split_keys", p3["low_identity_keys"] == keys[:half]
               and p3["high_identity_keys"] == keys[half:])
    checks.add("P3.halves", close(p3["delta_low_identity_half"], delta[:half].mean())
               and close(p3["delta_high_identity_half"], delta[half:].mean()))
    checks.add("P3.rho", close(p3["spearman_rho"], rho))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = [rho_recompute(ident[take], delta[take])
             for take in (rng.integers(len(keys), size=len(keys)) for _ in range(DRAWS))]
    ci = np.quantile(boots, [0.025, 0.975]).tolist()
    checks.add("P3.rho_ci", all(close(a, b) for a, b in zip(p3["spearman_ci95"], ci)))
    checks.add("P3.rule", p3["met"] == (rho > 0 and delta[:half].mean() <= delta[half:].mean() - 0.01))
    expected_verdict = ("harmful_positive_control_confirmed" if (p2["met"] and p4["met"])
                        else "no_harmful_signal_at_observed_identities" if not p2["met"]
                        else "harmful_signal_P4_not_met")
    checks.add("verdict", result["verdict"] == expected_verdict)
    weak = [d for d in donors if d["cohort"] == "confirm" and d["coverage"] < 0.5]
    checks.add("weak_alignment_flag",
               result["weak_alignment_instrument"] == (len(weak) > 0.5 * len(result["splits"]["confirm"])))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--confirmation", type=Path)
    parser.add_argument("--splits-json", type=Path)
    parser.add_argument("--prereg", type=Path, default=HERE / "preregistration.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.splits_json is None and (args.fit is None or args.confirmation is None):
        parser.error("need --fit/--confirmation or --splits-json")
    prereg = json.loads(args.prereg.read_text()) if args.prereg.exists() else {}
    checks = readback_homolog(args.run_dir, args, prereg)
    report = checks.report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"verified": report["verified"], "n_checks": report["n_checks"],
                      "n_failed": report["n_failed"]}), flush=True)
    if not report["verified"]:
        for item in report["checks"]:
            if not item["ok"]:
                print("FAILED:", item["check"], item["detail"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()