"""Independent readback for the task 1 calibration pilot.

Reconstructs the frozen construction hashes, recomputes per-family F1 from the
saved predicted pairs against reloaded truth (independent of the solver),
recomputes paired deltas/CIs/verdicts and the recovery endpoints, and checks
checkpoint identity. Any failed check -> exit 1; results must not be cited.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

import common
import injection_features as inj
from common import compare, verdict
from scientific_feature_audit import classify_effects, write_json

DELTA_PRIMARY = 0.04


def _f1_from_pairs(pred_pairs, truth):
    pairs = {tuple(p) for p in pred_pairs}
    tp, fp, fn = len(pairs & truth), len(pairs - truth), len(truth - pairs)
    f1 = 2 * tp / (2 * tp + fp + fn) if (pairs or truth) else 1.0
    return tp, fp, fn, f1


def _recompute_measure(saved_measure, rows):
    truth_by_id = {r["sequence_id"]: r["truth"] for r in rows}
    per_family = {}
    for fam, rec in saved_measure["per_family"].items():
        truth = truth_by_id[rec["id"]]
        tp, fp, fn, f1 = _f1_from_pairs(rec["pred_pairs"], truth)
        per_family[fam] = {"id": rec["id"], "tp": tp, "fp": fp, "fn": fn, "f1": f1}
    macro = float(np.mean([r["f1"] for r in per_family.values()]))
    return {"per_family": per_family, "macro_f1": macro}


def verify(out_dir, rows_by_cohort, projected, table, delta=DELTA_PRIMARY,
           block=common.BLOCK, categories=inj.CATEGORIES):
    out_dir = Path(out_dir)
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    with gzip.open(out_dir / "result.json.gz", "rt") as stream:
        result = json.load(stream)
    constructions = json.loads((out_dir / "construction_manifest.json").read_text())

    # 0. objective_scale must match the LIVE solver module attribute (absent=None passes;
    #    a fabricated default is rejected). Checkpoints are pilot-local atomic helpers.
    live_scale = common.solver_objective_scale()
    check("objective_scale_matches_live_module",
          result.get("objective_scale") == live_scale,
          f"recorded={result.get('objective_scale')} live={live_scale}")

    # 1. Construction hashes reconstructed independently.
    for category in categories:
        _, manifest = inj.construct(category, rows_by_cohort, projected, table, block)
        saved = constructions[category]["construction_sha256"]
        check(f"construction_hash_{category}", manifest["construction_sha256"] == saved,
              f"saved={saved[:16]} rebuilt={manifest['construction_sha256'][:16]}")

    # 2. Checkpoint identity + per-family F1 recompute.
    emb_payload = common.read_arm_checkpoint(out_dir / "arm-embedding.json.gz", "embedding")
    check("checkpoint_identity_embedding", True)
    recomputed = {"embedding": {}}
    for cohort in ("dev", "confirm"):
        recomputed["embedding"][cohort] = _recompute_measure(emb_payload[cohort], rows_by_cohort[cohort])
        saved_macro = result["cells"][categories[0]][cohort]["absolute_macro_f1"]["embedding"]
        check(f"macro_f1_embedding_{cohort}",
              math.isclose(recomputed["embedding"][cohort]["macro_f1"], saved_macro, abs_tol=1e-9))
    for category in categories:
        recomputed[category] = {}
        for arm in ("aligned", "shuffled"):
            payload = common.read_arm_checkpoint(
                out_dir / f"arm-{category}-{arm}.json.gz", arm)
            check(f"checkpoint_identity_{category}_{arm}", True)
            for cohort in ("dev", "confirm"):
                rm = _recompute_measure(payload[cohort], rows_by_cohort[cohort])
                recomputed[category].setdefault(cohort, {})[arm] = rm
                saved_macro = result["cells"][category][cohort]["absolute_macro_f1"][arm]
                check(f"macro_f1_{category}_{arm}_{cohort}",
                      math.isclose(rm["macro_f1"], saved_macro, abs_tol=1e-9))

    # 3. Paired deltas/CIs/verdicts recomputed from recomputed F1.
    for category in categories:
        for cohort in ("dev", "confirm"):
            ali = recomputed[category][cohort]["aligned"]
            shu = recomputed[category][cohort]["shuffled"]
            emb = recomputed["embedding"][cohort]
            effects = common.effects_two_controls(ali, emb, shu)
            saved_effects = result["cells"][category][cohort]["effects"]
            for control in ("embedding", "shuffled"):
                check(f"delta_{category}_{control}_{cohort}",
                      math.isclose(effects[control]["delta"], saved_effects[control]["delta"], abs_tol=1e-9))
                check(f"ci_{category}_{control}_{cohort}",
                      all(math.isclose(a, b, abs_tol=1e-9)
                          for a, b in zip(effects[control]["ci95"], saved_effects[control]["ci95"])))
            v = verdict(effects, delta)
            check(f"verdict_{category}_{cohort}", v == result["cells"][category][cohort]["verdict"],
                  f"rebuilt={v} saved={result['cells'][category][cohort]['verdict']}")

    # 4. Recovery endpoints recomputed.
    recovered = []
    for category in categories:
        expected = inj.EXPECTED_VERDICT[category]
        for cohort in ("dev", "confirm"):
            v = result["cells"][category][cohort]["verdict"]
            ok = (v in ("redundant", "inconclusive")) if expected == "null" else (v == expected)
            recovered.append(ok)
    accuracy = float(np.mean(recovered))
    check("verdict_recovery_accuracy",
          math.isclose(accuracy, result["summary"]["verdict_recovery_accuracy"], abs_tol=1e-9))
    null_flags = []
    for category, arm in (("Z", "aligned"), ("Z", "shuffled"), ("R", "aligned"),
                          ("R", "shuffled"), ("S", "shuffled"), ("H", "shuffled")):
        if category not in categories:
            continue
        for cohort in ("dev", "confirm"):
            cand = recomputed[category][cohort][arm]
            eff = common.effects_single_control(cand, recomputed["embedding"][cohort])
            null_flags.append(classify_effects(eff, delta) == "complement")
    rate = float(np.mean(null_flags)) if null_flags else None
    saved_rate = result["summary"]["false_complement_rate_null_arms"][f"delta_{delta}"]["rate"]
    check("false_complement_rate",
          (rate is None and saved_rate is None)
          or (rate is not None and saved_rate is not None and math.isclose(rate, saved_rate, abs_tol=1e-9)))

    verified = all(c["ok"] for c in checks)
    report = {"verified": verified, "n_checks": len(checks),
              "n_failed": sum(not c["ok"] for c in checks), "checks": checks,
              "synthetic": result.get("synthetic", False)}
    write_json(out_dir / "independent_readback.json", report)
    print(json.dumps({"verified": verified, "n_checks": len(checks),
                      "n_failed": report["n_failed"]}), flush=True)
    return verified


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True)
    ap.add_argument("--confirmation", type=Path, required=True)
    ap.add_argument("--table", type=Path, default=Path(common.TABLE))
    ap.add_argument("--delta", type=float, default=DELTA_PRIMARY)
    ap.add_argument("--block", type=int, default=common.BLOCK)
    args = ap.parse_args()
    pilot, hold = common.read_json(args.fit), common.read_json(args.confirmation)
    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    rows = common.load_rows(splits)
    embeddings = common.read_embeddings([r for cohort in rows.values() for r in cohort])
    projected, _, _, _, _ = common.full.project(rows["train"], embeddings, device="cpu")
    del embeddings
    table = common.BPfoldEnergyTable(args.table)
    ok = verify(args.run_dir, rows, projected, table, args.delta, args.block)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()