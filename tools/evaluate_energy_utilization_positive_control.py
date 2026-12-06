#!/usr/bin/env python3
import argparse
import json
from datetime import date
from pathlib import Path


SCHEMA_VERSION = "rna.energy_utilization_positive_control.v1"
MINIMUM_EFFECT = 0.02
MECHANISMS = {
    "joint_training": "family_supervised_heads_20261204/resnet_seed0/development_gate.json",
    "fixed_score_calibration": "conditional_family_scores_20261204/seed0/development_gate.json",
    "capacity_aware_gating": "gated_family_scores_20261204/seed0/development_gate.json",
    "family_balanced_training": "family_balanced_heads_20261204/resnet_seed0/development_gate.json",
    "full_readout_residual_stack": "full_readout_stack_20261205/seed0/development_gate.json",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mechanism_summary(name, gate):
    paired = gate.get("paired", {})
    effects = {}
    for control, value in paired.items():
        effects[control] = {
            "n_families": value.get("n_families"),
            "delta_macro": value.get("delta_macro"),
            "ci95": value.get("ci95"),
            "meets_minimum_effect": (
                value.get("delta_macro") is not None
                and value.get("delta_macro") >= MINIMUM_EFFECT
                and value.get("ci95") is not None
                and value.get("ci95")[0] > 0
            ),
        }
    return {
        "mechanism": name,
        "seed": gate.get("seed", 0 if "seed0" in name or "stack" in name else None),
        "gate_passed": gate.get("passed"),
        "n_families": sorted({v.get("n_families") for v in paired.values() if v.get("n_families") is not None}),
        "effects": effects,
        "all_controls_below_threshold": all(not effect["meets_minimum_effect"] for effect in effects.values()),
    }


def build_adjudication(positive_control, gates, stratum_result):
    author = positive_control["systems"]["bpfold_author_release"]
    contra = positive_control["systems"]["contrafold_mea"]
    positive_control_pass = (
        positive_control.get("verdict") == "PASS_AUTHOR_RELEASE_REPRODUCED_AND_REPLAY_DISTINCT"
        and author["registry_match"]
        and contra["registry_match"]
        and author["metrics"]["micro_f1"] > contra["metrics"]["micro_f1"]
    )

    mechanisms = {name: mechanism_summary(name, gate) for name, gate in gates.items()}
    all_utilization_fail = all(item["all_controls_below_threshold"] for item in mechanisms.values())
    any_gate_passed = any(item["gate_passed"] for item in mechanisms.values())

    predictions = stratum_result.get("predictions", {})
    p1 = predictions.get("P1_stem_interior_gt_other", {})
    p2 = predictions.get("P2_wobble_gt_canonical", {})
    p2_pass = bool(p2.get("passed")) and p2.get("ci95", [None, None])[0] is not None and p2["ci95"][0] > 0
    p1_fail = not bool(p1.get("passed"))

    if not positive_control_pass:
        verdict = "BLOCKED_IMPLEMENTATION_OR_ASSET"
        interpretation = "The author-release positive control did not reproduce; fix assets, labels, or implementation before interpreting utilization failures."
        next_action = "Repair the positive-control path; do not develop a new method."
    elif any_gate_passed or not all_utilization_fail:
        verdict = "METHOD_GATE_OPEN"
        interpretation = "At least one tested utilization mechanism meets the preregistered threshold; reproduce it across seeds and an external cohort before claiming a method contribution."
        next_action = "Freeze the passing mechanism and run matched multi-seed plus external validation."
    else:
        verdict = "PASS_POSITIVE_CONTROL_AND_ARCHITECTURE_SPECIFIC_FAILURE"
        interpretation = "The published BPfold system can use motif energies, while the tested RiNALMo heads do not produce a practical gain; the failure is architecture/mechanism-specific rather than evidence that the feature has no information."
        next_action = "Do not add modules blindly. Either preregister a genuinely new utilization mechanism or commit to the evaluation/negative-results paper."

    return {
        "schema_version": SCHEMA_VERSION,
        "date": str(date.today()),
        "minimum_effect": MINIMUM_EFFECT,
        "positive_control": {
            "verdict": positive_control.get("verdict"),
            "author_release_micro_f1": author["metrics"]["micro_f1"],
            "contrafold_micro_f1": contra["metrics"]["micro_f1"],
            "author_minus_contrafold": author["metrics"]["micro_f1"] - contra["metrics"]["micro_f1"],
            "passed": positive_control_pass,
            "panel": "bpRNA-new official reference, 5388 sequences",
        },
        "utilization": {
            "panel": "346 family-disjoint development families, 4846 sequences",
            "seed": 0,
            "mechanisms": mechanisms,
            "all_controls_below_threshold": all_utilization_fail,
            "any_gate_passed": any_gate_passed,
        },
        "preregistered_stratum_predictions": {
            "P1_stem_interior_gt_other": p1,
            "P2_wobble_gt_canonical": p2,
            "P1_failed": p1_fail,
            "P2_passed": p2_pass,
        },
        "verdict": verdict,
        "interpretation": interpretation,
        "next_action": next_action,
        "limitations": [
            "The positive control is on bpRNA-new; utilization gates are on 346 development families, so this is not a same-panel causal comparison.",
            "RNA strong-model utilization evidence is seed 0 only.",
            "A failure under tested mechanisms does not establish that every strong architecture must fail.",
            "The P2 interval is positive but close to zero; P1 fails with a direction reversal.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-control", type=Path, required=True)
    parser.add_argument("--gates-root", type=Path, required=True)
    parser.add_argument("--stratum-result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    positive_control = load_json(args.positive_control)
    gates = {name: load_json(args.gates_root / relative) for name, relative in MECHANISMS.items()}
    stratum_result = load_json(args.stratum_result)
    result = build_adjudication(positive_control, gates, stratum_result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.out)
    print(json.dumps({"verdict": result["verdict"], "out": str(args.out)}, indent=2))


if __name__ == "__main__":
    main()
