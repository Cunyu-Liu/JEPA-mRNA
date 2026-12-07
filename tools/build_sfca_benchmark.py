#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

from scientific_feature_audit import RULE_VERSION, classify_effects


def load_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rna-result", type=Path, required=True)
    parser.add_argument("--protein-summary", type=Path, required=True)
    parser.add_argument("--protein-consolidated", type=Path, required=True)
    parser.add_argument("--membrane-summary", type=Path, required=True)
    parser.add_argument("--membrane-consolidated", type=Path, required=True)
    parser.add_argument("--membrane-provenance", type=Path, required=True)
    parser.add_argument("--stratum-result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rna = load_json(args.rna_result)
    protein_summary = load_json(args.protein_summary)
    protein = load_json(args.protein_consolidated)
    membrane_summary = load_json(args.membrane_summary)
    membrane = load_json(args.membrane_consolidated)
    provenance = load_json(args.membrane_provenance)
    stratum_result = load_json(args.stratum_result) if args.stratum_result else None

    rna_methods = rna["panels"]["primary"]["pairs"]["methods"]
    rna_effects = {
        "representation_only": {"delta": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_embedding"]["delta_macro"],
                                "ci95": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_embedding"]["ci95"]},
        "shuffled": {"delta": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_shuffled"]["delta_macro"],
                     "ci95": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_shuffled"]["ci95"]},
    }
    protein_effects = {"no_moment": protein["paired"]["no_moment"],
                       "shuffled": protein["paired"]["shuffled"]}
    membrane_effects = {"no_moment": membrane["paired"]["no_moment"],
                        "shuffled": membrane["paired"]["shuffled"]}

    benchmark = {
        "schema_version": "1.0",
        "name": "Scientific Feature Complementarity Audit Benchmark",
        "date": "2026-12-07",
        "verdict_rules": {
            "rule_version": RULE_VERSION,
            "complement": "all aligned-minus-control deltas >= minimum_effect and interval lower bounds >= minimum_effect",
            "redundant": "all intervals include 0, upper bounds < minimum_effect and lower bounds > -minimum_effect",
            "harmful": "at least one delta <= -minimum_effect and interval upper bound < 0",
            "mixed": "at least one established gain and one established harm",
            "inconclusive": "all other cases",
        },
        "tasks": [
            {
                "id": "rna_motif_energy",
                "task": "RNA secondary-structure prediction",
                "representation": "frozen RiNALMo-giga 1280-d",
                "feature": "BPfold motif energy at native pair positions",
                "permutation": "within sequence, directed pair type and span bin",
                "primary_metric": "group_mean_pair_f1",
                "minimum_effect": 0.02,
                "bootstrap_unit": "structure_group",
                "data": {"primary_chains": 46, "primary_groups": 33,
                         "sensitivity_chains": 86, "sensitivity_groups": 67,
                         "earlier_chains": 181, "earlier_groups": 86},
                "absolute_results": {arm: {"group_mean_f1": rna_methods[arm]["family_group_mean"],
                                            "pooled_f1": rna_methods[arm]["micro_f1"]}
                                     for arm in ("full_readout_embedding", "full_readout_shuffled", "full_readout_aligned")},
                "effects": rna_effects,
                "verdict": classify_effects(rna_effects, 0.02),
                "strong_model_utilization": "no practical gain detected for four development mechanisms or the same-panel frozen-head diagnostic at threshold 0.02",
                "preregistered_stratum_predictions": stratum_result["predictions"] if stratum_result else None,
            },
            {
                "id": "protein_hydrophobic_moment_ss",
                "task": "protein secondary-structure prediction",
                "representation": "frozen ESM-2 35M",
                "feature": "11-residue hydrophobic moment",
                "permutation": "within protein and amino-acid type",
                "primary_metric": "per_protein_q3",
                "minimum_effect": 0.005,
                "bootstrap_unit": "protein",
                "data": {"train": 10753, "dev": 18, "test": 509,
                         "license": "not explicit; internal evidence only"},
                "absolute_results": protein_summary["across_fixed_seeds"]["test_q3"],
                "effects": protein_effects,
                "verdict": classify_effects(protein_effects, 0.005),
                "selection_sensitivity": "early-stop harmful verdict disappears under fixed-epoch three-seed evaluation",
            },
            {
                "id": "membrane_hydrophobic_moment_tmd",
                "task": "transmembrane-domain segmentation",
                "representation": "frozen ESM-2 35M 480-d",
                "feature": "11-residue hydrophobic moment",
                "permutation": "within protein and amino-acid type",
                "primary_metric": "per_protein_balanced_accuracy",
                "minimum_effect": 0.01,
                "bootstrap_unit": "protein",
                "data": {"train": 3464, "dev": 433, "test": 458,
                         "homology_clusters": 3794, "cluster_overlap": 0,
                         "license": provenance["license"], "source": provenance["source_url"]},
                "absolute_results": membrane_summary["across_seeds"]["balanced_accuracy"],
                "effects": membrane_effects,
                "verdict": classify_effects(membrane_effects, 0.01),
            },
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(benchmark, indent=2, allow_nan=False) + "\n")
    print(json.dumps(benchmark, indent=2))


if __name__ == "__main__":
    main()
