#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

from scientific_feature_audit import AuditSpec, classify_effects, write_json


def load_json(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rna-result", type=Path, required=True)
    parser.add_argument("--protein-result", type=Path, required=True)
    parser.add_argument("--membrane-result", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rna_spec = AuditSpec(
        name="rna_motif_energy",
        task="RNA secondary structure",
        representation="frozen RiNALMo-giga 1280-d",
        feature="BPfold motif energy",
        permutation_strata=["directed_pair_type", "span_bin"],
        primary_metric="group_mean_pair_f1",
        minimum_effect=0.02,
        bootstrap_unit="structure_group",
        external_cohort="temporal_pdb",
    )
    protein_spec = AuditSpec(
        name="protein_hydrophobic_moment",
        task="protein secondary structure",
        representation="frozen ESM-2 35M",
        feature="11-residue hydrophobic moment",
        permutation_strata=["amino_acid"],
        primary_metric="per_protein_q3",
        minimum_effect=0.005,
        bootstrap_unit="protein",
        external_cohort="CB513",
    )
    rna = load_json(args.rna_result)
    protein = json.loads(args.protein_result.read_text())
    rna_effects = {
        "representation_only": {
            "delta": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_embedding"]["delta_macro"],
            "ci95": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_embedding"]["ci95"],
        },
        "shuffled": {
            "delta": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_shuffled"]["delta_macro"],
            "ci95": rna["panels"]["primary"]["pairs"]["paired"]["full_readout_shuffled"]["ci95"],
        },
    }
    protein_effects = {
        "no_moment": protein["paired"]["no_moment"],
        "shuffled": protein["paired"]["shuffled"],
    }
    cases = [
        {"spec": rna_spec.to_dict(), "effects": rna_effects,
         "verdict": classify_effects(rna_effects, rna_spec.minimum_effect)},
        {"spec": protein_spec.to_dict(), "effects": protein_effects,
         "verdict": classify_effects(protein_effects, protein_spec.minimum_effect)},
    ]
    if args.membrane_result:
        membrane = json.loads(args.membrane_result.read_text())
        membrane_spec = AuditSpec(
            name="membrane_hydrophobic_moment",
            task="transmembrane domain segmentation",
            representation="frozen ESM-2 35M 480-d",
            feature="11-residue hydrophobic moment",
            permutation_strata=["amino_acid"],
            primary_metric="per_protein_balanced_accuracy",
            minimum_effect=0.01,
            bootstrap_unit="protein",
            external_cohort="homology_disjoint_test",
        )
        membrane_effects = {"no_moment": membrane["paired"]["no_moment"],
                            "shuffled": membrane["paired"]["shuffled"]}
        cases.append({"spec": membrane_spec.to_dict(), "effects": membrane_effects,
                      "verdict": classify_effects(membrane_effects, membrane_spec.minimum_effect)})
    output = {"framework": "scientific_feature_complementarity_audit", "cases": cases}
    write_json(args.out, output)
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
