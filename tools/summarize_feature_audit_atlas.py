#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root
    benchmark = load(args.benchmark)
    turner = load(root / "turner_full_embedding_probe_20261207/independent_verification.json")
    stratified = load(root / "stratified_energy_calibration_20261206/seed0/independent_verification.json")
    msa = load(root / "msa_covariance_audit_20261207/coverage_audit.json")
    dms = load(root / "shape_audit_20261207/dms_probe_independent_verification.json")
    with gzip.open(root / "homolog_transfer_harmful_pilot_20261207/result.json.gz", "rt", encoding="utf-8") as stream:
        homolog = json.load(stream)

    rows = [
        {
            "feature": "BPfold motif energy",
            "task": "RNA secondary structure",
            "representation": "frozen RiNALMo-giga + NucleicBERT cross-backbone, full-rank linear readout",
            "label_source": "TR1c database + temporal PDB/DSSR",
            "verdict": "complement",
            "effect": "+0.0979 / +0.0867 on temporal PDB",
            "practical_utilization": "not detected; mechanism dissection attributes the gap to capacity-driven redundancy",
            "limitation": "weak-readout absolute performance below strong baselines",
        },
        {
            "feature": "Hydrophobic moment",
            "task": "Protein secondary structure",
            "representation": "frozen ESM-2 35M, linear readout",
            "label_source": "CB513",
            "verdict": "redundant",
            "effect": "+0.00023 / +0.00019 per-protein Q3",
            "practical_utilization": "not applicable; fixed-epoch three-seed audit",
            "limitation": "18 development proteins; early-stop harmful was selection-sensitive",
        },
        {
            "feature": "Hydrophobic moment",
            "task": "Transmembrane-domain segmentation",
            "representation": "frozen ESM-2 35M, linear readout",
            "label_source": "CC BY 4.0 membrane topology dataset",
            "verdict": "redundant",
            "effect": "+0.00041 / +0.00037 per-protein balanced accuracy",
            "practical_utilization": "not applicable; fixed-epoch three-seed audit",
            "limitation": "500 proteins >1024 aa excluded",
        },
        {
            "feature": "Turner thermodynamic probabilities",
            "task": "RNA secondary structure",
            "representation": "frozen RiNALMo-giga + NucleicBERT cross-backbone, full-rank linear readout",
            "label_source": "TR1c family-disjoint dev/confirm",
            "verdict": "fail_or_inconclusive",
            "effect": "dev -0.0105 / -0.0108; confirm -0.0078 / -0.0126",
            "practical_utilization": "not tested; primary gate failed",
            "limitation": "does not generalize BPfold complementarity to a second thermodynamic feature",
        },
        {
            "feature": "Pair-type-stratified BPfold calibration",
            "task": "RNA secondary structure",
            "representation": "frozen supervised RiNALMo head + stratified calibration",
            "label_source": "TR1c family-disjoint development",
            "verdict": "fail",
            "effect": "+0.00484 vs no-energy; +0.00266 vs shuffled; -0.00187 vs global",
            "practical_utilization": "not detected",
            "limitation": "wobble mechanism contrast crossed zero",
        },
        {
            "feature": "Rfam MSA covariance",
            "task": "RNA secondary structure",
            "representation": "planned full-rank RiNALMo readout",
            "label_source": "locked temporal PDB/DSSR",
            "verdict": "inconclusive_design_underpowered",
            "effect": "no fit; family coverage 13.0% primary / 15.1% sensitivity",
            "practical_utilization": "not tested",
            "limitation": "below preregistered 50% coverage gate",
        },
        {
            "feature": "Experimental DMS reactivity",
            "task": "RNA secondary structure",
            "representation": "frozen RiNALMo-giga + NucleicBERT cross-backbone, full-rank linear readout",
            "label_source": "independent PDB/DSSR labels for six RNA clusters",
            "verdict": "fail_or_inconclusive",
            "effect": "+0.01431 vs embedding; +0.01428 vs shuffled",
            "practical_utilization": "not detected at delta=0.02",
            "limitation": "six clusters; intervals cross zero; low absolute F1",
        },
        {
            "feature": "Homology transfer",
            "task": "RNA secondary structure",
            "representation": "frozen RiNALMo-giga + NucleicBERT cross-backbone, full-rank linear readout",
            "label_source": "TR1c family-disjoint dev/confirm; donor labels from train representatives",
            "verdict": "fail_or_inconclusive",
            "effect": (f"confirm {homolog['predictions']['P2_confirm_harmful_primary']['delta_macro']:+.5f} vs embedding; "
                       f"{homolog['predictions']['P4_shuffle_relieves_harm']['delta_macro']:+.5f} vs shuffled; no harmful signal"),
            "practical_utilization": "not detected; intended harmful positive control failed",
            "limitation": "observed donor identities did not induce harm",
        },
    ]
    counts = {}
    for row in rows:
        counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
    atlas = {
        "schema_version": "scientific_feature_audit_atlas.v2",
        "n_cases": len(rows),
        "verdict_counts": counts,
        "rows": rows,
        "mechanism_dissection": {
            "question": "Why does the strong head not utilize the probe-complementary BPfold signal?",
            "preregistration": "docs/plans/2026-12-09-utilization-mechanism-dissection.md",
            "hypotheses": [
                {"name": "prior redundancy", "test": "E0 conditional probe; E1 prior-free head", "verdict": "rejected", "evidence": "BPfold complements given Turner +0.0551/+0.0596; prior-free head dev +0.0002, temporal +0.0007"},
                {"name": "injection point", "test": "E2 pre-calibration BPfold prior", "verdict": "rejected", "evidence": "dev -0.0007; temporal +0.0018"},
                {"name": "checkpoint selection", "test": "E3-lite final-epoch transfer", "verdict": "rejected", "evidence": "energy arms degrade at epoch 6; no-energy head OOD 0.6403->0.6568"},
                {"name": "capacity-driven redundancy", "test": "positive score-energy probe", "verdict": "supported", "evidence": "deep score energy partial R2 0.021 < readout 0.046, but truth full R2 0.081 > 0.056"}
            ],
            "conclusion": "Probe complementarity need not transfer to a stronger model that extracts additional structure information from the same representation; the feature becomes marginally redundant rather than literally absorbed.",
            "cross_backbone_replication": {"backbone": "NucleicBERT (1024-dim)", "dev_aligned_minus_embedding": 0.178, "confirm_aligned_minus_embedding": 0.180, "passed": True, "verified": True, "note": "effect scales inversely with backbone strength: NucleicBERT +0.18 > RiNALMo +0.064 > deep head ~0", "artifacts": "records/cross_backbone_nucleicbert_20261210/"},
            "cross_dataset_replication": {"datasets": [{"name": "ArchiveII (<=500nt)", "dev": 0.082, "confirm": 0.116}, {"name": "TestSetB", "dev": 0.034, "confirm": 0.040}], "passed": True, "verified": True, "note": "complementarity replicates on 3 independent datasets (TR1c, ArchiveII, TestSetB); effect scales inversely with readout strength", "artifacts": ["records/archiveii_cross_dataset_le500_20261210/", "records/testsetb_cross_dataset_20261210/"]},
            "artifacts": "records/utilization_mechanism_20261209/ (E0 joint probe, E1/E2 gates and temporal transfers with independent readback, absorption_probe.json)",
            "code_commits": ["a37cf35", "79e48b1", "7fcb166", "d1e8bb8"]
        },
        "synthesis": [
            "Domain relevance does not imply incremental information after a foundation representation.",
            "Information complementarity in a weak readout does not imply practical strong-model utilization; a preregistered dissection attributes the gap to capacity-driven redundancy.",
            "BPfold complementarity is backbone-general (RiNALMo, NucleicBERT) and dataset-general (TR1c, ArchiveII, TestSetB), scaling inversely with representation strength, consistent with capacity-driven redundancy.",
            "Label independence, coverage and checkpoint selection can dominate apparent feature effects.",
            "A useful audit must preserve positive, redundant, harmful, inconclusive and design-underpowered outcomes.",
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(atlas, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Scientific Feature Audit Atlas", "", "| Feature | Task | Verdict | Effect | Practical utilization | Main limitation |", "|---|---|---|---|---|---|"]
    for row in rows:
        lines.append("| {feature} | {task} | {verdict} | {effect} | {practical_utilization} | {limitation} |".format(**row))
    lines.extend(["", "## Synthesis", ""] + [f"- {item}" for item in atlas["synthesis"]])
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n_cases": len(rows), "verdict_counts": counts}, indent=2))


if __name__ == "__main__":
    main()
