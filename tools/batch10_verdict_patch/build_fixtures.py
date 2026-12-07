#!/usr/bin/env python3
"""Extract every recorded classify_effects verdict from local records into a
regression fixture with provenance. Where a stored label exists it is copied
verbatim; where only effects are recorded (early-stop protein run) the label is
derived with the ORIGINAL rule and marked derived=true.
"""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RECORDS = ROOT / "交接文档" / "records"

spec = importlib.util.spec_from_file_location(
    "original_sfa", HERE / "fixtures" / "original_scientific_feature_audit_pre_patch.py")
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

entries = []


def add(entry_id, source, effects, threshold, recorded=None):
    derived = recorded is None
    expected = original.classify_effects(effects, threshold) if derived else recorded
    if not derived:
        recomputed = original.classify_effects(effects, threshold)
        if recomputed != recorded:
            raise SystemExit(f"fixture fidelity failure for {entry_id}: stored={recorded} original={recomputed}")
    entries.append({"id": entry_id, "source": str(source), "effects": effects,
                    "threshold": threshold, "expected_original": expected, "derived": derived})


benchmark = RECORDS / "SFCA_BENCHMARK.json"
for task in json.loads(benchmark.read_text())["tasks"]:
    add(f"benchmark/{task['id']}", benchmark, task["effects"], task["minimum_effect"], task["verdict"])

for name in ("protein_ss_audit_20261205", "membrane_topology_audit_20261205"):
    path = RECORDS / name / "scientific_feature_audit_case_studies.json"
    for case in json.loads(path.read_text())["cases"]:
        add(f"case_studies/{name}/{case['spec']['name']}", path, case["effects"],
            case["spec"]["minimum_effect"], case["verdict"])
    path = RECORDS / name / "robustness_summary_consolidated.json"
    consolidated = json.loads(path.read_text())
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        for threshold, label in consolidated["threshold_sensitivity"][metric].items():
            add(f"consolidated/{name}/{metric}/{threshold}", path, consolidated[key],
                float(threshold), label)
        add(f"consolidated/{name}/{metric}/verdict", path, consolidated[key],
            0.005 if name.startswith("protein") else 0.01, consolidated["verdict"][metric])

for seed in (20261205, 20261206, 20261207):
    path = RECORDS / "protein_ss_audit_20261205" / f"robustness_fixed11_seed{seed}" / "results.json"
    run = json.loads(path.read_text())
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        for threshold, label in run["threshold_sensitivity"][metric].items():
            add(f"protein_fixed11/seed{seed}/{metric}/{threshold}", path, run[key], float(threshold), label)
    path = HERE / "data" / f"membrane_seed{seed}.results.json"
    run = json.loads(path.read_text())
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        for threshold, label in run["threshold_sensitivity"][metric].items():
            add(f"membrane/seed{seed}/{metric}/{threshold}", path, run[key], float(threshold), label)
        add(f"membrane/seed{seed}/{metric}/verdict", path, run[key], run["minimum_effect"],
            run["verdict"][metric])
    path = RECORDS / "membrane_topology_audit_20261205" / "verification" / f"seed{seed}.json"
    verification = json.loads(path.read_text())
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        add(f"membrane_verification/seed{seed}/{metric}", path, verification[key], 0.01,
            verification["verdict"][metric])

for cohort in ("CASP12", "CASP13"):
    path = RECORDS / "protein_ss_audit_20261205" / "external_results" / f"original_{cohort}_verification.json"
    verification = json.loads(path.read_text())
    for metric, key in (("per_protein", "paired"), ("pooled_residue", "paired_pooled")):
        for threshold, label in verification["threshold_sensitivity"][metric].items():
            add(f"external/{cohort}/{metric}/{threshold}", path, verification[key], float(threshold), label)

path = RECORDS / "protein_ss_audit_20261205" / "results" / "results.json"
run = json.loads(path.read_text())
add("protein_early_stop/per_protein/0.005", path, run["paired"], 0.005)

fixture = {"generated": "2026-12-07", "generator": "batch10_verdict_patch/build_fixtures.py",
           "n_entries": len(entries), "entries": entries}
out = HERE / "fixtures" / "recorded_verdicts.json"
out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
print(json.dumps({"n_entries": len(entries), "out": str(out)}))