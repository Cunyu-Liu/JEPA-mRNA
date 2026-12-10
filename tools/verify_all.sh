#!/usr/bin/env bash
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/teams/HoulabData_1788502323/liucunyu/foldnar}"
OUT_DIR="${OUT_DIR:-$DATA_ROOT/verification_$(date +%Y%m%d_%H%M%S)}"
PY="${PY:-/root/miniconda3/envs/lucaone_cu128/bin/python}"

mkdir -p "$OUT_DIR"
STATUS_FILE="$OUT_DIR/status.tsv"
: > "$STATUS_FILE"

cd "$REPO" || exit 1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REPO/tools${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

run_check() {
  local name="$1"
  shift
  local log="$OUT_DIR/$name.log"
  "$@" > "$log" 2>&1
  local code=$?
  printf '%s\t%s\n' "$name" "$code" >> "$STATUS_FILE"
  return 0
}

"$PY" - "$REPO" "$DATA_ROOT" "$OUT_DIR" <<'PY'
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

repo, data_root, out_dir = map(Path, sys.argv[1:])
import torch

def git(*args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

payload = {
    "captured_at_utc": datetime.now(timezone.utc).isoformat(),
    "repo": str(repo),
    "data_root": str(data_root),
    "git_commit": git("rev-parse", "HEAD"),
    "git_branch": git("branch", "--show-current"),
    "git_dirty": bool(git("status", "--porcelain")),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "numpy": __import__("numpy").__version__,
    "scipy": __import__("scipy").__version__,
    "pytest": __import__("pytest").__version__,
}
(out_dir / "environment.json").write_text(json.dumps(payload, indent=2) + "\n")
PY

run_check dp_decode_build bash tools/build_dp_decode_c.sh
run_check unit_tests "$PY" -m pytest -q -p no:cacheprovider tools/test_*.py
run_check full_embedding_probe "$PY" tools/verify_full_embedding_probe.py \
  --result "$DATA_ROOT/full_embedding_motif_probe_20261204/result.json.gz" \
  --fit "$DATA_ROOT/family_motif_probe_20261204/probe.json.gz" \
  --confirmation "$DATA_ROOT/family_motif_probe_20261204/confirmation.json.gz" \
  --max-gradient 2.5e-7
run_check turner_full_embedding_probe "$PY" tools/verify_full_embedding_probe.py \
  --result "$DATA_ROOT/turner_full_embedding_probe_20261207/result.json.gz" \
  --fit "$DATA_ROOT/family_motif_probe_20261204/probe.json.gz" \
  --confirmation "$DATA_ROOT/family_motif_probe_20261204/confirmation.json.gz"
run_check msa_coverage "$PY" tools/audit_msa_coverage.py \
  --manifest "$DATA_ROOT/temporal_pdb_locked_20261204/chain_manifest.tsv" \
  --primary-tbl "$DATA_ROOT/msa_covariance_audit_20261207/primary_cmscan.tbl" \
  --sensitivity-tbl "$DATA_ROOT/msa_covariance_audit_20261207/sensitivity_cmscan.tbl" \
  --out "$OUT_DIR/msa_coverage_audit.json"
run_check dms_probe_readback "$PY" tools/verify_dms_probe.py \
  --result "$DATA_ROOT/shape_audit_20261207/dms_probe.json" \
  --out "$OUT_DIR/dms_probe_independent_verification.json"
run_check temporal_full_readout "$PY" tools/verify_temporal_full_readout.py \
  --panel "$DATA_ROOT/temporal_pdb_locked_20261204"
run_check earlier_full_readout "$PY" tools/verify_full_readout_cohort.py \
  --reference "$DATA_ROOT/experimental_development_20240702_20250701/development_reference.jsonl" \
  --predictions "$DATA_ROOT/experimental_development_20240702_20250701/full_readout_predictions" \
  --result "$DATA_ROOT/experimental_development_20240702_20250701/full_readout_external_results.json.gz"
run_check gated_calibration "$PY" tools/verify_gated_calibration.py \
  --run "$DATA_ROOT/gated_family_scores_20261204/seed0" \
  --data "$DATA_ROOT/family_supervised_heads_20261204/development.jsonl"
run_check family_balanced "$PY" tools/verify_family_balanced.py \
  --run "$DATA_ROOT/family_balanced_heads_20261204/resnet_seed0" \
  --data "$DATA_ROOT/family_supervised_heads_20261204/development.jsonl"
run_check residual_stacking "$PY" tools/verify_full_readout_stack.py \
  --run "$DATA_ROOT/full_readout_stack_20261205/seed0" \
  --data "$DATA_ROOT/family_supervised_heads_20261204/development.jsonl"
run_check stratified_energy_readback "$PY" tools/verify_stratified_calibration.py \
  --data "$DATA_ROOT/family_supervised_heads_20261204/development.jsonl" \
  --pairs "$DATA_ROOT/stratified_energy_calibration_20261206/seed0/development_pairs.json.gz" \
  --gate "$DATA_ROOT/stratified_energy_calibration_20261206/seed0/development_gate.json" \
  --out "$OUT_DIR/stratified_energy_independent_verification.json"
run_check protein_readback "$PY" tools/verify_protein_ss_audit.py \
  --result "$DATA_ROOT/protein_ss_audit_20261205/results/results.json"
run_check protein_fixed_seed0 "$PY" tools/verify_protein_ss_audit.py \
  --result "$DATA_ROOT/protein_ss_audit_20261205/robustness_fixed11_seed20261205/results.json"
run_check protein_fixed_seed1 "$PY" tools/verify_protein_ss_audit.py \
  --result "$DATA_ROOT/protein_ss_audit_20261205/robustness_fixed11_seed20261206/results.json"
run_check protein_fixed_seed2 "$PY" tools/verify_protein_ss_audit.py \
  --result "$DATA_ROOT/protein_ss_audit_20261205/robustness_fixed11_seed20261207/results.json"
run_check protein_external_casp12_eval "$PY" tools/evaluate_protein_external.py \
  --embeddings "$DATA_ROOT/protein_ss_audit_20261205/external_embeddings" \
  --run "$DATA_ROOT/protein_ss_audit_20261205/results" --split CASP12 \
  --out "$OUT_DIR/protein_external_CASP12.json"
run_check protein_external_casp12_readback "$PY" tools/verify_protein_ss_audit.py \
  --result "$OUT_DIR/protein_external_CASP12.json"
run_check protein_external_casp13_eval "$PY" tools/evaluate_protein_external.py \
  --embeddings "$DATA_ROOT/protein_ss_audit_20261205/external_embeddings" \
  --run "$DATA_ROOT/protein_ss_audit_20261205/results" --split CASP13 \
  --out "$OUT_DIR/protein_external_CASP13.json"
run_check protein_external_casp13_readback "$PY" tools/verify_protein_ss_audit.py \
  --result "$OUT_DIR/protein_external_CASP13.json"
run_check protein_robustness_summary "$PY" tools/summarize_protein_robustness.py \
  --original "$DATA_ROOT/protein_ss_audit_20261205/results/results.json" \
  --fixed "$DATA_ROOT/protein_ss_audit_20261205/robustness_fixed11_seed20261205/results.json" \
          "$DATA_ROOT/protein_ss_audit_20261205/robustness_fixed11_seed20261206/results.json" \
          "$DATA_ROOT/protein_ss_audit_20261205/robustness_fixed11_seed20261207/results.json" \
  --out "$OUT_DIR/protein_robustness_summary.json"
run_check membrane_seed0 "$PY" tools/verify_membrane_topology_audit.py \
  --result "$DATA_ROOT/membrane_topology_audit_20261205/seed20261205/results.json" \
  --embeddings "$DATA_ROOT/membrane_topology_audit_20261205/embeddings"
run_check membrane_seed1 "$PY" tools/verify_membrane_topology_audit.py \
  --result "$DATA_ROOT/membrane_topology_audit_20261205/seed20261206/results.json" \
  --embeddings "$DATA_ROOT/membrane_topology_audit_20261205/embeddings"
run_check membrane_seed2 "$PY" tools/verify_membrane_topology_audit.py \
  --result "$DATA_ROOT/membrane_topology_audit_20261205/seed20261207/results.json" \
  --embeddings "$DATA_ROOT/membrane_topology_audit_20261205/embeddings"
run_check membrane_summary "$PY" tools/summarize_membrane_topology.py \
  --runs "$DATA_ROOT/membrane_topology_audit_20261205/seed20261205/results.json" \
          "$DATA_ROOT/membrane_topology_audit_20261205/seed20261206/results.json" \
          "$DATA_ROOT/membrane_topology_audit_20261205/seed20261207/results.json" \
  --out "$OUT_DIR/membrane_robustness_summary.json"
run_check framework_case_studies "$PY" tools/run_framework_case_studies.py \
  --rna-result "$DATA_ROOT/temporal_pdb_locked_20261204/external_results_full_readout.json.gz" \
  --protein-result "$OUT_DIR/protein_robustness_summary_consolidated.json" \
  --membrane-result "$OUT_DIR/membrane_robustness_summary_consolidated.json" \
  --out "$OUT_DIR/scientific_feature_audit_case_studies.json"
run_check earlier_stratum_prediction "$PY" tools/analyze_earlier_stratum_prediction.py \
  --reference "$DATA_ROOT/experimental_development_20240702_20250701/development_reference.jsonl" \
  --predictions "$DATA_ROOT/experimental_development_20240702_20250701/full_readout_predictions" \
  --out "$OUT_DIR/earlier_pdb_stratum_prediction.json"
run_check sfca_benchmark "$PY" tools/build_sfca_benchmark.py \
  --rna-result "$DATA_ROOT/temporal_pdb_locked_20261204/external_results_full_readout.json.gz" \
  --protein-summary "$OUT_DIR/protein_robustness_summary.json" \
  --protein-consolidated "$OUT_DIR/protein_robustness_summary_consolidated.json" \
  --membrane-summary "$OUT_DIR/membrane_robustness_summary.json" \
  --membrane-consolidated "$OUT_DIR/membrane_robustness_summary_consolidated.json" \
  --membrane-provenance "$DATA_ROOT/membrane_topology_audit_20261205/data/provenance.json" \
  --stratum-result "$OUT_DIR/earlier_pdb_stratum_prediction.json" \
  --out "$OUT_DIR/SFCA_BENCHMARK.json"
run_check feature_audit_atlas "$PY" tools/summarize_feature_audit_atlas.py \
  --data-root "$DATA_ROOT" \
  --benchmark "$OUT_DIR/SFCA_BENCHMARK.json" \
  --out-json "$OUT_DIR/feature_audit_atlas.json" \
  --out-md "$OUT_DIR/feature_audit_atlas.md"

run_check joint_probe_readback "$PY" tools/verify_joint_probe.py \
  --result "$DATA_ROOT/joint_turner_bpfold_probe_20261209/result.json.gz" \
  --fit "$DATA_ROOT/family_motif_probe_20261204/probe.json.gz" \
  --confirmation "$DATA_ROOT/family_motif_probe_20261204/confirmation.json.gz" \
  --out "$OUT_DIR/joint_probe_independent_verification.json"
for MODE in e1 e2; do
  for WEIGHTS in best final; do
    run_check "prior_swap_transfer_${MODE}_${WEIGHTS}" "$PY" tools/readback_prior_swap_transfer.py \
      --run-dir "$DATA_ROOT/utilization_mechanism_20261209/transfer_${MODE}_seed0_${WEIGHTS}" \
      --panel-root "$DATA_ROOT/temporal_pdb_locked_20261204" \
      --predictions-root "$DATA_ROOT/temporal_pdb_locked_20261204/frozen_predictions" \
      --heads-root "$DATA_ROOT/utilization_mechanism_20261209" \
      --mode "$MODE" --seed 0 --weights "$WEIGHTS"
  done
done
run_check capacity_gradient "$PY" tools/capacity_gradient_analysis.py \
  --data-root "$DATA_ROOT" \
  --out "$OUT_DIR/capacity_gradient.json"
run_check cross_backbone_nucleicbert "$PY" tools/verify_cross_backbone_probe.py \
  --result "$DATA_ROOT/cross_backbone_nucleicbert_20261210/result.json.gz" \
  --fit "$DATA_ROOT/family_motif_probe_20261204/probe.json.gz" \
  --confirmation "$DATA_ROOT/family_motif_probe_20261204/confirmation.json.gz" \
  --out "$OUT_DIR/cross_backbone_nucleicbert_independent_verification.json"
run_check archiveii_cross_dataset "$PY" tools/verify_archiveii_probe.py \
  --result "$DATA_ROOT/archiveii_cross_dataset_le500_20261210/result.json.gz" \
  --rows "$DATA_ROOT/archiveii_cross_dataset_le500_20261210/archiveii_rows.jsonl" \
  --split "$DATA_ROOT/archiveii_cross_dataset_le500_20261210/split.json" \
  --out "$OUT_DIR/archiveii_independent_verification.json"
run_check testsetb_cross_dataset "$PY" tools/verify_archiveii_probe.py \
  --result "$DATA_ROOT/testsetb_cross_dataset_20261210/result.json.gz" \
  --rows "$DATA_ROOT/testsetb_cross_dataset_20261210/archiveii_rows.jsonl" \
  --split "$DATA_ROOT/testsetb_cross_dataset_20261210/split.json" \
  --out "$OUT_DIR/testsetb_independent_verification.json"

"$PY" - "$OUT_DIR" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

out_dir = Path(sys.argv[1])
checks = []
for line in (out_dir / "status.tsv").read_text().splitlines():
    name, code = line.split("\t")
    checks.append({"name": name, "exit_code": int(code), "log": str(out_dir / f"{name}.log")})
summary = {
    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    "all_passed": all(check["exit_code"] == 0 for check in checks),
    "checks": checks,
}
(out_dir / "VERIFICATION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
raise SystemExit(0 if summary["all_passed"] else 1)
PY
