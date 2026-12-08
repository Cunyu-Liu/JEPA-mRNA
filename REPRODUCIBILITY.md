# Reproducibility Package

This package verifies the reported Scientific Feature Complementarity Audit results from saved predictions and labels. Verification is read-only with respect to model checkpoints and source data. It does not retrain the RNA or protein models.

## Environment

The reference environment is the computation server used for the experiments:

- Python 3.10.22
- PyTorch 2.7.1+cu128, CUDA 12.8
- NumPy 2.2.6
- SciPy 1.15.3
- pytest 9.1.1
- NVIDIA GeForce RTX 5090

The exact Git commit, branch, dirty state, Python packages and GPU are recorded in `VERIFICATION_SUMMARY.json` each time `tools/verify_all.sh` runs. The current code commit is `af3cbe631561e31778988c5875b99f97b14e87ca`; the full `verify_all.sh` run passed 126 unit tests and 29 readback/analysis checks (`all_passed=true`) in `verification_20261207_af3cbe6/`. Documentation and seed-reaudit instructions were subsequently committed as `874b0593c0c90393edaf0867b1ab0a28ad6a31b5`; the three-seed benchmark-card update is `3c6d58e1410905147557944f9a5b34936de90fbb`. Focused batch10/11 tests additionally passed 109 checks with 1 skip across separate CPU runs.

## Data and artifact roots

Set `DATA_ROOT` to the artifact root if it differs from the default:

```bash
export DATA_ROOT=/teams/HoulabData_1788502323/liucunyu/foldnar
```

The verification scripts expect these artifact groups:

- `full_embedding_motif_probe_20261204/`
- `temporal_pdb_locked_20261204/`
- `experimental_development_20240702_20250701/`
- `gated_family_scores_20261204/seed0/`
- `family_balanced_heads_20261204/resnet_seed0/`
- `full_readout_stack_20261205/seed0/`
- `family_supervised_heads_20261204/development.jsonl`
- `protein_ss_audit_20261205/results/results.json`
- `protein_ss_audit_20261205/robustness_fixed11_seed*/results.json`
- `protein_ss_audit_20261205/external_embeddings/`
- `membrane_topology_audit_20261205/data/`
- `membrane_topology_audit_20261205/embeddings/`
- `membrane_topology_audit_20261205/seed*/results.json`

The protein CSV files and ESM embeddings are not redistributed because the dataset license was not explicit on the hosting page. The protein result JSON contains all per-protein predictions required for independent readback.

## One-command verification

From the repository root on the computation server:

```bash
OUT_DIR="$DATA_ROOT/verification_$(date +%Y%m%d_%H%M%S)" \
PYTHONDONTWRITEBYTECODE=1 bash tools/verify_all.sh
```

If `OUT_DIR` is omitted, the script now creates a timestamped directory under `DATA_ROOT` instead of overwriting a previous verification run. The script runs serially to avoid GPU contention and writes:

- `VERIFICATION_SUMMARY.json`: command status, environment and provenance.
- `*.log`: complete stdout/stderr for each check.

A zero exit code means every check passed. A non-zero exit code means at least one readback or test failed; inspect the corresponding log and `VERIFICATION_SUMMARY.json`.

## Checks

1. Build the C-accelerated Nussinov decoder and run its reference-equivalence test.
2. All audit unit tests under `tools/test_*.py`.
3. Full-dimensional RNA probe readback for both BPfold and Turner features, including source-label reconstruction, optimization gradients, endpoint counts and paired family bootstrap.
4. Locked temporal PDB readback for both projected-pair and raw-chemical-pair references.
5. Earlier experimental PDB cohort readback.
6. Capacity-aware gating readback.
7. Family-balanced deep-head readback.
8. Full-rank residual stacking readback.
9. Independent readback of the preregistered stratified-energy calibration pilot, including its negative verdict.
10. Protein per-protein and pooled-residue Q3 readback, including threshold sensitivity.
11. Readback of all three fixed-epoch protein seeds.
12. CASP12 and CASP13 external evaluation and readback.
13. Regeneration of the protein robustness summary and consolidated verdict.
14. Readback of all three membrane-topology seeds.
15. Regeneration of the membrane-topology robustness summary.
16. Regeneration of the cross-task framework case-study verdicts.
17. Regeneration of the preregistered earlier-cohort stratum prediction test.
18. Regeneration of the machine-readable SFCA benchmark manifest, including the P1/P2 stratum predictions.
19. Rfam family-coverage audit for the locked temporal PDB panels, including the preregistered 50% design gate.
20. Independent readback of the six-cluster DMS reactivity leave-one-cluster-out pilot and its negative/inconclusive verdict.
21. Regeneration of the seven-case cross-feature audit atlas from the verified case artifacts.

## Retraining dependency

The verification suite is self-contained with respect to the saved predictions and labels. Full retraining or embedding extraction additionally requires the `rnajepa` package. The source is pinned to public commit `5b80abc4e77743ee0d8cafe6f5fed3a65c78099f` in `Cunyu-Liu/JEPA-mRNA`; the dependency is cloned into the ignored `.deps/` cache rather than vendored because the source repository does not declare a license.

On the current computation server, use the existing pinned checkout:

```bash
export RNAJEPA_DIR=/home/rna_jev_xens2_dualview_round56
bash tools/bootstrap_rnajepa.sh
export PYTHONPATH="$RNAJEPA_DIR/src:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
python -c "from rnajepa.harness import valid_pair_mask; print(valid_pair_mask('AUGC').shape)"
```

On a clean machine, point `RNAJEPA_DIR` to the ignored cache and let the bootstrap script shallow-clone the pinned public branch:

```bash
export RNAJEPA_DIR="$PWD/.deps/rnajepa-source"
bash tools/bootstrap_rnajepa.sh
export PYTHONPATH="$RNAJEPA_DIR/src:$PWD/tools${PYTHONPATH:+:$PYTHONPATH}"
```

The bootstrap script verifies the exact commit and expected package layout. GitHub cloning timed out from the current server, so the clean-network clone path remains externally unverified; the existing pinned checkout path is verified. Redistribution of the dependency source requires separate permission; the script is provided for reproducibility, not as a license grant.

## Optional protein robustness reruns

The original protein result used development-based early stopping and one seed. Fixed-epoch sensitivity runs use the same embeddings with three training seeds and a fixed 11-epoch budget:

```bash
export BASE=/teams/HoulabData_1788502323/liucunyu/foldnar/protein_ss_audit_20261205
export PY=/root/miniconda3/envs/lucaone_cu128/bin/python

for SPEC in 20261205 20261206 20261207; do
  OUT="$BASE/robustness_fixed11_seed$SPEC"
  mkdir -p "$OUT"
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=tools \
  CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  "$PY" tools/protein_ss_audit.py \
    --embeddings "$BASE/embeddings" --out "$OUT" \
    --seed "$SPEC" --shuffle-seed 20261205 --fixed-epochs 11
done
```

`CUBLAS_WORKSPACE_CONFIG=:4096:8` is required for deterministic CUDA backward passes in this environment. These runs are sensitivity analyses, not replacements for the original early-stopping result.

## Batch 10/11 focused checks

The same-panel frozen-head diagnostic, natural-convergence seed re-audit, verdict hardening and new-direction pilots have focused CPU tests:

```bash
export PY=/root/miniconda3/envs/lucaone_cu128/bin/python
export PYTHONPATH=/home/rna_jev_xens2_dualview_round56:/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools:$PWD/tools
export PYTHONDONTWRITEBYTECODE=1

$PY -m pytest -q -p no:cacheprovider \
  tools/batch10_frozen_transfer/test_diagnose_frozen_transfer.py \
  tools/batch10_seed_convergence/test_seed_convergence_reaudit.py \
  tools/batch10_verdict_patch/test_classify_effects_patch.py \
  tools/batch10_verdict_patch/test_recompute_cross_seed_paired_ci.py \
  tools/batch11_known_truth_calibration_pilot \
  tools/batch11_homolog_transfer_harmful_pilot/test_batch11.py
```

The GPU same-panel diagnostic is read back independently without modifying the failed development gate:

```bash
BASE=/teams/HoulabData_1788502323/liucunyu/foldnar
$PY tools/batch10_frozen_transfer/readback_frozen_transfer.py \
  --run-dir "$BASE/diagnostic_frozen_transfer_20261207_gpu" \
  --panel-root "$BASE/temporal_pdb_locked_20261204" \
  --predictions-root "$BASE/temporal_pdb_locked_20261204/frozen_predictions" \
  --heads-root "$BASE/family_supervised_heads_20261204" --seed 0
```

The new-direction pilots are preregistered and write independent output directories. Their real-data runs must use CUDA; the test fixtures may run on CPU but are not scientific results.

The RNA strong-head seed re-audit reuses the original trainer without a step cap:

```bash
BASE=/teams/HoulabData_1788502323/liucunyu/foldnar/family_supervised_heads_20261204
for SEED in 1 2; do
  $PY -u tools/batch10_seed_convergence/run_seed_convergence_reaudit.py --seed "$SEED"
done
$PY tools/batch10_seed_convergence/summarize_seed_convergence.py \
  --seeds 0 1 2 --out "$BASE/seed_convergence_reaudit_20261207"
```

Run one seed at a time when sharing the GPU. A completed seed is protected from overwrite; `resume.pt` is the only supported continuation point.

## Scope and limitations

- Local verification can recompute readback and verdict layers from saved predictions.
- Retraining and embedding extraction require the server datasets and GPU environment.
- The RNA full-dimensional solver artifact used for the reported result has `gradient_tolerance=2.5e-7`; the verifier is invoked with that value.
- A verified readback confirms internal consistency, not external validity or SOTA status.
- Negative and inconclusive outcomes are retained in the artifacts and must not be relabelled as positive results.
