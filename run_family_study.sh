#!/usr/bin/env bash
# Continue the registered RNA family study from existing checkpoints and completed stages.
set -euo pipefail
cd /home/rna_jev_prior_integration
export PYTHONPATH=/home/rna_jev_xens2_dualview_round56:/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/foldnar
FIT="$BASE/family_supervised_heads_20261204"
PANEL="$BASE/temporal_pdb_locked_20261204"
INPUTS="$PANEL/sensitivity_inputs.jsonl"
PRED="$PANEL/frozen_predictions"
mkdir -p "$PRED"
# A seed may already be running when this continuation is attached.
if [[ -n "${1:-}" ]]; then
  while kill -0 "$1" 2>/dev/null && [[ ! -s "$FIT/resnet_seed0/convergence.json" ]]; do sleep 60; done
fi
for seed in 0 1; do
  dir="$FIT/resnet_seed$seed"
  mkdir -p "$dir"
  if [[ ! -s "$dir/convergence.json" ]]; then
    "$PY" -u tools/train_family_resnet_energy.py --seed "$seed" >> "$dir/train.log" 2>&1
  fi
  if [[ ! -s "$dir/development_gate.json" ]]; then
    "$PY" -u tools/evaluate_family_resnet_energy.py --seed "$seed" > "$dir/development.log" 2>&1
  fi
  if [[ "$seed" == 0 ]]; then
    # The training process has released its CUDA allocation. These methods read sequences only.
    for method in bpfold_six mxfold2_trainsetab; do
      if [[ ! -s "$PRED/$method.json.gz" ]]; then
        "$PY" -u tools/predict_temporal_baselines.py --method "$method" --inputs "$INPUTS" --out "$PRED/$method.json.gz" >> "$PRED/$method.log" 2>&1 || echo "Sequence-only prediction incomplete for $method. See its native log."
      fi
    done
    if [[ ! -s "$PRED/structrfm_bprna1m_v008.json.gz" ]]; then
      "$PY" -u tools/predict_temporal_structrfm.py --inputs "$INPUTS" --out "$PRED/structrfm_bprna1m_v008.json.gz" >> "$PRED/structrfm_bprna1m_v008.log" 2>&1 || echo 'Sequence-only structRFM prediction incomplete. See its native log.'
    fi
  fi
  passed=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["passed"])' "$dir/development_gate.json")
  if [[ "$passed" != True ]]; then
    echo "Internal gate did not pass for seed $seed. External scores remain unopened."
    exit 0
  fi
done
for method in contrafold_mea eternafold_mea rnafold_mfe bpfold_six; do
  if [[ ! -s "$PRED/$method.json.gz" ]]; then
    "$PY" -u tools/predict_temporal_baselines.py --method "$method" --inputs "$INPUTS" --out "$PRED/$method.json.gz" >> "$PRED/$method.log" 2>&1
  fi
done
"$PY" -u tools/predict_temporal_neural.py --inputs "$INPUTS" --out "$PRED" --mode embeddings
"$PY" -u tools/predict_temporal_neural.py --inputs "$INPUTS" --out "$PRED" --mode ensembles
for seed in 0 1; do
  "$PY" -u tools/predict_temporal_neural.py --inputs "$INPUTS" --out "$PRED" --mode heads --seed "$seed"
done
if [[ ! -s "$PRED/mxfold2_trainsetab.json.gz" ]]; then
  if ! "$PY" -u tools/predict_temporal_baselines.py --method mxfold2_trainsetab --inputs "$INPUTS" --out "$PRED/mxfold2_trainsetab.json.gz" >> "$PRED/mxfold2_trainsetab.log" 2>&1; then
    echo 'Supplementary MXfold2 coverage is incomplete. The native log and finished BPSEQ records are retained.'
  fi
fi
"$PY" -u tools/score_temporal_frozen.py --panel "$PANEL"
modern="$PRED/structrfm_bprna1m_v008.json.gz"
if [[ ! -s "$modern" ]]; then
  "$PY" -u tools/predict_temporal_structrfm.py --inputs "$INPUTS" --out "$modern" >> "$PRED/structrfm_bprna1m_v008.log" 2>&1
fi
"$PY" -u tools/score_temporal_structrfm.py --panel "$PANEL"
