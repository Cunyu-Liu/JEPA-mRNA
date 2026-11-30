#!/bin/bash
# BPfold-prior plana training on tr1c with convergence stopping (GPU-gated, CUDA required).
# Waits for >=16GB free (confirmed twice), then trains to validation convergence (patience 5).
set -u
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
REPO=/home/rna_jev_xens2_dualview_round56
export PYTHONPATH=$REPO/src:$REPO/tools
DATA=/teams/HoulabData_1788502323/liucunyu/foldnar/official_label_training_v1
TEACHER=/root/rna_jepa_data/ss_data/teacher/bprna_tr1c
OUT=/home/rna_jev_prior_integration/runs/plana_bpfold_tr1c_s0
LOG=/home/rna_jev_prior_integration/train_bpfold.log
ENERGY=/home/rna_jev/third_party/BPfold/src/BPfold/paras/key.energy
NEED_MB=16000
mkdir -p "$OUT"
free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null; }

# GPU gate: wait for >=16GB free, confirmed twice 60s apart.
while true; do
  fb=$(free_mb); fb=${fb:-0}
  if [ "$fb" -ge "$NEED_MB" ]; then
    sleep 60; fb2=$(free_mb); fb2=${fb2:-0}
    [ "$fb2" -ge "$NEED_MB" ] && break
  fi
  sleep 300
done
echo "[train-bpfold] launching free=${fb2}MB $(date '+%F %T')" | tee -a "$LOG"

# Smoke preflight: 30 steps to verify model loads + trains on this GPU/env before the long run.
SMOKE=/home/rna_jev_prior_integration/runs/plana_bpfold_smoke
mkdir -p "$SMOKE"
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PY" "$REPO/tools/train_plan_a.py" \
  --out "$SMOKE" \
  --data "$DATA/bprna_tr1c_train.jsonl" \
  --teacher-dir "$TEACHER" \
  --bpfold-motif inner_outer --bpfold-energy-table "$ENERGY" \
  --steps 30 --batch-size 4 --head-lr 1e-4 --backbone-lr 1e-5 \
  --warmup-head-steps 16 --unfreeze-every 800 --unfreeze-per-step 2 \
  --save-every 30 >> "$LOG" 2>&1
smoke_rc=$?
echo "[train-bpfold] smoke rc=$smoke_rc $(date '+%F %T')" | tee -a "$LOG"
if [ "$smoke_rc" -ne 0 ]; then
  echo "[train-bpfold] SMOKE FAILED, aborting full run" | tee -a "$LOG"
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$PY" "$REPO/tools/train_plan_a.py" \
  --out "$OUT" \
  --data "$DATA/bprna_tr1c_train.jsonl" \
  --teacher-dir "$TEACHER" \
  --validation-data "$DATA/bprna_tr1c_val.jsonl" \
  --validation-teacher-dir "$TEACHER" \
  --validation-every 500 --validation-patience 5 --validation-min-delta 1e-6 \
  --bpfold-motif inner_outer \
  --bpfold-energy-table "$ENERGY" \
  --steps 100000 \
  --batch-size 4 --head-lr 1e-4 --backbone-lr 1e-5 \
  --warmup-head-steps 1600 --unfreeze-every 800 --unfreeze-per-step 2 \
  --save-every 500 --snapshot-every 2000 \
  >> "$LOG" 2>&1
rc=$?
echo "[train-bpfold] training rc=$rc $(date '+%F %T')" | tee -a "$LOG"