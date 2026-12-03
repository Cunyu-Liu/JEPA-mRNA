#!/usr/bin/env bash
# Original in-distribution TR1c energy arm. Its 500-row validation split is for early stopping.
set -euo pipefail
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
REPO=/home/rna_jev_xens2_dualview_round56
export PYTHONPATH="$REPO/src:$REPO/tools"
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/teams/HoulabData_1788502323/liucunyu/foldnar/official_label_training_v1
TEACHER=/root/rna_jepa_data/ss_data/teacher/bprna_tr1c
OUT="$DATA/plana_bpfold_tr1c_s0"
SMOKE="$DATA/plana_bpfold_unfreeze_smoke"
ENERGY=/home/rna_jev/third_party/BPfold/src/BPfold/paras/key.energy
mkdir -p "$OUT" "$SMOKE"
"$PY" -c 'import torch; assert torch.cuda.is_available(), "CUDA_UNAVAILABLE_ABORT"'
common=(--data "$DATA/bprna_tr1c_train.jsonl" --teacher-dir "$TEACHER" --lazy-teacher
        --bpfold-motif inner_outer --bpfold-energy-table "$ENERGY"
        --batch-size 4 --head-lr 1e-4 --backbone-lr 1e-5 --unfreeze-per-step 2)
"$PY" -u "$REPO/tools/train_plan_a.py" --out "$SMOKE" --snapshot-dir "$SMOKE" \
  "${common[@]}" --steps 3 --warmup-head-steps 1 --unfreeze-every 1 --save-every 3 \
  2>&1 | tee -a "$SMOKE/train.log"
"$PY" -u "$REPO/tools/train_plan_a.py" --out "$OUT" --snapshot-dir "$OUT" \
  "${common[@]}" --steps 0 --warmup-head-steps 1600 --unfreeze-every 800 \
  --validation-data "$DATA/bprna_tr1c_val.jsonl" --validation-teacher-dir "$TEACHER" \
  --validation-every 500 --validation-patience 5 --validation-min-delta 1e-6 \
  --save-every 500 --snapshot-every 2000 2>&1 | tee -a "$OUT/train.log"
