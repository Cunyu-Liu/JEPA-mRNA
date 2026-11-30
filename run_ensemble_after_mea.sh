#!/bin/bash
set -u
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
export PYTHONPATH=/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools
MEA=/teams/HoulabData_1788502323/liucunyu/foldnar/prior_weight_sweep_v1/mea_sweep.json
OUT=/teams/HoulabData_1788502323/liucunyu/foldnar/official_label_training_v1/ensemble_sweep.json
NEED_MB=11000
free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 2>/dev/null; }
while true; do
  if [ -f "$OUT" ]; then echo "[ens-watch] result exists, exit"; exit 0; fi
  if [ -f "$MEA" ]; then
    fb=$(free_mb); fb=${fb:-0}
    if [ "$fb" -ge "$NEED_MB" ]; then
      sleep 60; fb2=$(free_mb); fb2=${fb2:-0}
      if [ "$fb2" -ge "$NEED_MB" ]; then
        echo "[ens-watch] launching ensemble sweep free=${fb2}MB"
        CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
          $PY tools/xens2_ensemble_sweep.py --out "$OUT" --phase both > /home/rna_jev_prior_integration/ensemble_sweep.log 2>&1
        echo "[ens-watch] ensemble sweep rc=$?"
        exit 0
      fi
    fi
  fi
  sleep 300
done
