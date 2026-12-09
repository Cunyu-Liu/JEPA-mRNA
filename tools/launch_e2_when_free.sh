#!/bin/bash
# Memory-gated launch of E2 seed0: wait until >= 6 GiB free, then start.
OUT=/teams/HoulabData_1788502323/liucunyu/foldnar/utilization_mechanism_20261209
LOG=$OUT/e2_seed0_gate.log
cd /home/rna_jev_prior_integration
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  echo "$(date -Is) free_MiB=$FREE" >> $LOG
  if [ "$FREE" -ge 6144 ]; then
    echo "$(date -Is) launching e2 seed0" >> $LOG
    CUBLAS_WORKSPACE_CONFIG=:4096:8 nohup /root/miniconda3/envs/lucaone_cu128/bin/python tools/train_family_resnet_prior_swap.py --mode e2 --seed 0 > $OUT/e2_seed0.log 2>&1 < /dev/null &
    echo "$(date -Is) launched pid $!" >> $LOG
    break
  fi
  sleep 60
done
