#!/bin/bash
set -u
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
export PYTHONPATH=/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools
export CUDA_VISIBLE_DEVICES=0
CK=/teams/HoulabData_1788502323/liucunyu/rna_jev_data/weights_20261013/ckpts
OUT=/teams/HoulabData_1788502323/liucunyu/foldnar/official_label_training_v1
$PY tools/eval_plana_official.py --checkpoint $CK/plana_giga_s1_step20000.pt --label tr0_s1 --out $OUT/plana_tr0_s1_official.json
$PY tools/eval_plana_official.py --checkpoint $CK/plana_giga_tr1c_s0_step20000.pt --label tr1c_s0 --out $OUT/plana_tr1c_s0_official.json
echo LABEL_CONTRAST_DONE
