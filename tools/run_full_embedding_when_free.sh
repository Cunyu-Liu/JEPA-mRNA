#!/usr/bin/env bash
set -euo pipefail

cd /home/rna_jev_prior_integration
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
BASE=/teams/HoulabData_1788502323/liucunyu/foldnar
RUN="$BASE/full_embedding_motif_probe_20261204"
FIT="$BASE/family_motif_probe_20261204/probe.json.gz"
CONFIRM="$BASE/family_motif_probe_20261204/confirmation.json.gz"
DATA=/root/rna_jepa_data/ss_data/jsonl/bprna_tr1c.jsonl
PANEL="$BASE/model_dev_v1/tr1c_panel_records.jsonl.gz"
OUT="$RUN/result.json.gz"
LOG="$RUN/run.log"
WATCH_LOG="$RUN/watcher.log"
mkdir -p "$RUN"

exec 9>"$RUN/.lock"
flock -n 9 || exit 0

result_valid() {
    [[ -s "$OUT" ]] && "$PY" -c 'import gzip,json,sys; json.load(gzip.open(sys.argv[1]))' "$OUT" >/dev/null 2>&1
}

if result_valid; then
    echo "Result already exists and is valid: $OUT"
    exit 0
fi

[[ -s "$FIT" && -s "$CONFIRM" && -s "$DATA" && -s "$PANEL" ]]
[[ -s tools/family_full_embedding_motif_probe.py && -s tools/test_family_full_embedding_motif_probe.py ]]

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools

"$PY" -m pytest tools/test_family_full_embedding_motif_probe.py -q 2>&1 | tee -a "$LOG"

while true; do
    if result_valid; then
        echo "Result appeared while waiting: $OUT"
        exit 0
    fi
    free_mib=$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | awk 'NR==1{print}')
    printf '%s free_mib=%s\n' "$(date -Is)" "$free_mib" >> "$WATCH_LOG"
    if [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= 6144 )); then
        break
    fi
    sleep 120
done

"$PY" tools/family_full_embedding_motif_probe.py \
    --fit "$FIT" \
    --confirmation "$CONFIRM" \
    --out "$OUT" 2>&1 | tee -a "$LOG"

"$PY" tools/verify_full_embedding_probe.py \
    --result "$OUT" \
    --fit "$FIT" \
    --confirmation "$CONFIRM" \
    --data "$DATA" \
    --panel "$PANEL" 2>&1 | tee -a "$LOG"
