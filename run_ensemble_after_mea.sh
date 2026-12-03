#!/usr/bin/env bash
# Resume a complete VL0 selection on the official panel.
set -euo pipefail
cd /home/rna_jev_prior_integration
PY=/root/miniconda3/envs/lucaone_cu128/bin/python
export PYTHONPATH=/home/rna_jev_xens2_dualview_round56/src:/home/rna_jev_xens2_dualview_round56/tools
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/teams/HoulabData_1788502323/liucunyu/foldnar
OUT="$ROOT/official_label_training_v1/ensemble_sweep.json"
while [[ ! -s "$ROOT/prior_weight_sweep_v1/mea_sweep.json" ]]; do sleep 300; done
phase=$("$PY" - "$OUT" <<'PY'
import json
from pathlib import Path
import sys
path = Path(sys.argv[1])
result = json.loads(path.read_text()) if path.is_file() else {}
if result.get("schema_version") != 2 or result.get("subset_limit") != 0:
    print("both")
elif result.get("official_panel_heldout", {}).get("n_sequences") == 5388 and path.with_name(path.stem + ".official.pairs.json.gz").is_file():
    print("done")
elif result.get("vl0_selection"):
    print("eval")
else:
    print("both")
PY
)
if [[ "$phase" == done ]]; then echo "Complete official panel found at $OUT"; exit 0; fi
"$PY" -u tools/xens2_ensemble_sweep.py --out "$OUT" --phase "$phase" 2>&1 |
  tee -a "$ROOT/official_label_training_v1/ensemble_sweep.log"
