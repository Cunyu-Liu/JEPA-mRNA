#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CC="${CC:-gcc}"
"$CC" -O3 -fopenmp -shared -fPIC \
  -o "$REPO/tools/dp_decode_c.so" "$REPO/tools/dp_decode_c.c" -lm
printf 'DP_DECODE_C_BUILT %s\n' "$REPO/tools/dp_decode_c.so"
