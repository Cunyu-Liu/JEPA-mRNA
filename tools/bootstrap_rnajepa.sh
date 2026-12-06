#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RNAJEPA_URL="${RNAJEPA_URL:-https://github.com/Cunyu-Liu/JEPA-mRNA.git}"
RNAJEPA_BRANCH="${RNAJEPA_BRANCH:-foldnar-e0-20261118}"
RNAJEPA_COMMIT="${RNAJEPA_COMMIT:-5b80abc4e77743ee0d8cafe6f5fed3a65c78099f}"
RNAJEPA_DIR="${RNAJEPA_DIR:-}"
if [[ -z "$RNAJEPA_DIR" ]]; then
  if [[ -d /home/rna_jev_xens2_dualview_round56/.git ]]; then
    RNAJEPA_DIR=/home/rna_jev_xens2_dualview_round56
  else
    RNAJEPA_DIR="$REPO/.deps/rnajepa-source"
  fi
fi

if [[ -d "$RNAJEPA_DIR/.git" ]]; then
  current="$(git -C "$RNAJEPA_DIR" rev-parse HEAD)"
  if [[ "$current" != "$RNAJEPA_COMMIT" ]]; then
    git -C "$RNAJEPA_DIR" fetch --depth=1 origin "$RNAJEPA_BRANCH"
    git -C "$RNAJEPA_DIR" checkout --detach "$RNAJEPA_COMMIT"
  fi
else
  mkdir -p "$(dirname "$RNAJEPA_DIR")"
  git clone --depth=1 --filter=blob:none --branch "$RNAJEPA_BRANCH" "$RNAJEPA_URL" "$RNAJEPA_DIR"
  current="$(git -C "$RNAJEPA_DIR" rev-parse HEAD)"
  if [[ "$current" != "$RNAJEPA_COMMIT" ]]; then
    git -C "$RNAJEPA_DIR" fetch --depth=1 origin "$RNAJEPA_COMMIT"
    git -C "$RNAJEPA_DIR" checkout --detach "$RNAJEPA_COMMIT"
  fi
fi

current="$(git -C "$RNAJEPA_DIR" rev-parse HEAD)"
if [[ "$current" != "$RNAJEPA_COMMIT" ]]; then
  echo "RNAJEPA_COMMIT_MISMATCH expected=$RNAJEPA_COMMIT actual=$current" >&2
  exit 1
fi
if [[ ! -f "$RNAJEPA_DIR/src/rnajepa/harness.py" ]]; then
  echo "RNAJEPA_LAYOUT_INVALID missing=$RNAJEPA_DIR/src/rnajepa/harness.py" >&2
  exit 1
fi

printf 'RNAJEPA_READY commit=%s dir=%s\n' "$current" "$RNAJEPA_DIR"
printf 'export PYTHONPATH="%s/src:%s/tools${PYTHONPATH:+:$PYTHONPATH}"\n' "$RNAJEPA_DIR" "$REPO"
