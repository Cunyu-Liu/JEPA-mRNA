#!/usr/bin/env python3
"""Convert official bpRNA TR0 bpseq (from BPfold archive) to training jsonl.

Produces name/seq/structure/pairs/source records matching the train_decision format, with
zero-based inclusive pairs and dot-bracket structure. Validates structure-pair consistency.
Pure CPU; training-data preparation for the official-label candidate.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import subprocess
import tempfile

ARCHIVE = Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/source_corpora/BPfold_data.tar.gz")


def parse_bpseq(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():
                rows.append((int(parts[0]), parts[1], int(parts[2])))
    rows.sort()
    seq = "".join(b for _, b, _ in rows).upper().replace("T", "U")
    struct = ["."] * len(seq)
    pairs = []
    for idx, _base, pt in rows:
        i = idx - 1
        if pt > 0:
            j = pt - 1
            if i < j:
                struct[i] = "("; struct[j] = ")"; pairs.append([i, j])
            elif j < i:
                struct[i] = ")"
    return seq, "".join(struct), pairs


def structure_consistent(struct, pairs):
    pairset = {tuple(p) for p in pairs}
    stack = []
    for i, c in enumerate(struct):
        if c == "(":
            stack.append(i)
        elif c == ")":
            if not stack:
                return False
            j = stack.pop()
            if (j, i) not in pairset:
                return False
    return not stack


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    records = []
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["tar", "xzf", str(ARCHIVE), "-C", tmp, "BPfold_data/bpRNA/TR0"], check=True)
        for p in sorted(glob.glob(f"{tmp}/BPfold_data/bpRNA/TR0/*.bpseq")):
            seq, struct, pairs = parse_bpseq(p)
            if not structure_consistent(struct, pairs):
                bad += 1
            records.append({"name": Path(p).name, "seq": seq, "structure": struct,
                            "pairs": pairs, "n_pairs": len(pairs),
                            "source": "BPFOLD_OFFICIAL_BPRNA_TR0"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    print(json.dumps({"n_records": len(records), "structure_inconsistent": bad,
                      "output": str(args.output)}, indent=2))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())