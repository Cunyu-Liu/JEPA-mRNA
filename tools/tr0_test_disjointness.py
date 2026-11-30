#!/usr/bin/env python3
"""Verify official bpRNA TR0 train vs bpRNA-new official test disjointness (exact sequence + name).

Extracts TR0 bpseq from the BPfold archive, parses sequences, and compares against the official
bpRNA-new 5388 reference. Pure CPU; training-feasibility audit for the official-label candidate.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
from pathlib import Path
import subprocess
import tempfile

ARCHIVE = Path("/teams/HoulabData_1788502323/liucunyu/rna_ssp_20261024/source_corpora/BPfold_data.tar.gz")
OFFICIAL = Path("/home/rna_jev_foldnar_integration/source_data/bprna_official_reference_5388/official_reference_5388.jsonl.gz")


def bpseq_seq(path):
    bases = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():
                bases.append(parts[1])
    return "".join(bases).upper().replace("T", "U")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["tar", "xzf", str(ARCHIVE), "-C", tmp, "BPfold_data/bpRNA/TR0"], check=True)
        tr0 = {}
        for p in glob.glob(f"{tmp}/BPfold_data/bpRNA/TR0/*.bpseq"):
            tr0[Path(p).name] = bpseq_seq(p)
    off = {}
    with gzip.open(OFFICIAL, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            off[r["name"]] = str(r["seq"]).upper().replace("T", "U")
    tr0_seqs = set(tr0.values()); off_seqs = set(off.values())
    report = {
        "schema_version": 1,
        "status": "OFFICIAL_TR0_TRAIN_VS_BPRNANEW_TEST_DISJOINTNESS",
        "tr0_n": len(tr0), "tr0_unique_seqs": len(tr0_seqs),
        "bprnanew_n": len(off), "bprnanew_unique_seqs": len(off_seqs),
        "name_overlap": len(set(tr0) & set(off)),
        "exact_sequence_overlap": len(tr0_seqs & off_seqs),
        "test_seqs_present_in_train": sum(1 for s in off.values() if s in tr0_seqs),
        "exact_disjoint": len(tr0_seqs & off_seqs) == 0 and len(set(tr0) & set(off)) == 0,
        "note": "exact-level disjoint; homology (MMseqs2 80%) check still required before training claim",
        "scope": {"model_selection": False, "gpu_used": False, "training": False},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())