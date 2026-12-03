#!/usr/bin/env python3
"""Measure downstream entity overlap in the proposed BPfold-prior training split."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

FOLDNAR = Path("/teams/HoulabData_1788502323/liucunyu/foldnar")
SPLIT = FOLDNAR / "official_label_training_v1"
PANEL = FOLDNAR / "model_dev_v1/tr1c_panel_records.jsonl.gz"
TR1C = Path("/root/rna_jepa_data/ss_data/jsonl/bprna_tr1c.jsonl")


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(l) for l in f]


def sequences(data):
    return {r["seq"].upper().replace("T", "U") for r in data}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    full, panel = rows(TR1C), rows(PANEL)
    train, val = (rows(SPLIT / f"bprna_tr1c_{s}.jsonl") for s in ("train", "val"))
    tr, va = sequences(train), sequences(val)
    if len(tr) != len(train) or len(va) != len(val) or tr & va or tr | va != sequences(full):
        raise ValueError("expected a complete disjoint partition of the unique TR1c sequences")
    meta = {}
    for r in panel:
        orig = full[r["source_row_index"]]
        seq = orig["seq"].upper().replace("T", "U")
        if (r["name"], r["length"]) != (orig["name"], len(seq)):
            raise ValueError("TR1c row-order mismatch")
        meta[seq] = r
    if len(panel) != len(full) or meta.keys() != tr | va:
        raise ValueError("incomplete entity annotations")
    result = {"source_files": [str(TR1C), str(PANEL), *(str(SPLIT / f"bprna_tr1c_{s}.jsonl") for s in ("train","val"))],
              "training_rows": len(tr), "validation_rows": len(va), "exact_sequence_overlap": len(tr & va),
              "training_sources": dict(Counter(r["source"].split(":")[0] for r in train)),
              "validation_sources": dict(Counter(r["source"].split(":")[0] for r in val))}
    for field in ("cluster_id", "family_id"):
        a = {meta[seq][field] for seq in tr} - {None}
        b = Counter(meta[seq][field] for seq in va)
        missing = b.pop(None, 0)
        common = a.intersection(b)
        result[field] = {"train_units": len(a), "mapped_val_units": len(b), "shared_units": len(common),
                         "mapped_val_rows": sum(b.values()), "unmapped_val_rows": missing,
                         "val_rows_in_train_units": sum(b[k] for k in common)}
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
