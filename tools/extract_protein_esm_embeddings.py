#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel


AA = set("ACDEFGHIKLMNPQRSTVWYX")
LABELS = set("HEC")


def load_rows(path, max_length):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = []
    for index, row in enumerate(rows):
        seq = row["input"].strip().upper()
        label = row["dssp3"].strip().upper()
        if len(seq) != len(label) or not 5 <= len(seq) <= max_length:
            continue
        if not set(seq) <= AA or not set(label) <= LABELS:
            continue
        output.append({"id": f"{path.stem}:{index}", "seq": seq, "label": label})
    return output


def batches(rows, size):
    ordered = sorted(rows, key=lambda row: len(row["seq"]))
    for start in range(0, len(ordered), size):
        yield ordered[start:start + size]


@torch.inference_mode()
def extract(rows, tokenizer, model, device, batch_size):
    ids, chunks = [], []
    for batch in batches(rows, batch_size):
        encoded = tokenizer([row["seq"] for row in batch], return_tensors="pt", padding=True,
                            truncation=False, add_special_tokens=False).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = model(**encoded).last_hidden_state
        lengths = [len(row["seq"]) for row in batch]
        for i, length in enumerate(lengths):
            ids.append(batch[i]["id"])
            chunks.append(hidden[i, :length].float().cpu().numpy().astype(np.float16))
        print("embedded", len(ids), "of", len(rows), flush=True)
    offsets = np.cumsum([0] + [len(chunk) for chunk in chunks], dtype=np.int64)
    return ids, offsets, np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--split", action="append", default=None,
                        help="optional NAME=FILENAME split; repeats override the default train/dev/test list")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = EsmModel.from_pretrained(args.model, local_files_only=True).to(device).eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    splits = (("train", "training_hhblits.csv"), ("dev", "CASP14.csv"), ("test", "CB513.csv"))
    if args.split:
        splits = []
        for spec in args.split:
            if "=" not in spec:
                parser.error("--split must have the form NAME=FILENAME")
            splits.append(tuple(spec.split("=", 1)))
    for split, filename in splits:
        started = time.monotonic()
        rows = load_rows(args.data_dir / filename, args.max_length)
        ids, offsets, values = extract(rows, tokenizer, model, device, args.batch_size)
        out = args.out_dir / f"{split}_esm.npz"
        tmp = out.with_suffix(".partial.npz")
        np.savez(tmp, ids=np.asarray(ids), offsets=offsets, values=values)
        tmp.replace(out)
        meta = args.out_dir / f"{split}_rows.jsonl"
        with meta.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        summary[split] = {"n_sequences": len(rows), "n_residues": len(values),
                          "duration_seconds": time.monotonic() - started,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        print(split, summary[split], flush=True)
    (args.out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
