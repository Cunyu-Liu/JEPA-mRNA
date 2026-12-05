#!/usr/bin/env python3
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, EsmModel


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
        for i, row in enumerate(batch):
            ids.append(row["id"])
            chunks.append(hidden[i, :len(row["seq"])].float().cpu().numpy().astype(np.float16))
        print("embedded", len(ids), "of", len(rows), flush=True)
    offsets = np.cumsum([0] + [len(chunk) for chunk in chunks], dtype=np.int64)
    return ids, offsets, np.concatenate(chunks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA_UNAVAILABLE_ABORT")
    torch.use_deterministic_algorithms(True)
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = EsmModel.from_pretrained(args.model, local_files_only=True).to(device).eval()
    rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in ("train", "dev", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        started = time.monotonic()
        ids, offsets, values = extract(split_rows, tokenizer, model, device, args.batch_size)
        out = args.out_dir / f"{split}_esm.npz"
        tmp = out.with_suffix(".partial.npz")
        np.savez(tmp, ids=np.asarray(ids), offsets=offsets, values=values)
        tmp.replace(out)
        with (args.out_dir / f"{split}_rows.jsonl").open("w") as stream:
            for row in split_rows:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        summary[split] = {"n_sequences": len(split_rows), "n_residues": len(values),
                          "duration_seconds": time.monotonic() - started,
                          "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        print(split, summary[split], flush=True)
    (args.out_dir / "extraction_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
