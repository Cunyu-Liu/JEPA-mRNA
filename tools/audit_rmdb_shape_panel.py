#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import yaml


def parse_entry(path):
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return None
    parts = text.split("---", 2)
    if len(parts) < 3:
        return None
    try:
        data = yaml.safe_load(parts[1])
    except Exception:
        return None
    annotation = data.get("annotation") or {}
    modifiers = [str(value).upper() for value in (annotation.get("modifier") or [])]
    if not any(modifier in {"SHAPE", "DMS"} for modifier in modifiers):
        return None
    sequence = str(data.get("sequence") or "").upper().replace("T", "U")
    structure = str(data.get("structure") or "")
    if not re.fullmatch(r"[ACGU]+", sequence):
        return None
    if not any(symbol in "()[]{}<>" for symbol in structure):
        return None
    return data


def download(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "RNA-JEV-research-audit"})
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
            temporary.replace(destination)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}: {last_error}")


def construct_records(rdat_path, entry):
    from rdat_kit.handler import RDATFile

    with rdat_path.open(encoding="utf-8") as stream:
        parsed = RDATFile()
        parsed.load(stream)
    records = []
    for construct_name, construct in parsed.constructs.items():
        sequence = str(construct.sequence or "").upper().replace("T", "U")
        structure = str(construct.structure or "")
        if not re.fullmatch(r"[ACGU]+", sequence):
            continue
        if len(structure) != len(sequence) or not any(symbol in "()[]{}<>" for symbol in structure):
            continue
        best = None
        for data_index, section in enumerate(construct.data):
            values = np.asarray(section.values, dtype=np.float64)
            if len(values) != len(sequence):
                continue
            finite = np.isfinite(values)
            coverage = float(finite.mean())
            candidate = {
                "source_id": entry["rmdb_id"],
                "construct": construct_name,
                "data_index": data_index,
                "modifiers": [str(value).upper() for value in ((entry.get("annotation") or {}).get("modifier") or [])],
                "sequence": sequence,
                "structure": structure,
                "reactivity": [float(value) if np.isfinite(value) else None for value in values],
                "finite_count": int(finite.sum()),
                "coverage": coverage,
                "rdat_path": str(rdat_path),
            }
            if best is None or candidate["finite_count"] > best["finite_count"]:
                best = candidate
        if best is not None:
            records.append(best)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entries-dir", type=Path, required=True)
    parser.add_argument("--rdatkit-path", type=Path, default=Path("/home/rna_jev_prior_integration/.deps/RDATKit"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    sys.path.insert(0, str(args.rdatkit_path))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    entries = [parse_entry(path) for path in sorted(args.entries_dir.glob("*.md"))]
    entries = [entry for entry in entries if entry is not None]

    def process(entry):
        destination = args.out_dir / f"{entry['rmdb_id']}.rdat"
        download(entry["rdat"], destination)
        return construct_records(destination, entry)

    all_records = []
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process, entry): entry for entry in entries}
        for future in concurrent.futures.as_completed(futures):
            entry = futures[future]
            try:
                all_records.extend(future.result())
            except Exception as exc:
                failures.append({"source_id": entry["rmdb_id"], "error": str(exc)})

    usable = [record for record in all_records if record["finite_count"] >= 10 and record["coverage"] >= 0.5]
    by_sequence = {}
    for record in usable:
        current = by_sequence.get(record["sequence"])
        if current is None or (record["coverage"], record["finite_count"]) > (current["coverage"], current["finite_count"]):
            by_sequence[record["sequence"]] = record
    panel = sorted(by_sequence.values(), key=lambda record: record["source_id"])
    panel_path = args.out.with_suffix(".panel.jsonl")
    with panel_path.open("w", encoding="utf-8") as stream:
        for record in panel:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    summary = {
        "n_entries": len(entries),
        "n_constructs": len(all_records),
        "n_usable_constructs": len(usable),
        "n_unique_sequences": len(panel),
        "n_failures": len(failures),
        "failures": failures,
        "coverage_quantiles": np.quantile([record["coverage"] for record in usable], [0, 0.25, 0.5, 0.75, 1.0]).tolist() if usable else [],
        "panel_path": str(panel_path),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
