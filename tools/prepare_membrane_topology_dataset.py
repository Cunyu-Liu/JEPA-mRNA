#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path


AA = set("ACDEFGHIKLMNPQRSTVWYX")
VIEWER_URL = "https://topology.bioch.ox.ac.uk/"
ARTICLE_URL = "https://pmc.ncbi.nlm.nih.gov/articles/PMC13220792/"
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def fetch_html(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8")


def parse_proteins(html):
    match = re.search(r"const PROTEINS_INLINE = (\[.*?\]);\s*\n", html, re.S)
    if not match:
        raise ValueError("PROTEINS_INLINE not found")
    return json.loads(match.group(1))


def clean_rows(rows, max_length):
    output = []
    rejected = {"invalid_sequence": 0, "length_mismatch": 0, "too_long": 0,
                "too_short": 0, "no_tmd": 0, "label_mismatch": 0, "overlap": 0}
    for index, row in enumerate(rows):
        seq = row.get("sequence", "")
        if not seq or not set(seq) <= AA:
            rejected["invalid_sequence"] += 1
            continue
        if len(seq) != row.get("length"):
            rejected["length_mismatch"] += 1
            continue
        if len(seq) > max_length:
            rejected["too_long"] += 1
            continue
        if len(seq) < 31:
            rejected["too_short"] += 1
            continue
        tmds = row.get("tmds", [])
        if not tmds:
            rejected["no_tmd"] += 1
            continue
        labels = [0] * len(seq)
        previous_end = 0
        overlap = False
        for tmd in tmds:
            start, end = int(tmd["start"]) - 1, int(tmd["end"])
            if start < previous_end or not 0 <= start < end <= len(seq):
                overlap = True
                break
            labels[start:end] = [1] * (end - start)
            previous_end = end
        if overlap:
            rejected["overlap"] += 1
            continue
        if sum(labels) != sum(int(tmd["length"]) for tmd in tmds):
            rejected["label_mismatch"] += 1
            continue
        output.append({"id": row["uniprot"], "gene": row.get("gene"), "seq": seq,
                       "length": len(seq), "num_tmds": int(row["numTMDs"]),
                       "n_terminus": row["nTerminus"], "c_terminus": row["cTerminus"],
                       "labels": labels, "tmds": tmds, "source_index": index})
    return output, rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path)
    parser.add_argument("--url", default=VIEWER_URL)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    html = args.html.read_text() if args.html else fetch_html(args.url)
    rows = parse_proteins(html)
    cleaned, rejected = clean_rows(rows, args.max_length)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "membrane_topology_raw.json"
    rows_path = args.out_dir / "membrane_topology_sequences.jsonl"
    fasta_path = args.out_dir / "membrane_topology_sequences.fasta"
    raw_path.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    with rows_path.open("w") as stream:
        for row in cleaned:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    with fasta_path.open("w") as stream:
        for row in cleaned:
            stream.write(f">{row['id']}\n{row['seq']}\n")
    provenance = {
        "dataset": "human_membrane_protein_topology",
        "source_url": args.url,
        "article_url": ARTICLE_URL,
        "license": "CC BY 4.0",
        "license_url": LICENSE_URL,
        "citation": "Wu H, Hegde RS. Design principles of human membrane protein topology. J Cell Biol. 2026;225(8):e202604059.",
        "retrieved_date": "2026-12-05",
        "parser": "extract const PROTEINS_INLINE from official viewer HTML",
        "html_sha256": hashlib.sha256(html.encode()).hexdigest(),
        "raw_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "rows_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
        "fasta_sha256": hashlib.sha256(fasta_path.read_bytes()).hexdigest(),
        "raw_proteins": len(rows), "clean_proteins": len(cleaned),
        "max_length": args.max_length, "rejected": rejected,
        "label": "1 inside annotated TMD, 0 otherwise",
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
