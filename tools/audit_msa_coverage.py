#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path


def read_hits(path):
    hits = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) <= 16:
                continue
            hits.append({
                "target": parts[0],
                "accession": parts[1],
                "query": parts[2],
                "score": float(parts[14]),
                "evalue": float(parts[15]),
            })
    return hits


def panel_summary(manifest_rows, group_column, total_chains, hits, threshold):
    chains = {hit["query"] for hit in hits}
    all_groups = {row[group_column] for row in manifest_rows if row[group_column]}
    covered_groups = {row[group_column] for row in manifest_rows if row["sequence_id"] in chains}
    chain_coverage = len(chains) / total_chains if total_chains else 0.0
    group_coverage = len(covered_groups) / len(all_groups) if all_groups else 0.0
    return {
        "n_hits": len(hits),
        "n_covered_chains": len(chains),
        "total_chains": total_chains,
        "chain_coverage": chain_coverage,
        "n_covered_groups": len(covered_groups),
        "total_groups": len(all_groups),
        "group_coverage": group_coverage,
        "families": sorted({(hit["accession"], hit["target"]) for hit in hits}),
        "passed": chain_coverage >= threshold and group_coverage >= threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--primary-tbl", type=Path, required=True)
    parser.add_argument("--sensitivity-tbl", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = {
        "threshold": args.threshold,
        "primary": panel_summary(rows, "primary_group", 46, read_hits(args.primary_tbl), args.threshold),
        "sensitivity": panel_summary(rows, "sensitivity_group", 86, read_hits(args.sensitivity_tbl), args.threshold),
    }
    result["verdict"] = "PROCEED_TO_COVARIANCE" if result["primary"]["passed"] else "INCONCLUSIVE_DESIGN_UNDERPOWERED"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
