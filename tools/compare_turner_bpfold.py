#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpfold", type=Path, required=True)
    parser.add_argument("--turner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bpfold = load(args.bpfold)
    turner = load(args.turner)
    comparison = {
        "bpfold_passed": bpfold["passed"],
        "turner_passed": turner["passed"],
        "panels": {},
    }
    for panel in ("dev", "confirm"):
        comparison["panels"][panel] = {}
        for arm in ("embedding", "aligned", "shuffled"):
            comparison["panels"][panel][arm] = {
                "bpfold_macro_f1": bpfold[panel][arm]["macro_f1"],
                "turner_macro_f1": turner[panel][arm]["macro_f1"],
                "turner_minus_bpfold_macro_f1": turner[panel][arm]["macro_f1"] - bpfold[panel][arm]["macro_f1"],
            }
        comparison["panels"][panel]["paired"] = {
            "bpfold": bpfold[panel]["paired"],
            "turner": turner[panel]["paired"],
        }
    comparison["interpretation"] = (
        "Descriptive head-to-head comparison only. The features were fitted in separate matched readouts; "
        "no joint model or pooled effect is estimated."
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
