#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

from evaluate_family_resnet_energy import paired_result
from score_temporal_frozen import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.reference.open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    predictions = {}
    reference_ids = {row["name"] for row in rows}
    for method in ("full_readout_embedding", "full_readout_aligned", "full_readout_shuffled"):
        with gzip.open(args.predictions / (method + ".json.gz"), "rt") as stream:
            record = json.load(stream)
        if not reference_ids <= set(record["pairs"]):
            raise ValueError("prediction coverage mismatch: " + method)
        predictions[method] = record["pairs"]
    report = {"n": len(rows), "groups": len({row["group"] for row in rows}), "methods": {}, "paired": {}}
    for reference_key in [key for key in ("pairs", "raw_chemical_pairs") if key in rows[0]]:
        scores = {method: summarize(rows, values, reference_key) for method, values in predictions.items()}
        paired = {
            control: paired_result(scores["full_readout_aligned"]["group_f1"], scores[control]["group_f1"])
            for control in ("full_readout_embedding", "full_readout_shuffled")
        }
        paired["passed"] = all(value["delta_macro"] >= 0.02 and value["ci95"][0] > 0
                               for key, value in paired.items() if key != "passed")
        report["methods"][reference_key] = scores
        report["paired"][reference_key] = paired
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
    print(json.dumps({"out": str(args.out), "paired": report["paired"]}), flush=True)


if __name__ == "__main__":
    main()
