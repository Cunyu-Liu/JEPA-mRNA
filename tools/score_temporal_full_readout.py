#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

from score_temporal_frozen import summarize
from evaluate_family_resnet_energy import paired_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=Path, required=True)
    args = parser.parse_args()
    lock = json.loads((args.panel / "panel_lock.json").read_text())
    prediction_dir = args.panel / "frozen_predictions"
    methods = ["full_readout_embedding", "full_readout_aligned", "full_readout_shuffled",
               "contrafold_mea", "eternafold_mea", "rnafold_mfe", "bpfold_six",
               "mxfold2_trainsetab", "structrfm_bprna1m_v008"]
    external_input = Path(lock["panels"]["sensitivity"]["inputs"])
    with external_input.open() as stream:
        ids = {row["name"] for row in map(json.loads, stream)}
    predictions = {}
    skipped = {}
    for method in methods:
        path = prediction_dir / (method + ".json.gz")
        if not path.exists():
            continue
        with gzip.open(path, "rt") as stream:
            record = json.load(stream)
        if record["method"] != method or Path(record["inputs"]) != external_input:
            raise ValueError("prediction identity mismatch: " + method)
        if set(record["pairs"]) != ids:
            if method.startswith("full_readout_"):
                raise ValueError("full-readout prediction coverage mismatch: " + method)
            skipped[method] = {"n": len(record["pairs"]), "expected": len(ids)}
            continue
        predictions[method] = record["pairs"]
    report = {"status": "temporal_full_readout_external_evaluation", "panels": {},
              "methods": sorted(predictions), "skipped_incomplete_baselines": skipped}
    for panel_name, spec in lock["panels"].items():
        with Path(spec["reference"]).open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        report["panels"][panel_name] = {}
        for reference_key in ("pairs", "raw_chemical_pairs"):
            scores = {method: summarize(rows, values, reference_key)
                      for method, values in predictions.items()}
            paired = {}
            for control in ("full_readout_embedding", "full_readout_shuffled"):
                paired[control] = paired_result(scores["full_readout_aligned"]["group_f1"],
                                                scores[control]["group_f1"])
            paired["passed"] = all(value["delta_macro"] >= 0.02 and value["ci95"][0] > 0
                                   for key, value in paired.items() if key != "passed")
            report["panels"][panel_name][reference_key] = {"methods": scores, "paired": paired}
    output = args.panel / "external_results_full_readout.json.gz"
    tmp = output.with_suffix(".json.gz.tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(report, stream, separators=(",", ":"), allow_nan=False)
    tmp.replace(output)
    print(json.dumps({"output": str(output),
                      "primary": report["panels"]["primary"]["pairs"]["paired"]}), flush=True)


if __name__ == "__main__":
    main()
