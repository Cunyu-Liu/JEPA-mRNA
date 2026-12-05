#!/usr/bin/env python3
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


ARMS = ("full_readout_embedding", "full_readout_shuffled", "full_readout_aligned")


def load_json(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def load_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def paired(candidate, control, seed=20261206, draws=10000):
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("candidate and control group sets differ")
    diff = np.array([candidate[key] - control[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n_groups": len(diff), "delta_macro": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def summarize(group_f1, selected):
    selected_set = set(selected)
    filtered = {
        arm: {group: value for group, value in group_f1[arm].items() if group in selected_set}
        for arm in ARMS
    }
    means = {arm: float(np.mean([filtered[arm][group] for group in selected])) for arm in ARMS}
    effects = {
        "full_readout_embedding": paired(filtered["full_readout_aligned"],
                                          filtered["full_readout_embedding"]),
        "full_readout_shuffled": paired(filtered["full_readout_aligned"],
                                         filtered["full_readout_shuffled"]),
    }
    return {"n_groups": len(selected), "means": means, "paired": effects}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--earlier-result", type=Path, required=True)
    parser.add_argument("--earlier-reference", type=Path, required=True)
    parser.add_argument("--temporal-result", type=Path, required=True)
    parser.add_argument("--exposure-groups", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    earlier = load_json(args.earlier_result)
    earlier_rows = load_jsonl(args.earlier_reference)
    groups = sorted({row["group"] for row in earlier_rows})
    stored_groups = earlier["groups"]
    if isinstance(stored_groups, list):
        stored_group_set = set(stored_groups)
    else:
        stored_group_set = None
    if (stored_group_set is not None and set(groups) != stored_group_set) or (
            stored_group_set is None and len(groups) != int(stored_groups)):
        raise ValueError("earlier group manifest differs from reference rows")
    nonempty_groups = sorted({row["group"] for row in earlier_rows if row["pairs"]})
    empty_groups = sorted(set(groups) - set(nonempty_groups))
    earlier_group_f1 = {
        arm: earlier["methods"]["pairs"][arm]["group_f1"] for arm in ARMS
    }
    earlier_summary = {
        "all_chains": summarize(earlier_group_f1, groups),
        "nonempty_reference_groups": summarize(earlier_group_f1, nonempty_groups),
        "empty_reference_groups": {
            "n_groups": len(empty_groups),
            "means": {arm: float(np.mean([earlier_group_f1[arm][group] for group in empty_groups]))
                      for arm in ARMS},
        },
        "empty_reference_chains": sum(not row["pairs"] for row in earlier_rows),
        "nonempty_reference_chains": sum(bool(row["pairs"]) for row in earlier_rows),
    }

    temporal = load_json(args.temporal_result)
    exposure = load_json(args.exposure_groups)
    temporal_summary = {}
    for panel_name, panel in temporal["panels"].items():
        all_groups = sorted(panel["pairs"]["methods"]["full_readout_aligned"]["group_f1"])
        excluded = set(exposure["panels"][panel_name]["any_overlap_groups"])
        selected = [group for group in all_groups if group not in excluded]
        group_f1 = {arm: panel["pairs"]["methods"][arm]["group_f1"] for arm in ARMS}
        temporal_summary[panel_name] = {
            "excluded_groups": sorted(excluded),
            "all_groups": summarize(group_f1, all_groups),
            "exposure_excluded": summarize(group_f1, selected),
        }

    output = {
        "analysis": "rna_reference_and_exposure_sensitivity",
        "date": "2026-12-05",
        "bootstrap": {"unit": "structure_group", "draws": 10000, "seed": 20261206},
        "earlier_pdb": earlier_summary,
        "temporal_pdb": temporal_summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(output, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
