#!/usr/bin/env python3
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
from typing import Any

import numpy as np


RULE_VERSION = "sfca-classify-2026-12-07-patch1"


@dataclass
class AuditSpec:
    name: str
    task: str
    representation: str
    feature: str
    permutation_strata: list[str]
    primary_metric: str
    minimum_effect: float
    bootstrap_unit: str
    external_cohort: str | None = None

    def to_dict(self):
        return asdict(self)


def stratified_permutation(values: np.ndarray, strata: np.ndarray, seed: int) -> np.ndarray:
    values = np.asarray(values)
    strata = np.asarray(strata)
    if values.ndim == 0 or len(values) != len(strata):
        raise ValueError("values and strata must have the same leading dimension")
    output = values.copy()
    rng = np.random.default_rng(seed)
    for stratum in np.unique(strata):
        indices = np.flatnonzero(strata == stratum)
        if len(indices) > 1:
            output[indices] = values[rng.permutation(indices)]
    return output


def paired_bootstrap(candidate: dict[Any, float], control: dict[Any, float], seed: int,
                     draws: int = 10000) -> dict[str, Any]:
    keys = sorted(candidate)
    if set(keys) != set(control):
        raise ValueError("candidate and control keys differ")
    diff = np.array([candidate[key] - control[key] for key in keys], dtype=np.float64)
    if len(diff) == 0:
        raise ValueError("empty paired sample")
    rng = np.random.default_rng(seed)
    values = rng.choice(diff, (draws, len(diff)), replace=True).mean(axis=1)
    return {"n": len(diff), "delta": float(diff.mean()),
            "ci95": np.quantile(values, [0.025, 0.975]).tolist()}


def classify_effects(effects: dict[str, dict[str, Any]], minimum_effect: float) -> str:
    if not effects:
        return "inconclusive"
    deltas = {key: float(value["delta"]) for key, value in effects.items()}
    intervals = {key: value["ci95"] for key, value in effects.items()}

    def established_gain(key: str) -> bool:
        return (deltas[key] >= minimum_effect and intervals[key][0] > 0
                and intervals[key][0] >= minimum_effect)

    def established_harm(key: str) -> bool:
        return deltas[key] <= -minimum_effect and intervals[key][1] < 0

    if all(established_gain(key) for key in effects):
        return "complement"
    if any(established_gain(key) for key in effects) and any(established_harm(key) for key in effects):
        return "mixed"
    if any(established_harm(key) for key in effects):
        return "harmful"
    if all(intervals[key][0] <= 0 <= intervals[key][1]
           and intervals[key][1] < minimum_effect
           and intervals[key][0] > -minimum_effect
           for key in effects):
        return "redundant"
    return "inconclusive"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
