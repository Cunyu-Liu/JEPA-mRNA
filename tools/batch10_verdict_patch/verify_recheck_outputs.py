#!/usr/bin/env python3
"""Independent read-back verification of the cross-seed recheck outputs.

Checks, without re-running any bootstrap:
  1. per-seed readback against the original implementations passed;
  2. the reproduced envelope's joint verdicts equal the recorded consolidated
     verdicts (protein/membrane robustness_summary_consolidated.json);
  3. the primary entity_mean caliber's joint verdicts equal those same recorded
     verdicts (headline adjudication preserved);
  4. every input file's sha256 still matches the hash recorded in the output.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RECORDS = ROOT / "交接文档" / "records"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    errors = []
    checks = {}
    for task, name in (("protein", "protein_ss_audit_20261205"),
                       ("membrane", "membrane_topology_audit_20261205")):
        output = json.loads((HERE / "outputs" / f"{task}_cross_seed_paired_ci.json").read_text())
        recorded = json.loads((RECORDS / name / "robustness_summary_consolidated.json").read_text())
        if not output["readback_verification"]["verified"]:
            errors.append(f"{task}: per-seed readback not verified")
        for metric in ("per_protein", "pooled_residue"):
            envelope = output["envelope_reference_not_a_ci"][metric]["joint_verdict"]
            primary = output["entity_mean_then_bootstrap"][metric]["joint_verdict"]
            expected = recorded["verdict"][metric]
            if envelope != expected:
                errors.append(f"{task}/{metric}: envelope joint {envelope} != recorded {expected}")
            if primary != expected:
                errors.append(f"{task}/{metric}: primary joint {primary} != recorded {expected}")
            checks[f"{task}/{metric}"] = {"recorded": expected, "envelope_joint": envelope,
                                          "primary_joint": primary,
                                          "secondary_joint": output["pooled_then_bootstrap"][metric]["joint_verdict"]}
        for entry in output["inputs"]:
            path = Path(entry["path"])
            if not path.is_absolute():
                path = (HERE / path).resolve()
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                errors.append(f"{task}: input modified: {entry['path']}")
    payload = {"verified": not errors, "errors": errors, "checks": checks,
               "date": "2026-12-07"}
    out = HERE / "outputs" / "recheck_verification.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    raise SystemExit(0 if not errors else 1)


if __name__ == "__main__":
    main()