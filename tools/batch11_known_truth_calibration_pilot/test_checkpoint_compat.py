"""CPU tests for the pilot-local checkpoint / OBJECTIVE_SCALE version compat.

The remote final solver module lacks arm_checkpoint_path / write_arm_checkpoint /
read_arm_checkpoint / OBJECTIVE_SCALE (local intermediate mirror has them). These
tests verify the pilot-local helpers reproduce the registered schema/atomicity/
resume semantics, record the live objective_scale (None when absent, never
fabricated), and that the runner binds the local helpers. Not scientific claims.
"""
import gzip
import json

import pytest

import common
import family_full_embedding_motif_probe as full


def _payload():
    return {"arm": "aligned", "fit": {"coefs": [0.0, 1.0], "stop_reason": "test"},
            "dev": {"macro_f1": 0.5}, "confirm": {"macro_f1": 0.6}}


def _raw(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def test_local_writer_matches_official_schema_when_present(tmp_path):
    if not hasattr(full, "write_arm_checkpoint"):
        pytest.skip("official writer absent in this module version")
    a, b = tmp_path / "a.json.gz", tmp_path / "b.json.gz"
    common.write_arm_checkpoint(a, _payload())
    full.write_arm_checkpoint(b, _payload())
    assert _raw(a) == _raw(b)


def test_atomic_write_leaves_no_tmp(tmp_path):
    p = tmp_path / "c.json.gz"
    common.write_arm_checkpoint(p, _payload())
    assert p.exists()
    assert not (tmp_path / "c.json.gz.tmp").exists()


def test_wrong_arm_rejected(tmp_path):
    p = tmp_path / "c.json.gz"
    common.write_arm_checkpoint(p, _payload())
    with pytest.raises(RuntimeError):
        common.read_arm_checkpoint(p, "shuffled")


def test_objective_scale_absent_recorded_null_not_fabricated(tmp_path, monkeypatch):
    monkeypatch.delattr(full, "OBJECTIVE_SCALE", raising=False)
    assert common.solver_objective_scale() is None
    p = tmp_path / "c.json.gz"
    common.write_arm_checkpoint(p, _payload())
    raw = _raw(p)
    assert "objective_scale" not in raw  # omitted, not fabricated
    rec = common.read_arm_checkpoint(p, "aligned")  # passes without the field
    assert rec["arm"] == "aligned"
    audit = common.solver_module_attributes()
    assert audit["OBJECTIVE_SCALE"] == {"present": False, "value": None}


def test_checkpoint_helpers_work_without_solver_exports(tmp_path, monkeypatch):
    for name in ("write_arm_checkpoint", "read_arm_checkpoint", "arm_checkpoint_path"):
        if hasattr(full, name):
            monkeypatch.delattr(full, name)
    p = tmp_path / "c.json.gz"
    common.write_arm_checkpoint(p, _payload())
    assert common.read_arm_checkpoint(p, "aligned")["arm"] == "aligned"


def test_runner_binds_local_helpers_not_solver_exports():
    import calibration_runner as cr
    import readback_calibration as rb
    for module in (cr, rb):
        src = open(module.__file__).read()
        assert "full.write_arm_checkpoint" not in src
        assert "full.read_arm_checkpoint" not in src
        assert "full.OBJECTIVE_SCALE" not in src


def test_readback_rejects_fabricated_scale(panel, tmp_path):
    import calibration_runner as cr
    import readback_calibration as rb
    out = tmp_path / "cal"
    cr.run_calibration(panel["rows_by_cohort"], panel["projected"], panel["table"],
                       out, device="cpu", synthetic=True)
    with gzip.open(out / "result.json.gz", "rt") as stream:
        result = json.load(stream)
    result["objective_scale"] = 12345.0  # fabricated, differs from live module
    with gzip.open(out / "result.json.gz", "wt") as stream:
        json.dump(result, stream, allow_nan=False)
    assert rb.verify(out, panel["rows_by_cohort"], panel["projected"], panel["table"]) is False