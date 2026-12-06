import csv
import json

from audit_msa_coverage import panel_summary, read_hits


def test_read_hits_parses_cmscan_table(tmp_path):
    path = tmp_path / "scan.tbl"
    path.write_text(
        "# header\n"
        "family RF00001 query - cm 1 10 1 10 + no 1 0.4 0.0 20.0 1e-5 ! description\n"
    )
    hits = read_hits(path)
    assert hits == [{"target": "family", "accession": "RF00001", "query": "query", "score": 20.0, "evalue": 1e-5}]


def test_panel_summary_coverage_and_verdict():
    rows = [
        {"sequence_id": "a", "primary_group": "g1"},
        {"sequence_id": "b", "primary_group": "g2"},
    ]
    hits = [{"query": "a", "accession": "RF00001", "target": "family"}]
    summary = panel_summary(rows, "primary_group", 4, hits, 0.5)
    assert summary["n_covered_chains"] == 1
    assert summary["chain_coverage"] == 0.25
    assert summary["group_coverage"] == 0.5
    assert summary["passed"] is False
