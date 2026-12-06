#!/usr/bin/env python3
import argparse
import json
import re
import subprocess
import urllib.request
from pathlib import Path

import gemmi
import numpy as np
from Bio.Align import PairwiseAligner

from dp_decode_c_wrapper import nussinov_map_single
from rnajepa.harness import valid_pair_mask


SELECTED = {
    "16SFWJ_DMS_0001": ("10FZ", "1"),
    "HIV3PR_DMS_0001": ("7OL0", "14"),
    "RNASEP_DMS_0001": ("3DHS", "1"),
    "TPPRSW_DMS_0000": ("2GDI", "1"),
    "TRP4P6_DMS_0005": ("1GID", "1"),
    "YDAORS_DMS_0000": ("4QLN", "1"),
    "ZIKAXR_DMS_0000": ("5TPY", "1"),
}
CANONICAL = {"AU", "UA", "GC", "CG", "GU", "UG"}


def download(url, destination):
    if destination.exists() and destination.stat().st_size > 0:
        return
    request = urllib.request.Request(url, headers={"User-Agent": "RNA-JEV-research-audit"})
    with urllib.request.urlopen(request, timeout=180) as response, destination.open("wb") as stream:
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            stream.write(chunk)


def residue_code(mon_id):
    info = gemmi.find_tabulated_residue(mon_id)
    if info is not None and info.kind == gemmi.ResidueKind.RNA:
        return info.one_letter_code.upper()
    if mon_id and mon_id[0].upper() in "ACGU":
        return mon_id[0].upper()
    return "N"


def chain_maps(cif_path):
    block = gemmi.cif.read_file(str(cif_path)).sole_block()
    table = block.find_mmcif_category("_pdbx_poly_seq_scheme.")
    chains = {}
    for row in table:
        values = list(row)
        strand = str(values[9])
        seq_id = int(values[2])
        mon_id = str(values[3])
        pdb_seq_num = str(values[5])
        insertion = str(values[10])
        chains.setdefault(strand, {"sequence": {}, "map": {}})
        chains[strand]["sequence"][seq_id] = residue_code(mon_id)
        chains[strand]["map"][(pdb_seq_num, insertion)] = seq_id
    for strand, chain in chains.items():
        chain["seq_ids"] = sorted(chain["sequence"])
        chain["sequence"] = "".join(chain["sequence"][key] for key in chain["seq_ids"])
    return chains


def parse_dssr_nt(value):
    match = re.match(r"^([^.]+)\.([A-Za-z][A-Za-z0-9]*?)(\d+)([A-Za-z]?)$", value)
    if match is None:
        raise ValueError(f"cannot parse DSSR nucleotide: {value}")
    return match.group(1), match.group(3), match.group(4) or "."


def project_pairs(sequence, candidates):
    if not candidates:
        return []
    mask = valid_pair_mask(sequence).copy()
    scores = np.full(mask.shape, -np.inf, dtype=np.float64)
    for i, j in candidates:
        if 0 <= i < j < len(sequence) and sequence[i] + sequence[j] in CANONICAL:
            mask[i, j] = True
            scores[i, j] = 1.0
    return sorted(map(tuple, nussinov_map_single(scores, mask)))


def build_one(record, pdb_id, entity_id, output_dir, dssr_bin):
    cif_path = output_dir / f"{pdb_id}.cif"
    dssr_path = output_dir / f"{pdb_id}.dssr.json"
    download(f"https://files.rcsb.org/download/{pdb_id}.cif", cif_path)
    if not dssr_path.exists():
        subprocess.run([dssr_bin, f"-i={cif_path}", "--json", f"-o={dssr_path}", "--pair-only"], check=True)
    dssr = json.loads(dssr_path.read_text())
    chains = chain_maps(cif_path)
    aligner = PairwiseAligner()
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -1.0
    candidates_by_chain = []
    for strand, chain in chains.items():
        seq_ids = chain["seq_ids"]
        chain_sequence = chain["sequence"]
        alignment = aligner.align(record["sequence"], chain_sequence)[0]
        coordinates = alignment.coordinates
        mapping = {}
        matches = 0
        for index in range(coordinates.shape[1] - 1):
            query_start, query_end = coordinates[0, index], coordinates[0, index + 1]
            chain_start, chain_end = coordinates[1, index], coordinates[1, index + 1]
            if query_end <= query_start or chain_end <= chain_start:
                continue
            for query_index, chain_index in zip(range(query_start, query_end), range(chain_start, chain_end)):
                mapping[query_index] = seq_ids[chain_index]
                matches += record["sequence"][query_index] == chain_sequence[chain_index]
        if len(mapping) < 30:
            continue
        identity = matches / len(mapping)
        if identity < 0.9:
            continue
        candidates_by_chain.append((len(mapping), identity, strand, chain, mapping))
    if not candidates_by_chain:
        raise ValueError(f"no high-identity chain mapping for {record['source_id']} in {pdb_id}")
    _, identity, strand, chain, query_to_chain = max(candidates_by_chain, key=lambda item: (item[0], item[1]))
    query_start = min(query_to_chain)
    query_end = max(query_to_chain) + 1
    local_sequence = record["sequence"][query_start:query_end]
    local_reactivity = record["reactivity"][query_start:query_end]
    chain_to_local = {chain_id: query_index - query_start for query_index, chain_id in query_to_chain.items()}
    candidates = []
    for pair in dssr.get("pairs", []):
        try:
            chain1, number1, insertion1 = parse_dssr_nt(pair["nt1"])
            chain2, number2, insertion2 = parse_dssr_nt(pair["nt2"])
        except ValueError:
            continue
        if chain1 != strand or chain2 != strand:
            continue
        seq1 = chain["map"].get((number1, insertion1))
        seq2 = chain["map"].get((number2, insertion2))
        if seq1 is None or seq2 is None:
            continue
        i = chain_to_local.get(seq1)
        j = chain_to_local.get(seq2)
        if i is None or j is None:
            continue
        i, j = sorted((i, j))
        if 0 <= i < j < len(local_sequence) and local_sequence[i] + local_sequence[j] in CANONICAL:
            candidates.append((i, j))
    pairs = project_pairs(local_sequence, candidates)
    return {
        "name": record["source_id"],
        "source_id": record["source_id"],
        "pdb_id": pdb_id,
        "entity_id": entity_id,
        "strand": strand,
        "query_start": query_start,
        "query_end": query_end,
        "alignment_identity": identity,
        "mapped_query_positions": len(query_to_chain),
        "seq": local_sequence,
        "pairs": [list(pair) for pair in pairs],
        "reactivity": local_reactivity,
        "modifiers": record["modifiers"],
        "n_dssr_candidate_pairs": len(candidates),
        "n_projected_pairs": len(pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dssr", type=str, default="/home/rna_jev/third_party/DSSR-v1.9.10/x3dna-dssr")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = {record["source_id"]: record for record in (json.loads(line) for line in args.panel.read_text().splitlines() if line)}
    output = []
    audit = []
    failures = []
    for source_id, (pdb_id, entity_id) in SELECTED.items():
        try:
            record = build_one(records[source_id], pdb_id, entity_id, args.out_dir, args.dssr)
        except Exception as exc:
            failures.append({"source_id": source_id, "pdb_id": pdb_id, "error": str(exc)})
            print(json.dumps(failures[-1]), flush=True)
            continue
        if record["n_projected_pairs"] == 0:
            failures.append({"source_id": source_id, "pdb_id": pdb_id, "error": "no projected PDB base pairs in mapped region"})
            print(json.dumps(failures[-1]), flush=True)
            continue
        output.append(record)
        audit.append({key: record[key] for key in ("source_id", "pdb_id", "entity_id", "strand", "query_start", "query_end", "alignment_identity", "mapped_query_positions", "n_dssr_candidate_pairs", "n_projected_pairs")})
        print(json.dumps(audit[-1]), flush=True)
    labels_path = args.out_dir / "dms_pdb_labels.jsonl"
    with labels_path.open("w", encoding="utf-8") as stream:
        for record in output:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    (args.out_dir / "dms_pdb_panel_audit.json").write_text(json.dumps({"n_records": len(output), "records": audit, "failures": failures}, indent=2) + "\n")
    print(json.dumps({"n_records": len(output), "labels": str(labels_path)}, indent=2))


if __name__ == "__main__":
    main()
