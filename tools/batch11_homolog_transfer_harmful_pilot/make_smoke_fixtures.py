#!/usr/bin/env python3
"""Build synthetic smoke fixtures for CPU tests (never science).

Sequence source resolution (portable, explicit, never silent):
1. local read-only mirror 交接文档/records/2026-12-03_bprna_review/source_supervision/fit.jsonl.gz;
2. else the compute-server file
   /teams/HoulabData_1788502323/liucunyu/foldnar/family_supervised_heads_20261204/fit.jsonl;
3. else explicitly synthetic stem-loop sequences (seed 17), validated against the
   BPfold energy table so every candidate-pair motif key exists.
The chosen source is recorded in splits_rows.json (sequence_source).

Embeddings are synthetic low-rank Gaussian 1280-dim vectors (rank 16 + small noise,
seed 5, chosen so all three reused-solver arms converge on CPU for the local source);
family/cluster identities are synthetic. Fixtures built from different sources may
select different rows; tests assert mechanics, never scientific values.
"""
import _bootstrap  # noqa: F401

import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
LOCAL_SOURCE = ROOT / "交接文档/records/2026-12-03_bprna_review/source_supervision/fit.jsonl.gz"
REMOTE_SOURCE = Path("/teams/HoulabData_1788502323/liucunyu/foldnar"
                     "/family_supervised_heads_20261204/fit.jsonl")
LOCAL_TABLE = ROOT / ".gap_work/batch10_frozen_transfer/remote_mirror/key.energy"
FIXTURE_SEED = 5
LOW_RANK = 16
SYNTH_SEED = 17
COHORT_SIZES = {"train": 6, "dev": 4, "confirm": 4}
MIN_LEN, MAX_LEN = 80, 120
COMPLEMENT = {"A": "U", "U": "A", "G": "C", "C": "G"}


def resolve_table():
    if LOCAL_TABLE.is_file():
        return LOCAL_TABLE
    from family_motif_probe import TABLE as SERVER_TABLE
    if Path(SERVER_TABLE).is_file():
        return Path(SERVER_TABLE)
    raise RuntimeError("KEY_ENERGY_TABLE_UNAVAILABLE: neither the local batch10 mirror nor "
                       f"{SERVER_TABLE} exists; cannot build or run smoke fixtures")


TABLE = resolve_table()


def _synthetic_stem_loop(rng):
    length = int(rng.integers(MIN_LEN, MAX_LEN + 1))
    stem = int(rng.integers(5, 9))
    loop = int(rng.integers(4, 12))
    start = int(rng.integers(0, length - 2 * stem - loop + 1))
    partner = start + stem + loop
    seq = [str(rng.choice(list("ACGU"))) for _ in range(length)]
    for k in range(stem):
        left = str(rng.choice(list("ACGU")))
        seq[start + k] = left
        seq[partner + stem - 1 - k] = COMPLEMENT[left]
    pairs = [[start + k, partner + stem - 1 - k] for k in range(stem)]
    return "".join(seq), pairs


def _motif_keys_valid(seq, table):
    from rnajepa.bpfold_motif import motif_keys
    from rnajepa.harness import valid_pair_mask
    i, j = np.nonzero(np.triu(valid_pair_mask(seq), k=1))
    for a, b in zip(i.tolist(), j.tolist()):
        outer, inner = motif_keys(seq, a, b)
        if outer not in table.energy or inner not in table.energy:
            return False
    return True


def synthetic_rows(count):
    from rnajepa.bpfold_motif import BPfoldEnergyTable
    table = BPfoldEnergyTable(TABLE)
    rng = np.random.default_rng(SYNTH_SEED)
    rows, attempts = [], 0
    while len(rows) < count:
        attempts += 1
        if attempts > 1000:
            raise RuntimeError("SYNTHETIC_FIXTURE_GENERATION_FAILED: no motif-valid synthetic "
                               f"sequence found within {attempts} attempts")
        seq, pairs = _synthetic_stem_loop(rng)
        if _motif_keys_valid(seq, table):
            index = len(rows)
            rows.append({"name": f"SYN_SMOKE_{index:03d}", "seq": seq, "pairs": pairs,
                         "source_row_index": 900000 + index})
    return rows


def read_source():
    total = sum(COHORT_SIZES.values())
    if LOCAL_SOURCE.is_file():
        with gzip.open(LOCAL_SOURCE, "rt") as stream:
            rows = [json.loads(line) for line in stream]
        return "local_source_supervision_gz", rows
    if REMOTE_SOURCE.is_file():
        with REMOTE_SOURCE.open() as stream:
            rows = [json.loads(line) for line in stream]
        return "remote_family_supervised_heads_fit_jsonl", rows
    return "synthetic_fallback", synthetic_rows(total)


def pick_rows():
    label, source = read_source()
    chosen = []
    for row in source:
        seq = row["seq"].upper().replace("T", "U")
        if MIN_LEN <= len(seq) <= MAX_LEN and set(seq) <= set("ACGU") and row["pairs"]:
            chosen.append({"name": row["name"], "seq": seq, "pairs": row["pairs"],
                           "source_row_index": int(row["source_row_index"])})
        if len(chosen) == sum(COHORT_SIZES.values()):
            break
    if len(chosen) != sum(COHORT_SIZES.values()):
        raise RuntimeError(f"not enough eligible rows for the smoke fixture from {label}: "
                           f"{len(chosen)}/{sum(COHORT_SIZES.values())}")
    return label, chosen


def build_fixture(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label, chosen = pick_rows()
    rng = np.random.default_rng(FIXTURE_SEED)
    rows, splits, embedding_blocks, seqs, offsets = [], {}, [], [], [0]
    cursor = 0
    used_names = set()
    for cohort, size in COHORT_SIZES.items():
        splits[cohort] = {}
        for _ in range(size):
            row = chosen[cursor]
            ident = row["name"] if row["name"] not in used_names else f"{row['name']}_{cursor}"
            used_names.add(ident)
            family = f"SMOKE_{cohort.upper()}_{cursor:03d}"
            record = {"sequence_id": ident, "family_id": family, "cluster_id": family,
                      "name": ident, "length": len(row["seq"]),
                      "source_row_index": int(row["source_row_index"]),
                      "seq": row["seq"], "pairs": row["pairs"]}
            rows.append(record)
            splits[cohort][family] = ident
            seqs.append(row["seq"])
            # Low-rank synthetic embeddings mimic the effective low rank of real frozen
            # RiNALMo residues and keep the reused LBFGS solver well-conditioned on CPU.
            hidden = rng.standard_normal((len(row["seq"]), LOW_RANK))
            mixing = rng.standard_normal((LOW_RANK, 1280))
            block = hidden @ mixing / np.sqrt(LOW_RANK) + 0.01 * rng.standard_normal((len(row["seq"]), 1280))
            embedding_blocks.append((block * 0.05).astype(np.float32))
            offsets.append(offsets[-1] + len(row["seq"]))
            cursor += 1
    splits_path = out_dir / "splits_rows.json"
    splits_path.write_text(json.dumps({"splits": splits, "rows": rows,
                                       "sequence_source": label,
                                       "note": "synthetic smoke fixture, not science"},
                                      ensure_ascii=False, indent=1) + "\n")
    embeddings_path = out_dir / "embeddings.npz"
    np.savez(embeddings_path, seqs=np.array(seqs, dtype=object),
             offsets=np.array(offsets, dtype=np.int64), h=np.concatenate(embedding_blocks))
    return splits_path, embeddings_path


def main():
    splits_path, embeddings_path = build_fixture(HERE / "smoke_fixtures")
    print(json.dumps({"splits_json": str(splits_path), "embeddings_npz": str(embeddings_path)}))


if __name__ == "__main__":
    main()