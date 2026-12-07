"""Shared loading / device / manifest helpers for the batch11 pilot runners.

Real-data mode reuses family_embedding_motif_probe.load_rows / read_embeddings /
read_json on the registered 384/192/154 split files. Override mode (--splits-json
+ --embeddings-npz) exists only for CPU synthetic smoke and tests; its outputs
are labeled smoke and must never be cited as science.
"""
import _bootstrap  # noqa: F401

import gzip
import json
from pathlib import Path

import numpy as np
import torch

import family_full_embedding_motif_probe as full
import family_embedding_motif_probe as emb
import family_motif_probe as probe
import scientific_feature_audit as audit

SEED = full.SEED
PENALTY = full.PENALTY
TOL = full.TOL
WIDTH = full.WIDTH
BLOCK = full.BLOCK


def solver_objective_scale():
    # OBJECTIVE_SCALE is an engineering LBFGS rescaling that exists only in the local
    # intermediate mirror of family_full_embedding_motif_probe; the remote final version
    # does not define it. Read the actual module attribute at runtime and record None
    # when absent; never fabricate a default. Scientific protocol (seed/L2/TOL) is
    # identical across versions and does not depend on this field.
    return getattr(full, "OBJECTIVE_SCALE", None)


def setup_device(device):
    if device == "cuda":
        full.require_cuda()
    elif device != "cpu":
        raise ValueError(f"unknown device {device!r}")
    return torch.device(device)


def load_real(args):
    pilot, hold = full.read_json(args.fit), full.read_json(args.confirmation)
    splits = {"train": pilot["train"], "dev": pilot["dev"], "confirm": hold["hold"]}
    rows = emb.load_rows(splits)
    shard = Path(args.shard) if getattr(args, "shard", None) else emb.SHARD
    embeddings = emb.read_embeddings([r for cohort in rows.values() for r in cohort], shard=shard)
    return splits, rows, embeddings, {"mode": "registered", "fit": str(args.fit),
                                      "confirmation": str(args.confirmation),
                                      "panel": str(probe.META), "data": str(probe.DATA),
                                      "embedding_shard": str(shard)}


def load_override(args):
    payload = json.loads(Path(args.splits_json).read_text())
    splits = payload["splits"]
    table = {r["sequence_id"]: r for r in payload["rows"]}
    rows = {}
    for name, families in splits.items():
        cohort = []
        for family, ident in families.items():
            row = dict(table[ident])
            if row["family_id"] != family or row["length"] != len(row["seq"]):
                raise ValueError(f"override row identity mismatch: {ident}")
            row["seq"] = row["seq"].upper().replace("T", "U")
            row["truth"] = {tuple(p) for p in row["pairs"]}
            cohort.append(row)
        rows[name] = cohort
    with np.load(args.embeddings_npz, allow_pickle=True) as data:
        seqs, offsets, values = data["seqs"], data["offsets"], data["h"]
    wanted = {r["seq"] for cohort in rows.values() for r in cohort}
    embeddings = {}
    for index, seq in enumerate(seqs):
        seq = str(seq)
        if seq in wanted:
            embeddings[seq] = values[offsets[index]:offsets[index + 1]]
    if embeddings.keys() != wanted:
        raise ValueError("override embeddings do not cover the override rows")
    return splits, rows, embeddings, {"mode": "override_smoke_not_science",
                                      "splits_json": str(args.splits_json),
                                      "embeddings_npz": str(args.embeddings_npz)}


def project_cohorts(rows, embeddings, device, no_projection):
    if no_projection:
        projected = {seq: np.asarray(arr, dtype=np.float32) for seq, arr in embeddings.items()}
        return projected, {"projection": "none_override_smoke_only"}
    projected, mean, transform, eigenvalues, explained = full.project(
        rows["train"], embeddings, device=str(device))
    return projected, {"projection": "full_rank_train_whitened",
                       "projected_variance_fraction": explained,
                       "_mean": mean, "_transform": transform, "_eigenvalues": eigenvalues}


def save_projection_if_any(out_dir, info):
    if "_mean" not in info:
        return None
    path = Path(out_dir) / "family_full_embedding_projection.npz"
    full.save_projection(path, info.pop("_mean"), info.pop("_transform"), info.pop("_eigenvalues"))
    info["projection_file"] = str(path)
    return path


def feature_sha256(array):
    arr = np.ascontiguousarray(array, dtype=np.float64)
    import hashlib
    return hashlib.sha256(arr.tobytes()).hexdigest()


def construction_hashes():
    here = Path(__file__).resolve().parent
    names = ("homolog_transfer_features.py", "run_homolog_transfer.py",
             "readback_batch11.py", "_common.py", "_bootstrap.py",
             "make_smoke_fixtures.py")
    return {name: audit.sha256_file(here / name) for name in names}


def write_json_gz(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def read_json_gz(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def arm_checkpoint_path(out, arm):
    # Pilot-local minimal checkpoint helpers: the remote final solver module does not
    # export arm_checkpoint_path / write_arm_checkpoint / read_arm_checkpoint (the local
    # intermediate mirror does). These reproduce the registered schema, atomic write and
    # resume validation exactly, without depending on the solver module version and
    # without modifying the official solver. objective_scale is included only when the
    # live module defines it (never fabricated; see solver_objective_scale).
    out = Path(out)
    return out.with_name(out.name + f".arm-{arm}.json.gz")


def write_arm_checkpoint(path, payload):
    path = Path(path)
    record = {"seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL}
    scale = solver_objective_scale()
    if scale is not None:
        record["objective_scale"] = scale
    record.update(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as stream:
        json.dump(record, stream, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def read_arm_checkpoint(path, arm):
    with gzip.open(path, "rt") as stream:
        record = json.load(stream)
    expected = {"arm": arm, "seed": SEED, "l2": PENALTY, "gradient_tolerance": TOL}
    scale = solver_objective_scale()
    if scale is not None:
        expected["objective_scale"] = scale
    for key, value in expected.items():
        if record.get(key) != value:
            raise RuntimeError(f"checkpoint mismatch for {key} in {path}: "
                               f"expected {value!r}, got {record.get(key)!r}")
    return record


def add_override_args(parser):
    parser.add_argument("--fit", type=Path, help="registered family_probe.json.gz (train/dev)")
    parser.add_argument("--confirmation", type=Path, help="registered family_confirmation.json.gz (hold)")
    parser.add_argument("--shard", type=Path, default=None, help="embedding shard override (registered mode)")
    parser.add_argument("--splits-json", type=Path, default=None,
                        help="synthetic smoke override: splits+rows json (never science)")
    parser.add_argument("--embeddings-npz", type=Path, default=None,
                        help="synthetic smoke override: packed seqs/offsets/h npz")
    parser.add_argument("--no-projection", action="store_true",
                        help="skip whitening; only allowed with override inputs (smoke)")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--block", type=int, default=BLOCK)
    parser.add_argument("--table", type=Path, default=probe.TABLE)
    parser.add_argument("--resume", action="store_true")


def resolve_inputs(args):
    override = args.splits_json is not None or args.embeddings_npz is not None
    if override:
        if args.splits_json is None or args.embeddings_npz is None:
            raise ValueError("override mode needs both --splits-json and --embeddings-npz")
        if args.fit is not None or args.confirmation is not None:
            raise ValueError("override mode must not be combined with registered split files")
        return load_override(args)
    if args.no_projection:
        raise ValueError("--no-projection is only allowed with override (smoke) inputs")
    if args.fit is None or args.confirmation is None:
        raise ValueError("registered mode needs --fit and --confirmation")
    return load_real(args)