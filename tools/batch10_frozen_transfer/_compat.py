"""Import bootstrap for the batch10 frozen-transfer diagnostic tools.

On the compute server the reused project modules import normally. On a local
CPU mirror the heavy ensemble/extractor dependencies are unavailable; this
module then installs minimal stand-ins that expose only the import-time names
the reused functions never call. Every stand-in raises if invoked, and each
installation is recorded so the run manifest can disclose it. No project file
is modified.
"""
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
MIRROR = HERE / "remote_mirror" / "src"
INSTALLED_STUBS = []


def _refuse(*args, **kwargs):
    raise RuntimeError("a stubbed dependency was called; this path must run on the compute server")


def _stub(name, attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    INSTALLED_STUBS.append(name)


def bootstrap():
    for path in (str(TOOLS), str(MIRROR)):
        if Path(path).is_dir() and path not in sys.path:
            sys.path.insert(0, path)
    try:
        import xens2_ensemble_sweep  # noqa: F401
    except Exception:
        _stub("xens2_ensemble_sweep", {
            "FOLDNAR": Path("/teams/HoulabData_1788502323/liucunyu/foldnar"),
            "BASELINE": "xens2_baseline", "CONFIGS": {},
            "locked_selection": _refuse, "score_members": _refuse})
    try:
        import extract_rinalmo_embeddings  # noqa: F401
    except Exception:
        _stub("extract_rinalmo_embeddings", {
            "embed_split": _refuse, "JSONL_DIR": None, "OUT_DIR": None})
    return list(INSTALLED_STUBS)