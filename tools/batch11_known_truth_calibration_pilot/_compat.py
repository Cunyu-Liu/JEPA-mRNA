"""Import bootstrap for batch11 known-truth calibration pilot.

On the compute server the reused project modules import normally. Locally the
TR1c panel/sequence/embedding assets are absent, but the reused solver modules
only need numpy/torch and the rnajepa source mirror; this module puts the
project tools directory and the local rnajepa mirror on sys.path. Any heavy
import-time dependency that is unavailable locally is replaced by a stand-in
that raises if called, and each installation is recorded for the run manifest.
No project file outside this batch directory is modified.
"""
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
MIRROR_SRC = TOOLS.parent / ".round57_work" / "remote_code" / "src"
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
    for path in (str(TOOLS), str(MIRROR_SRC)):
        if Path(path).is_dir() and path not in sys.path:
            sys.path.insert(0, path)
    return list(INSTALLED_STUBS)