"""Import bootstrap for batch11 pilot tools (no project file is modified).

On the compute server the reused project modules import from the registered
checkout. Locally the .round57_work/remote_code/src mirror provides rnajepa.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GAP = HERE.parent
ROOT = GAP.parent

for candidate in (
    str(GAP),
    str(ROOT / ".round57_work" / "remote_code" / "src"),
    "/home/rna_jev_xens2_dualview_round56/src",
    "/home/rna_jev_xens2_dualview_round56/tools",
):
    if Path(candidate).is_dir() and candidate not in sys.path:
        sys.path.insert(0, candidate)