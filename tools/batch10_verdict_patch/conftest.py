import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _candidate in (HERE.parent, HERE):
    _entry = str(_candidate)
    if _entry in sys.path:
        sys.path.remove(_entry)
    sys.path.insert(0, _entry)