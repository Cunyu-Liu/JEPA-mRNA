import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import _compat
_compat.bootstrap()

from synthetic_fixtures import make_panel, reduced_dim


@pytest.fixture
def panel():
    with reduced_dim(16):
        yield make_panel(dim=16)