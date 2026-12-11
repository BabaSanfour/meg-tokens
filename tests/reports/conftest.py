import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

matplotlib.use("Agg", force=True)

_SCRIPTS = str(Path(__file__).parents[2] / "scripts" / "figures")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)


@pytest.fixture(autouse=True)
def _close_all_figures():
    yield
    plt.close("all")
