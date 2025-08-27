import os
import random
import sys

import pytest

try:
    import numpy as np
except Exception:  # numpy may be optional for now
    np = None

# Ensure src is importable when running locally without installing the package
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if os.path.isdir(SRC) and SRC not in sys.path:
    sys.path.insert(0, SRC)


@pytest.fixture(autouse=True, scope="session")
def _set_seeds():
    random.seed(7)
    if np is not None:
        np.random.seed(7)
