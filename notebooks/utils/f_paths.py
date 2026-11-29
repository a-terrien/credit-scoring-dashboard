"""Project paths used by the notebooks (data, raw input tables, images)."""
from pathlib import Path
import os

# Project root: two levels above this file
# parents[0] = .../utils, parents[1] = .../notebooks, parents[2] = .../project
DEFAULT_ROOT = Path(__file__).resolve().parents[2]

# Can be overridden with the PROJECT_ROOT environment variable
ROOT = Path(os.getenv("PROJECT_ROOT", DEFAULT_ROOT))

# Data folders
PATH_DIR = ROOT / "data"
PATH_INPUT = PATH_DIR / "input"
PATH_IMAGE = PATH_DIR / "image"

# Create the folders if they do not exist yet
for d in [PATH_DIR, PATH_INPUT, PATH_IMAGE]:
    d.mkdir(parents=True, exist_ok=True)
