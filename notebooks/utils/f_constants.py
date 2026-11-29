"""Global constants shared by the notebooks (formerly my_packages/__init__.py)."""
from .f_paths import PATH_INPUT, PATH_IMAGE  # noqa: F401

# String ending with "/" as in the former project: the old notebooks
# build paths with `path + "file.csv"`.
PATH_DATA = f"{PATH_INPUT}/"
RANDOM_STATE = 42  # fixed seed for reproducible results
