"""Load the raw CSV tables of the Home Credit dataset from ``PATH_INPUT``."""
from time import time
from .f_paths import PATH_INPUT
from pandas import read_csv

# Names (without extension) of every CSV file available in the input folder
file_names = [file.stem for file in PATH_INPUT.glob("*.csv")]


# Previous version, which also returned the name (kept for reference)
# def import_data(name):
#     file_path = PATH_INPUT / f"{name}.csv"
#     start = time()
#     try:
#         df = read_csv(file_path, encoding="ISO-8859-1")
#         duration = time() - start
#         print(f"✅ {name}.csv loaded in {duration:.2f}s — shape: {df.shape}")
#         return name, df
#     except Exception as e:
#         print(f"❌ {name}.csv failed: {e}")
#         return name, None

def import_data(name):
    """Load ``<PATH_INPUT>/<name>.csv`` and print its loading time and shape.

    Args:
        name (str): Table name without the ``.csv`` extension.

    Returns:
        pd.DataFrame | None: The table, or None if it could not be read.
    """
    file_path = PATH_INPUT / f"{name}.csv"
    start = time()
    try:
        df = read_csv(file_path, encoding="ISO-8859-1")
        duration = time() - start
        print(f"✅ {name}.csv loaded in {duration:.2f}s — shape: {df.shape}")
        return df
    except Exception as e:
        print(f"❌ {name}.csv failed: {e}")
        return None
