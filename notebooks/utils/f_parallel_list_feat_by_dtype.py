"""Count the column types of several tables at once (one row per table)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pandas import concat, DataFrame, to_numeric
import numpy as np


def parallel_list_feat_by_dtype(df_dict, max_workers=12):
    """Apply ``list_feat_by_dtype`` in parallel to every DataFrame of ``df_dict``.

    Args:
        df_dict (dict[str, pd.DataFrame]): Tables by name.
        max_workers (int): Number of threads.

    Returns:
        pd.DataFrame: One row of counts per table, with a ``table`` column.
    """
    results = []

    def process_table(name, df):
        """Type counts of one table, labelled with its name."""
        temp_df = list_feat_by_dtype(df)
        temp_df["table"] = name
        return temp_df

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_table, name, df): name
            for name, df in df_dict.items()
        }
        for future in as_completed(futures):
            results.append(future.result())

    return concat(results, ignore_index=True)


def list_feat_by_dtype(df):
    """Count the columns of each type in a DataFrame.

    Integers stored as floats (because of NaN) or as text are counted as integers.
    Note: unlike ``separate_feat_by_dtype``, a binary column is also counted in its
    dtype group, so the counts may add up to more than the number of columns.

    Returns:
        pd.DataFrame: A single row with one count per type.
    """
    result = {
        "categorical": 0,
        "float": 0,
        "Integer": 0,
        "Time-related": 0,
        "Binary": 0,
        "Constant": 0,
        "Only NAs": 0,
    }

    for col in df.columns:
        series = df[col]
        dtype = series.dtype

        # Only NaNs
        if series.isna().all():
            result["Only NAs"] += 1
            continue

        # Constant
        if series.nunique(dropna=False) == 1:
            result["Constant"] += 1
            continue

        # Binary (no `continue`: also counted in its dtype group below)
        if series.dropna().nunique() == 2:
            result["Binary"] += 1

        # Text columns: truly categorical, or numbers stored as text
        if dtype == "object":
            converted = to_numeric(series.dropna(), errors="coerce")

            if converted.isna().any():
                # Some values are not numeric -> real categorical column
                result["categorical"] += 1
            else:
                # Every value is numeric: integer or float stored as text
                if np.all(np.mod(converted.values, 1) == 0):
                    result["Integer"] += 1
                else:
                    result["float"] += 1

        elif dtype.name == "category":
            result["categorical"] += 1

        # Time-related
        elif np.issubdtype(dtype, np.datetime64):
            result["Time-related"] += 1

        # Float or Integer (detect real ints inside float columns)
        elif np.issubdtype(dtype, np.floating):
            # Check if all non-null values are actually integers
            values = series.dropna().values
            if np.all(np.mod(values, 1) == 0):
                result["Integer"] += 1
            else:
                result["float"] += 1

        # Real integers
        elif np.issubdtype(dtype, np.integer):
            result["Integer"] += 1

    return DataFrame([result])
