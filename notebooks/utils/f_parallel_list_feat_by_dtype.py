from concurrent.futures import ThreadPoolExecutor, as_completed
from pandas import concat, DataFrame, to_numeric
import numpy as np


# Version parallèle sur df_dict
def parallel_list_feat_by_dtype(df_dict, max_workers=12):
    """
    Applique list_feat_by_dtype en parallèle sur tous les DataFrames de
    df_dict
    """
    results = []

    def process_table(name, df):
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
    """
    Analyse les types de colonnes dans un DataFrame avec détection corrigée
    des entiers.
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

        # Binary
        if series.dropna().nunique() == 2:
            result["Binary"] += 1

        # Categorical
        if dtype == "object":
            converted = to_numeric(series.dropna(), errors="coerce")

            if converted.isna().any():
                # Certaines valeurs ne sont pas numériques ➤ vrai object
                result["categorical"] += 1
            else:
                # Toutes les valeurs sont numériques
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
