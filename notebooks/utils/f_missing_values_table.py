"""Table of the columns that contain missing values, with their count and percentage."""
from concurrent.futures import ThreadPoolExecutor
from IPython.display import display, HTML
from pandas import DataFrame


def missing_values_table(df, max_workers=12):
    """List the columns that contain missing values (columns processed in parallel).

    Args:
        df (pd.DataFrame): Data to analyse.
        max_workers (int): Number of threads.

    Returns:
        pd.DataFrame: One row per column with missing values (name, count, % of rows),
        sorted by decreasing percentage; empty if there is no missing value.
    """
    total_cols = df.shape[1]
    total_rows = len(df)

    def analyze_column(col):
        """(name, count, %) for one column, or None if it has no missing value."""
        missing = df[col].isna().sum()
        if missing > 0:
            return (col, missing, round(100 * missing / total_rows, 1))
        return None

    # One task per column, run in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(analyze_column, df.columns))

    # Keep only the columns that have missing values
    missing_data = [r for r in results if r is not None]

    # No missing value at all: return an empty table
    if not missing_data:
        display(HTML(f"Le dataframe sélectionné a \
            <b>{total_cols}</b> colonnes.<br>"))
        display(HTML("Il n'y a <b>aucune</b> colonne \
            avec des valeurs manquantes.<br>"))
        return DataFrame(columns=["Valeurs Manquantes",
                                  "% des Valeurs Totales"])

    # Build the result table
    missing_df = DataFrame(
        missing_data,
        columns=["Description", "Valeurs Manquantes", "% des Valeurs Totales"],
    )
    missing_df = missing_df.sort_values(by="% des Valeurs Totales",
                                        ascending=False)

    # Short summary displayed above the table
    display(HTML(f"Le dataframe sélectionné a \
        <b>{total_cols}</b> colonnes.<br>"))
    display(
        HTML(
            f"Il y a <b>{missing_df.shape[0]}</b> colonnes \
                qui ont des valeurs manquantes.<br>"
        )
    )

    return missing_df
