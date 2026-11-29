"""Column-by-column summary table of a DataFrame (types, uniques, missing values, duplicates)."""
from concurrent.futures import ThreadPoolExecutor
from IPython.display import display
from pandas import DataFrame


def info_table(df, max_workers=12):
    """Display a structured summary of the columns of a DataFrame.

    For each column: name, dtype, number of values, number of unique values,
    % of missing values and % of duplicated values (within the column).

    Args:
        df (pd.DataFrame): Data to describe.
        max_workers (int): Number of threads (columns are processed in parallel).

    Returns:
        None: the table is displayed in the notebook.
    """

    def process_column(col):
        """Statistics of one column (one row of the summary table)."""
        total = df.shape[0]
        non_null = df[col].notna().sum()
        null_pct = round(100 * (1 - non_null / total), 2)
        unique = df[col].nunique(dropna=False)
        duplicated_pct = round(100 * df[col].duplicated(keep=False).sum() /
                               total, 2)

        return {
            "Description": col,
            "Type du format": df[col].dtype.name,
            "Nombre de valeurs totale": total,
            "Nombre de valeurs uniques": unique,
            "Pourcentage de valeurs manquantes": null_pct,
            "Pourcentage de duplicates": duplicated_pct,
        }

    # One task per column, run in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_column, df.columns))

    # Display as a table in Jupyter
    return display(DataFrame(results))
