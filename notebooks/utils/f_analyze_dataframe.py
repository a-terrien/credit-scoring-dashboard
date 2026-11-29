"""Quick shape / missing-value / duplicate summary of a DataFrame."""


def analyze_dataframe(name, df):
    """Summarise the size and quality of a DataFrame in one row.

    Counts columns, rows, cells, missing cells (and their percentage) and
    rows that are exact duplicates of another row.

    Args:
        name (str): label of the dataset, stored in the output.
        df (pd.DataFrame): DataFrame to analyse.

    Returns:
        dict: keys Dataset_name, Nb_columns, Nb_rows, Nb_values, Nb_missing,
        Perc_missing and identical_rows (every copy of a duplicated row is
        counted, because keep=False).
    """
    n_rows, n_cols = df.shape
    n_values = n_rows * n_cols
    n_missing = df.isna().sum().sum()
    perc_missing = round((n_missing / n_values) * 100, 2) if n_values else 0.0
    duplicated_rows = df.duplicated(keep=False).sum()

    return {
        "Dataset_name": name,
        "Nb_columns": n_cols,
        "Nb_rows": n_rows,
        "Nb_values": n_values,
        "Nb_missing": n_missing,
        "Perc_missing": perc_missing,
        "identical_rows": duplicated_rows,
    }
