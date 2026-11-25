# Observation du nombre de colonnes, lignes, valeurs, valeurs manquantes,
# pourcentage de valeurs manquantes
# et de lignes dupliquées superficiellement dans les deux datasets
def analyze_dataframe(name, df):
    """Analyse rapide d'un DataFrame"""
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
