from concurrent.futures import ThreadPoolExecutor
from IPython.display import display
from pandas import DataFrame


# Fonction pour afficher un résumé structuré des colonnes d’un DataFrame
def info_table(df, max_workers=12):
    """
    Affiche un résumé structuré des colonnes d’un DataFrame :
    - Nom, type, nombre total, uniques, % NaNs, % duplicats (colonne entière)
    """

    def process_column(col):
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

    # Exécution parallèle par colonne
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(process_column, df.columns))

    # Affichage formaté (Jupyter-friendly)
    return display(DataFrame(results))
