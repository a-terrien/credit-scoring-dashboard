from concurrent.futures import ThreadPoolExecutor
from IPython.display import display, HTML
from pandas import DataFrame


# Fonction pour afficher un tableau des valeurs manquantes
def missing_values_table(df, max_workers=12):
    """
    Analyse et affiche les colonnes avec valeurs manquantes (parallélisé).
    """
    total_cols = df.shape[1]
    total_rows = len(df)

    # Fonction qui calcule pour une seule colonne
    def analyze_column(col):
        missing = df[col].isna().sum()
        if missing > 0:
            return (col, missing, round(100 * missing / total_rows, 1))
        return None

    # ThreadPoolExecutor pour paralléliser l’analyse colonne par colonne
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(executor.map(analyze_column, df.columns))

    # Filtrage des colonnes avec valeurs manquantes
    missing_data = [r for r in results if r is not None]

    # Si aucune valeur manquante
    if not missing_data:
        display(HTML(f"Le dataframe sélectionné a \
            <b>{total_cols}</b> colonnes.<br>"))
        display(HTML("Il n'y a <b>aucune</b> colonne \
            avec des valeurs manquantes.<br>"))
        return DataFrame(columns=["Valeurs Manquantes",
                                  "% des Valeurs Totales"])

    # Construction du DataFrame résultat
    missing_df = DataFrame(
        missing_data,
        columns=["Description", "Valeurs Manquantes", "% des Valeurs Totales"],
    )
    missing_df = missing_df.sort_values(by="% des Valeurs Totales",
                                        ascending=False)

    # Affichage
    display(HTML(f"Le dataframe sélectionné a \
        <b>{total_cols}</b> colonnes.<br>"))
    display(
        HTML(
            f"Il y a <b>{missing_df.shape[0]}</b> colonnes \
                qui ont des valeurs manquantes.<br>"
        )
    )

    return missing_df
