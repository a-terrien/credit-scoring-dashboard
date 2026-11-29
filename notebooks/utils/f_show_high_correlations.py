"""Heatmap restricted to the features involved in at least one strong correlation."""
from utils.f_heatmap_chart import heatmap_chart


def show_high_correlations(df, threshold=0.9):
    """Plot the correlations between the features that have |corr| >= ``threshold`` with another one.

    Args:
        df (pd.DataFrame): Data; only numeric columns are used.
        threshold (float): Minimum absolute correlation.

    Note:
        ``heatmap_chart`` recomputes a correlation on the matrix it receives (see its note).
    """
    correlation_matrix = df.select_dtypes(include="number").corr()

    # Features involved in at least one pair above the threshold (upper triangle only)
    high_corr_vars = set()
    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):
            if abs(correlation_matrix.iloc[i, j]) >= threshold:
                high_corr_vars.add(correlation_matrix.columns[i])
                high_corr_vars.add(correlation_matrix.columns[j])

    if high_corr_vars:
        filtered_matrix = correlation_matrix.loc[
            list(high_corr_vars), list(high_corr_vars)
        ]
        heatmap_chart(filtered_matrix, figsize=(20, 30), annot=False)
    else:
        print(f"Aucune corrélation >= {threshold} trouvée")
