from utils.f_heatmap_chart import heatmap_chart


# Usage corrigé pour les corrélations élevées
def show_high_correlations(df, threshold=0.9):
    correlation_matrix = df.select_dtypes(include="number").corr()

    # Trouver les variables avec corrélations élevées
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
