import matplotlib.pyplot as plt


def bar_chart(df, column, title):
    """
    Affiche un histogramme avec les effectifs et pourcentages pour une
    variable catégorielle ou binaire.

    Args:
        df (pd.DataFrame): le DataFrame à analyser
        column (str): le nom de la colonne à afficher
        title (str): le titre du graphique
    """
    value_counts = df[column].value_counts(dropna=False).sort_index()
    total = value_counts.sum()
    percentages = value_counts / total * 100

    # Création du graphique
    _, ax = plt.subplots(figsize=(3, 3))
    bars = ax.bar(
        value_counts.index.astype(str), value_counts.values, color="lightgrey"
    )

    for i, bar in enumerate(bars):
        height = bar.get_height()
        label = f"{value_counts.iloc[i]:,} ({percentages.iloc[i]:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + total * 0.005,
            label,
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_title(title, fontsize=14)
    ax.set_xlabel(column, fontsize=12)
    ax.set_ylabel("Nombre total de clients", fontsize=12)
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11)
    plt.tight_layout()
    plt.show()
