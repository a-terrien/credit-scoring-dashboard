import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def heatmap_chart(
    df,
    annot: bool = True,
    figsize=(20, 15),
    abs_values: bool = False,  # << activer valeur absolue
    fmt: str = ".2f",  # format des annotations
    mask_upper: bool = True,  # triangle inférieur par défaut
    square: bool = True,  # cellules carrées (comme img #2)
    cmap_div: str = "coolwarm",  # palette pour corrélation signée
    cmap_seq: str = "Blues",  # palette pour |corr|
    vmin: float | None = None,
    vmax: float | None = None,
):
    """
    Affiche une heatmap de corrélations :
    - si abs_values=True, on trace |corr| avec une palette séquentielle;
    - sinon on trace la corrélation signée avec une palette divergente.
    """

    # 1) Corrélation (ou utiliser la matrice passée directement)
    if hasattr(df, "select_dtypes"):
        corr = df.select_dtypes(include="number").corr()
    else:
        corr = df

    # 2) Nettoyage
    if corr.isna().all().all():
        print("Aucune donnée de corrélation valide")
        return
    corr = corr.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if corr.empty:
        print("Aucune corrélation à afficher")
        return

    # 3) Valeurs et style
    data = corr.abs() if abs_values else corr
    cmap = cmap_seq if abs_values else cmap_div
    center = None if abs_values else 0  # pas de centre pour |corr|
    if vmin is None:
        vmin = 0 if abs_values else -1
    if vmax is None:
        vmax = 1

    # 4) Masque triangle supérieur (incluant la diagonale)
    mask = None
    if mask_upper:
        mask = np.zeros_like(data, dtype=bool)
        mask[np.triu_indices_from(mask)] = True

    # 5) Rendu “proche image #2”
    with sns.axes_style("white"):  # arrière-plan blanc, grille légère
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(
            data,
            mask=mask,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            center=center,
            square=square,
            cbar=True,
            cbar_kws={"shrink": 0.85},
            linewidths=1,  # grille visible
            linecolor="white",
            annot=annot,
            fmt=fmt,
            annot_kws={"fontsize": 10},
        )
        ax.set_title(
            "Heatmap des corrélations linéaires entre variables numériques",
            fontsize=18,
            pad=12,
        )
        # lisibilité des labels comme sur l’image 2
        ax.tick_params(axis="x", labelrotation=45)
        ax.tick_params(axis="y", labelrotation=0)
        fig.tight_layout()
        plt.show()
