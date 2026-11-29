"""Seaborn correlation heatmap (signed or absolute), lower triangle only by default."""
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


def heatmap_chart(
    df,
    annot: bool = True,
    figsize=(20, 15),
    abs_values: bool = False,  # plot |corr| instead of the signed correlation
    fmt: str = ".2f",  # annotation format
    mask_upper: bool = True,  # show the lower triangle only
    square: bool = True,  # square cells
    cmap_div: str = "coolwarm",  # diverging palette for signed correlations
    cmap_seq: str = "Blues",  # sequential palette for |corr|
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Display a correlation heatmap.

    - with ``abs_values=True``, |corr| is plotted with a sequential palette;
    - otherwise the signed correlation is plotted with a diverging palette centred on 0.

    Args:
        df (pd.DataFrame): Data; its numeric columns are correlated.
        annot (bool): Write the coefficient in each cell.
        figsize (tuple): Figure size.
        vmin, vmax (float | None): Colour scale bounds (defaults: -1/0 and 1).

    Note:
        Any DataFrame has ``select_dtypes``, so a correlation matrix passed as ``df``
        is itself correlated again (the "else" branch is only reached for non-DataFrames).
    """

    # 1) Correlation matrix (or use the given matrix directly)
    if hasattr(df, "select_dtypes"):
        corr = df.select_dtypes(include="number").corr()
    else:
        corr = df

    # 2) Drop rows / columns that are entirely NaN (e.g. constant features)
    if corr.isna().all().all():
        print("Aucune donnée de corrélation valide")
        return
    corr = corr.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if corr.empty:
        print("Aucune corrélation à afficher")
        return

    # 3) Values and colour scale
    data = corr.abs() if abs_values else corr
    cmap = cmap_seq if abs_values else cmap_div
    center = None if abs_values else 0  # no centre for |corr|
    if vmin is None:
        vmin = 0 if abs_values else -1
    if vmax is None:
        vmax = 1

    # 4) Mask the upper triangle (diagonal included): the matrix is symmetric
    mask = None
    if mask_upper:
        mask = np.zeros_like(data, dtype=bool)
        mask[np.triu_indices_from(mask)] = True

    # 5) Rendering
    with sns.axes_style("white"):  # white background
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
            linewidths=1,  # visible cell borders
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
        # Readable tick labels
        ax.tick_params(axis="x", labelrotation=45)
        ax.tick_params(axis="y", labelrotation=0)
        fig.tight_layout()
        plt.show()
