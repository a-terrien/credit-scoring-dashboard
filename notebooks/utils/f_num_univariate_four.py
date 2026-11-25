import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter


# ---------- Helpers ----------
def _whiskers_iqr(x):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan, np.nan
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    xin = x[(x >= lo) & (x <= hi)]
    return (x.min(), x.max()) if xin.size == 0 else (xin.min(), xin.max())


def _is_integer_like(x: np.ndarray, tol=1e-9):
    return x.size > 0 and np.all(np.isclose(x, np.round(x), atol=tol))


def _fmt_thousands(x, pos):
    # format 1000 -> "1 000"
    return f"{int(np.round(x)):,}".replace(",", " ")


def _set_adaptive_xticks(ax, data: np.ndarray, fig, min_tick_px=70):
    """
    Ticks X adaptatifs en fonction de la largeur du panneau;
    entiers si données entières.
    """
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    width_px = max(1.0, bbox.width * fig.dpi)
    nbins = max(3, int(width_px // min_tick_px))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=nbins,
                                           integer=_is_integer_like(data)))
    ax.xaxis.set_major_formatter(FuncFormatter(_fmt_thousands))


# ---------- Main ----------
def num_univariate_four(df,
                        features,
                        bins=70,
                        figsize=None,
                        smooth=True,
                        x_min_px=70):
    """
    Affiche 1 à 4 variables numériques en 2 lignes :
      - Haut (ratio 1) : boxplot horizontal ultra-fin,
      SANS afficher de ticks/labels X
      - Bas  (ratio 3) : histogramme gris + courbe lissée optionnelle
    Les deux panneaux d'une même colonne partagent l'abscisse,
    sans espace vertical. Bordures extérieures uniquement.
    Ticks X ADAPTATIFS sur le bas (sans libellé).
    """
    n = len(features)
    assert 1 <= n <= 4, "Passe entre 1 et 4 variables."

    if figsize is None:
        figsize = (5.5 * n, 3)  # ~22x3 pour 4 features

    fig, axes = plt.subplots(
        2,
        n,
        sharex="col",
        figsize=figsize,
        gridspec_kw={"height_ratios": [1, 3], "hspace": 0.0, "wspace": 0.25},
        constrained_layout=False,
    )

    # Uniformiser l'indexation quand n==1
    if n == 1:
        axes = np.asarray(axes).reshape(2, 1)

    outer_lw = 1.2  # bordures extérieures

    for i, feat in enumerate(features):
        x = df[feat].dropna().to_numpy()
        ax_top = axes[0, i]
        ax_bot = axes[1, i]

        # ===== Bas : histogramme =====
        counts, edges, _ = ax_bot.hist(
            x,
            bins=bins,
            color="#d9d9d9",
            edgecolor="#cfcfcf",
            linewidth=0.6,
            alpha=0.95,
        )
        if smooth and counts.size > 5:
            k = max(5, counts.size // 35)
            kernel = np.ones(k) / k
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax_bot.plot(
                centers,
                np.convolve(counts, kernel, mode="same"),
                color="#7a7a7a",
                linewidth=1.4,
            )

        # Ticks X ADAPTATIFS (avec nombres) uniquement en bas
        _set_adaptive_xticks(ax_bot, x, fig, min_tick_px=x_min_px)
        ax_bot.set_xlabel("")  # pas de libellé "titre" sous le graphe
        ax_bot.tick_params(axis="x", which="both", bottom=True,
                           labelbottom=True)

        ax_bot.set_ylabel("Count" if i == 0 else "", fontsize=13)
        ax_bot.grid(True, axis="both", alpha=0.28, linewidth=0.6)
        ax_bot.tick_params(labelsize=11)

        # Bordures extérieures : bas (left/right/bottom ON, top OFF)
        for s in ("left", "right", "bottom"):
            ax_bot.spines[s].set_visible(True)
            ax_bot.spines[s].set_linewidth(outer_lw)
            ax_bot.spines[s].set_color("#6b6b6b")
        ax_bot.spines["top"].set_visible(False)

        xmin, xmax = ax_bot.get_xlim()

        # ===== Haut : boxplot manuel =====
        ax_top.set_xlim(xmin, xmax)
        ax_top.set_ylim(0, 1)
        ax_top.set_title(feat, fontsize=18, pad=6)

        # NE PAS supprimer les ticks partagés -> on cache juste ceux du haut
        for lab in ax_top.get_xticklabels():
            lab.set_visible(False)
        ax_top.tick_params(
            axis="x",
            which="both",
            bottom=False,
            top=False,
            labelbottom=False,
            labeltop=False,
        )

        # Bordures extérieures : haut (left/right/top ON, bottom OFF)
        for s in ("left", "right", "top"):
            ax_top.spines[s].set_visible(True)
            ax_top.spines[s].set_linewidth(outer_lw)
            ax_top.spines[s].set_color("#6b6b6b")
        ax_top.spines["bottom"].set_visible(False)
        ax_top.set_yticks([])

        if x.size:
            med = float(np.median(x))
            q1, q3 = np.percentile(x, [25, 75])
            wlow, whigh = _whiskers_iqr(x)

            y_bar = 0.62
            box_h = 0.32
            cap_h = 0.14

            # moustaches + caps
            ax_top.hlines(y_bar, wlow, whigh, color="#6b6b6b", linewidth=1.4)
            ax_top.vlines(
                [wlow, whigh],
                y_bar - cap_h / 2,
                y_bar + cap_h / 2,
                color="#6b6b6b",
                linewidth=1.4,
            )

            # boîte (Q1–Q3)
            ax_top.add_patch(
                plt.Rectangle(
                    (q1, y_bar - box_h / 2),
                    q3 - q1,
                    box_h,
                    facecolor="#bfbfbf",
                    edgecolor="#6b6b6b",
                    linewidth=1.0,
                )
            )
            # médiane
            ax_top.vlines(
                med,
                y_bar - box_h / 2,
                y_bar + box_h / 2,
                color="#3c3c3c",
                linewidth=1.3,
            )

            # pastille de médiane
            ax_top.text(
                med,
                0.98,
                f"{med:.1f}",
                ha="center",
                va="top",
                fontsize=12,
                color="white",
                bbox=dict(
                    boxstyle="round,pad=0.35", fc="#7a7a7a", ec="#565656",
                    alpha=0.95
                ),
            )

    plt.show()
