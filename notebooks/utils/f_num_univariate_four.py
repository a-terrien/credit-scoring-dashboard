"""Compact univariate view of 1 to 4 numeric features: thin box plot above a histogram."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter


# ---------- Helpers ----------
def _whiskers_iqr(x):
    """Box-plot whisker ends: most extreme values within 1.5 x IQR of the quartiles (Tukey)."""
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
    """True if every value is (numerically) an integer."""
    return x.size > 0 and np.all(np.isclose(x, np.round(x), atol=tol))


def _fmt_thousands(x, pos):
    # Tick formatter: 1000 -> "1 000"
    return f"{int(np.round(x)):,}".replace(",", " ")


def _set_adaptive_xticks(ax, data: np.ndarray, fig, min_tick_px=70):
    """Choose the number of x ticks from the panel width (one tick every ``min_tick_px`` pixels).

    Ticks are integers when the data are integers, with spaces as thousands separators.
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
    """Display 1 to 4 numeric features, one column each, on two rows.

    - top (height 1): very thin horizontal box plot drawn by hand, without x ticks;
    - bottom (height 3): grey histogram + optional smoothed curve (moving average).

    Both panels of a column share the x axis, with no vertical gap and outer borders
    only; the bottom x ticks adapt to the panel width.

    Args:
        df (pd.DataFrame): Data.
        features (list[str]): 1 to 4 numeric features.
        bins (int): Number of histogram bins.
        figsize (tuple | None): Figure size (default: 5.5 inches per feature x 3).
        smooth (bool): Draw the smoothed curve over the histogram.
        x_min_px (int): Minimum spacing between x ticks, in pixels.
    """
    n = len(features)
    assert 1 <= n <= 4, "Passe entre 1 et 4 variables."

    if figsize is None:
        figsize = (5.5 * n, 3)  # ~22x3 for 4 features

    fig, axes = plt.subplots(
        2,
        n,
        sharex="col",
        figsize=figsize,
        gridspec_kw={"height_ratios": [1, 3], "hspace": 0.0, "wspace": 0.25},
        constrained_layout=False,
    )

    # Same 2D indexing when there is a single feature
    if n == 1:
        axes = np.asarray(axes).reshape(2, 1)

    outer_lw = 1.2  # width of the outer borders

    for i, feat in enumerate(features):
        x = df[feat].dropna().to_numpy()
        ax_top = axes[0, i]
        ax_bot = axes[1, i]

        # ===== Bottom: histogram =====
        counts, edges, _ = ax_bot.hist(
            x,
            bins=bins,
            color="#d9d9d9",
            edgecolor="#cfcfcf",
            linewidth=0.6,
            alpha=0.95,
        )
        if smooth and counts.size > 5:
            # Moving average of the bar heights (window ~ 1/35 of the bins)
            k = max(5, counts.size // 35)
            kernel = np.ones(k) / k
            centers = 0.5 * (edges[:-1] + edges[1:])
            ax_bot.plot(
                centers,
                np.convolve(counts, kernel, mode="same"),
                color="#7a7a7a",
                linewidth=1.4,
            )

        # Adaptive x ticks (with numbers) on the bottom panel only
        _set_adaptive_xticks(ax_bot, x, fig, min_tick_px=x_min_px)
        ax_bot.set_xlabel("")  # no axis title under the chart
        ax_bot.tick_params(axis="x", which="both", bottom=True,
                           labelbottom=True)

        ax_bot.set_ylabel("Count" if i == 0 else "", fontsize=13)
        ax_bot.grid(True, axis="both", alpha=0.28, linewidth=0.6)
        ax_bot.tick_params(labelsize=11)

        # Outer borders, bottom panel (left/right/bottom on, top off)
        for s in ("left", "right", "bottom"):
            ax_bot.spines[s].set_visible(True)
            ax_bot.spines[s].set_linewidth(outer_lw)
            ax_bot.spines[s].set_color("#6b6b6b")
        ax_bot.spines["top"].set_visible(False)

        xmin, xmax = ax_bot.get_xlim()

        # ===== Top: box plot drawn by hand =====
        ax_top.set_xlim(xmin, xmax)
        ax_top.set_ylim(0, 1)
        ax_top.set_title(feat, fontsize=18, pad=6)

        # Do NOT remove the shared ticks (that would remove them below too): just hide them here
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

        # Outer borders, top panel (left/right/top on, bottom off)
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

            # Whiskers + caps
            ax_top.hlines(y_bar, wlow, whigh, color="#6b6b6b", linewidth=1.4)
            ax_top.vlines(
                [wlow, whigh],
                y_bar - cap_h / 2,
                y_bar + cap_h / 2,
                color="#6b6b6b",
                linewidth=1.4,
            )

            # Box (Q1-Q3)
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
            # Median line
            ax_top.vlines(
                med,
                y_bar - box_h / 2,
                y_bar + box_h / 2,
                color="#3c3c3c",
                linewidth=1.3,
            )

            # Median value label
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
