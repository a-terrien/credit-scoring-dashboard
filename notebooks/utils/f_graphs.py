"""Bar charts of categorical / binary features with counts and percentages (1 to 4 per row)."""

# Previous version of this module, kept commented out for reference.
# The active code starts after this block.
# from matplotlib import pyplot as plt
# import numpy as np

# def bar_chart(df, column, title):
#     """
#     Affiche un histogramme avec les effectifs et pourcentages pour
#     une variable catégorielle ou binaire.
#     """
#     # Comptage des occurrences
#     value_counts = df[column].value_counts(dropna=False).sort_index()
#     total = value_counts.sum()
#     percentages = value_counts / total * 100

#     # Création du graphique
#     fig, ax = plt.subplots(figsize=(3.5, 3))
#     bars = ax.bar(value_counts.index.astype(str), value_counts.values,
#       color = 'lightgrey')

#     # Ajout des effectifs et pourcentages au-dessus des barres
#     for i, bar in enumerate(bars):
#         height = bar.get_height()
#         label = f"{value_counts.iloc[i]:,} \n({percentages.iloc[i]:.1f}%)"
#         ax.text(bar.get_x() + bar.get_width() / 2, height + total * 0.005,
#                 label, ha='center', va='bottom', fontsize=9)

#     # Titres et labels
#     ax.set_title(title, fontsize=12)
#     ax.set_xlabel(column, fontsize=11)
#     ax.set_ylabel("Nombre total de clients", fontsize=11)

#     # Grille horizontale derrière les barres
#     ax.yaxis.grid(True, linestyle="-", alpha=0.7)
#     ax.set_axisbelow(True)

#     plt.xticks(fontsize=10)
#     plt.yticks(fontsize=10)
#     plt.tight_layout()
#     plt.show()

# def _bar_chart_on_ax(df, column, ax, title=None):
#     value_counts = df[column].value_counts(dropna=False).sort_index()
#     total = value_counts.sum()
#     percentages = value_counts / total * 100

#     bars = ax.bar(value_counts.index.astype(str),
#                   value_counts.values, color='lightgrey')

#     for i, bar in enumerate(bars):
#         h = bar.get_height()
#         label = f"{value_counts.iloc[i]:,} \n({percentages.iloc[i]:.1f}%)"
#         ax.text(bar.get_x() + bar.get_width()/2,
#                 h + total * 0.005,
#                 label, ha='center', va='bottom', fontsize=9)

#     ax.set_xlabel(column, fontsize=11)
#     ax.set_ylabel("Count", fontsize=11)
#     ax.yaxis.grid(True, alpha=0.7)
#     ax.set_axisbelow(True)
#     ax.tick_params(labelsize=10)

# def plot_four_bar_charts(df, columns, figsize=(15, 3)):
#     """
#     Affiche de 1 à 4 graphiques barres côte à côte.
#     """
#     n = len(columns)
#     if n == 0:
#         return

#     # squeeze=False -> tableau 2D; on aplatit ensuite pour être robuste
#     fig, axes = plt.subplots(1, 4, figsize=figsize, sharey=True,
# squeeze=False)
#     axes = np.array(axes).ravel()  # -> vecteur d'Axes de longueur 4

#     for i, col in enumerate(columns):
#         _bar_chart_on_ax(df, col, axes[i], title=col)

#     for j in range(n, 4):
#         axes[j].axis('off')

#     plt.tight_layout(w_pad=2.0)
#     plt.show()
# ----------------------------------------------------------------------------- active code
import matplotlib.pyplot as plt
import numpy as np


def _bar_chart_on_ax(df, column, ax, title=None, show_ylabel=True):
    """Draw the bar chart of ``column`` on an existing matplotlib axis (internal helper).

    Bars are sorted by category value (NaN included) and annotated with the count
    and the percentage of the total.
    """
    value_counts = df[column].value_counts(dropna=False).sort_index()
    total = value_counts.sum()
    percentages = value_counts / total * 100

    bars = ax.bar(
        value_counts.index.astype(str), value_counts.values, color="lightgrey"
    )

    # Count and percentage above each bar
    for i, bar in enumerate(bars):
        height = bar.get_height()
        label = f"{value_counts.iloc[i]:,}\n({percentages.iloc[i]:.1f}%)"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + total * 0.005,
            label,
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Axis titles and grid
    if title:
        ax.set_title(title, fontsize=12)
    ax.set_xlabel(column, fontsize=11)
    if show_ylabel:
        ax.set_ylabel("Nombre total de clients", fontsize=11)

    ax.yaxis.grid(True, linestyle="-", alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)


def bar_chart(df, column, title):
    """Display a bar chart with counts and percentages for a categorical or binary feature.

    Args:
        df (pd.DataFrame): Data.
        column (str): Feature to plot.
        title (str): Chart title.
    """
    fig, ax = plt.subplots(figsize=(3.5, 3))
    _bar_chart_on_ax(df, column, ax, title)
    plt.tight_layout()
    plt.show()


def plot_four_bar_charts(df, columns, figsize=(15, 3)):
    """Display 1 to 4 bar charts side by side, sharing the y axis.

    Args:
        df (pd.DataFrame): Data.
        columns (list[str]): 1 to 4 features; unused panels are hidden.
        figsize (tuple): Figure size.
    """
    n = len(columns)
    if n == 0:
        return

    fig, axes = plt.subplots(1, 4, figsize=figsize, sharey=True, squeeze=False)
    axes = np.array(axes).ravel()

    for i, col in enumerate(columns):
        _bar_chart_on_ax(df, col, axes[i], title=col, show_ylabel=(i == 0))

    # Hide the unused panels
    for j in range(n, 4):
        axes[j].axis("off")

    plt.tight_layout(w_pad=2.0)
    plt.show()
