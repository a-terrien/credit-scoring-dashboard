"""Scatter plot to compare two numeric features."""
import matplotlib.pyplot as plt


def num_comparison_graph(df, var1, var2, figsize=(8, 6)):
    """Scatter plot of ``var2`` against ``var1`` (semi-transparent points).

    Args:
        df (pd.DataFrame): Data.
        var1 (str): Feature on the x axis.
        var2 (str): Feature on the y axis.
        figsize (tuple): Figure size.
    """
    plt.figure(figsize=figsize)
    plt.scatter(df[var1], df[var2], alpha=0.5)
    plt.xlabel(f'{var1}')
    plt.ylabel(f'{var2}')
    plt.title(f'Comparaison entre {var1} et {var2}')
    plt.grid(True)
    plt.show()
