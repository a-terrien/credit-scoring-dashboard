"""Fast correlation heatmap with matplotlib only (no seaborn), for many features.

Taken from the former P7 project (my_packages/modules_visual.py).
"""
import numpy as np
import matplotlib.pyplot as plt


def faster_heatmap(df, figsize=(20,30), annot=True):
    """Heatmap of the absolute Pearson correlations between the columns of ``df``.

    Args:
        df (pd.DataFrame): Numeric data.
        figsize (tuple): Figure size.
        annot (bool): Write the coefficient in each cell (slow for many columns).
    """
    # Absolute correlation matrix
    correlation_matrix = df.corr().abs()

    # Column names, used for both axes
    columns = df.columns

    # Draw the heatmap
    plt.figure(figsize=figsize)
    plt.imshow(correlation_matrix, 
               cmap="coolwarm", 
               interpolation='nearest')

    # Axis tick labels
    plt.xticks(np.arange(len(columns)), columns, rotation=90)
    plt.yticks(np.arange(len(columns)), columns)

    # Colour scale
    plt.colorbar(shrink=0.5)
    
    # Coefficient in each cell
    if annot:
        for i in range(len(columns)):
            for j in range(len(columns)):
                plt.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}", ha='center', va='center')
    
    # Title and display
    plt.title('Pearson Correlation of features', size=15)
    plt.show()
