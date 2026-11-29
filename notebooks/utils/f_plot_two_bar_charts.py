"""Two bar charts side by side with the count and % of each category.

Taken from the former P7 project (my_packages/modules_visual.py).
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_two_bar_charts(df, feats, figsize=(15, 5)):
    """Bar chart of the category counts for two features, annotated with counts and %.

    Args:
        df (pd.DataFrame): Data.
        feats (list[str]): Two categorical features; missing ones are reported.
        figsize (tuple): Figure size.
    """
    rows = 1
    cols = 2
    figsize = figsize
    sns.set(style="whitegrid")

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False, sharey=False)

    for i, feat in enumerate(feats):
        col = i  # a single row of subplots: the index is the column

        if feat in df.columns:
            temp = df[feat].value_counts()
            df_temp = pd.DataFrame({'labels': temp.index, 'values': temp.values})

            total_values = df_temp['values'].sum()
            df_temp['percentage'] = (df_temp['values'] / total_values) * 100

            ax = sns.barplot(x='labels', y='values', data=df_temp, color='lightgray', ax=axes[col])
            ax.set_title(feat.capitalize(), fontsize=14)
            ax.set_xlabel("", fontsize=12)  # no x axis label
            ax.set_ylabel('Count', fontsize=12)

            for index, value in enumerate(df_temp['values']):
                ax.text(index, value, f"{value}\n({df_temp['percentage'][index]:.1f}%)",
                        ha='center', va='bottom', fontsize=10, color='black')

            ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='right')  # vertical x tick labels

            if ax.get_legend():
                ax.get_legend().remove()  # remove the legend if any
        else:
            # The column is not in the DataFrame: report it instead of failing
            print(f"La colonne {feat} n'existe pas dans le DataFrame.")

    plt.tight_layout()
    plt.show()
    
