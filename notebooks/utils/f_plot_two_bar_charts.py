# Repris de l'ancien projet P7 (my_packages/modules_visual.py)
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def plot_two_bar_charts(df, feats, figsize=(15, 5)):
    rows = 1
    cols = 2
    figsize = figsize
    sns.set(style="whitegrid")

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False, sharey=False)

    for i, feat in enumerate(feats):
        col = i  # Utilisez simplement l'index pour spécifier la colonne, car nous avons une seule ligne

        if feat in df.columns:
            temp = df[feat].value_counts()
            df_temp = pd.DataFrame({'labels': temp.index, 'values': temp.values})

            total_values = df_temp['values'].sum()
            df_temp['percentage'] = (df_temp['values'] / total_values) * 100

            ax = sns.barplot(x='labels', y='values', data=df_temp, color='lightgray', ax=axes[col])
            ax.set_title(feat.capitalize(), fontsize=14)
            ax.set_xlabel("", fontsize=12)  # Supprime le label de l'axe x
            ax.set_ylabel('Count', fontsize=12)

            for index, value in enumerate(df_temp['values']):
                ax.text(index, value, f"{value}\n({df_temp['percentage'][index]:.1f}%)",
                        ha='center', va='bottom', fontsize=10, color='black')

            ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='right')  # Rotation des étiquettes sur l'axe x

            if ax.get_legend():
                ax.get_legend().remove()  # Supprime la légende si elle existe
        else:
            # Si la colonne n'existe pas dans le DataFrame, affiche un message d'erreur
            print(f"La colonne {feat} n'existe pas dans le DataFrame.")

    plt.tight_layout()
    plt.show()
    
