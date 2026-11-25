# Repris de l'ancien projet P7 (my_packages/modules_visual.py)
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def bivariate_barplot(df, x_var, y_var='TARGET', figsize=(3, 2)):
    plt.figure(figsize=figsize)
    sns.countplot(data=df, x=x_var, hue=y_var, palette='Dark2')
    plt.title(f"{x_var.capitalize()} vs {y_var.capitalize()}", fontsize=14, pad=30)
    plt.xlabel(x_var.capitalize(), fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.legend(title=y_var.capitalize(), loc='upper right', labels=df[y_var].unique())

    # Ajout des annotations (pourcentage et nombre de count) au-dessus des barres
    total_values = df[x_var].value_counts().sum()
    for p in plt.gca().patches:
        height = p.get_height()
        plt.gca().annotate(f"{height}\n({height/total_values*100:.1f}%)", 
                           xy=(p.get_x() + p.get_width() / 2, height), 
                           xytext=(0, 3),  # 3 points de décalage au-dessus de la barre
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=10, color='black')

    plt.show()

def plot_four_bivariate_barplots(df, feats):
    rows = 1
    cols = 4
    figsize = (15, 3)
    sns.set(style="whitegrid")

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False, sharey=False)

    for i, feat in enumerate(feats):
        if feat in df.columns:
            ax = axes[i]  # Sélectionne l'axe actuel pour tracer le graphe
            sns.countplot(data=df, x=feat, hue='TARGET', palette='Dark2', ax=ax)
            ax.set_title(feat.capitalize(), fontsize=14, pad=30)
            ax.set_xlabel("", fontsize=12)
            ax.set_ylabel("Count", fontsize=12)
            ax.legend(title='TARGET', loc='upper right', labels=df['TARGET'].unique())

            # Ajout des annotations (pourcentage et nombre de count) au-dessus des barres
            total_values = df[feat].value_counts().sum()
            for p in ax.patches:
                height = p.get_height() 
                ax.annotate(f"{height}\n({height/total_values*100:.1f}%)", 
                            xy=(p.get_x() + p.get_width() / 2, height), 
                            xytext=(0, 3),  # 3 points de décalage au-dessus de la barre
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10, color='black')

        else:
            # Si la colonne n'existe pas dans le DataFrame, affiche un message d'erreur
            print(f"La colonne {feat} n'existe pas dans le DataFrame.")

    plt.tight_layout()
    plt.show()

def crosstab_fct(df, x_var, y_var='TARGET'):
    crosstab_list = (pd.crosstab(df[x_var], df[y_var], normalize='index')
                    .stack()
                    .reset_index()
                    .sort_values(by=y_var, ascending=True)
                    .iloc[:, 2]
                    .to_numpy()* 100).round(2)
    return crosstab_list

def plot_bivariate_relative_barplot(df, x_var, y_var='TARGET', figsize=(15, 3.5)):
    # Création du graphe
    plt.figure(figsize=figsize)
    sns.countplot(data=df, x=x_var, hue=y_var, palette='Dark2')
    plt.title(f"{x_var.capitalize()} vs {y_var.capitalize()}", fontsize=14, pad=30)
    plt.xlabel(x_var.capitalize(), fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.legend(title=y_var.capitalize(), loc='upper right', labels=df[y_var].unique())
    plt.xticks(rotation=90)
    
    # Calcul du pourcentage 
    crosstab_list = crosstab_fct(df, x_var, y_var)

    # Ajout des annotations (percentages) au dessus des barres
    for p, percentage in zip(plt.gca().patches, crosstab_list):
        x, height = p.get_x(), p.get_height()
        if not pd.isnull(height):
            plt.gca().annotate(f"{height} ({percentage:.1f}%)",
                               xy=(x + p.get_width() / 2, height),
                               xytext=(0, 3),  # 3 points de décalage au-dessus de la barre
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=10, color='black', rotation=90)
    plt.show()
    
def plot_several_bivariate_relative_barplots(df, feats, y_var='TARGET', cols=4):
    rows = 1
    if cols == 2:
        figsize = (15, 5)
    else: 
        cols = 4
        figsize = (15, 3.5)
    sns.set(style="whitegrid")

    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=False, sharey=False)

    for i, feat in enumerate(feats):
        if feat in df.columns:
            ax = axes[i]  # Sélectionne l'axe actuel pour tracer le graphe
            sns.countplot(data=df, x=feat, hue=y_var, palette='Dark2', ax=ax)
            ax.set_title(f"{feat.capitalize()} vs {y_var.capitalize()}", fontsize=14, pad=30)
            ax.set_xlabel("", fontsize=12)
            ax.set_ylabel("Nombre", fontsize=12)
            ax.legend(title=y_var.upper(), loc='upper right', labels=df[y_var].unique())    
            
            # Calcul du pourcentage 
            crosstab_list = crosstab_fct(df, feat, y_var)
            
            # Ajout des annotations (percentages) au dessus des barres
            for p, percentage in zip(ax.patches, crosstab_list):
                x, height = p.get_x(), p.get_height()
                if not pd.isnull(height):
                    ax.annotate(f"{height}\n({percentage:.1f}%)",
                                    xy=(x + p.get_width() / 2, height),
                                    xytext=(0, 3),  # 3 points de décalage au-dessus de la barre
                                    textcoords="offset points",
                                    ha='center', va='bottom', fontsize=10, color='black')
        else:
            pass
    plt.tight_layout()
    plt.show() 
    

