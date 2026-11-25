# Repris de l'ancien projet P7 (my_packages/modules_visual.py)
import numpy as np
import matplotlib.pyplot as plt


def faster_heatmap(df, figsize=(20,30), annot=True):
    # Calculer la matrice de corrélation
    correlation_matrix = df.corr().abs()

    # Récupération des noms de colonnes pour l'axe x et y
    columns = df.columns

    # Création de la heatmap 
    plt.figure(figsize=figsize)
    plt.imshow(correlation_matrix, 
               cmap="coolwarm", 
               interpolation='nearest')

    # Ajout des étiquettes pour les axes x et y
    plt.xticks(np.arange(len(columns)), columns, rotation=90)
    plt.yticks(np.arange(len(columns)), columns)

    # Ajout d'une légende 
    plt.colorbar(shrink=0.5)
    
    # Ajout des pourcentages de corr dans chaque cellule
    if annot:
        for i in range(len(columns)):
            for j in range(len(columns)):
                plt.text(j, i, f"{correlation_matrix.iloc[i, j]:.2f}", ha='center', va='center')
    
    # Ajouter un titre et afficher la heatmap
    plt.title('Pearson Correlation of features', size=15)
    plt.show()
