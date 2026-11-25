import matplotlib.pyplot as plt


# Fonction pour comparer deux variables numériques
def num_comparison_graph(df, var1, var2, figsize=(8, 6)):
    plt.figure(figsize=figsize)
    plt.scatter(df[var1], df[var2], alpha=0.5)
    plt.xlabel(f'{var1}')
    plt.ylabel(f'{var2}')
    plt.title(f'Comparaison entre {var1} et {var2}')
    plt.grid(True)
    plt.show()
