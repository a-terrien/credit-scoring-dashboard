# Repris de l'ancien projet P7 (my_packages/modules_visual.py)
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects


def add_median_labels(ax, precision='.1f'):
    lines = ax.get_lines()
    boxes = [c for c in ax.get_children() if type(c).__name__ == 'PathPatch']
    lines_per_box = int(len(lines) / len(boxes))
    for median in lines[4:len(lines):lines_per_box]:
        x, y = (data.mean() for data in median.get_data())
        # choose value depending on horizontal or vertical plot orientation
        value = x if (median.get_xdata()[1] - median.get_xdata()[0]) == 0 else y
        text = ax.text(x, y, f'{value:{precision}}', ha='center', va='center',
                       fontweight='bold', color='white', fontsize = 15)
        # create median-colored border around white text for contrast
        text.set_path_effects([
            path_effects.Stroke(linewidth=3, foreground=median.get_color()),
            path_effects.Normal(),
        ])
        
        
        

# Représentation univariée de la répartition des valeurs d'un feature numérique - boxplot et displot
def num_univariate(df, i, figsize=(3,3)):
    sns.set_theme(style="whitegrid")
    # Create a figure with two rows and one column, specifying the relative heights
    fig, (ax1, ax2) = plt.subplots(nrows=2, sharex=True, figsize=figsize)
    #, gridspec_kw={'height_ratios': [1, 4]}
    # Boxplot
    sns.boxplot(data = df 
                  , x = df[i]
                  , color = 'darkgray'
                  , saturation = 0.7
                  , showmeans=True
                  , meanprops={"marker":"o",
                           "markerfacecolor":"white", 
                           "markeredgecolor":"black",
                           "markersize":"10"}
                  , linewidth = 1.0
                  , ax = ax1)

    # Displot
    sns.histplot(data = df
                  , x=df[i]
                  , kde = True
                  , color = 'darkgray'
                  , ax=ax2).set_ylabel('Count', fontsize = 12)

    add_median_labels(ax1)
    
    # Déplacement du titre au milieu et en haut + suppression de l'espace entre les subplots
    fig.subplots_adjust(top=.94, hspace=0.0)

    #Ajout d'un titre générala
    #fig.suptitle(f"{i}")
    fig.show()

