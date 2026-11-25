# Anciennes versions (projet P7, 2023) des fonctions dont la signature
# ou le résultat diffère de la version actuelle dans utils/.
# Utilisé par les notebooks 02 à 09 pour garder leur comportement d'origine.
import time
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from .f_num_univariate import add_median_labels


def import_data(df_name, path, client_id=None, bur_id=None):
    """ Import dataframe

    Args:
        df_name (str): CSV table's name
        path (str): Path's name
        client_id (list): List of client IDs to filter (optional)

    Returns:
        pd.DataFrame: Table's dataframe
    """
    start_time = time.time()
    df_name = f"{df_name}.csv"
    df = pd.read_csv(Path(path) / df_name, encoding='ISO-8859-1')
    
    if client_id is not None:
        df = df.query('SK_ID_CURR in @client_id')
    if bur_id is not None:
        df = df.query('SK_ID_BUREAU in @bur_id')
        
    print(f'{df_name} has successfully being imported in {round(time.time()-start_time, 2):.2f}s.')
    print(f'Dataframe size: {df.shape}')
    print(120 * '_')
    return df

def separate_feat_by_dtype(df):
    """ Identify categorical, float, integer, time-related, and binary columns

    Args:
        df (DATAFRAME.CORE.PANDAS): Dataframe to analyze

    Returns:
        LIST(s): categorical, float, integer, time-related, and binary lists
    """
    null_ft = list(df.columns[df.isnull().all()])
    binary_ft = [ft for ft in df.columns if df[ft].nunique() == 2]
    constant_ft = [ft for ft in df.columns if df[ft].nunique() == 1]
    # Get list of columns with low variance
    low_var_ft = binary_ft + constant_ft + null_ft
    # Drop low variance columns from temporary dataframe
    temp_df = df.copy()
    temp_df.drop(columns=low_var_ft, inplace=True)

    categorical_ft =  list(temp_df.select_dtypes(include=['object', 'category']).columns)
    float_ft =  list(temp_df.select_dtypes(include=['float']).columns)
    integer_ft =  list(temp_df.select_dtypes(include=['int']).columns)
    time_ft =  list(temp_df.select_dtypes(include=['datetime64[ns]', 'timedelta64[ns]']).columns)

    # Generate summary message
    print("The table contains:")
    print(f"- {len(categorical_ft)} categorical columns")
    print(f"- {len(float_ft)} float columns")
    print(f"- {len(integer_ft)} integer columns")
    print(f"- {len(time_ft)} time-related columns")
    print(f"- {len(binary_ft)} binary columns")
    print(f"- {len(constant_ft)} constant columns")
    print(f"- {len(null_ft)} columns with only NAs.")

    return categorical_ft, float_ft, integer_ft, time_ft, binary_ft, constant_ft, null_ft

def list_feat_by_dtype(df):
    """_summary_

    Args:
        df (_type_): _description_

    Returns:
        _type_: _description_
    """
    # Identify categorical, float, integer, time-related, and binary columns
    null_ft = list(df.columns[df.isnull().all()])
    binary_ft = [ft for ft in df.columns if df[ft].nunique() == 2]
    constant_ft = [ft for ft in df.columns if df[ft].nunique() == 1]
    # Get list of columns with low variance
    low_var_ft = binary_ft + constant_ft + null_ft
    # Drop low variance columns from temporary dataframe
    temp_df = df.copy()
    temp_df.drop(columns=low_var_ft, inplace=True)

    categorical_ft =  len(temp_df.select_dtypes(include=['object', 'category']).columns)
    float_ft =  len(temp_df.select_dtypes(include=['float']).columns)
    integer_ft =  len(temp_df.select_dtypes(include=['int']).columns)
    time_ft =  len(temp_df.select_dtypes(include=['datetime64[ns]', 'timedelta64[ns]']).columns)

    # Generate summary message
    type_df = pd.DataFrame([categorical_ft, float_ft, integer_ft, time_ft,
                            len(binary_ft), len(constant_ft), len(null_ft)],
                           index=['categorical', 'float', 'Integer', 'Time-related',
                                  'Binary', 'Constant', 'Only NAs']).T
    return type_df


def info_table(df):
    """ Identify all general information for each column

    Args:
        df (DATAFRAME.CORE.PANDAS): dataframe to analyze

    Returns:
        DATAFRAME.CORE.PANDAS: general information per column 
    """
    listName = list(df.columns)
    listType = list(df.dtypes)
    listNotNa = list(df.count())

    listUnique = list(df.nunique())
    listMissing = list(round(df.isna().mean()*100, 2))
    listDuplicates = list([round(df[col].duplicated(
        keep=False).mean()*100, 2) for col in df.columns])

    listDefinition = list(df.columns)
    listColonne = (listDefinition, listType, listNotNa, listUnique, listMissing, listDuplicates)
    
    df = pd.DataFrame(listColonne, index=(['Description', 'Type du format',
                                           "Nombre de valeurs totale",
                                           'Nombre de valeurs uniques',
                                           'Pourcentage de valeurs manquantes',
                                           'Pourcentage de duplicats'
                                           ]), columns=listName).T
    return df


def missing_values_table(df):
    """ Identify number and percentage of missing values per column

    Args:
        df (DATAFRAME.CORE.PANDAS): dataframe to analyze

    Returns:
        DATAFRAME.CORE.PANDAS: dataframe with number and percentage of missing values per column
    """
    # Total des valeurs manquantes
    mis_val = df.isnull().sum()

    # Pourcentage de valeurs manquantes
    mis_val_percent = 100 * df.isnull().sum() / len(df)

    # Création d'une table avec les résultats
    mis_val_table = pd.concat([mis_val, mis_val_percent], axis=1)

    # Renommer les colonnes
    mis_val_table_ren_columns = mis_val_table.rename(
    columns = {0 : 'Valeurs Manquantes', 1 : '% des Valeurs Totales'})

    # Trier la table par pourcentage de manquants en ordre décroissant
    mis_val_table_ren_columns = mis_val_table_ren_columns[
        mis_val_table_ren_columns.iloc[:,1] != 0].sort_values(
    '% des Valeurs Totales', ascending=False).round(1)

    # Afficher un message d'information
    print ("Le dataframe sélectionné a " + str(df.shape[1]) + " colonnes.\n"
    "Il y a " + str(mis_val_table_ren_columns.shape[0]) +
        " colonnes qui ont des valeurs manquantes.")

    # Retourner le dataframe avec les informations manquantes
    return mis_val_table_ren_columns


def bar_chart(df, feat, title_feat, figsize=(3,3), rotation=0):
    # Une palette color-friendly
    # cb_palette = sns.color_palette("Dark2", n_colors=df[feat].nunique())

    temp = df[feat].value_counts()
    df = pd.DataFrame({'labels': temp.index,
                       'values': temp.values
                       })

    total_values = df['values'].sum()
    df['percentage'] = (df['values'] / total_values) * 100

    sns.set(style="whitegrid")
    plt.figure(figsize=figsize)
    sns.barplot(x='labels', y='values', data=df, color='lightgray')#, palette=cb_palette)
    plt.title(title_feat, fontsize=16)
    plt.xlabel(feat.capitalize(), fontsize=12)
    plt.ylabel('Nombre total de clients', fontsize=12)

    for index, value in enumerate(df['values']):
        plt.text(index, value, f"{value}\n({df['percentage'][index]:.1f}%)",
                 ha='center', va='bottom', fontsize=10, color='black', rotation=rotation)

    plt.xticks(rotation=rotation, ha='right')
    plt.tight_layout()
    plt.show()


def plot_four_bar_charts(df, feats, figsize=(15, 3)):
    rows = 1
    cols = 4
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
            #ax.set_title(feat.capitalize(), fontsize=14)
            ax.set_xlabel(feat.capitalize(), fontsize=12)  # Supprime le label de l'axe x
            ax.set_ylabel('Count', fontsize=14)

            for index, value in enumerate(df_temp['values']):
                ax.text(index, value, f"{value}\n({df_temp['percentage'][index]:.1f}%)",
                        ha='center', va='bottom', fontsize=10, color='black')

            ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha='right')  # Rotation des étiquettes sur l'axe x

            if ax.get_legend():
                ax.get_legend().remove()  # Supprime la légende si elle existe
        else:
            # Si la colonne n'existe pas dans le DataFrame, affiche un message d'erreur
            print(f"La colonne {feat} n'existe pas dans le DataFrame.")

    plt.tight_layout()
    plt.show()
    
    
def num_univariate_four(df, feature_list, figsize=(15, 3)):
    sns.set_theme(style="whitegrid")
    num_features = len(feature_list)

    plt.figure(figsize=figsize)
    gss = GridSpec(2, num_features, height_ratios=[1, 4])

    for idx, feature in enumerate(feature_list):
        ax_boxplot = plt.subplot(gss[0, idx])
        ax_histplot = plt.subplot(gss[1, idx])

        # Boxplot
        sns.boxplot(data=df,
                    x=df[feature],
                    color='darkgray',
                    saturation=0.7,
                    showmeans=True,
                    meanprops={"marker": "o",
                               "markerfacecolor": "white",
                               "markeredgecolor": "black",
                               "markersize": "10"},
                    linewidth=1.0,
                    ax=ax_boxplot)

        # Displot
        sns.histplot(data=df,
                     x=df[feature],
                     kde=True,
                     color='darkgray',
                     ax=ax_histplot).set_ylabel('Count', fontsize=12)

        add_median_labels(ax_boxplot)

    # Déplacement du titre au milieu et en haut + suppression de l'espace entre les subplots
    plt.subplots_adjust(top=.94, hspace=0.0)

    # Ajout d'un titre général
    plt.show()   
    
    
    
def heatmap_chart(df, annot=False, figsize=(20,15)):
    #import matplotlib_inline
    contingency = df.select_dtypes(include='number').corr()
    mask = np.zeros_like(contingency)
    mask[np.triu_indices_from(contingency)] = True
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(contingency, 
                    annot=annot,
                    fmt=".2f", 
                    annot_kws={'size':12}, 
                    mask=mask, 
                    center=0.5,
                    cbar=True,
                    linewidths=.5,
                    cmap="coolwarm" #sns.cubehelix_palette(start=.9, rot=-.5, as_cmap=True) 
                    )
    plt.title("Heatmap des corrélations linéaires entre variables numériques\n", fontsize = 18)
    plt.show()
    
    

