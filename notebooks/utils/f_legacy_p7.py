"""Legacy versions (P7 project, 2023) of helpers whose signature or output differs from utils/.

They are kept unchanged on purpose: notebooks 02 to 09 import them so that their
results stay exactly reproducible. New code should use the current versions in utils/.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from .f_num_univariate import add_median_labels


def import_data(df_name, path, client_id=None, bur_id=None):
    """ Import a CSV table, optionally filtered on client / bureau identifiers.

    Args:
        df_name (str): CSV table's name (without extension)
        path (str): Folder of the file
        client_id (list): List of client IDs (SK_ID_CURR) to keep (optional)
        bur_id (list): List of bureau credit IDs (SK_ID_BUREAU) to keep (optional)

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
    """ Identify categorical, float, integer, time-related, binary, constant and all-NaN columns.

    Binary, constant and all-NaN columns are detected first and excluded from the
    dtype-based groups. Prints a summary.

    Args:
        df (pd.DataFrame): Dataframe to analyze

    Returns:
        tuple[list[str], ...]: categorical, float, integer, time-related, binary,
        constant and all-NaN column lists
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
    """ Count the columns of each type (same rules as ``separate_feat_by_dtype``).

    Args:
        df (pd.DataFrame): Dataframe to analyze

    Returns:
        pd.DataFrame: A single row with one count per type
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

    # One-row summary table
    type_df = pd.DataFrame([categorical_ft, float_ft, integer_ft, time_ft,
                            len(binary_ft), len(constant_ft), len(null_ft)],
                           index=['categorical', 'float', 'Integer', 'Time-related',
                                  'Binary', 'Constant', 'Only NAs']).T
    return type_df


def info_table(df):
    """ Identify all general information for each column

    Args:
        df (pd.DataFrame): dataframe to analyze

    Returns:
        pd.DataFrame: dtype, count, uniques, % missing and % duplicates per column 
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
        df (pd.DataFrame): dataframe to analyze

    Returns:
        pd.DataFrame: dataframe with number and percentage of missing values per column
    """
    # Number of missing values per column
    mis_val = df.isnull().sum()

    # Percentage of missing values per column
    mis_val_percent = 100 * df.isnull().sum() / len(df)

    # Put both in one table
    mis_val_table = pd.concat([mis_val, mis_val_percent], axis=1)

    # Rename the columns
    mis_val_table_ren_columns = mis_val_table.rename(
    columns = {0 : 'Valeurs Manquantes', 1 : '% des Valeurs Totales'})

    # Keep the columns with missing values, sorted by decreasing percentage
    mis_val_table_ren_columns = mis_val_table_ren_columns[
        mis_val_table_ren_columns.iloc[:,1] != 0].sort_values(
    '% des Valeurs Totales', ascending=False).round(1)

    # Short summary message
    print ("Le dataframe sélectionné a " + str(df.shape[1]) + " colonnes.\n"
    "Il y a " + str(mis_val_table_ren_columns.shape[0]) +
        " colonnes qui ont des valeurs manquantes.")

    # Return the table of missing values
    return mis_val_table_ren_columns


def bar_chart(df, feat, title_feat, figsize=(3,3), rotation=0):
    """ Bar chart of the category counts of ``feat``, annotated with counts and %.

    Args:
        df (pd.DataFrame): Data
        feat (str): Categorical feature
        title_feat (str): Chart title
        figsize (tuple): Figure size
        rotation (float): Rotation of the x tick labels and annotations
    """
    # A colour-blind friendly palette (option, not used)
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
    """ Up to four bar charts of category counts side by side, annotated with counts and %.

    Args:
        df (pd.DataFrame): Data
        feats (list[str]): Up to four categorical features; missing ones are reported
        figsize (tuple): Figure size
    """
    rows = 1
    cols = 4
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
            #ax.set_title(feat.capitalize(), fontsize=14)
            ax.set_xlabel(feat.capitalize(), fontsize=12)  # feature name as the x axis label
            ax.set_ylabel('Count', fontsize=14)

            for index, value in enumerate(df_temp['values']):
                ax.text(index, value, f"{value}\n({df_temp['percentage'][index]:.1f}%)",
                        ha='center', va='bottom', fontsize=10, color='black')

            ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha='right')  # x tick labels

            if ax.get_legend():
                ax.get_legend().remove()  # remove the legend if any
        else:
            # The column is not in the DataFrame: report it instead of failing
            print(f"La colonne {feat} n'existe pas dans le DataFrame.")

    plt.tight_layout()
    plt.show()
    
    
def num_univariate_four(df, feature_list, figsize=(15, 3)):
    """ Box plot (top) and histogram with KDE (bottom) for each feature, side by side.

    Args:
        df (pd.DataFrame): Data
        feature_list (list[str]): Numeric features
        figsize (tuple): Figure size
    """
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

        # Histogram with a kernel density estimate
        sns.histplot(data=df,
                     x=df[feature],
                     kde=True,
                     color='darkgray',
                     ax=ax_histplot).set_ylabel('Count', fontsize=12)

        add_median_labels(ax_boxplot)

    # Title space at the top, no gap between the two rows
    plt.subplots_adjust(top=.94, hspace=0.0)

    # (no overall title)
    plt.show()   
    
    
    
def heatmap_chart(df, annot=False, figsize=(20,15)):
    """ Heatmap of the Pearson correlations between numeric features (lower triangle).

    Args:
        df (pd.DataFrame): Data
        annot (bool): Write the coefficient in each cell
        figsize (tuple): Figure size
    """
    # import matplotlib_inline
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
                    cmap="coolwarm"  # alternative: sns.cubehelix_palette(start=.9, rot=-.5, as_cmap=True)
                    )
    plt.title("Heatmap des corrélations linéaires entre variables numériques\n", fontsize = 18)
    plt.show()
    
    

