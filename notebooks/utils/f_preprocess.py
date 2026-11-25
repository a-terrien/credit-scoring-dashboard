# Repris de l'ancien projet P7 (my_packages/modules_preprocess.py)

def reduced_similar_numerical_feat(df):
    # Suffixes à rechercher
    suffixes_to_search = ['_MEDI', '_MEAN', '_MODE', '_MAX', '_MIN', '_AVG']

    # Créer le dictionnaire des parties de noms trouvées sans les suffixes
    variable_groups = {}
    for var_name in df.columns:
        for suffix in suffixes_to_search:
            if var_name.endswith(suffix):
                variable_name = var_name[:-len(suffix)]
                if variable_name not in variable_groups:
                    variable_groups[variable_name] = []
                variable_groups[variable_name].append(suffix)

    # Fonction lambda pour définir la priorité des suffixes
    def priority_order(suffix):
        return {'_MEDI': 0, '_AVG': 1, '_MEAN': 2, '_MODE': 3}.get(suffix, 4)

    # Générer la liste des colonnes à conserver et à supprimer
    kept_feat = [f"{key}{min(values, key=priority_order)}" for key, values in variable_groups.items()]
    
        # Générer la liste des colonnes à conserver et à supprimer
    kept_feat = [f"{key}{min(values, key=priority_order)}" for key, values in variable_groups.items()]
    del_list = []
    for key, values in variable_groups.items():
        for value in values: 
            del_feat = key+value
            del_list = del_list + [del_feat]
    del_list = set(del_list) - set(kept_feat)
    del_list = list(del_list)
    
    print(f'features to keep: {kept_feat}')
    print(f'features to delete: {del_list}')
    return variable_groups, kept_feat, del_list

def reduced_similar_flag_feat(df):
    flag_feat = list(df.columns[df.columns.str.startswith('FLAG_DOCUMENT')])
    # Séparation des FLAG_DOCUMENTS selon leur lien statistique (et si ce dernier est positivement ou négativement liée) à TARGET
    negative_impact_flag = ['FLAG_DOCUMENT_18']
    positive_impact_flag = ['FLAG_DOCUMENT_3', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_8']

    # Somme des valeurs des FLAG_DOCUMENT qui sont dans la liste 'no_impact_flag'
    df['FLAG_DOCUMENT_NEGATIVE_SUM'] = df[negative_impact_flag].sum(axis=1)

    # Somme des valeurs des FLAG_DOCUMENT qui sont dans la liste 'positive_impact_flag'
    df['FLAG_DOCUMENT_POSITIVE_SUM'] = df[positive_impact_flag].sum(axis=1)

    # Suppression des variables de type flag_document (à l'exception des deux créées)
    df.drop(columns=flag_feat, inplace=True)
    print(df.shape)
    return df

