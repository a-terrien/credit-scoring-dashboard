"""Feature reduction helpers for the application table.

Taken from the former P7 project (my_packages/modules_preprocess.py).
"""

def reduced_similar_numerical_feat(df):
    """Find groups of near-duplicate statistics of the same variable and keep one per group.

    The housing variables exist as ``_MEDI``, ``_AVG`` and ``_MODE`` versions (and other
    aggregations): for each base name, one version is kept by priority
    MEDI > AVG > MEAN > MODE > others; the others are listed for deletion.

    Args:
        df (pd.DataFrame): Data (only its column names are used).

    Returns:
        tuple: (dict base name -> suffixes found, columns to keep, columns to delete).
    """
    # Suffixes to look for
    suffixes_to_search = ['_MEDI', '_MEAN', '_MODE', '_MAX', '_MIN', '_AVG']

    # Group the columns by base name (name without its suffix)
    variable_groups = {}
    for var_name in df.columns:
        for suffix in suffixes_to_search:
            if var_name.endswith(suffix):
                variable_name = var_name[:-len(suffix)]
                if variable_name not in variable_groups:
                    variable_groups[variable_name] = []
                variable_groups[variable_name].append(suffix)

    # Priority of the suffixes (lowest value is kept)
    def priority_order(suffix):
        return {'_MEDI': 0, '_AVG': 1, '_MEAN': 2, '_MODE': 3}.get(suffix, 4)

    # Columns to keep: the best suffix of each group
    kept_feat = [f"{key}{min(values, key=priority_order)}" for key, values in variable_groups.items()]
    
    # (same computation repeated; harmless)
    kept_feat = [f"{key}{min(values, key=priority_order)}" for key, values in variable_groups.items()]
    # Columns to delete: every other member of each group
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
    """Replace the FLAG_DOCUMENT_* columns by two sums, according to their link with TARGET.

    Modifies ``df`` in place (adds FLAG_DOCUMENT_NEGATIVE_SUM and
    FLAG_DOCUMENT_POSITIVE_SUM, drops every FLAG_DOCUMENT_* column) and returns it.
    """
    flag_feat = list(df.columns[df.columns.str.startswith('FLAG_DOCUMENT')])
    # Documents grouped by the sign of their statistical link with TARGET (from the EDA)
    negative_impact_flag = ['FLAG_DOCUMENT_18']
    positive_impact_flag = ['FLAG_DOCUMENT_3', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_8']

    # Number of documents provided among the 'negative' list
    df['FLAG_DOCUMENT_NEGATIVE_SUM'] = df[negative_impact_flag].sum(axis=1)

    # Number of documents provided among the 'positive' list
    df['FLAG_DOCUMENT_POSITIVE_SUM'] = df[positive_impact_flag].sum(axis=1)

    # Drop the original FLAG_DOCUMENT_* columns (the two new sums are kept)
    df.drop(columns=flag_feat, inplace=True)
    print(df.shape)
    return df

