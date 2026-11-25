import numpy as np
import re


def separate_feat_by_dtype(df):
    # Listes mutuellement exclusives
    categorical_ft, float_ft, integer_ft = [], [], []
    time_ft, binary_ft, constant_ft, null_ft = [], [], [], []

    date_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}")  # YYYY-MM-DD

    for col in df.columns:
        s = df[col]

        # 1) Only NAs
        if s.isna().all():
            null_ft.append(col)
            continue

        # 2) Constant (une seule valeur, NaN inclus)
        if s.nunique(dropna=False) == 1:
            constant_ft.append(col)
            continue

        # 3) Time-related (datetime64 OU objet ressemblant à YYYY-MM-DD)
        if np.issubdtype(s.dtype, np.datetime64):
            time_ft.append(col)
            continue
        if s.dtype == "object":
            sample = s.dropna().astype(str).head(50)
            if (
                not sample.empty
                and sample.str.match(date_pattern).mean() > 0.8
            ):
                time_ft.append(col)
                continue

        # 4) Binary = exactement 2 valeurs distinctes (hors NaN)
        if s.dropna().nunique() == 2:
            binary_ft.append(col)
            continue

        # 5) Numérique (float vs integer)
        if np.issubdtype(s.dtype, np.floating):
            float_ft.append(col)
            continue
        if np.issubdtype(s.dtype, np.integer):
            integer_ft.append(col)
            continue

        # 6) Sinon: catégorielle
        categorical_ft.append(col)

    return (
        categorical_ft,
        float_ft,
        integer_ft,
        time_ft,
        binary_ft,
        constant_ft,
        null_ft,
    )


def summarize_features(df, assert_partition=True):
    categorical_ft, float_ft, integer_ft, time_ft, binary_ft, \
        constant_ft, null_ft = separate_feat_by_dtype(df)

    total = (
        len(categorical_ft)
        + len(float_ft)
        + len(integer_ft)
        + len(time_ft)
        + len(binary_ft)
        + len(constant_ft)
        + len(null_ft)
    )

    if assert_partition:
        assert (
            total == df.shape[1]
        ), f"Partition mismatch: counted {total} columns but dataframe has \
            {df.shape[1]}"

    print("The table contains:")
    print(f"- {len(categorical_ft)} categorical columns")
    print(f"- {len(float_ft)} float columns")
    print(f"- {len(integer_ft)} integer columns")
    print(f"- {len(time_ft)} time-related columns")
    print(f"- {len(binary_ft)} binary columns")
    print(f"- {len(constant_ft)} constant columns")
    print(f"- {len(null_ft)} columns with only NAs")
