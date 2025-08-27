# src/credit_scoring/services/scoring.py
from __future__ import annotations
import pandas as pd
from credit_scoring.data.sample_data import CLIENTS


def get_clients_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ID": c["id"],
                "Client": c["nom"],
                "Score": c["score"],
                "Probabilité de défaut": c["proba_defaut"],
                "Revenu": c["revenu"],
                "Âge": c["age"],
                "Utilisation du crédit": c["utilisation_credit"],
                "Retards 30j": c["retards_30j"],
            }
            for c in CLIENTS
        ]
    )


def get_client_by_id(cid: str) -> dict | None:
    return next((c for c in CLIENTS if c["id"] == cid), None)


def niveau_risque(score: int) -> str:
    if score >= 750:
        return "faible"
    if score >= 650:
        return "moyen"
    return "eleve"


def summary_stats(niveau: str = "tous") -> dict:
    df = get_clients_df()
    if niveau != "tous":
        df = df[df["Score"].apply(lambda s: niveau_risque(s) == niveau)]
    return {
        "count": int(df.shape[0]),
        "score_mean": float(df["Score"].mean()),
        "pd_mean": float(df["Probabilité de défaut"].mean()),
    }
