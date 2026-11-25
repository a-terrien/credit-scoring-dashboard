# src/credit_scoring/data/sample_data.py
from __future__ import annotations
from typing import Dict, List

CLIENTS: List[Dict] = [
    {
        "id": "C001",
        "nom": "Alice Martin",
        "score": 812,
        "proba_defaut": 0.04,
        "revenu": 52000,
        "age": 34,
        "utilisation_credit": 0.22,
        "retards_30j": 0,
        "features": {
            "Historique de paiement": +35,
            "Utilisation du crédit": +18,
            "Âge du dossier": +10,
            "Revenu": +8,
            "Demandes récentes": -3,
        },
    },
    {
        "id": "C002",
        "nom": "Bernard Leroy",
        "score": 685,
        "proba_defaut": 0.11,
        "revenu": 39000,
        "age": 45,
        "utilisation_credit": 0.48,
        "retards_30j": 1,
        "features": {
            "Historique de paiement": +10,
            "Utilisation du crédit": -20,
            "Âge du dossier": +5,
            "Revenu": +6,
            "Demandes récentes": -6,
        },
    },
    {
        "id": "C003",
        "nom": "Chloé Dubois",
        "score": 572,
        "proba_defaut": 0.23,
        "revenu": 31000,
        "age": 29,
        "utilisation_credit": 0.82,
        "retards_30j": 3,
        "features": {
            "Historique de paiement": -25,
            "Utilisation du crédit": -30,
            "Âge du dossier": -5,
            "Revenu": +4,
            "Demandes récentes": -8,
        },
    },
    {
        "id": "C004",
        "nom": "Diego Rossi",
        "score": 734,
        "proba_defaut": 0.07,
        "revenu": 61000,
        "age": 38,
        "utilisation_credit": 0.36,
        "retards_30j": 0,
        "features": {
            "Historique de paiement": +20,
            "Utilisation du crédit": +5,
            "Âge du dossier": +12,
            "Revenu": +10,
            "Demandes récentes": -3,
        },
    },
]
