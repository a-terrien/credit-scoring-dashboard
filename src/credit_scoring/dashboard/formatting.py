"""Formatting of the client information for a non-expert audience (French labels and units)."""
from __future__ import annotations

import math

MISSING = "Non renseigné"  # shown instead of None / NaN

# Translation of the original (English) categories of the Home Credit dataset
TRANSLATIONS = {
    "education": {
        "Secondary / secondary special": "Secondaire",
        "Higher education": "Supérieur",
        "Incomplete higher": "Supérieur non terminé",
        "Lower secondary": "Collège",
        "Academic degree": "Doctorat",
    },
    "situation_familiale": {
        "Married": "Marié(e)",
        "Single / not married": "Célibataire",
        "Civil marriage": "Union libre",
        "Separated": "Séparé(e)",
        "Widow": "Veuf / veuve",
    },
    "logement": {
        "House / apartment": "Maison / appartement",
        "With parents": "Chez ses parents",
        "Municipal apartment": "Logement social",
        "Rented apartment": "Location",
        "Office apartment": "Logement de fonction",
        "Co-op apartment": "Coopérative",
    },
    "profession": {
        "Laborers": "Ouvrier",
        "Sales staff": "Commercial",
        "Core staff": "Employé",
        "Managers": "Cadre",
        "Drivers": "Chauffeur",
        "High skill tech staff": "Technicien qualifié",
        "Accountants": "Comptable",
        "Medicine staff": "Personnel médical",
        "Cooking staff": "Cuisinier",
        "Security staff": "Agent de sécurité",
        "Cleaning staff": "Agent d'entretien",
        "Private service staff": "Service à la personne",
        "Low-skill Laborers": "Ouvrier non qualifié",
        "Realty agents": "Agent immobilier",
        "HR staff": "Ressources humaines",
        "Secretaries": "Secrétaire",
        "IT staff": "Informatique",
        "Waiters/barmen staff": "Serveur / barman",
    },
}

# (field, label, unit) of the information table, in display order
INFO_FIELDS = [
    ("genre", "Genre", None),
    ("age", "Âge", "ans"),
    ("situation_familiale", "Situation familiale", None),
    ("nb_enfants", "Nombre d'enfants", None),
    ("education", "Niveau d'études", None),
    ("profession", "Profession", None),
    ("anciennete_emploi", "Ancienneté dans l'emploi", "ans"),
    ("revenu_annuel", "Revenu annuel", "money"),
    ("logement", "Logement", None),
    ("proprietaire", "Propriétaire", None),
    ("voiture", "Voiture", None),
    ("type_contrat", "Type de crédit", None),
    ("montant_credit", "Montant du crédit", "money"),
    ("annuite", "Annuité", "money"),
    ("prix_bien", "Prix du bien financé", "money"),
]

# Numeric variables offered in the comparison drop-down (field -> label)
COMPARABLE = {
    "probability": "Probabilité de défaut",
    "age": "Âge (ans)",
    "revenu_annuel": "Revenu annuel",
    "montant_credit": "Montant du crédit",
    "annuite": "Annuité",
    "anciennete_emploi": "Ancienneté dans l'emploi (ans)",
}


def is_missing(value) -> bool:
    """True for None and NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def format_number(value, unit: str | None = None) -> str:
    """Format a number the French way: 135000.0 -> "135 000"; 41.37 with unit="ans" -> "41 ans"."""
    if is_missing(value):
        return MISSING
    if unit == "ans":
        return f"{value:.0f} ans"
    if unit == "%":
        return f"{value:.0%}".replace("%", " %")
    number = f"{value:,.0f}".replace(",", " ")  # thin non-breaking space as thousands separator
    return number


def format_value(field: str, value) -> str:
    """Format one field: translate categories, add units to numbers, handle missing values."""
    if is_missing(value):
        return MISSING
    if field in TRANSLATIONS:
        return TRANSLATIONS[field].get(value, value)
    unit = next((u for f, _, u in INFO_FIELDS if f == field), None)
    if isinstance(value, (int, float)):
        return format_number(value, unit if unit != "money" else None)
    return str(value)


def info_rows(client: dict) -> list[dict]:
    """Rows "Information / Valeur" of the client information table."""
    return [{"Information": label, "Valeur": format_value(field, client.get(field))}
            for field, label, _ in INFO_FIELDS]


def percent(value: float) -> str:
    """0.494 -> "49 %" (French style, with a space before the sign)."""
    return f"{value * 100:.0f} %"
