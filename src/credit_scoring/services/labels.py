"""Traduction des noms de variables techniques en libellés lisibles (français).

Les variables du modèle combinent une source (préfixe), une variable de base
et une agrégation (suffixe), par exemple ``PREV_AMT_ANNUITY_MEAN``
→ « Demandes précédentes : annuité (moyenne) ».
"""
from __future__ import annotations

# Variables les plus fréquentes ou les plus influentes
BASE_LABELS = {
    "EXT_SOURCE_1": "Score externe n°1",
    "EXT_SOURCE_2": "Score externe n°2",
    "EXT_SOURCE_3": "Score externe n°3",
    "CODE_GENDER": "Genre",
    "NAME_CONTRACT_TYPE": "Type de contrat",
    "FLAG_OWN_CAR": "Possède une voiture",
    "FLAG_OWN_REALTY": "Propriétaire de son logement",
    "CNT_CHILDREN": "Nombre d'enfants",
    "CNT_FAM_MEMBERS": "Taille du foyer",
    "AMT_INCOME_TOTAL": "Revenu annuel",
    "AMT_CREDIT": "Montant du crédit",
    "AMT_ANNUITY": "Annuité",
    "AMT_GOODS_PRICE": "Prix du bien financé",
    "AMT_PAYMENT": "Montant payé",
    "AMT_INSTALMENT": "Montant de l'échéance",
    "AMT_APPLICATION": "Montant demandé",
    "AMT_DOWN_PAYMENT": "Apport",
    "AMT_BALANCE": "Solde",
    "AMT_CREDIT_SUM": "Montant total des crédits",
    "AMT_CREDIT_SUM_DEBT": "Dette restante",
    "AMT_CREDIT_LIMIT_ACTUAL": "Plafond de la carte",
    "DAYS_BIRTH": "Âge",
    "AGE": "Âge",
    "DAYS_EMPLOYED": "Ancienneté dans l'emploi",
    "DAYS_EMPLOYED_PERC": "Part de la vie passée en emploi",
    "DAYS_REGISTRATION": "Ancienneté de l'enregistrement",
    "DAYS_ID_PUBLISH": "Ancienneté de la pièce d'identité",
    "DAYS_LAST_PHONE_CHANGE": "Dernier changement de téléphone",
    "DAYS_CREDIT": "Ancienneté du crédit",
    "DAYS_CREDIT_ENDDATE": "Échéance du crédit",
    "DAYS_DECISION": "Date de la décision",
    "REGION_RATING_CLIENT": "Note de la région",
    "REGION_RATING_CLIENT_W_CITY": "Note de la région (avec la ville)",
    "REGION_POPULATION_RELATIVE": "Densité de population de la région",
    "GOODS_PRICE_ON_CREDIT_RATE": "Prix du bien / montant du crédit",
    "OWN_CAR_AGE": "Âge de la voiture",
    "MONTHS_BALANCE": "Ancienneté du relevé (mois)",
    "CNT_PAYMENT": "Nombre d'échéances",
    "COUNT": "Nombre",
    "STATUS": "Statut",
    "CREDIT_TYPE": "Type de crédit",
    "WEEKDAY_APPR_PROCESS_START": "Jour de la demande",
    "HOUR_APPR_PROCESS_START": "Heure de la demande",
    "RATE_DOWN_PAYMENT": "Taux d'apport",
    "APP_CREDIT_PERC": "Montant demandé / montant accordé",
    "PAYMENT_RATE": "Annuité / montant du crédit",
    "ANNUITY_INCOME_PERC": "Annuité / revenu",
    "INCOME_CREDIT_PERC": "Revenu / montant du crédit",
    "INCOME_PER_PERSON": "Revenu par personne du foyer",
    "CREDIT_USAGE": "Utilisation du crédit",
    "AMT_REQ_CREDIT_BUREAU_HOUR": "Demandes au bureau de crédit (dernière heure)",
    "AMT_REQ_CREDIT_BUREAU_DAY": "Demandes au bureau de crédit (dernier jour)",
    "AMT_REQ_CREDIT_BUREAU_WEEK": "Demandes au bureau de crédit (dernière semaine)",
    "AMT_REQ_CREDIT_BUREAU_MON": "Demandes au bureau de crédit (dernier mois)",
    "AMT_REQ_CREDIT_BUREAU_QRT": "Demandes au bureau de crédit (3 derniers mois)",
    "AMT_REQ_CREDIT_BUREAU_YEAR": "Demandes au bureau de crédit (dernière année)",
    "FLAG_EMAIL": "A fourni un e-mail",
    "DPD": "Jours de retard de paiement",
    "DBD": "Jours d'avance de paiement",
    "SK_DPD": "Jours de retard de paiement",
    "SK_DPD_DEF": "Jours de retard (au-delà de la tolérance)",
    "AVG_DPD": "Retard de paiement moyen (jours)",
    "PAYMENT_PERC": "Part de l'échéance payée",
    "PAYMENT_DIFF": "Écart échéance − montant payé",
}

# Variables catégorielles encodées en one-hot : préfixe → libellé de la catégorie
CATEGORY_LABELS = {
    "OCCUPATION_TYPE": "Profession",
    "ORGANIZATION_TYPE": "Secteur d'activité",
    "NAME_EDUCATION_TYPE": "Niveau d'études",
    "NAME_FAMILY_STATUS": "Situation familiale",
    "NAME_INCOME_TYPE": "Type de revenu",
    "NAME_HOUSING_TYPE": "Logement",
    "NAME_TYPE_SUITE": "Accompagnant lors de la demande",
    "NAME_CONTRACT_STATUS": "Statut de la demande",
    "NAME_CONTRACT_TYPE": "Type de contrat",
    "NAME_CASH_LOAN_PURPOSE": "Objet du prêt",
    "NAME_GOODS_CATEGORY": "Catégorie du bien",
    "NAME_PORTFOLIO": "Portefeuille",
    "NAME_PRODUCT_TYPE": "Type de produit",
    "NAME_SELLER_INDUSTRY": "Secteur du vendeur",
    "NAME_CLIENT_TYPE": "Type de client",
    "WEEKDAY_APPR_PROCESS_START": "Jour de la demande",
    "WALLSMATERIAL_MODE": "Matériau des murs",
    "HOUSETYPE_MODE": "Type d'habitation",
    "FONDKAPREMONT_MODE": "Fonds de rénovation",
    "CREDIT_TYPE": "Type de crédit",
    "CREDIT_ACTIVE": "État du crédit",
    "STATUS": "Statut mensuel",
}

PREFIX_LABELS = {
    "PREV": "Demandes précédentes",
    "APPROVED": "Demandes acceptées",
    "REFUSED": "Demandes refusées",
    "BURO": "Crédits dans d'autres organismes",
    "ACTIVE": "Crédits en cours (autres organismes)",
    "CLOSED": "Crédits clôturés (autres organismes)",
    "INSTAL": "Remboursements",
    "POS": "Crédits point de vente",
    "CC": "Carte de crédit",
}

SUFFIX_LABELS = {
    "MEAN": "moyenne",
    "MAX": "maximum",
    "MIN": "minimum",
    "SUM": "total",
    "VAR": "variance",
    "MEDI": "médiane",
    "SIZE": "nombre",
}


def feature_label(name: str) -> str:
    """Renvoie un libellé lisible pour un nom de variable du modèle."""
    if name in BASE_LABELS:
        return BASE_LABELS[name]

    parts = name.split("_")
    source = PREFIX_LABELS.get(parts[0])
    if source:
        parts = parts[1:]

    aggregations = []
    while parts and parts[-1] in SUFFIX_LABELS:
        aggregations.insert(0, SUFFIX_LABELS[parts.pop()])

    base = "_".join(parts)
    base_label = BASE_LABELS.get(base)
    if base_label is None:
        category = next((c for c in CATEGORY_LABELS if base.startswith(c + "_")), None)
        if category:
            value = base[len(category) + 1:].replace("_", " ")
            base_label = f"{CATEGORY_LABELS[category]} = {value}"
        else:
            base_label = base.replace("_", " ").lower().capitalize()

    label = f"{source} : {base_label.lower()}" if source else base_label
    if aggregations:
        label += f" ({', '.join(aggregations)})"
    return label
