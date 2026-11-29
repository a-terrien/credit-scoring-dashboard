"""Tests of the translation of feature names into readable labels."""
import pytest

from credit_scoring.services.labels import feature_label


@pytest.mark.parametrize("name, label", [
    ("EXT_SOURCE_2", "Score externe n°2"),
    ("AMT_CREDIT", "Montant du crédit"),
    ("INSTAL_AMT_PAYMENT_MIN", "Remboursements : montant payé (minimum)"),
    ("REFUSED_RATE_DOWN_PAYMENT_MAX", "Demandes refusées : taux d'apport (maximum)"),
    ("OCCUPATION_TYPE_Managers", "Profession = Managers"),
    ("ORGANIZATION_TYPE_Self-employed", "Secteur d'activité = Self-employed"),
])
def test_libelles_connus(name, label):
    """Base variables, prefixes, suffixes and one-hot categories are translated."""
    assert feature_label(name) == label


def test_toutes_les_variables_ont_un_libelle(service):
    """Every model feature gets a non-empty label."""
    for name in service.features:
        label = feature_label(name)
        assert label and isinstance(label, str)


def test_variable_inconnue_reste_lisible():
    """An unknown name falls back to a cleaned-up version of itself."""
    assert feature_label("SOME_NEW_FEATURE") == "Some new feature"
