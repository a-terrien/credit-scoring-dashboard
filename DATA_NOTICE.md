# Note sur les données

**Source :** Kaggle, compétition *Home Credit Default Risk*
(<https://www.kaggle.com/c/home-credit-default-risk/data>). Les données sont soumises aux conditions de la compétition :
elles ne sont **pas redistribuées** dans ce dépôt.

## Ce qui n’est pas versionné

- `data/input/` : les 10 fichiers CSV d’origine (`application_train.csv`, `application_test.csv`, `bureau.csv`,
  `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`, `installments_payments.csv`,
  `credit_card_balance.csv`, `HomeCredit_columns_description.csv`, `sample_submission.csv`). Pour reproduire le projet,
  les télécharger depuis Kaggle (après acceptation des conditions) et les placer dans ce dossier.
- `data/output/` : `df_train.parquet` et `df_test.parquet`, produits par le notebook 08.
- `mlflow.db`, `mlartifacts/` : base et artefacts MLflow, recréés par le notebook 09 ou par le pipeline
  d’entraînement (`python -m credit_scoring.training`).
- `artifacts_candidate/`, `registre/` : modèle candidat non promu et raccourcis lisibles vers les versions MLflow,
  produits par le pipeline.

## Ce qui est versionné

- `artifacts/clients_features.parquet` et `artifacts/clients_info.parquet` : un **échantillon de 1 000 clients**
  tirés au hasard parmi les nouveaux clients (`application_test`, issue du crédit inconnue, jamais utilisés pour
  l’entraînement), avec les variables du modèle et
  quelques informations descriptives (âge, revenu, montant du crédit…). Il sert uniquement à la démonstration de
  l’API et du dashboard. Les identifiants sont ceux du jeu Kaggle (`SK_ID_CURR`) ; ces données sont déjà anonymisées
  par Home Credit.
- `reports/` : rapports Evidently de data drift (statistiques agrégées par variable).
