# Notebooks

Les notebooks s’exécutent **depuis ce dossier**, **dans l’ordre**, avec l’environnement Poetry du projet
(`poetry install --with dev,notebooks`). Les données Kaggle doivent être dans `../data/input/` (voir
[DATA_NOTICE.md](../DATA_NOTICE.md)). Les tableaux sont interactifs (itables) et les sorties sont enregistrées : on peut
lire les résultats sans rien relancer.

| Notebook | Contenu | Produit |
|---|---|---|
| `01_common_eda` | vue d’ensemble des 10 fichiers : dimensions, types de variables, valeurs manquantes | — |
| `02_eda_applications` | analyse de la demande de crédit (`application_train` / `test`) : cible, univarié, bivarié, corrélations | `application_train.pkl`, `column_types.json` |
| `03_eda_credit_card_balance` | historique des cartes de crédit | — |
| `04_eda_previous_applications` | demandes précédentes chez Home Credit | — |
| `05_eda_bureaux` | crédits dans d’autres organismes (`bureau`, `bureau_balance`) | — |
| `06_eda_installment_payments` | historique des remboursements | — |
| `07_eda_pos_cash_balance` | crédits en point de vente et prêts en espèces | — |
| `08_eda_final` | **préparation des variables** : agrégation de toutes les tables par client, nouvelles variables, encodage, suppression des variables constantes et corrélées → **458 variables** | `../data/output/df_train.parquet`, `df_test.parquet` |
| `09_models` | **modélisation** : coût métier, contrôle du data leakage, comparaison de 4 algorithmes × (SMOTE / pondération), affinage, seuil hors-pli, évaluation sur le test, SHAP, suivi MLflow et registre | `../mlflow.db`, `../mlartifacts/`, `../artifacts/` (modèle servi par l’API) |
| `10_data_drift` | **data drift** avec Evidently : `application_train` (référence) contre `application_test` (nouveaux clients) | `../reports/*.html` |

Les fonctions communes (graphiques, tableaux de valeurs manquantes, import des données, chemins) sont dans
[`utils/`](utils/). Les fichiers produits par les notebooks (`*.pkl`, `input_features/`, `column_types.json`) ne sont pas
versionnés : ils sont recréés à l’exécution.

**Durées indicatives** (portable, 8 cœurs) : **environ 45 minutes pour le 09** (toutes les données ; `NB_QUICK=1` lance une version rapide sur 12 000 clients),
3 minutes pour le 10.

```bash
# exécuter un notebook en ligne de commande, résultats enregistrés dans le fichier
python -m nbconvert --to notebook --execute --inplace 09_models.ipynb
```

---

## Kernels et travaux réutilisés

### Kaggle : *LightGBM with simple features* (Aguiar)

<https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features>

Kernel de référence de la compétition : une fonction par table, qui agrège l’historique de chaque client
(moyenne, min, max, somme, variance…) et l’ajoute à la demande de crédit, puis un LightGBM en validation croisée.

**Repris :** l’architecture « une fonction de préparation par table » (`process_application_test_train`,
`process_bureau_and_balance`, `process_previous_application`, `process_pos_cash`, `process_installments_payment`,
`process_credit_card_balance`), l’encodage one-hot (`one_hot_encoder`), le chronomètre (`timer`), le traitement de la
valeur aberrante `DAYS_EMPLOYED = 365243` et les ratios de base : `DAYS_EMPLOYED_PERC`, `INCOME_CREDIT_PERC`,
`INCOME_PER_PERSON`, `ANNUITY_INCOME_PERC`, `PAYMENT_RATE`, `APP_CREDIT_PERC`, `PAYMENT_PERC`, `PAYMENT_DIFF`, `DPD`,
`DBD`.

### GitHub : `abdullahkbc/Home-Credit-Default-Risk`

<https://github.com/abdullahkbc/Home-Credit-Default-Risk>

**Repris (et adapté) :** des variables métier supplémentaires, notamment sur les cartes de crédit (situation du
**dernier mois** de chaque carte : retards, dépassements du plafond, paiements inférieurs au minimum), les demandes
précédentes (écarts entre les dates de décision, de première et de dernière échéance) et la demande de crédit.

### Adaptations réalisées dans ce projet

| Adaptation | Pourquoi |
|---|---|
| **Nouvelles variables** : `AGE`, `WORKING_YEARS`, `GOODS_PRICE_ON_CREDIT_RATE` (prix du bien / crédit), `CREDIT_USAGE`, écarts de surface et de note de région (`LIVING_AREA_DIFF`, `DIFF_RATING_W_CITY`), comptes de documents fournis (`FLAG_DOCUMENT_POSITIVE` / `NEGATIVE`), regroupements de catégories (`ORGANIZATION_GROUP`, `POS_GENERAL_CATEGORY`…) | variables plus lisibles pour le métier ; l’âge et le rapport prix du bien / crédit font partie des variables importantes du modèle |
| **Sélection des variables** : suppression des variables constantes, puis des variables corrélées à plus de 0,9 entre elles (liste enregistrée et réappliquée aux nouveaux clients) | réduire la redondance (458 variables au final) et rendre les explications plus stables |
| **Même pipeline pour l’entraînement et les nouveaux clients** (`fct_preprocess_pipeline(test=…)`), avec les mêmes colonnes dans le même ordre | éviter qu’un nouveau client soit préparé différemment, condition pour l’API et pour l’analyse du drift |
| **Optimisation mémoire** : conversion des types (`convert_types_and_delete_constant`, `float32`), lecture par colonnes, sauvegarde en Parquet | tenir sur un ordinateur portable (les tables d’historique comptent des dizaines de millions de lignes) |
| **Modélisation refaite** : à la place du LightGBM en validation croisée du kernel, comparaison de 4 algorithmes scikit-learn, coût métier, seuil hors-pli, SHAP et MLflow (notebook 09) | répondre aux exigences du projet (coût métier, interprétabilité, MLOps) ; la cellule `kfold_lightgbm` du kernel est conservée à la fin du notebook 09 pour référence |
