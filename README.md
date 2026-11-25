# Prêt à dépenser – Modèle de scoring crédit

Outil de **scoring crédit** pour la société financière *Prêt à dépenser* : il prédit la probabilité qu’un client ne
rembourse pas son crédit, en déduit une décision (**accordé** / **refusé**) et **explique** cette décision au chargé de
relation client.

Projet OpenClassrooms *Implémentez un modèle de scoring* (parcours Data Scientist / MLOps).

| | |
|---|---|
| **Modèle** | HistGradientBoosting (scikit-learn), pondération des classes, seuil métier 0,50 |
| **Résultat sur le test** | coût métier 0,493 (référence 0,807, soit −39 %) · AUC 0,785 · 69 % des défauts détectés |
| **API** | FastAPI — [`src/credit_scoring/api`](src/credit_scoring/api/README.md) — https://scoring-credit-api-it9j.onrender.com |
| **Dashboard** | Dash — [`src/credit_scoring/dashboard`](src/credit_scoring/dashboard/README.md) — https://scoring-credit-dash.onrender.com |
| **Suivi des expériences** | MLflow (tracking + registre de modèles `credit-scoring-model`, alias `champion`) |
| **Data drift** | Evidently — rapports HTML dans [`reports/`](reports/) |

---

## Démarche

1. **Exploration** des 9 tables Home Credit, une par notebook (`notebooks/01` à `07`).
2. **Préparation des variables** (`notebooks/08`) : agrégation de l’historique par client, ratios métier, encodage
   one-hot, suppression des variables constantes ou corrélées à plus de 0,9 → **458 variables**. Adapté du kernel
   Kaggle *LightGBM with simple features*.
3. **Modélisation** (`notebooks/09`), suivie dans MLflow :
   - **coût métier** : un faux négatif (crédit accordé à un client qui ne rembourse pas) coûte 10 fois plus qu’un
     faux positif (bon client refusé) : `coût = (10 × FN + FP) / n` ;
   - découpage stratifié 80 / 20, recherche d’hyperparamètres en validation croisée, **seuil choisi sur les
     prédictions hors-pli** (le test ne sert qu’une fois) ;
   - 4 algorithmes (Dummy, régression logistique, Random Forest, HistGradientBoosting), chacun testé avec **SMOTE**
     et avec la **pondération des classes** ;
   - interprétabilité **SHAP** globale et locale ; contrôle du data leakage.
4. **Mise en production** : API FastAPI et dashboard Dash séparés, tests pytest, intégration continue GitHub Actions,
   déploiement sur Render.
5. **Surveillance** (`notebooks/10`) : analyse du data drift avec Evidently entre `application_train` (référence) et
   `application_test` (nouveaux clients).

Le détail de la méthode et des résultats est dans la [note méthodologique](docs/note_methodologique.md) ; le rôle de
chaque notebook et les kernels Kaggle réutilisés sont décrits dans [notebooks/README.md](notebooks/README.md).

---

## Structure du dépôt

```
02_LOCAL_PROJECT/
├── artifacts/                 # modèle servi par l'API (exporté du registre MLflow)
│   ├── model.joblib           #   pipeline scikit-learn (imputation + modèle)
│   ├── model_metadata.json    #   seuil, coûts, variables, métriques, version MLflow
│   ├── clients_features.parquet  # 1 000 clients de démonstration (variables du modèle)
│   └── clients_info.parquet      # leurs informations lisibles (âge, revenu…)
├── data/                      # données Kaggle (non versionnées, voir DATA_NOTICE.md)
├── docs/                      # note méthodologique
├── infra/                     # Dockerfile.api, Dockerfile.dash
├── notebooks/                 # 01–07 exploration, 08 variables, 09 modèles, 10 data drift
├── reports/                   # rapports Evidently (HTML) et figures
├── src/credit_scoring/
│   ├── api/                   # API FastAPI          → README et requirements.txt dédiés
│   ├── dashboard/             # dashboard Dash       → README et requirements.txt dédiés
│   └── services/              # chargement du modèle, prédictions, SHAP, libellés français
├── tests/                     # 54 tests pytest (services, API, dashboard)
├── .github/workflows/         # intégration continue
├── pyproject.toml / poetry.lock   # dépendances (Poetry)
├── docker-compose.yml         # API + dashboard en local avec Docker
└── render.yaml                # déploiement Render
```

---

## Installation

Prérequis : Python 3.11 et [Poetry](https://python-poetry.org/) 2.x.

```bash
cd 02_LOCAL_PROJECT
poetry install --with dev               # API, dashboard et tests
poetry install --with dev,notebooks     # + notebooks (MLflow, SHAP, Evidently, imbalanced-learn…)
source .venv/bin/activate               # l'environnement est créé dans .venv/
```

Les données Kaggle *Home Credit Default Risk* vont dans `data/input/` (voir [DATA_NOTICE.md](DATA_NOTICE.md)).
Elles ne sont nécessaires que pour les notebooks : l’API et le dashboard n’utilisent que `artifacts/`.

---

## Utilisation

### API et dashboard en local

```bash
# terminal 1 : API sur http://127.0.0.1:8000 (documentation : /docs)
uvicorn credit_scoring.api.main:app --reload

# terminal 2 : dashboard sur http://127.0.0.1:8050
python -m credit_scoring.dashboard.app
```

Ou les deux avec Docker : `docker compose up --build`.

### Notebooks et MLflow

Les notebooks s’exécutent depuis `notebooks/`, dans l’ordre (08 produit `data/output/df_train.parquet` et
`df_test.parquet`, utilisés par 09 et 10). Le notebook 09 prend environ 40 minutes sur toutes les données ; la
variable d’environnement `NB_QUICK=1` lance une version rapide sur un échantillon.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db    # puis http://127.0.0.1:5000
```

À la fin du notebook 09, le modèle portant l’alias `champion` est rechargé depuis le registre, vérifié, puis exporté
dans `artifacts/` pour l’API.

### Tests et qualité du code

```bash
pytest          # 54 tests
flake8 src tests
```

---

## Intégration et déploiement continus

- **GitHub Actions** (`.github/workflows/python-app.yml`) : à chaque push, installation de l’environnement avec
  Poetry, vérification du style (flake8), exécution des tests, puis construction des deux images Docker et vérification
  que l’API démarre.
- **Render** (`render.yaml`, Blueprint) : une image Docker par application (`infra/Dockerfile.api`,
  `infra/Dockerfile.dash`), chacune avec ses propres dépendances (`requirements.txt` de l’application). Render
  redéploie automatiquement à chaque push sur `main`, **uniquement si la CI est verte** (`autoDeployTrigger:
  checksPass`). Le dashboard reçoit l’adresse de l’API par la variable `API_BASE_URL`.
- Offre gratuite : les services se mettent en veille après 15 minutes sans visite ; le premier appel peut prendre
  environ une minute.

---

## Données et licence

Données : Kaggle, *Home Credit Default Risk* — non redistribuées dans ce dépôt (voir [DATA_NOTICE.md](DATA_NOTICE.md)).
Code sous licence MIT (voir [LICENSE](LICENSE)).
