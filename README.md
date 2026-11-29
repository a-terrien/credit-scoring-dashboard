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
     et avec la **pondération des classes** ; SMOTE n’est retenu que s’il gagne de plus d’une erreur standard
     (**règle 1-SE**, Breiman et al., 1984) ;
   - interprétabilité **SHAP** globale et locale ; contrôle du data leakage ;
   - ces étapes sont aussi disponibles sous forme de **pipeline d’entraînement** reproductible
     (`src/credit_scoring/training/`), lancé en une commande (voir plus bas).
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
│   ├── services/              # chargement du modèle, prédictions, SHAP, libellés français
│   └── training/              # pipeline d'entraînement (comparaison, seuil, MLflow, export)
├── tests/                     # 76 tests pytest (services, API, dashboard, entraînement, versions)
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
poetry install --with dev               # API, dashboard, tests et pipeline d'entraînement
poetry install --with dev,notebooks     # + notebooks (MLflow, SHAP, Evidently, imbalanced-learn…)
source .venv/bin/activate               # l'environnement est créé dans .venv/
```

Les données Kaggle *Home Credit Default Risk* vont dans `data/input/` (voir [DATA_NOTICE.md](DATA_NOTICE.md)).
Elles ne sont nécessaires que pour les notebooks et le pipeline d’entraînement : l’API et le dashboard n’utilisent
que `artifacts/`.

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

### Pipeline d’entraînement

Le pipeline reprend les étapes de modélisation du notebook 09 (mêmes paramètres, mêmes graines aléatoires) sous
forme de modules Python : il se relance en **une commande**, sans ouvrir Jupyter, par exemple quand l’analyse de
dérive signale que les données ont changé.

```bash
poetry run python -m credit_scoring.training --quick     # vérification sur 12 000 clients (~15 min)
poetry run python -m credit_scoring.training             # entraînement complet (~40 min)
poetry run python -m credit_scoring.training --promote   # ... et remplacement du modèle de l'API
poetry run python -m credit_scoring.training --help      # toutes les options
```

| Étape | Module | Ce qui est fait |
|---|---|---|
| 1. Données | `data.py` | lecture de `data/output/df_train.parquet` (notebook 08), découpage stratifié 80 / 20, contrôle du data leakage |
| 2. Comparaison | `models.py` | 4 algorithmes × (SMOTE, pondération), validation croisée à 3 plis, coût métier + règle 1-SE |
| 3. Affinage | `pipeline.py` | recherche autour des meilleurs hyperparamètres du meilleur algorithme |
| 4. Modèle final | `metrics.py`, `pipeline.py` | seuil choisi sur les prédictions hors-pli (5 plis), entraînement final, évaluation unique sur le test |
| 5. Registre | `pipeline.py` | enregistrement d'une nouvelle version dans le registre MLflow `credit-scoring-model` |
| 6. Export | `export.py` | modèle rechargé depuis le registre, exporté avec 1 000 clients au format lu par l'API |

**Promotion du modèle.** Par défaut, la nouvelle version reçoit l’alias **`challenger`** et est exportée dans
`artifacts_candidate/` (non versionné) : le modèle de l’API n’est pas modifié. On compare alors les deux versions
dans MLflow ; avec `--promote`, la nouvelle version devient **`champion`** et remplace `artifacts/`. Il reste à
commiter `artifacts/` : la CI vérifie le modèle, puis Render redéploie l’API.

### Versions des modèles

Chaque entraînement crée une **nouvelle version numérotée** du modèle `credit-scoring-model` dans le registre MLflow :
la version 1 est la plus ancienne, le numéro le plus élevé la plus récente. Le pipeline enregistre pour chaque version
sa **provenance** (commit Git du code, empreinte SHA-256 des données) et écrit dans sa description **ce qui a changé par
rapport à la version précédente** : algorithme, hyperparamètres, seuil, scores sur le test, données, code. Les alias
indiquent le rôle de chaque version : `champion` (servie par l’API) et `challenger` (candidate).

```bash
poetry run python -m credit_scoring.training.versions             # historique, de la plus ancienne à la plus récente
poetry run python -m credit_scoring.training.versions --diff 2 3  # changements de la version 2 à la version 3
poetry run python -m credit_scoring.training.versions --annoter   # nom lisible + changements sur les anciennes versions
poetry run python -m credit_scoring.training.versions --index     # raccourcis lisibles dans registre/
```

MLflow range les fichiers de chaque version sous un identifiant aléatoire (`mlartifacts/models/m-0feb76…`), que la
base utilise pour les retrouver : ces dossiers ne doivent pas être renommés. Le dossier **`registre/`** (non versionné,
recréé à chaque entraînement) contient des raccourcis aux noms lisibles et un tableau `LISEZMOI.md` :

```
registre/
├── v3_CHAMPION_HistGradientBoosting_ponderation_seuil-0.50  →  mlartifacts/models/m-afd7b2…
├── v2_HistGradientBoosting_SMOTE_seuil-0.09                 →  mlartifacts/models/m-ffeec5…
└── v1_HistGradientBoosting_ponderation_seuil-0.50           →  mlartifacts/models/m-0feb76…
```

```
Version  Créée le          Alias      Modèle                 Seuil    Coût     AUC
      1  2026-11-25 20:53  —          HistGradientBoosting   0.500   0.493   0.785
      2  2026-11-25 21:56  —          HistGradientBoosting   0.090   0.493   0.784
      3  2026-11-25 22:49  champion   HistGradientBoosting   0.500   0.493   0.785

Version 3 :
  - desequilibre : SMOTE → Pondération des classes
  - seuil : 0.090 → 0.500
  - coût métier test : 0.4925 → 0.4930 (+0.0005, moins bien)
  - AUC test : 0.7841 → 0.7855 (+0.0014, mieux)
  - rappel des défauts : 0.6862 → 0.6902 (+0.0040, mieux)
```

La version 3 a un coût test très légèrement supérieur à la version 2 (+0,0005), un écart bien inférieur à l’erreur
standard : c’est la règle 1-SE qui a fait préférer la pondération, plus simple.

Le fichier `artifacts/model_metadata.json` reprend la version servie, la version précédente et la liste des changements.

### Tests et qualité du code

```bash
pytest          # 76 tests (dont 22 pour le pipeline d'entraînement et les versions, sur des données synthétiques)
flake8 src tests
```

Les tests du pipeline l’exécutent de bout en bout sur un petit jeu de données synthétique, avec une base MLflow
temporaire (environ 30 secondes), puis vérifient que l’API sait charger le modèle exporté.

---

## Intégration et déploiement continus

- **GitHub Actions** (`.github/workflows/python-app.yml`) : à chaque push, installation de l’environnement avec
  Poetry, vérification du style (flake8), exécution des tests, puis construction des deux images Docker et vérification
  que l’API démarre. Elle s’exécute aussi sur chaque **pull request** vers `main` : une évolution est développée sur
  une branche, vérifiée par la CI, puis fusionnée.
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
