# API de scoring crédit

**Objectif :** mettre le modèle de scoring à disposition sous forme de service web. Pour un client, l’API renvoie sa
**probabilité de défaut**, la **décision** (accordé / refusé selon le seuil métier) et les **facteurs** qui
l’expliquent (valeurs SHAP). Elle est utilisée par le [dashboard](../dashboard/README.md), et peut l’être par
n’importe quel autre outil.

- Framework : **FastAPI** (validation des données avec Pydantic, documentation interactive automatique)
- En ligne : https://scoring-credit-api-it9j.onrender.com · documentation : https://scoring-credit-api-it9j.onrender.com/docs

## Structure

```
api/
├── main.py            # création de l'application, CORS, chargement du modèle au démarrage
├── schemas.py         # formats des requêtes et des réponses (Pydantic)
└── routers/
    ├── meta.py        # /api/health, /api/model
    ├── clients.py     # /api/clients, /api/client/{id}
    └── predict.py     # /api/predict
```

La logique métier n’est pas dans l’API mais dans [`services/`](../services/) :

- `services/model.py` : classe `ScoringService`, chargée une seule fois. Elle lit `artifacts/`, calcule les
  probabilités et la décision, les contributions SHAP (`TreeExplainer` pour un modèle à arbres) et les clients
  similaires (50 plus proches voisins sur l’âge, le revenu, le montant et le type de crédit) ;
- `services/labels.py` : traduction des noms techniques des variables en libellés français.

## Endpoints

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/api/health` | l’API répond et le modèle est chargé |
| GET | `/api/model` | modèle, paramètres, seuil, coûts métier, métriques de test, importance globale des variables |
| GET | `/api/clients?decision=accordé` | liste des 1 000 clients de démonstration (filtre optionnel `accordé` / `refusé`) |
| GET | `/api/client/{id}?n_factors=10` | fiche d’un client : score, décision, facteurs explicatifs, clients similaires (404 si inconnu) |
| POST | `/api/predict` | score d’un nouveau client à partir de ses variables (422 si une variable est inconnue) |

### Exemple : prédire le risque d’un nouveau client

Les variables absentes sont considérées comme manquantes et remplacées par la médiane (imputation du pipeline).

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
     -H "Content-Type: application/json" \
     -d '{"features": {"EXT_SOURCE_2": 0.6, "EXT_SOURCE_3": 0.5, "AMT_CREDIT": 450000}}'
```

```json
{
  "probability": 0.442,
  "decision": "accordé",
  "threshold": 0.5,
  "factors": [
    {"feature": "PAYMENT_RATE", "label": "Annuité / montant du crédit", "value": null,
     "contribution": 0.142, "effect": "augmente le risque"},
    "… 9 autres facteurs"
  ]
}
```

Une contribution positive augmente le risque par rapport à un client moyen ; la valeur de base plus la somme des
contributions redonne exactement le score du client (en log-odds). Ici, `value: null` signale une variable non
fournie, remplacée par la médiane : un client décrit par 3 variables seulement reste proche du seuil.

## Lancer l’API

Depuis `02_LOCAL_PROJECT`, environnement activé :

```bash
uvicorn credit_scoring.api.main:app --reload       # http://127.0.0.1:8000/docs
```

Avec Docker : `docker build -f infra/Dockerfile.api -t credit-api . && docker run -p 8000:8000 credit-api`.

| Variable d’environnement | Rôle | Défaut |
|---|---|---|
| `CREDIT_ARTIFACTS_DIR` | dossier du modèle et des clients | `02_LOCAL_PROJECT/artifacts` |

## Modèle servi

Le dossier `artifacts/` est produit par le notebook `09_models.ipynb` : le modèle portant l’alias `champion` dans le
registre MLflow (`credit-scoring-model`) est rechargé, ses prédictions sont vérifiées, puis il est exporté avec ses
métadonnées (`model_metadata.json` : seuil, coûts, liste des 458 variables, métriques, version MLflow). Changer de
modèle revient à déplacer l’alias puis relancer l’export : le code de l’API ne change pas.

## Tests

`tests/api/test_endpoints.py` (routes, codes d’erreur) et `tests/services/` (probabilités, décision, additivité
SHAP, clients similaires, libellés) : `pytest tests/api tests/services`.
