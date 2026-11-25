# Dashboard « Comprendre une décision de crédit »

**Objectif :** aider les **chargés de relation client** à expliquer de façon transparente une décision d’octroi de
crédit, et à situer un client par rapport aux autres. Le dashboard ne contient pas le modèle : il interroge
l’[API de scoring](../api/README.md) en HTTP.

- Framework : **Dash** (Plotly), servi par Gunicorn en production
- En ligne : https://scoring-credit-dash.onrender.com

## Parcours utilisateur

| Section | Ce que voit le chargé de relation |
|---|---|
| 1. Choisir un client | recherche par identifiant, filtre « accordé » / « refusé » |
| 2. Décision | jauge de la probabilité de défaut avec le seuil, décision et phrase explicative |
| 3. Pourquoi cette décision ? | les 10 facteurs qui pèsent le plus (valeurs SHAP), ↑ augmentent le risque, ↓ le diminuent |
| 4. Informations du client | 15 informations descriptives traduites en français |
| 5. Comparaison | distribution d’une variable chez tous les clients ou chez les 50 clients les plus similaires, nuage de points de deux variables |
| 6. Le modèle | importance globale des variables, seuil et coût métier |

## Structure

```
dashboard/
├── app.py             # mise en page et callbacks (appels à l'API), expose `app` et `server`
├── formatting.py      # traduction et mise en forme des valeurs (montants, âges, pourcentages)
├── assets/style.css   # styles (tailles en rem, contrastes vérifiés)
└── graphs/
    ├── _theme.py      # palette commune (adaptée aux daltoniens, contrastes calculés)
    ├── gauge.py       # jauge du score
    ├── factors.py     # facteurs explicatifs du client
    ├── comparison.py  # distribution et nuage de points
    └── importance.py  # importance globale des variables
```

## Accessibilité (WCAG)

| Critère | Mise en œuvre |
|---|---|
| 1.1.1 Contenu non textuel | chaque graphique a une description textuelle (`figcaption`) générée à partir des données |
| 1.4.1 Utilisation de la couleur | l’information n’est jamais portée par la couleur seule : ✔ / ✖, flèches ↑ / ↓, barres pleines ou hachurées, ronds ou croix |
| 1.4.3 Contraste minimum | ratios calculés de 5,9:1 à 15:1 |
| 1.4.4 Redimensionnement du texte | tailles en `rem`, mise en page adaptative |
| 2.4.2 Titre de page | titre explicite et langue `fr` déclarée |

## Lancer le dashboard

L’API doit être démarrée. Depuis `02_LOCAL_PROJECT`, environnement activé :

```bash
python -m credit_scoring.dashboard.app      # http://127.0.0.1:8050
```

Avec Docker : `docker compose up --build` lance l’API et le dashboard ensemble.

| Variable d’environnement | Rôle | Défaut |
|---|---|---|
| `API_BASE_URL` | adresse de l’API | `http://127.0.0.1:8000/api` |
| `API_TIMEOUT` | délai d’attente des appels à l’API (secondes) | `30` |
| `PORT` | port du serveur de développement | `8050` |

Si l’API ne répond pas, le dashboard affiche un message d’alerte au lieu de planter.

## Tests

`tests/dashboard/` : mise en forme, construction des graphiques (couleurs doublées par des symboles, descriptions),
titre et langue de la page, comportement quand l’API est indisponible — `pytest tests/dashboard`.
