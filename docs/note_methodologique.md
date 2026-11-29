<!--
Brouillon de la note méthodologique (7 pages maximum).
Les chiffres sont ceux du notebook 09 (version 3 du modèle dans le registre MLflow, alias champion) et du notebook 10. Figures : docs/figures/ (extraites des notebooks) et docs/captures/.
-->

![Logo Prêt à dépenser](figures/logo_pret_a_depenser.png){.logo width=2.4cm}

# Note méthodologique<br>Modèle de scoring crédit « Prêt à dépenser »

*Audrey Terrien, décembre 2026, projet OpenClassrooms « Implémentez un modèle de scoring »*

**Objectif :** prédire la probabilité qu'un client ne rembourse pas son crédit, et en déduire une décision
(crédit accordé ou refusé) **explicable** au client par le chargé de relation.

**Données :** *Home Credit Default Risk* (Kaggle) : 307 511 demandes de crédit avec leur issue (`application_train`),
48 744 nouvelles demandes sans issue (`application_test`), et 7 tables d'historique (crédits auprès d'autres
organismes, demandes précédentes, remboursements, cartes de crédit, crédits en point de vente).

---

## 1. Méthodologie d'entraînement

### 1.1 Stratégie globale

| Étape | Contenu | Notebooks |
|---|---|---|
| Exploration | Analyse de chacune des 9 tables : valeurs manquantes, distributions, lien avec la cible | 01 à 07 |
| Préparation des variables | Agrégation de l'historique par client (moyenne, min, max, somme, variance), ratios métier (annuité / crédit, part de la vie en emploi…), encodage one-hot, suppression des variables constantes et des variables corrélées à plus de 0,9 entre elles → **458 variables** | 08 |
| Modélisation | Comparaison de 4 algorithmes, traitement du déséquilibre, optimisation d'un coût métier, choix du seuil, interprétabilité, suivi dans MLflow | 09 + pipeline |
| Surveillance | Analyse du data drift avec Evidently | 10 |

La préparation des variables reprend le kernel Kaggle *LightGBM with simple features* et le dépôt
GitHub `abdullahkbc/Home-Credit-Default-Risk`, adaptés (fonctions par table, contrôle des corrélations, même
pipeline pour les clients d'entraînement et les nouveaux clients).

**Contrôle du data leakage :** aucune variable n'est corrélée à plus de 0,18 (en valeur absolue) avec la cible, et
toutes sont connues au moment de la demande (dossier du client et crédits antérieurs). Aucune information
postérieure à la décision n'entre dans le modèle.

### 1.2 Découpage des données et validation

- **Découpage stratifié 80 / 20** de `application_train` : 246 005 clients pour l'entraînement, 61 502 pour le
  **test**, mis de côté et utilisé **une seule fois**, pour l'évaluation finale.
- **Recherche des hyperparamètres** sur un sous-échantillon stratifié de 30 % de l'entraînement (73 801 clients),
  en **validation croisée stratifiée à 3 plis** ; la stratification garde 8 % de défauts dans chaque pli.
- **Choix du seuil** sur les prédictions **hors-pli** (validation croisée à 5 plis) de tout l'entraînement : chaque
  client est prédit par un modèle qui ne l'a pas vu, sans toucher au test.
- **Modèle final** réentraîné sur les 246 005 clients d'entraînement.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

### 1.3 Choix des algorithmes {.saut-page}

Progression du plus simple au plus complexe :

| Algorithme | Rôle |
|---|---|
| `DummyClassifier` (prédit la fréquence des défauts) | **référence** : tout modèle doit faire mieux |
| Régression logistique (variables standardisées) | modèle **linéaire**, rapide et directement interprétable |
| Random Forest | modèle **non linéaire** à base d'arbres indépendants |
| HistGradientBoosting (scikit-learn) | **gradient boosting** : arbres construits successivement pour corriger les erreurs des précédents ; gère nativement les valeurs manquantes |

**Optimisation (CE7) :** pour chaque algorithme, une première recherche (quelques combinaisons tirées au hasard avec
`ParameterSampler`, évaluées par `GridSearchCV`) ; puis **affinage** du meilleur algorithme sur une grille resserrée
autour des meilleurs réglages (9 combinaisons du taux d'apprentissage et du nombre de feuilles par arbre).

**Suivi des expériences avec MLflow :** chaque essai est enregistré (paramètres, coût métier, AUC, accuracy, temps
d'entraînement). Le modèle final est enregistré dans le **registre de modèles** (`credit-scoring-model`, alias
`champion`) ; l'API utilise exactement ce modèle, exporté depuis le registre.

**Pipeline d'entraînement reproductible :** les étapes du notebook 09 sont aussi disponibles sous forme de modules
Python (`src/credit_scoring/training/`), relancés en une commande (`python -m credit_scoring.training`) avec les
mêmes réglages. La nouvelle version est enregistrée avec l'alias `challenger` ; elle ne devient `champion`, et ne
remplace le modèle de l'API, qu'après comparaison (option `--promote`). Vingt-deux tests le vérifient à chaque pull
request, dont neuf qui l'exécutent de bout en bout sur des données synthétiques.

![Registre MLflow : versions 1 à 3 du modèle, seuils et alias champion](captures/mlflow_registre_recadre.png)

*Registre MLflow : la version 3 porte l'alias `champion` ; la version 2 (SMOTE) demandait un seuil de 0,09.*

---

## 2. Traitement du déséquilibre des classes

### 2.1 Analyse

Seuls **8,1 %** des clients sont en défaut (1 défaut pour 11 bons clients). Un modèle qui accorde tous les crédits
a une accuracy de 92 %… et ne détecte aucun défaut : l'accuracy n'est donc pas un bon critère, et le modèle doit
être poussé à « prêter attention » à la classe minoritaire.

### 2.2 Méthodes comparées

| Méthode | Principe |
|---|---|
| **SMOTE** (*Synthetic Minority Over-sampling Technique*) | création de défauts synthétiques, par interpolation entre un défaut et ses voisins, jusqu'à équilibrer les classes. Appliqué **dans chaque pli d'entraînement uniquement** (pipeline imbalanced-learn), pour ne jamais évaluer sur des données synthétiques |
| **Pondération des classes** (`class_weight="balanced"`) | aucune donnée créée : chaque erreur sur un défaut pèse 11 fois plus que sur un bon client pendant l'apprentissage |

Les deux méthodes sont testées **à hyperparamètres identiques** pour chaque algorithme : la comparaison ne dépend
que de la méthode.

### 2.3 Résultats

| Modèle | SMOTE | Pondération des classes |
|---|---|---|
| Régression logistique | 0,551 | **0,521** |
| Random Forest | 0,588 | **0,535** |
| HistGradientBoosting | 0,512 | **0,513** |

*(meilleur coût métier moyen par client en validation croisée à 3 plis, plus bas = mieux)*

La pondération l'emporte nettement pour la régression logistique et la forêt aléatoire. Pour le HistGradientBoosting,
SMOTE est devant de 0,001. Pour trancher, on applique la **règle de l'erreur standard** (*one-standard-error rule*,
Breiman et al., 1984 ; Hastie, Tibshirani et Friedman, 2009, section 7.10) : on retient la solution la plus simple
dont le coût ne dépasse pas celui de la meilleure de plus d'une erreur standard, $SE = s/\sqrt{K}$, où $s$ est
l'écart-type des scores des $K$ plis. Ici, $SE = 0{,}0066$ pour la meilleure combinaison avec SMOTE : l'écart de
0,001 n'est pas significatif. La **pondération des classes** est donc retenue : elle ne crée pas de clients artificiels, n'alourdit pas l'entraînement
(SMOTE double presque la taille des données) et garde des probabilités directement interprétables. Le cas a été
vérifié dans le registre MLflow : avec SMOTE (version 2), le modèle obtenait le même coût sur le test, mais avec un
seuil de 0,09, signe que SMOTE n'avait presque aucun effet et qu'il fallait le compenser par le seuil.

---

## 3. Fonction coût métier, algorithme d'optimisation et métrique d'évaluation

### 3.1 Définition

Les deux erreurs n'ont pas le même coût pour la banque :

- **faux négatif (FN)** : crédit accordé à un client qui ne rembourse pas → perte du capital ;
- **faux positif (FP)** : crédit refusé à un bon client → perte de la marge.

Hypothèse métier : **un FN coûte 10 fois plus qu'un FP**. Le coût moyen par client est :

$$\text{coût} = \frac{10 \times FN + 1 \times FP}{n}$$

### 3.2 Optimisation du seuil

Le modèle prédit une **probabilité de défaut** ; la décision dépend d'un **seuil** (crédit refusé si probabilité ≥
seuil). Le seuil par défaut, 0,5, n'a aucune raison d'être le meilleur pour ce coût asymétrique. On calcule donc le coût
pour tous les seuils de 0,01 à 0,99, et on garde le seuil qui le minimise :

- pendant la recherche d'hyperparamètres, le score d'un modèle est **son coût au meilleur seuil** (scorer
  scikit-learn personnalisé) : les modèles sont comparés sur ce qu'ils permettent réellement d'obtenir ;
- pour le modèle final, le seuil est choisi sur les **prédictions hors-pli** de l'entraînement : **0,50**. La
  pondération des classes a déjà recalé les probabilités ; le seuil a bien été cherché, il se trouve tomber sur 0,5.

![Coût métier selon le seuil, courbe ROC et matrice de confusion](figures/seuil_roc_confusion.png)

*À gauche : coût métier selon le seuil, minimal à 0,50 sur les prédictions hors-pli (trait plein) comme sur le test (pointillés). Au centre : courbe ROC (AUC 0,785). À droite : matrice de confusion au seuil de 0,50.*

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

### 3.3 Métriques d'évaluation {.saut-page}

- **Critère principal : le coût métier** (au seuil choisi).
- **Suivies pour contrôle :** l'**AUC** (capacité à classer les clients du plus risqué au moins risqué,
  indépendamment du seuil) et l'**accuracy**. Une AUC supérieure à 0,82 (le score du 1er de la compétition Kaggle)
  serait suspecte de surapprentissage ou de fuite de données.
- **Autres indicateurs (CE2) :** rappel des défauts, taux de refus, temps d'entraînement, coefficients de la
  régression logistique selon la pénalisation, erreurs selon le score externe et selon l'âge.

---

## 4. Tableau de synthèse des résultats

### 4.1 Comparaison des modèles (validation croisée, 73 801 clients)

| Modèle | Coût métier | AUC | Accuracy (seuil 0,5) | Temps d'un entraînement |
|---|---|---|---|---|
| Dummy (référence) | 0,807 | 0,500 | 0,919 | 2 s |
| Régression logistique | 0,521 | 0,761 | 0,706 | 4 s |
| Random Forest | 0,535 | 0,751 | 0,773 | 5 s |
| **HistGradientBoosting** | **0,513** | **0,768** | 0,758 | 40 s |

*(chaque modèle avec la pondération des classes, à ses meilleurs hyperparamètres)*

### 4.2 Modèle final sur le test (61 502 clients jamais vus)

| Indicateur | Valeur |
|---|---|
| Coût métier | **0,493** (référence : 0,807, soit −39 %) |
| AUC | **0,785** (entraînement : 0,828 → écart de 0,04, pas de surapprentissage marqué) |
| Défauts détectés (rappel) | 69 % |
| Taux de refus | 30 % |
| Matrice de confusion | 41 596 VN · 14 941 FP · 1 538 FN · 3 427 VP |

### 4.3 Justification du choix

Le **HistGradientBoosting** avec pondération des classes est retenu : meilleur coût métier et meilleure AUC, en
validation croisée comme sur le test, avec un écart entraînement / test limité. La régression logistique est
proche (0,521) et plus simple ; le gain du gradient boosting est modeste mais constant, et l'interprétabilité est
assurée par SHAP (partie 5). L'AUC de 0,785 reste sous le seuil d'alerte de 0,82.

---

## 5. Interprétabilité globale et locale

L'interprétabilité repose sur les **valeurs SHAP** (*SHapley Additive exPlanations*) : pour un client, la valeur SHAP
d'une variable mesure de combien elle déplace le score par rapport au client moyen. Propriété clé, **vérifiée par
un test automatisé** : *valeur de base + somme des valeurs SHAP = score du client*. L'explication est donc exacte, et
non une approximation.

```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

### 5.1 Interprétabilité globale {.saut-page}

Importance d'une variable = moyenne des |valeurs SHAP| sur les clients.

| Rang | Variable | Effet d'une valeur élevée |
|---|---|---|
| 1 | Score externe n°2 | diminue le risque |
| 2 | Score externe n°3 | diminue le risque |
| 3 | Score externe n°1 | diminue le risque |
| 4 | Genre | augmente le risque (hommes) |
| 5 | Annuité / montant du crédit | diminue le risque |
| 6 | Prix du bien / montant du crédit | diminue le risque |
| 7 | Retards de paiement passés | augmente le risque |

![Graphique SHAP beeswarm : effet de chaque variable selon sa valeur](figures/shap_beeswarm.png){style="max-height:52mm"}

*Chaque point est un client : à droite, la variable augmente le risque ; la couleur indique une valeur élevée (rose) ou faible (bleu).*

### 5.2 Interprétabilité locale

Pour chaque client, l'API renvoie les 10 variables qui pèsent le plus dans **sa** décision, avec leur sens. Exemple
(client accordé, probabilité de défaut 11,6 %) : un bon score externe n°2 (−0,68) et n°1 (−0,26) et un niveau d'études
supérieur (−0,17) l'emportent sur une annuité élevée (+0,15).

![Explication SHAP d'un client accordé (waterfall)](figures/shap_client_accorde.png){style="max-height:52mm"}

*Explication d'un autre client accordé (probabilité de défaut 4 %) : en partant de la valeur moyenne, chaque variable déplace le score ; les scores externes élevés le font baisser.*

Dans le **dashboard**, ces contributions sont traduites en phrases et en libellés français, avec des flèches ↑ / ↓ et des
motifs en plus des couleurs (accessibilité WCAG), pour que le chargé de relation puisse les expliquer au client.

---

## 6. Limites et améliorations

**Limites :**

- **Hypothèse de coût 10:1**, non validée par le métier, alors que le seuil et le choix du modèle en dépendent.
- **Recherche d'hyperparamètres limitée** (30 % des données, peu de combinaisons), pour tenir sur un portable.
- **Équité :** le modèle refuse davantage les jeunes (51 % de refus chez les 18-29 ans contre 14 % chez les 60-69 ans),
  ce qui suit le taux de défaut réel (11 % contre 5 %), mais laisse passer plus de défauts chez les seniors (56 % non
  détectés). Le genre fait partie des variables importantes : son usage doit être validé au regard de la
  réglementation (non-discrimination).
- **Scores externes** : les variables les plus influentes, mais construites par des tiers (boîte noire).

**État de l'art : des coûts propres à chaque client.** Notre coût est *dépendant de la classe* : une erreur sur
un défaut coûte toujours 10, quel que soit le crédit. La littérature récente recommande des coûts *dépendant de
l'exemple* (Bahnsen et al., 2014 ; Petrides et al., 2022 ; Xiao et al., 2025 ; Ballegeer et al., 2025), qui tiennent
compte du montant $A_i$ du crédit demandé par le client $i$ :

$$C_i(\text{FN}) = A_i \cdot \text{LGD} \qquad C_i(\text{FP}) = r_i + C_{\text{alt}}, \quad C_{\text{alt}} = -\bar r\,\pi_0 + \bar A \cdot \text{LGD} \cdot \pi_1$$

où LGD est la part du crédit perdue en cas de défaut (0,75 chez Ballegeer et al.), $r_i$ le gain perdu en refusant
un bon client, $\pi_0$ et $\pi_1$ les taux de bons et de mauvais payeurs, $\bar r$ et $\bar A$ le gain et le montant
moyens (coût d'un client « de remplacement »). Le modèle est évalué, voire directement entraîné, sur le coût attendu
moyen, avec $s_i$ la probabilité de défaut prédite :

$$\text{AEC} = \frac{1}{n}\sum_{i=1}^{n} \Big[\, y_i\,(1 - s_i)\,A_i\,\text{LGD} + (1 - y_i)\, s_i\, C_i(\text{FP}) \Big]$$

Notre ratio 10:1 revient à supposer $A_i \cdot \text{LGD} \approx 10 \times C_i(\text{FP})$ pour tous les clients. Les
données contiennent le montant (`AMT_CREDIT`) et l'annuité (`AMT_ANNUITY`), qui permettraient d'estimer $A_i$ et
$r_i$. Deux réserves : Ballegeer et al. montrent que ces modèles donnent des explications SHAP moins stables, en
tension avec l'objectif de transparence ; et les mesures fondées sur le profit, comme l'*expected maximum profit*
(Verbraken et al., 2014), traitent la LGD comme incertaine plutôt que fixe.

**Pistes d'amélioration :**

- valider la fonction de coût avec le métier, puis passer à des **coûts par client** (montant, LGD, gain perdu) et à
  un apprentissage sensible au coût de chaque exemple ;
- tester **LightGBM**, plus rapide, pour élargir la recherche (Optuna) ;
- **réduire le nombre de variables** (par exemple aux 100 plus importantes selon SHAP) : modèle plus rapide, plus
  stable et plus simple à expliquer ;
- **calibrer les probabilités** pour qu'une probabilité de 20 % corresponde réellement à 20 % de défauts ;
- mesurer l'équité (taux de refus et d'erreurs par groupe) et la suivre en production ;
- **déclencher le pipeline d'entraînement automatiquement** (chaque mois, ou sur alerte de dérive).

---

## 7. Analyse du data drift

### 7.1 Méthodologie

On simule la mise en production : `application_train` joue le rôle des données de **référence** (modélisation),
`application_test` celui des **nouveaux clients**. Pour chaque variable, **Evidently** (`DataDriftPreset`) compare les
deux distributions :

- variables numériques : **distance de Wasserstein** normalisée (déplacement moyen de la distribution, en écarts-types) ;
- variables catégorielles : **distance de Jensen-Shannon** (de 0, identiques, à 1, totalement différentes).

Une variable dérive si sa distance dépasse **0,1** ; le jeu de données dérive si plus de **50 %** des variables
dérivent. Deux analyses : les 120 colonnes de la demande, puis les **20 variables les plus importantes du modèle**
(selon SHAP), qui sont celles qui comptent vraiment pour les prédictions.

### 7.2 Résultats

- **9 variables sur 120 dérivent (7,5 %)** : pas de dérive globale.
- Trois familles dérivent : les **demandes au bureau de crédit** (3 mois : 0,36 ; 1 mois : 0,28), les **montants**
  (prix du bien et crédit 0,21, annuité 0,16), plus faibles, et le **type de contrat** (0,15) : les crédits
  renouvelables passent de 9,5 % à 0,9 % des demandes.
- Les **scores externes**, les 3 variables les plus importantes du modèle, sont **stables** (0,03 à 0,06).
- Parmi les 20 variables les plus importantes du modèle, **2** dérivent : l'annuité (0,16) et surtout le **rapport
  annuité / montant du crédit** (0,58), 5e variable du modèle. Les nouveaux crédits se remboursent plus vite : l'annuité
  représente 6,1 % du crédit par an contre 5,0 % (durée médiane d'environ 16 ans au lieu de 20).

![Les 15 variables qui dérivent le plus](figures/drift_top15.png)

*Distance entre les clients d'entraînement et les nouveaux clients ; au-delà de 0,1, la variable est en dérive. Rapport HTML complet : `reports/data_drift_application.html`.*

### 7.3 Conclusions et actions

La dérive observée reflète un **changement de l'offre de crédit et des processus** (autre période, moins de crédits
renouvelables, crédits plus courts, collecte différente des demandes au bureau de crédit) plutôt qu'une erreur de
données. Les 3 variables les plus importantes sont stables, mais le **rapport annuité / crédit** mérite une attention
particulière : le modèle associe un rapport élevé à un risque plus faible, il pourrait donc **sous-estimer le risque**
des nouveaux clients. Actions proposées en production :

1. **surveiller chaque mois** le drift des variables importantes, avec le même rapport Evidently, sur les demandes
   réellement reçues, en priorité le rapport annuité / crédit ;
2. **alerter** si une variable du top 20 SHAP dépasse le seuil, ou si plus de 30 % des variables dérivent ;
3. **suivre les performances réelles** (AUC, coût métier) dès que les remboursements sont connus : c'est le seul moyen
   de savoir si la dérive dégrade vraiment le modèle ;
4. en cas de dégradation, **réentraîner** avec le pipeline sur des données récentes : la nouvelle version arrive
   en `challenger`, et n'est promue `champion` que si elle fait mieux que la version en production.

### Références {.refs-titre}

::: refs
**Validation et choix du modèle (partie 2.3)**

1. L. Breiman, J. Friedman, R. Olshen, C. Stone. *Classification and Regression Trees*. Wadsworth, 1984 (règle de l'erreur standard).
2. T. Hastie, R. Tibshirani, J. Friedman. *The Elements of Statistical Learning*, 2^e^ éd. Springer, 2009, § 7.10 (validation croisée, règle 1-SE).

**Coûts dépendant de l'exemple (état de l'art, partie 6)**

3. A. Correa Bahnsen, D. Aouada, B. Ottersten. « Example-Dependent Cost-Sensitive Logistic Regression for Credit Scoring ». *ICMLA*, 2014.
4. T. Verbraken, C. Bravo, R. Weber, B. Baesens. « Development and application of consumer credit scoring models using profit-based classification measures ». *EJOR*, 238(2), 2014.
5. G. Petrides, D. Moldovan, L. Coenen, T. Guns, W. Verbeke. « Cost-sensitive learning for profit-driven credit scoring ». *Journal of the Operational Research Society*, 73(2), 338-350, 2022. doi:10.1080/01605682.2020.1843975
6. J. Xiao et al. « Example dependent cost sensitive learning based selective deep ensemble model for customer credit scoring ». *Scientific Reports*, 15, 6000, 2025. doi:10.1038/s41598-025-89880-7
7. M. Ballegeer, M. Bogaert, D. F. Benoit. « Evaluating the stability of model explanations in instance-dependent cost-sensitive credit scoring ». *EJOR*, 326(3), 630-640, 2025. doi:10.1016/j.ejor.2025.05.039
:::
