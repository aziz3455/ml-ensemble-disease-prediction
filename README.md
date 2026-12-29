# DermaAI — Ensemble Learning pour la prédiction de maladies

Application web (backend **FastAPI** + frontend **Angular**) du projet *Ensemble Learning – Classification*. Elle reprend l'article de **Mahajan, Uddin et al. (2024)**, *Health and Technology* 14:597-613, qui compare le bagging, le boosting et le stacking pour prédire des maladies, et elle va plus loin : mêmes 16 modèles, mêmes tests statistiques, et une interface pour **essayer les modèles sur un patient**.

> **Usage recherche et pédagogique uniquement.** L'application ne pose aucun diagnostic.

---

## Sommaire

1. [Ce que contient l'application](#ce-que-contient-lapplication)
2. [Installation](#installation)
3. [Lancement](#lancement)
4. [Les pages](#les-pages)
5. [Protocole expérimental](#protocole-expérimental)
6. [Résultats des modules Fusion et D14](#résultats-des-modules-fusion-et-d14)
7. [Ajouter sa partie (un module par jeu de données)](#ajouter-sa-partie)
8. [Architecture du dépôt](#architecture-du-dépôt)
9. [API REST](#api-rest)
10. [Limites connues](#limites-connues)
11. [Équipe](#équipe)

---

## Ce que contient l'application

| Partie | Jeu de données | Type | Page |
| --- | --- | --- | --- |
| D15 | HAM10000 (lésions de peau) | images + métadonnées, 7 classes | `/d15` |
| D16 | UCI Dermatology | 34 variables cliniques, 6 classes | `/d16` |
| **Fusion D12+D13** | maladie rénale chronique (400 patients) | 24 variables cliniques, binaire | `/module/fusion` |
| **D14** | cristaux d'oxalate de calcium (90 lignes) | 6 mesures d'urine, binaire | `/module/d14` |
| *vos jeux* | *à ajouter* | | `/module/<id>` |

Les pages **Fusion** et **D14** sont des *modules* : une page unique, générique, alimentée par un dossier de données. Ajouter un jeu de données = ajouter un dossier, sans toucher au code (voir [Ajouter sa partie](#ajouter-sa-partie)).

Chaque module offre trois onglets :

- **Predict** : formulaire généré depuis le schéma du module, patients d'exemple (vraies lignes du jeu de données), réponse du modèle déployé **et** des 16 modèles.
- **Model comparison** : classement des 16 modèles sur 6 métriques (accuracy, precision, recall, F1, ROC-AUC, AUPRC) avec intervalles de confiance, tests statistiques, matrice de confusion, scores par pli, hyperparamètres retenus, importance des variables.
- **Data & method** : description des données, valeurs manquantes, protocole, lecture des métriques.

---

## Installation

Prérequis : **Python 3.10+** et **Node.js 20+** (npm).

```bash
git clone https://github.com/aziz3455/ml-ensemble-disease-prediction.git
cd ml-ensemble-disease-prediction
git checkout interface

# 1) Backend
python -m venv .venv
# Windows : .venv\Scripts\activate      macOS/Linux : source .venv/bin/activate
pip install -r backend/requirements.txt

# 2) Frontend
cd frontend
npm install
cd ..
```

Les pages **D15** (images) demandent en plus l'environnement PanDerm décrit dans `backend/services/d15_service.py` (GPU recommandé). **Les modules Fusion et D14 n'en ont pas besoin.**

---

## Lancement

### Option A — seulement les modules (le plus simple, sans GPU)

- **Windows** : double-cliquer sur `start-modules.bat`.
- **macOS / Linux** : `./start-modules.sh`.

Ou à la main, dans deux terminaux :

```bash
# terminal 1
cd backend
python -m uvicorn main_modules_only:app --port 8000

# terminal 2
cd frontend
npx ng serve --open
```

Puis ouvrir http://localhost:4200 (documentation de l'API : http://localhost:8000/docs).

> **Premier lancement** : les 16 modèles de chaque module sont entraînés sur tout le jeu de données (10 à 30 secondes). Ils sont ensuite gardés dans `backend/modules/<id>/.cache/` ; le cache est refait tout seul si la version de scikit-learn change.

### Option B — application complète (D15 + D16 + modules)

```bash
cd backend
python -m uvicorn main:app --port 8000
```

et `ng serve` comme ci-dessus. `start-dermaai.bat` (lancement d'origine, avec WSL et PanDerm) fonctionne toujours, mais ses chemins sont écrits en dur pour une seule machine.

---

## Les pages

| Page | Ce qu'on y fait |
| --- | --- |
| **Home** | Cartes de tous les jeux de données ; les cartes des modules sont créées automatiquement. |
| **HAM10000 / Dermatology** | Classification d'une image de lésion (D15) ou d'un patient (D16). |
| **Kidney · CKD / Kidney stones · D14** | Modules Fusion et D14 : prédiction, comparaison des 16 modèles, données et méthode. |
| **Research** | Tableaux de résultats de D15 et D16. |

Dans **Predict** d'un module : *Load a real row of the dataset* remplit le formulaire avec une vraie ligne (typique malade, typique sain, cas le plus difficile). Un champ laissé vide est remplacé par la médiane de l'entraînement, comme pendant les expériences.

---

## Protocole expérimental

Le même protocole est appliqué à **chaque** modèle (code : `backend/modules/ml_kit.py`, réglage complet : `lancer_reglage.py` du rendu) :

1. **Prétraitement dans un `Pipeline`**, appris sur la partie entraînement de chaque pli seulement : valeurs impossibles → case vide, valeurs extrêmes ramenées aux quantiles 1 % / 99 %, remplissage (médiane, ou valeur la plus fréquente pour les variables 0/1), normalisation Min-Max. Aucune fuite de données.
2. **Validation croisée imbriquée.** Boucle externe : 5 plis × 2 répétitions (graine 42) = 10 plis de test, qui donnent le score honnête. Boucle interne : `GridSearchCV` à 5 plis dans chaque pli d'entraînement pour choisir les hyperparamètres ; à score égal, on garde le réglage **le plus simple**.
3. **Les mêmes 10 découpages** pour tous les modèles : les scores sont appariés, condition des tests statistiques.
4. **Intervalle de confiance à 95 %** avec la **correction de Nadeau–Bengio** (facteur de variance 1/n + 0,25), car les plis partagent des données d'entraînement.
5. **Tests statistiques** : test de Friedman (tous les modèles sont-ils équivalents ?), puis tests t appariés corrigés de Nadeau–Bengio de chaque modèle contre la régression logistique et contre le meilleur, avec la **correction de Holm** pour les 15 comparaisons.
6. **Modèle final** : réglage retenu, réentraîné sur toutes les données, utilisé pour la page *Predict*.

Les 16 modèles : **bagging** (Classical bagging, Random forest, Extra trees, Dagging, Random subspace), **boosting** (Classical boosting, AdaBoost, CatBoost, XGBoost, LightGBM, LogitBoost), **stacking** (Classical, Two-level, Multi-level), **arbre de décision**, et une **régression logistique** de référence.

Reproductibilité : `python tools/build_results.py fusion --tuning <dossier des JSON du réglage>` rejoue les 10 plis de chaque modèle avec le réglage choisi dans chaque pli et **vérifie qu'on retrouve exactement l'accuracy enregistrée** avant d'écrire `results.json`.

---

## Résultats des modules Fusion et D14

Accuracy en validation croisée imbriquée (moyenne des 10 plis de test ; entre crochets, l'intervalle à 95 %, plafonné à 100 %).

| | Fusion D12+D13 (400 patients) | D14 (90 lignes) |
| --- | --- | --- |
| Meilleur modèle | Two-level stacking : 99,8 % | LightGBM : 85,6 % [76,8 ; 94,3] |
| Régression logistique (référence) | 99,0 % | 74,4 % |
| Toujours la classe majoritaire | 62,5 % | 50,0 % |
| Friedman | χ² = 59,5 ; p = 3·10⁻⁷ | χ² = 48,2 ; p = 2·10⁻⁵ |
| Un modèle prouvé meilleur que la régression logistique ? | non (p corrigé de Holm = 1,0) | non (p corrigé de Holm = 1,0) |

**Lecture.** Les modèles ne sont pas tous équivalents (Friedman), mais le haut du classement est une égalité statistique : sur Fusion, presque tous dépassent 97 % et la régression logistique fait jeu égal avec les ensembles ; sur D14, 90 lignes ne permettent pas de départager les meilleurs (intervalles de ± 9 points environ). Le détail (matrices de confusion, scores par pli, hyperparamètres) est dans l'onglet *Model comparison* de chaque module.

---

## Ajouter sa partie

Chaque membre ajoute son jeu de données comme un **module** : un dossier dans `backend/modules/`. Le backend le découvre au démarrage, le menu et l'accueil se mettent à jour tout seuls.

```text
backend/modules/mon_jeu/
├── module.json    # titre, classes, variables du formulaire, modèle déployé
├── data.csv       # le jeu de travail (variables + colonne cible)
└── results.json   # résultats des 16 modèles (fabriqué par tools/build_results.py)
```

Le guide pas à pas, avec le format de `module.json`, est dans **`backend/modules/README_MODULE.md`**. Les modules **Fusion** et **D14** servent de modèles à copier.

Limite actuelle : le module générique gère les **classifications binaires**. D15 (7 classes) et D16 (6 classes) ont leurs propres pages ; les gérer comme modules demanderait d'étendre `registry.py` et la matrice de confusion.

---

## Architecture du dépôt

```text
.
├── README.md
├── start-modules.bat / start-modules.sh   # lancement portable (modules seulement)
├── start-dermaai.bat                      # lancement d'origine (WSL + PanDerm)
├── tools/
│   └── build_results.py                   # fabrique results.json d'un module
├── backend/
│   ├── main.py                            # serveur complet (D15 + D16 + modules)
│   ├── main_modules_only.py               # serveur léger (modules seulement)
│   ├── requirements.txt
│   ├── services/                          # D15 (images) et D16
│   ├── artifacts/                         # modèles D15 et D16
│   └── modules/
│       ├── registry.py                    # découvre les modules, routes /api/modules
│       ├── ml_kit.py                      # prétraitement + 16 modèles du groupe
│       ├── README_MODULE.md               # comment ajouter un module
│       ├── fusion/   {module.json, data.csv, results.json}
│       └── d14/      {module.json, data.csv, results.json}
└── frontend/src/app/
    ├── pages/module/                      # page générique d'un module (3 onglets)
    ├── components/module-cards/           # cartes de l'accueil
    ├── services/modules.ts                # appels API des modules
    └── pages/{home,d15,d16,research}/     # pages existantes
```

---

## API REST

| Méthode | Route | Rôle |
| --- | --- | --- |
| GET | `/api/health` | État de l'API et liste des modules |
| GET | `/api/modules` | Liste des modules et chiffres clés |
| GET | `/api/modules/{id}` | Fiche d'un module : formulaire, exemples, notes |
| GET | `/api/modules/{id}/results` | Comparaison des 16 modèles, statistiques, matrices, importances |
| POST | `/api/modules/{id}/predict` | Prédiction : avis du modèle déployé et des 16 modèles |
| GET / POST | `/api/d16/...`, `/api/d15/...` | Pages D16 et D15 (existantes) |

---

## Limites connues

- **D14 est minuscule** (90 lignes, dont 13 qui semblent synthétiques et ont été arrondies) : une erreur vaut 5,6 points d'accuracy dans un pli de test, les intervalles sont larges (de ± 9 à ± 15 points selon le modèle) et la plupart des écarts entre modèles ne sont pas significatifs.
- **Fusion est un jeu facile** : presque tous les modèles dépassent 97 %, le classement du haut est un hasard statistique.
- Le **modèle final** est entraîné sur toutes les données : les probabilités qu'il affiche ne sont **pas calibrées** et paraissent plus sûres qu'elles ne sont. Les patients d'exemple font partie de l'entraînement.
- L'importance des variables (permutation) mesure ce dont **le modèle** se sert, pas une cause médicale.
- Les résultats affichés (`results.json`) ont été calculés avec une version précise de scikit-learn, XGBoost, LightGBM et CatBoost ; le modèle final est réentraîné avec **vos** versions et peut différer très légèrement.
- Les intervalles de Nadeau–Bengio peuvent dépasser 100 % : l'interface les plafonne.
- Pas de SHAP ni d'explication par patient (l'importance affichée est globale).

---

## Équipe

À compléter : noms des 6 membres et partie de chacun (D12+D13 / D14 : …, D15 : …, D16 : …).

Projet réalisé à l'ESPRIT dans le cadre du module de Machine Learning (encadrant : Fedi Baccar).
