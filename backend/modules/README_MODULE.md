# Ajouter un module (sa partie du projet)

Un **module** = un jeu de données du groupe. Le backend découvre tout seul chaque dossier de `backend/modules/` qui contient un `module.json` ; le menu, la carte d'accueil et la page `/module/<id>` apparaissent sans modifier le code Python ni Angular.

Modèles à copier : `fusion/` et `d14/`.

## 1. Les trois fichiers

```text
backend/modules/mon_jeu/
├── module.json
├── data.csv
└── results.json
```

### `data.csv`
Le jeu de travail déjà nettoyé : une colonne par variable (dans l'ordre du formulaire) **+ la colonne cible en dernier**, codée 0 / 1. Les cases vides sont autorisées : le pipeline les remplit **dans chaque pli**.

### `module.json`

```json
{
  "id": "mon_jeu",
  "title": "Titre de la page",
  "subtitle": "ligne au-dessus du titre sur la carte",
  "nav_label": "Texte du menu",
  "eyebrow": "THEME · TYPE DE DONNEES",
  "dataset_name": "Nom court du jeu de données",
  "description": "Deux phrases : ce qu'on prédit, avec quelles données.",
  "classes": [{"id": 0, "name": "Pas malade"}, {"id": 1, "name": "Malade"}],
  "deployed_model": "LightGBM",
  "min_filled": 6,
  "data_notes": ["3 phrases utiles sur les données", "..."],
  "sources": ["Source du jeu de données", "Article de référence"],
  "examples_text": {"positive": "Patient typique malade", "negative": "Patient typique sain"},
  "builder": {"type": "ml_kit", "key": "MON_JEU"},
  "features": [
    {"name": "age", "label": "Age", "group": "Patient", "type": "number",
     "unit": "years", "min": 1, "max": 120, "step": 1, "help": "", "required": false},
    {"name": "htn", "label": "Hypertension", "group": "Antecedents", "type": "choice",
     "options": [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}],
     "unit": "", "help": "", "required": false}
  ]
}
```

Règles :

- `features` : **dans le même ordre que les colonnes de `data.csv`** (sans la cible). `type` = `number` (champ libre entre `min` et `max`) ou `choice` (boutons ; valeurs listées dans `options`).
- `required: false` → champ optionnel (rempli par la médiane / valeur la plus fréquente). `min_filled` = nombre minimal de champs à remplir.
- `group` : les champs d'un même groupe sont rangés ensemble dans le formulaire.
- `classes[1]` est la classe **positive** (celle dont on calcule precision, recall, F1, AUC).
- `deployed_model` : nom d'un des 16 modèles, celui qui répond dans la page *Predict*.

### `results.json`
Ne s'écrit pas à la main : il est fabriqué par `tools/build_results.py` à partir des JSON du réglage (un par modèle, produits par `lancer_reglage.py`).

```bash
python tools/build_results.py mon_jeu --tuning ../rendu_final/resultats/mon_jeu
```

Le script rejoue les 10 plis externes avec le réglage choisi dans chaque pli, **s'arrête si l'accuracy d'un pli ne correspond pas à celle du JSON**, puis calcule intervalles de confiance (Nadeau–Bengio), Friedman, tests corrigés + Holm, matrices de confusion, importance des variables et patients d'exemple.

## 2. Brancher le prétraitement du jeu

Dans `backend/modules/ml_kit.py` :

1. `DOSSIERS` : ajouter `"MON_JEU": ICI / "mon_jeu"`.
2. `JEUX` : ajouter une entrée avec la colonne cible (`cible`), les variables 0/1 (`binaires`), les bornes des valeurs impossibles (`impossibles`), les variables continues à winsoriser (`continues`) et le nombre de lignes « vraies » (`n_reel`, ou `None`).

Le prétraitement reste ainsi identique à celui des notebooks.

## 3. Vérifier

```bash
cd backend
python -m uvicorn main_modules_only:app --port 8000
# puis http://localhost:8000/api/modules  -> le module doit apparaître
```

Au premier appel, les 16 modèles sont entraînés sur tout le jeu et mis en cache dans `mon_jeu/.cache/` (ignoré par git).

## Cas particuliers

- **Prétraitement très différent** (images, texte...) : mettre `"builder": {"type": "python", "file": "build.py"}` et écrire dans `build.py` une fonction `build_models(folder)` qui renvoie `{nom_du_modèle: estimateur_déjà_entraîné}` ; chaque estimateur doit accepter un `DataFrame` (colonnes dans l'ordre de `features`) et fournir `predict_proba`.
- **Plus de 2 classes** (D15, D16) : non géré par le module générique (binaire seulement). Ces jeux gardent leurs pages `/d15` et `/d16`.
