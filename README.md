# Classificador de Risco de Crédito — EEL891

Projet Kaggle de classification du risque de crédit pour la discipline EEL891 — Introdução ao Aprendizado de Máquina.

L'objectif est de prédire la variable cible `inadimplente` :

- `0` : bom pagador ;
- `1` : inadimplente.

La métrique utilisée par Kaggle est l'accuracy.

## Structure

```text
.
├── data/
├── notebooks/
├── outputs/
│   ├── submissions/
│   ├── figures/
│   ├── metrics/
│   └── models/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── features.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluate.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Installation

Sur macOS/Linux :

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sur Windows PowerShell :

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Commandes principales

Entrainer les modèles, comparer les résultats, tuner les meilleurs et sauvegarder le meilleur pipeline :

```bash
python -m src.train
```

Générer le fichier Kaggle :

```bash
python -m src.predict
```

Le fichier de soumission est créé ici :

```text
outputs/submissions/submission_best.csv
```

## Ce que fait `src.train`

Le script `src.train` exécute toute la pipeline :

1. charge `conjunto_de_treinamento.csv`, `conjunto_de_teste.csv` et l'exemple de soumission ;
2. vérifie les dimensions, les colonnes, les ids, l'absence de doublons et la cible ;
3. nettoie les champs texte vides ou composés uniquement d'espaces ;
4. génère les figures d'analyse exploratoire dans `outputs/figures/` ;
5. construit les features dans une pipeline sklearn, sans fuite train/test ;
6. teste plusieurs configurations de colonnes et de sélection de variables ;
7. compare plusieurs modèles en validation croisée stratifiée 5 folds ;
8. tune les 3 meilleurs modèles avec `RandomizedSearchCV` ;
9. teste un `VotingClassifier` et un `StackingClassifier` si possible ;
10. choisit le meilleur modèle selon l'accuracy moyenne en validation croisée ;
11. réentraine ce modèle sur tout le train ;
12. sauvegarde le pipeline complet dans `outputs/models/best_model.joblib`.

Le script affiche une progression avec temps écoulé et ETA pour le benchmark, le tuning et les ensembles.

## Quel modèle est utilisé ?

Le modèle final n'est pas fixé à l'avance. Le projet teste plusieurs candidats puis garde automatiquement le meilleur.

Modèles testés par défaut :

- `DummyClassifier` : baseline ;
- `LogisticRegression` ;
- `RandomForestClassifier` ;
- `ExtraTreesClassifier` ;
- `GradientBoostingClassifier` ;
- `HistGradientBoostingClassifier`.

Modèles optionnels, utilisés seulement si les bibliothèques sont installées :

- `XGBClassifier` ;
- `LGBMClassifier` ;
- `CatBoostClassifier`.

Pour connaitre le modèle finalement choisi après un entrainement, regarde :

```text
outputs/metrics/best_params.json
outputs/metrics/model_comparison.csv
outputs/metrics/tuning_results.csv
```

`best_params.json` contient le nom du meilleur modèle, ses hyperparamètres, son score moyen, son écart-type, les colonnes utilisées et les colonnes supprimées.

## Pipeline de données

Le pipeline ne doit jamais utiliser `id_solicitante` comme variable explicative.

Nettoyage :

- les champs texte vides deviennent `NaN` ;
- les espaces en début/fin de texte sont supprimés ;
- `sexo` manquant est remplacé par `N` ;
- `estado_onde_nasceu == "XX"` est traité comme valeur manquante.

Colonnes supprimées par défaut :

```python
[
    "id_solicitante",
    "grau_instrucao",
    "possui_telefone_celular",
]
```

Une variante supprime aussi :

```python
[
    "qtde_contas_bancarias_especiais",
]
```

## Feature engineering

Les features sont créées dans `src/features.py`, à l'intérieur d'un transformer sklearn.

Exemples :

- `renda_total` ;
- `tem_renda_extra` ;
- `tem_patrimonio` ;
- logs des variables financières ;
- `renda_por_dependente` ;
- `patrimonio_por_renda` ;
- `qtde_cartoes` ;
- indicateurs de téléphone et de lien formel avec entreprise ;
- comparaisons géographiques entre naissance, résidence et travail ;
- `idade_bin`.

Comme ces transformations sont dans la pipeline, elles sont refaites correctement pour chaque fold de validation croisée.

## Prétraitement

Deux familles de preprocessors existent dans `src/preprocessing.py`.

Pour modèles d'arbres :

- imputation numérique par médiane ;
- imputation catégorielle par `"missing"` ;
- one-hot encoding avec `handle_unknown="ignore"` ;
- pas de scaling.

Pour modèles linéaires :

- même imputation ;
- même one-hot encoding ;
- scaling numérique avec `RobustScaler`.

## Paramètres que tu peux modifier facilement

### 1. Nombre d'itérations du tuning

Par défaut :

```bash
python -m src.train
```

équivaut à :

```bash
KAGGLE_N_ITER=40 python -m src.train
```

Pour aller plus vite :

```bash
KAGGLE_N_ITER=10 python -m src.train
```

Pour chercher plus largement :

```bash
KAGGLE_N_ITER=80 python -m src.train
```

Sur Windows PowerShell :

```powershell
$env:KAGGLE_N_ITER=20
python -m src.train
```

### 2. Désactiver les ensembles

Les ensembles peuvent être longs. Pour les sauter :

```bash
KAGGLE_SKIP_ENSEMBLES=1 python -m src.train
```

Sur Windows PowerShell :

```powershell
$env:KAGGLE_SKIP_ENSEMBLES=1
python -m src.train
```

### 3. Colonnes catégorielles et numériques

À modifier dans `src/config.py` :

- `CATEGORICAL_FEATURES` ;
- `NUMERIC_FEATURES` ;
- `DROP_DEFAULT` ;
- `DROP_EXTENDED`.

### 4. Modèles testés

À modifier dans `src/models.py`, fonction `get_model_specs()`.

C'est là que tu peux :

- ajouter un modèle ;
- retirer un modèle trop lent ;
- changer les paramètres par défaut ;
- changer les grilles de `RandomizedSearchCV`.

### 5. Validation croisée

À modifier dans `src/evaluate.py` :

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

Tu peux changer `n_splits`, mais 5 folds est un bon compromis entre stabilité et temps de calcul.

### 6. Sélection automatique de variables

À modifier dans `src/train.py`, fonction `build_benchmark_experiments()`.

Le projet teste notamment :

- `VarianceThreshold` ;
- `SelectKBest(mutual_info_classif)` ;
- `SelectFromModel(ExtraTreesClassifier)` si les arbres sklearn fonctionnent dans l'environnement.

## Génération de soumission par fonction Python

Tu peux aussi générer la soumission depuis un notebook ou une console Python :

```python
from src.predict import generate_submission

submission = generate_submission()
```

Par défaut, la fonction recharge le meilleur modèle, le réentraine sur tout le train, prédit le test et sauvegarde :

```text
outputs/submissions/submission_best.csv
```

Si tu veux utiliser le modèle sauvegardé sans le réentrainer :

```python
from src.predict import generate_submission

submission = generate_submission(refit=False)
```

## Fichiers produits

Après `python -m src.train` :

```text
outputs/models/best_model.joblib
outputs/metrics/model_comparison.csv
outputs/metrics/cv_results.csv
outputs/metrics/tuning_results.csv
outputs/metrics/best_params.json
outputs/metrics/best_cv_score.json
outputs/metrics/classification_report.json
outputs/figures/*.png
```

Après `python -m src.predict` :

```text
outputs/submissions/submission_best.csv
```

Le notebook de rapport est :

```text
notebooks/relatorio_credito.ipynb
```

## Notes pratiques

Si l'environnement Python a un problème avec les modèles sklearn basés sur `DecisionTreeClassifier`, `src.train` les détecte et les ignore automatiquement pour éviter un crash. Les modèles ignorés sont listés dans :

```text
outputs/metrics/skipped_models.json
```

Le contenu prédictif de `exemplo_arquivo_respostas.csv` n'est jamais utilisé. Ce fichier sert uniquement à valider le format final de la soumission.
