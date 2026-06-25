from dataclasses import dataclass

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import RANDOM_STATE
from .features import CreditFeatureEngineer
from .preprocessing import get_feature_lists, make_preprocessor

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None


@dataclass
class ModelSpec:
    name: str
    estimator: object
    preprocessor: str
    param_distributions: dict


def _mutual_info_score(X, y):
    return mutual_info_classif(X, y, random_state=RANDOM_STATE)


class SafeSelectKBest(BaseEstimator, TransformerMixin):
    def __init__(self, k=120):
        self.k = k

    def fit(self, X, y=None):
        k = min(self.k, X.shape[1]) if isinstance(self.k, int) else self.k
        self.selector_ = SelectKBest(score_func=_mutual_info_score, k=k)
        self.selector_.fit(X, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)

    def get_support(self):
        return self.selector_.get_support()


def get_model_specs():
    specs = [
        ModelSpec(
            name="DummyClassifier",
            estimator=DummyClassifier(strategy="most_frequent"),
            preprocessor="tree",
            param_distributions={},
        ),
        ModelSpec(
            name="LogisticRegression",
            estimator=LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
            preprocessor="linear",
            param_distributions={
                "model__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
                "model__penalty": ["l2"],
                "model__class_weight": [None, "balanced"],
                "model__solver": ["lbfgs", "liblinear"],
            },
        ),
        ModelSpec(
            name="RandomForestClassifier",
            estimator=RandomForestClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            preprocessor="tree",
            param_distributions={
                "model__n_estimators": [300, 500, 800],
                "model__max_depth": [None, 6, 10, 15, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 5, 10],
                "model__max_features": ["sqrt", "log2", None],
                "model__class_weight": [None, "balanced"],
            },
        ),
        ModelSpec(
            name="ExtraTreesClassifier",
            estimator=ExtraTreesClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_leaf=2,
                n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            preprocessor="tree",
            param_distributions={
                "model__n_estimators": [300, 500, 800],
                "model__max_depth": [None, 6, 10, 15, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 5, 10],
                "model__max_features": ["sqrt", "log2", None],
                "model__class_weight": [None, "balanced"],
            },
        ),
        ModelSpec(
            name="GradientBoostingClassifier",
            estimator=GradientBoostingClassifier(random_state=RANDOM_STATE),
            preprocessor="tree",
            param_distributions={
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__min_samples_leaf": [1, 5, 10, 20],
                "model__subsample": [0.75, 0.9, 1.0],
            },
        ),
        ModelSpec(
            name="HistGradientBoostingClassifier",
            estimator=HistGradientBoostingClassifier(max_iter=250, random_state=RANDOM_STATE),
            preprocessor="tree",
            param_distributions={
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__max_iter": [200, 400, 700],
                "model__max_leaf_nodes": [15, 31, 63],
                "model__l2_regularization": [0.0, 0.01, 0.1, 1.0],
                "model__min_samples_leaf": [10, 20, 50],
            },
        ),
    ]

    if XGBClassifier is not None:
        specs.append(
            ModelSpec(
                name="XGBClassifier",
                estimator=XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    reg_lambda=3,
                    min_child_weight=1,
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=1,
                    random_state=RANDOM_STATE,
                ),
                preprocessor="tree",
                param_distributions={
                    "model__n_estimators": [300, 500, 800],
                    "model__max_depth": [2, 3, 4, 5],
                    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__colsample_bytree": [0.7, 0.85, 1.0],
                    "model__reg_lambda": [1, 3, 5, 10],
                    "model__min_child_weight": [1, 3, 5],
                },
            )
        )

    if LGBMClassifier is not None:
        specs.append(
            ModelSpec(
                name="LGBMClassifier",
                estimator=LGBMClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    n_jobs=1,
                    random_state=RANDOM_STATE,
                    verbose=-1,
                ),
                preprocessor="tree",
                param_distributions={
                    "model__n_estimators": [300, 500, 800],
                    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                    "model__num_leaves": [15, 31, 63],
                    "model__max_depth": [-1, 4, 6, 8],
                    "model__min_child_samples": [10, 20, 50],
                    "model__subsample": [0.7, 0.85, 1.0],
                    "model__colsample_bytree": [0.7, 0.85, 1.0],
                },
            )
        )

    if CatBoostClassifier is not None:
        specs.append(
            ModelSpec(
                name="CatBoostClassifier",
                estimator=CatBoostClassifier(
                    iterations=300,
                    depth=6,
                    learning_rate=0.05,
                    loss_function="Logloss",
                    eval_metric="Accuracy",
                    random_seed=RANDOM_STATE,
                    verbose=False,
                    allow_writing_files=False,
                ),
                preprocessor="tree",
                param_distributions={
                    "model__iterations": [300, 500, 800],
                    "model__depth": [4, 6, 8],
                    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                    "model__l2_leaf_reg": [1, 3, 5, 10],
                },
            )
        )

    return specs


def make_selector(selector_name):
    if selector_name is None:
        return None
    if selector_name == "variance":
        return VarianceThreshold(threshold=0.0)
    if selector_name == "kbest":
        return SafeSelectKBest(k=120)
    if selector_name == "sfm_extratrees":
        return SelectFromModel(
            ExtraTreesClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=1),
            threshold="median",
        )
    raise ValueError(f"Seletor desconhecido: {selector_name}")


def build_pipeline(spec: ModelSpec, drop_columns=None, selector_name=None):
    numeric_features, categorical_features = get_feature_lists(drop_columns)
    steps = [
        ("features", CreditFeatureEngineer()),
        ("preprocessor", make_preprocessor(numeric_features, categorical_features, kind=spec.preprocessor)),
    ]
    selector = make_selector(selector_name)
    if selector is not None:
        steps.append(("selector", selector))
    steps.append(("model", clone(spec.estimator)))
    return Pipeline(steps)
