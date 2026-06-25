import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from .config import (
    CATEGORICAL_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
)


def _to_numeric(X):
    if isinstance(X, pd.DataFrame):
        return X.apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame(X).apply(pd.to_numeric, errors="coerce").to_numpy()


def _to_object(X):
    if isinstance(X, pd.DataFrame):
        frame = X.astype("object")
        return frame.where(pd.notna(frame), np.nan)
    frame = pd.DataFrame(X).astype("object")
    return frame.where(pd.notna(frame), np.nan).to_numpy(dtype=object)


def _to_string(X):
    if isinstance(X, pd.DataFrame):
        return X.astype(str)
    return np.asarray(X).astype(str)


def make_one_hot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def get_feature_lists(drop_columns=None):
    drop_columns = set(drop_columns or [])
    numeric = [column for column in NUMERIC_FEATURES if column not in drop_columns]
    categorical = [column for column in CATEGORICAL_FEATURES if column not in drop_columns]
    numeric = numeric + [column for column in ENGINEERED_NUMERIC_FEATURES if column not in drop_columns]
    categorical = categorical + [column for column in ENGINEERED_CATEGORICAL_FEATURES if column not in drop_columns]
    return list(dict.fromkeys(numeric)), list(dict.fromkeys(categorical))


def make_preprocessor(numeric_features, categorical_features, kind: str = "tree"):
    numeric_steps = [
        ("to_numeric", FunctionTransformer(_to_numeric, validate=False, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if kind == "linear":
        numeric_steps.append(("scaler", RobustScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("to_object", FunctionTransformer(_to_object, validate=False, feature_names_out="one-to-one")),
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("to_string", FunctionTransformer(_to_string, validate=False, feature_names_out="one-to-one")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def preprocessor_tree(numeric_features, categorical_features):
    return make_preprocessor(numeric_features, categorical_features, kind="tree")


def preprocessor_linear(numeric_features, categorical_features):
    return make_preprocessor(numeric_features, categorical_features, kind="linear")
