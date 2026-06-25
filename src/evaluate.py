import os
import logging
import time
import warnings
from pathlib import Path

_CACHE_ROOT = Path(__file__).resolve().parents[1] / "outputs"
(_CACHE_ROOT / ".matplotlib").mkdir(parents=True, exist_ok=True)
(_CACHE_ROOT / ".cache").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / ".matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / ".cache"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("PYTHONWARNINGS", "ignore:X does not have valid feature names:UserWarning")

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib").setLevel(logging.WARNING)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    make_scorer,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.exceptions import ConvergenceWarning

from .config import (
    CATEGORICAL_FEATURES,
    FIGURES_DIR,
    MAIN_CATEGORICAL_ANALYSIS,
    METRICS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from .utils import ensure_directories, get_logger, save_json

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings(
    "ignore",
    message=r"X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    category=UserWarning,
)
LOGGER = get_logger(__name__)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def estimate_eta(phase_started: float, completed: int, total: int) -> str:
    if completed <= 0:
        return "calculando"
    elapsed = time.perf_counter() - phase_started
    remaining = elapsed / completed * max(total - completed, 0)
    return format_duration(remaining)


def get_cv(n_splits: int = 5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def get_scoring():
    return {
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }


def evaluate_experiments(experiments, X, y, output_prefix: str = ""):
    ensure_directories()
    comparison_rows = []
    cv_rows = []
    total = len(experiments)
    phase_started = time.perf_counter()

    for index, experiment in enumerate(experiments, start=1):
        LOGGER.info("Benchmark [%s/%s] iniciando %s", index, total, experiment["name"])
        started = time.perf_counter()
        scores = cross_validate(
            experiment["pipeline"],
            X,
            y,
            cv=get_cv(),
            scoring=get_scoring(),
            n_jobs=1,
            return_train_score=False,
            error_score="raise",
        )
        elapsed = time.perf_counter() - started
        phase_elapsed = time.perf_counter() - phase_started

        row = {
            "experiment": experiment["name"],
            "model": experiment["model"],
            "config": experiment["config"],
            "selector": experiment.get("selector") or "none",
            "drop_columns": ",".join(experiment["drop_columns"]),
            "training_time_seconds": elapsed,
            "fit_time_mean": float(np.mean(scores["fit_time"])),
            "score_time_mean": float(np.mean(scores["score_time"])),
        }
        for metric in get_scoring():
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
            for split, value in enumerate(values, start=1):
                cv_rows.append(
                    {
                        "experiment": experiment["name"],
                        "model": experiment["model"],
                        "config": experiment["config"],
                        "selector": experiment.get("selector") or "none",
                        "split": split,
                        "metric": metric,
                        "score": float(value),
                    }
                )
        comparison_rows.append(row)
        LOGGER.info(
            "Benchmark [%s/%s] finalizado %s | accuracy %.5f +/- %.5f | etapa %s | decorrido %s | ETA %s",
            index,
            total,
            experiment["name"],
            row["accuracy_mean"],
            row["accuracy_std"],
            format_duration(elapsed),
            format_duration(phase_elapsed),
            estimate_eta(phase_started, index, total),
        )

    comparison = pd.DataFrame(comparison_rows).sort_values("accuracy_mean", ascending=False)
    cv_results = pd.DataFrame(cv_rows)

    if output_prefix:
        comparison_path = METRICS_DIR / f"{output_prefix}_model_comparison.csv"
        cv_path = METRICS_DIR / f"{output_prefix}_cv_results.csv"
    else:
        comparison_path = METRICS_DIR / "model_comparison.csv"
        cv_path = METRICS_DIR / "cv_results.csv"

    comparison.to_csv(comparison_path, index=False)
    cv_results.to_csv(cv_path, index=False)
    plot_model_comparison(comparison)
    return comparison, cv_results


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    if comparison.empty:
        return
    plot_data = comparison.sort_values("accuracy_mean", ascending=True).tail(15)
    height = max(5, 0.35 * len(plot_data) + 1.5)
    plt.figure(figsize=(11, height))
    labels = plot_data["experiment"]
    plt.barh(labels, plot_data["accuracy_mean"], xerr=plot_data["accuracy_std"], color="#4C78A8")
    plt.xlabel("Acurácia média em validação cruzada")
    plt.ylabel("")
    plt.xlim(max(0, plot_data["accuracy_mean"].min() - 0.04), min(1.0, plot_data["accuracy_mean"].max() + 0.04))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_accuracy.png", dpi=160)
    plt.close()


def plot_eda_figures(train: pd.DataFrame, test: pd.DataFrame) -> None:
    ensure_directories()
    sns.set_theme(style="whitegrid")
    _plot_target_distribution(train)
    _plot_missing_values(train, "missing_values_train.png", "Valores ausentes no treino")
    _plot_missing_values(test, "missing_values_test.png", "Valores ausentes no teste")
    _plot_numeric_distributions(train)
    _plot_income_boxplots(train)
    _plot_categorical_cardinality(train)
    _plot_correlation_heatmap(train)
    _plot_target_rate_by_categories(train)


def _plot_target_distribution(train: pd.DataFrame) -> None:
    counts = train[TARGET_COLUMN].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=counts.index.astype(str), y=counts.values, color="#4C78A8")
    plt.xlabel("inadimplente")
    plt.ylabel("Quantidade")
    plt.title("Distribuição da variável alvo")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "target_distribution.png", dpi=160)
    plt.close()


def _plot_missing_values(df: pd.DataFrame, filename: str, title: str) -> None:
    missing = df.isna().mean().sort_values(ascending=False).head(30) * 100
    plt.figure(figsize=(10, 8))
    sns.barplot(x=missing.values, y=missing.index, color="#72B7B2")
    plt.xlabel("% de valores ausentes")
    plt.ylabel("")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def _plot_numeric_distributions(train: pd.DataFrame) -> None:
    columns = [column for column in NUMERIC_FEATURES if column in train.columns]
    rows = int(np.ceil(len(columns) / 3))
    fig, axes = plt.subplots(rows, 3, figsize=(15, 4 * rows))
    axes = np.asarray(axes).ravel()
    for ax, column in zip(axes, columns):
        sns.histplot(train, x=column, hue=TARGET_COLUMN, bins=35, stat="density", common_norm=False, ax=ax)
        ax.set_title(column)
    for ax in axes[len(columns) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "numeric_distributions.png", dpi=160)
    plt.close(fig)


def _plot_income_boxplots(train: pd.DataFrame) -> None:
    columns = ["renda_mensal_regular", "renda_extra", "valor_patrimonio_pessoal"]
    frame = train[[TARGET_COLUMN] + columns].copy()
    for column in columns:
        frame[column] = np.log1p(pd.to_numeric(frame[column], errors="coerce").clip(lower=0))
    melted = frame.melt(id_vars=TARGET_COLUMN, value_vars=columns, var_name="variavel", value_name="log1p_valor")
    plt.figure(figsize=(11, 5))
    sns.boxplot(data=melted, x="variavel", y="log1p_valor", hue=TARGET_COLUMN)
    plt.xlabel("")
    plt.ylabel("log1p(valor)")
    plt.title("Distribuição das variáveis financeiras por classe")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "income_boxplots.png", dpi=160)
    plt.close()


def _plot_categorical_cardinality(train: pd.DataFrame) -> None:
    cardinality = train[[column for column in CATEGORICAL_FEATURES if column in train.columns]].nunique(dropna=False)
    cardinality = cardinality.sort_values(ascending=True)
    plt.figure(figsize=(10, 9))
    sns.barplot(x=cardinality.values, y=cardinality.index, color="#F58518")
    plt.xlabel("Quantidade de categorias")
    plt.ylabel("")
    plt.title("Cardinalidade das variáveis categóricas")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "categorical_cardinality.png", dpi=160)
    plt.close()


def _plot_correlation_heatmap(train: pd.DataFrame) -> None:
    columns = [column for column in NUMERIC_FEATURES + [TARGET_COLUMN] if column in train.columns]
    frame = train[columns].apply(pd.to_numeric, errors="coerce")
    corr = frame.corr()
    plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True)
    plt.title("Correlação entre variáveis numéricas")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


def _plot_target_rate_by_categories(train: pd.DataFrame) -> None:
    columns = [column for column in MAIN_CATEGORICAL_ANALYSIS if column in train.columns]
    rows = int(np.ceil(len(columns) / 2))
    fig, axes = plt.subplots(rows, 2, figsize=(15, 4.2 * rows))
    axes = np.asarray(axes).ravel()
    for ax, column in zip(axes, columns):
        top_values = train[column].astype("string").fillna("missing").value_counts().head(12).index
        frame = train[train[column].astype("string").fillna("missing").isin(top_values)].copy()
        frame[column] = frame[column].astype("string").fillna("missing")
        rates = frame.groupby(column, dropna=False)[TARGET_COLUMN].mean().sort_values(ascending=False)
        sns.barplot(x=rates.values, y=rates.index.astype(str), ax=ax, color="#54A24B")
        ax.set_title(column)
        ax.set_xlabel("Taxa média de inadimplência")
        ax.set_ylabel("")
        ax.set_xlim(0, 1)
    for ax in axes[len(columns) :]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "target_rate_by_main_categories.png", dpi=160)
    plt.close(fig)


def generate_oof_diagnostics(estimator, X, y) -> dict:
    y_pred = cross_val_predict(clone(estimator), X, y, cv=get_cv(), method="predict", n_jobs=1)
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    save_json(METRICS_DIR / "classification_report.json", report)

    matrix = confusion_matrix(y, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 5))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriz de confusão out-of-fold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_best_model.png", dpi=160)
    plt.close(fig)

    scores = _cross_val_scores_for_roc(estimator, X, y)
    if scores is not None:
        fpr, tpr, _ = roc_curve(y, scores)
        auc = roc_auc_score(y, scores)
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=auc).plot(ax=ax)
        ax.set_title("Curva ROC out-of-fold")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "roc_curve_best_model.png", dpi=160)
        plt.close(fig)
        report["roc_auc_oof"] = auc
    else:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "Curva ROC indisponível", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "roc_curve_best_model.png", dpi=160)
        plt.close(fig)

    report["accuracy_oof"] = accuracy_score(y, y_pred)
    report["precision_oof"] = precision_score(y, y_pred, zero_division=0)
    report["recall_oof"] = recall_score(y, y_pred, zero_division=0)
    report["f1_oof"] = f1_score(y, y_pred, zero_division=0)
    save_json(METRICS_DIR / "classification_report.json", report)
    return report


def _cross_val_scores_for_roc(estimator, X, y):
    try:
        proba = cross_val_predict(clone(estimator), X, y, cv=get_cv(), method="predict_proba", n_jobs=1)
        return proba[:, 1]
    except Exception:
        try:
            return cross_val_predict(clone(estimator), X, y, cv=get_cv(), method="decision_function", n_jobs=1)
        except Exception:
            return None


def plot_feature_importance(fitted_estimator) -> None:
    names, importances = _extract_feature_importance(fitted_estimator)
    if names is None or importances is None or len(importances) == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "Importância de variáveis indisponível", ha="center", va="center")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "feature_importance_best_model.png", dpi=160)
        plt.close(fig)
        return

    frame = (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(30)
        .sort_values("importance", ascending=True)
    )
    plt.figure(figsize=(10, 9))
    sns.barplot(data=frame, x="importance", y="feature", color="#4C78A8")
    plt.xlabel("Importância")
    plt.ylabel("")
    plt.title("Principais variáveis do melhor modelo")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance_best_model.png", dpi=160)
    plt.close()


def _extract_feature_importance(estimator):
    if not hasattr(estimator, "named_steps"):
        return None, None
    steps = estimator.named_steps
    if "preprocessor" not in steps or "model" not in steps:
        return None, None
    try:
        feature_names = np.asarray(steps["preprocessor"].get_feature_names_out())
    except Exception:
        return None, None
    if "selector" in steps and hasattr(steps["selector"], "get_support"):
        support = steps["selector"].get_support()
        feature_names = feature_names[support]

    model = steps["model"]
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_)).ravel()
    elif hasattr(model, "get_feature_importance"):
        importances = np.asarray(model.get_feature_importance())
    else:
        return None, None
    if len(feature_names) != len(importances):
        feature_names = np.asarray([f"x{i}" for i in range(len(importances))])
    return feature_names, importances
