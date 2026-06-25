import os
import re
import subprocess
import sys
import time
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
os.environ.setdefault("PYTHONWARNINGS", "ignore:X does not have valid feature names:UserWarning")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, RandomizedSearchCV, cross_validate
from sklearn.exceptions import ConvergenceWarning

from .config import (
    DROP_DEFAULT,
    DROP_EXTENDED,
    METRICS_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from .data import detect_target_column, load_data
from .evaluate import (
    evaluate_experiments,
    estimate_eta,
    format_duration,
    generate_oof_diagnostics,
    get_cv,
    get_scoring,
    plot_eda_figures,
    plot_feature_importance,
)
from .models import build_pipeline, get_model_specs
from .preprocessing import get_feature_lists
from .utils import ensure_directories, get_logger, now_iso, save_json


LOGGER = get_logger(__name__)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings(
    "ignore",
    message=r"X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    category=UserWarning,
)


BROKEN_SKLEARN_TREE_MODELS = {
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
}


def sklearn_tree_predict_available() -> bool:
    code = (
        "import numpy as np; "
        "from sklearn.tree import DecisionTreeClassifier; "
        "X=np.random.RandomState(42).rand(80,6); "
        "y=np.random.RandomState(43).randint(0,2,80); "
        "m=DecisionTreeClassifier(random_state=42).fit(X,y); "
        "m.predict(np.random.RandomState(44).rand(5,6))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    return result.returncode == 0


def filter_model_specs_for_environment(specs):
    if sklearn_tree_predict_available():
        save_json(METRICS_DIR / "skipped_models.json", {"skipped_models": [], "reason": None})
        return specs, True
    kept = [spec for spec in specs if spec.name not in BROKEN_SKLEARN_TREE_MODELS]
    skipped = [spec.name for spec in specs if spec.name in BROKEN_SKLEARN_TREE_MODELS]
    save_json(
        METRICS_DIR / "skipped_models.json",
        {
            "skipped_models": skipped,
            "reason": "DecisionTreeClassifier.predict falha neste ambiente sklearn/numpy.",
        },
    )
    LOGGER.warning("Modelos baseados em DecisionTree foram ignorados neste ambiente: %s", ", ".join(skipped))
    return kept, False


def build_benchmark_experiments(specs, tree_predict_available=True):
    experiments = []
    configs = [
        ("A_completa", DROP_DEFAULT, None),
        ("B_sem_duplicada_suspeita", DROP_EXTENDED, None),
    ]
    for config_name, drop_columns, selector_name in configs:
        for spec in specs:
            experiments.append(
                {
                    "name": f"{config_name}__{spec.name}",
                    "model": spec.name,
                    "config": config_name,
                    "selector": selector_name,
                    "drop_columns": drop_columns,
                    "pipeline": build_pipeline(spec, drop_columns=drop_columns, selector_name=selector_name),
                }
            )

    selector_models = {"LogisticRegression", "HistGradientBoostingClassifier"}
    selectors = ["variance", "kbest"]
    if tree_predict_available:
        selector_models.add("ExtraTreesClassifier")
        selectors.append("sfm_extratrees")
    for selector_name in selectors:
        for spec in specs:
            if spec.name not in selector_models:
                continue
            experiments.append(
                {
                    "name": f"C_{selector_name}__{spec.name}",
                    "model": spec.name,
                    "config": "C_selecao_automatica",
                    "selector": selector_name,
                    "drop_columns": DROP_EXTENDED,
                    "pipeline": build_pipeline(spec, drop_columns=DROP_EXTENDED, selector_name=selector_name),
                }
            )
    return experiments


def tune_top_models(comparison, experiments, specs, X, y):
    n_iter = max(1, int(os.getenv("KAGGLE_N_ITER", "40")))
    specs_by_name = {spec.name: spec for spec in specs}
    experiments_by_name = {experiment["name"]: experiment for experiment in experiments}
    tuned = []
    tuning_rows = []
    rows_to_tune = []

    for _, row in comparison.iterrows():
        spec = specs_by_name[row["model"]]
        if spec.param_distributions:
            rows_to_tune.append(row)
        if len(rows_to_tune) >= 3:
            break

    total = len(rows_to_tune)
    phase_started = time.perf_counter()

    for index, row in enumerate(rows_to_tune, start=1):
        spec = specs_by_name[row["model"]]
        experiment = experiments_by_name[row["experiment"]]
        total_candidates = len(ParameterGrid(spec.param_distributions))
        current_n_iter = min(n_iter, total_candidates)
        pipeline = build_pipeline(
            spec,
            drop_columns=experiment["drop_columns"],
            selector_name=experiment["selector"],
        )
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=spec.param_distributions,
            n_iter=current_n_iter,
            cv=get_cv(),
            scoring="accuracy",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            refit=True,
            verbose=1,
            return_train_score=False,
        )
        LOGGER.info("Tuning [%s/%s] iniciando %s (%s iterações)", index, total, row["experiment"], current_n_iter)
        started = time.perf_counter()
        search.fit(X, y)
        elapsed = time.perf_counter() - started
        phase_elapsed = time.perf_counter() - phase_started
        best_index = search.best_index_
        score_mean = float(search.cv_results_["mean_test_score"][best_index])
        score_std = float(search.cv_results_["std_test_score"][best_index])
        tuned_name = f"tuned__{row['experiment']}"
        tuned.append(
            {
                "name": tuned_name,
                "model": row["model"],
                "config": row["config"],
                "selector": row["selector"],
                "drop_columns": experiment["drop_columns"],
                "estimator": search.best_estimator_,
                "best_params": search.best_params_,
                "accuracy_mean": score_mean,
                "accuracy_std": score_std,
                "training_time_seconds": elapsed,
            }
        )
        tuning_rows.append(
            {
                "experiment": tuned_name,
                "model": row["model"],
                "config": row["config"],
                "selector": row["selector"],
                "accuracy_mean": score_mean,
                "accuracy_std": score_std,
                "training_time_seconds": elapsed,
                "best_params": str(search.best_params_),
            }
        )
        LOGGER.info(
            "Tuning [%s/%s] finalizado %s | accuracy %.5f +/- %.5f | etapa %s | decorrido %s | ETA %s",
            index,
            total,
            row["experiment"],
            score_mean,
            score_std,
            format_duration(elapsed),
            format_duration(phase_elapsed),
            estimate_eta(phase_started, index, total),
        )

    if not tuned:
        raise RuntimeError("Nenhum modelo ajustável foi selecionado para tuning.")

    pd.DataFrame(tuning_rows).sort_values("accuracy_mean", ascending=False).to_csv(
        METRICS_DIR / "tuning_results.csv",
        index=False,
    )
    return sorted(tuned, key=lambda item: item["accuracy_mean"], reverse=True)


def evaluate_ensembles(tuned_candidates, X, y):
    if len(tuned_candidates) < 2 or os.getenv("KAGGLE_SKIP_ENSEMBLES", "0") == "1":
        pd.DataFrame().to_csv(METRICS_DIR / "ensemble_results.csv", index=False)
        return []

    top = tuned_candidates[:3]
    estimators = [(f"m{index}_{_safe_name(candidate['name'])}", clone(candidate["estimator"])) for index, candidate in enumerate(top, start=1)]
    ensembles = []
    if all(hasattr(candidate["estimator"], "predict_proba") for candidate in top):
        ensembles.append(
            (
                "VotingClassifier_soft",
                VotingClassifier(estimators=estimators, voting="soft", n_jobs=-1),
            )
        )
    ensembles.append(
        (
            "StackingClassifier",
            StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=3000, random_state=RANDOM_STATE),
                cv=3,
                n_jobs=-1,
                stack_method="auto",
            ),
        )
    )

    rows = []
    results = []
    total = len(ensembles)
    phase_started = time.perf_counter()
    for index, (name, estimator) in enumerate(ensembles, start=1):
        LOGGER.info("Ensemble [%s/%s] iniciando %s", index, total, name)
        started = time.perf_counter()
        try:
            scores = cross_validate(
                estimator,
                X,
                y,
                cv=get_cv(),
                scoring=get_scoring(),
                n_jobs=1,
                return_train_score=False,
                error_score="raise",
            )
        except Exception as error:
            LOGGER.warning("Ensemble [%s/%s] ignorado %s | erro: %s", index, total, name, error)
            continue
        elapsed = time.perf_counter() - started
        phase_elapsed = time.perf_counter() - phase_started
        row = {
            "experiment": name,
            "model": name,
            "config": "ensemble",
            "selector": "multiple",
            "training_time_seconds": elapsed,
        }
        for metric in get_scoring():
            values = scores[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        rows.append(row)
        results.append(
            {
                "name": name,
                "model": name,
                "config": "ensemble",
                "selector": "multiple",
                "drop_columns": [candidate["drop_columns"] for candidate in top],
                "estimator": estimator,
                "best_params": {"base_estimators": [candidate["name"] for candidate in top]},
                "accuracy_mean": row["accuracy_mean"],
                "accuracy_std": row["accuracy_std"],
                "training_time_seconds": elapsed,
            }
        )
        LOGGER.info(
            "Ensemble [%s/%s] finalizado %s | accuracy %.5f +/- %.5f | etapa %s | decorrido %s | ETA %s",
            index,
            total,
            name,
            row["accuracy_mean"],
            row["accuracy_std"],
            format_duration(elapsed),
            format_duration(phase_elapsed),
            estimate_eta(phase_started, index, total),
        )

    pd.DataFrame(rows).sort_values("accuracy_mean", ascending=False).to_csv(
        METRICS_DIR / "ensemble_results.csv",
        index=False,
    )
    return sorted(results, key=lambda item: item["accuracy_mean"], reverse=True)


def choose_best_model(tuned_candidates, ensemble_candidates):
    candidates = tuned_candidates + ensemble_candidates
    return sorted(candidates, key=lambda item: item["accuracy_mean"], reverse=True)[0]


def save_best_metadata(best, diagnostics):
    if isinstance(best["drop_columns"], list) and best["drop_columns"] and isinstance(best["drop_columns"][0], list):
        columns_used = "multiple_pipeline_configurations"
        dropped = best["drop_columns"]
    else:
        numeric, categorical = get_feature_lists(best["drop_columns"])
        columns_used = numeric + categorical
        dropped = best["drop_columns"]
    payload = {
        "nome_melhor_modelo": best["name"],
        "modelo_base": best["model"],
        "configuracao": best["config"],
        "seletor": best["selector"],
        "parametros": _json_params(best["best_params"]),
        "score_medio": best["accuracy_mean"],
        "desvio_padrao": best["accuracy_std"],
        "data_treinamento": now_iso(),
        "colunas_usadas": columns_used,
        "colunas_removidas": dropped,
        "diagnosticos_oof": diagnostics,
    }
    save_json(METRICS_DIR / "best_params.json", payload)
    save_json(
        METRICS_DIR / "best_cv_score.json",
        {
            "nome_melhor_modelo": best["name"],
            "accuracy_mean": best["accuracy_mean"],
            "accuracy_std": best["accuracy_std"],
            "data_treinamento": payload["data_treinamento"],
        },
    )


def _json_params(params):
    simple = (str, int, float, bool, type(None))
    return {str(key): value if isinstance(value, simple) else str(value) for key, value in params.items()}


def _safe_name(value):
    safe = re.sub(r"[^A-Za-z0-9]+", "_", value)
    safe = re.sub(r"_+", "_", safe).strip("_").lower()
    return safe[:50] or "model"


def main():
    run_started = time.perf_counter()
    ensure_directories()
    train, test, _ = load_data()
    target_column = detect_target_column(train)
    X = train.drop(columns=[target_column])
    y = train[target_column].astype(int)

    LOGGER.info("Gerando figuras exploratórias")
    plot_eda_figures(train, test)

    specs, tree_predict_available = filter_model_specs_for_environment(get_model_specs())
    experiments = build_benchmark_experiments(specs, tree_predict_available=tree_predict_available)
    LOGGER.info("Benchmark com %s experimentos", len(experiments))
    comparison, _ = evaluate_experiments(experiments, X, y)

    LOGGER.info("Tuning dos três melhores modelos ajustáveis")
    tuned_candidates = tune_top_models(comparison, experiments, specs, X, y)

    LOGGER.info("Testando ensembles")
    ensemble_candidates = evaluate_ensembles(tuned_candidates, X, y)
    best = choose_best_model(tuned_candidates, ensemble_candidates)
    LOGGER.info("Melhor modelo: %s | accuracy %.5f", best["name"], best["accuracy_mean"])

    LOGGER.info("Gerando diagnósticos out-of-fold")
    diagnostics = generate_oof_diagnostics(best["estimator"], X, y)

    LOGGER.info("Treinando modelo final em todo o conjunto de treino")
    final_estimator = clone(best["estimator"])
    final_estimator.fit(X, y)
    joblib.dump(final_estimator, MODELS_DIR / "best_model.joblib")
    plot_feature_importance(final_estimator)
    save_best_metadata(best, diagnostics)

    LOGGER.info("Artefatos salvos em outputs/ | tempo total %s", format_duration(time.perf_counter() - run_started))


if __name__ == "__main__":
    main()
