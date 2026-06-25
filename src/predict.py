import joblib
import pandas as pd

from .config import ID_COLUMN, MODELS_DIR, SUBMISSIONS_DIR, TARGET_COLUMN
from .data import load_data
from .train import main as train_main
from .utils import ensure_directories, get_logger


LOGGER = get_logger(__name__)


def validate_submission(submission: pd.DataFrame, test: pd.DataFrame, sample_submission: pd.DataFrame) -> None:
    errors = []
    if submission.shape[0] != 5000:
        errors.append(f"submissão deveria ter 5000 linhas, recebeu {submission.shape[0]}")
    if list(submission.columns) != list(sample_submission.columns):
        errors.append("colunas da submissão não correspondem ao exemplo")
    if not submission[ID_COLUMN].equals(test[ID_COLUMN]):
        errors.append("ids da submissão não seguem a mesma ordem do teste")
    if submission.isna().any().any():
        errors.append("submissão contém valores ausentes")
    if not set(submission[TARGET_COLUMN].unique()).issubset({0, 1}):
        errors.append("predições devem conter apenas 0 e 1")
    if errors:
        raise ValueError("Falhas na submissão:\n- " + "\n- ".join(errors))


def generate_submission(
    model_path=None,
    output_path=None,
    refit: bool = True,
) -> pd.DataFrame:
    ensure_directories()
    model_path = model_path or (MODELS_DIR / "best_model.joblib")
    output_path = output_path or (SUBMISSIONS_DIR / "submission_best.csv")

    if not model_path.exists():
        LOGGER.info("Modelo não encontrado. Executando treinamento.")
        train_main()

    train, test, sample_submission = load_data()
    model = joblib.load(model_path)
    X_train = train.drop(columns=[TARGET_COLUMN])
    y_train = train[TARGET_COLUMN].astype(int)
    X_test = test.copy()

    if refit:
        LOGGER.info("Reajustando o melhor pipeline em todo o treino")
        model.fit(X_train, y_train)
        joblib.dump(model, model_path)

    predictions = model.predict(X_test).astype(int)
    submission = pd.DataFrame(
        {
            ID_COLUMN: test[ID_COLUMN],
            TARGET_COLUMN: predictions,
        }
    )
    validate_submission(submission, test, sample_submission)
    submission.to_csv(output_path, index=False)
    LOGGER.info("Submissão salva em %s", output_path)
    return submission


def main():
    generate_submission()


if __name__ == "__main__":
    main()
