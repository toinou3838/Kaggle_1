import numpy as np
import pandas as pd

from .config import (
    DATA_DICTIONARY_PATH,
    ID_COLUMN,
    SAMPLE_SUBMISSION_PATH,
    TARGET_COLUMN,
    TEST_PATH,
    TRAIN_PATH,
)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    text_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in text_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace(r"^\s*$", np.nan, regex=True)
        cleaned[column] = cleaned[column].astype("object")
        cleaned[column] = cleaned[column].where(pd.notna(cleaned[column]), np.nan)
    if "sexo" in cleaned.columns:
        cleaned["sexo"] = cleaned["sexo"].fillna("N").replace("", "N")
    if "estado_onde_nasceu" in cleaned.columns:
        cleaned["estado_onde_nasceu"] = cleaned["estado_onde_nasceu"].replace("XX", np.nan)
    return cleaned


def load_data(validate: bool = True):
    train = clean_dataframe(pd.read_csv(TRAIN_PATH))
    test = clean_dataframe(pd.read_csv(TEST_PATH))
    submission = clean_dataframe(pd.read_csv(SAMPLE_SUBMISSION_PATH))
    if validate:
        basic_data_checks(train, test, submission)
    return train, test, submission


def detect_target_column(df: pd.DataFrame) -> str:
    if TARGET_COLUMN in df.columns:
        return TARGET_COLUMN
    candidates = [column for column in df.columns if column.lower() == TARGET_COLUMN]
    if candidates:
        return candidates[0]
    raise ValueError(f"Coluna alvo não encontrada: {TARGET_COLUMN}")


def basic_data_checks(train: pd.DataFrame, test: pd.DataFrame, submission: pd.DataFrame) -> None:
    errors = []
    if train.shape != (20000, 42):
        errors.append(f"train deveria ter shape (20000, 42), recebido {train.shape}")
    if test.shape != (5000, 41):
        errors.append(f"test deveria ter shape (5000, 41), recebido {test.shape}")
    if TARGET_COLUMN not in train.columns:
        errors.append(f"{TARGET_COLUMN} ausente do treino")
    if TARGET_COLUMN in test.columns:
        errors.append(f"{TARGET_COLUMN} não deveria estar no teste")
    for name, df in [("train", train), ("test", test), ("submission", submission)]:
        if ID_COLUMN not in df.columns:
            errors.append(f"{ID_COLUMN} ausente em {name}")
        elif df[ID_COLUMN].duplicated().any():
            errors.append(f"{ID_COLUMN} duplicado em {name}")
    if list(test.columns) != [column for column in train.columns if column != TARGET_COLUMN]:
        errors.append("as colunas do teste não correspondem ao treino sem a coluna alvo")
    if list(submission.columns) != [ID_COLUMN, TARGET_COLUMN]:
        errors.append("o arquivo de exemplo não possui as colunas esperadas")
    if ID_COLUMN in train.columns and not train[ID_COLUMN].equals(pd.Series(range(1, 20001), name=ID_COLUMN)):
        errors.append("ids do treino não estão no intervalo 1-20000 na ordem esperada")
    if ID_COLUMN in test.columns and not test[ID_COLUMN].equals(pd.Series(range(20001, 25001), name=ID_COLUMN)):
        errors.append("ids do teste não estão no intervalo 20001-25000 na ordem esperada")
    if TARGET_COLUMN in train.columns:
        counts = train[TARGET_COLUMN].value_counts().to_dict()
        if counts.get(0) != 10000 or counts.get(1) != 10000:
            errors.append(f"distribuição da variável alvo inesperada: {counts}")
    if errors:
        raise ValueError("Falhas nos dados:\n- " + "\n- ".join(errors))


def load_data_dictionary() -> pd.DataFrame:
    return clean_dataframe(pd.read_excel(DATA_DICTIONARY_PATH))
