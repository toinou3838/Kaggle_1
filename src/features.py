import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


CARD_COLUMNS = [
    "possui_cartao_visa",
    "possui_cartao_mastercard",
    "possui_cartao_diners",
    "possui_cartao_amex",
    "possui_outros_cartoes",
]


def _numeric_column(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce")


def _string_column(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(pd.NA, index=df.index, dtype="object")
    return df[column].astype("string").str.strip().str.upper()


def _yes_flag(df: pd.DataFrame, column: str) -> pd.Series:
    return (_string_column(df, column) == "Y").astype(int)


def _equal_flag(left: pd.Series, right: pd.Series) -> pd.Series:
    return (left.notna() & right.notna() & (left == right)).astype(int)


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CreditFeatureEngineer requer um pandas DataFrame.")
        df = X.copy()

        renda_regular = _numeric_column(df, "renda_mensal_regular").fillna(0)
        renda_extra = _numeric_column(df, "renda_extra").fillna(0)
        patrimonio = _numeric_column(df, "valor_patrimonio_pessoal").fillna(0)
        dependentes = _numeric_column(df, "qtde_dependentes").fillna(0)
        idade = _numeric_column(df, "idade")

        df["renda_total"] = renda_regular + renda_extra
        df["tem_renda_extra"] = (renda_extra > 0).astype(int)
        df["tem_patrimonio"] = (patrimonio > 0).astype(int)
        df["log_renda_mensal_regular"] = np.log1p(renda_regular.clip(lower=0))
        df["log_renda_extra"] = np.log1p(renda_extra.clip(lower=0))
        df["log_renda_total"] = np.log1p(df["renda_total"].clip(lower=0))
        df["log_valor_patrimonio_pessoal"] = np.log1p(patrimonio.clip(lower=0))
        df["renda_por_dependente"] = df["renda_total"] / (dependentes + 1)
        df["patrimonio_por_renda"] = patrimonio / (df["renda_total"] + 1)

        card_values = [_numeric_column(df, column).fillna(0).clip(lower=0, upper=1) for column in CARD_COLUMNS]
        df["qtde_cartoes"] = sum(card_values)
        df["tem_algum_cartao"] = (df["qtde_cartoes"] > 0).astype(int)

        estado_nascimento = _string_column(df, "estado_onde_nasceu")
        estado_reside = _string_column(df, "estado_onde_reside")
        estado_trabalho = _string_column(df, "estado_onde_trabalha")
        local_reside = _string_column(df, "local_onde_reside")
        local_trabalha = _string_column(df, "local_onde_trabalha")

        df["estado_nascimento_igual_residencia"] = _equal_flag(estado_nascimento, estado_reside)
        df["estado_residencia_igual_trabalho"] = _equal_flag(estado_reside, estado_trabalho)
        df["local_reside_igual_trabalha"] = _equal_flag(local_reside, local_trabalha)
        df["tem_telefone_residencial"] = _yes_flag(df, "possui_telefone_residencial")
        df["tem_telefone_trabalho"] = _yes_flag(df, "possui_telefone_trabalho")
        df["tem_vinculo_formal"] = _yes_flag(df, "vinculo_formal_com_empresa")
        df["sexo_missing_ou_N"] = (_string_column(df, "sexo").fillna("N") == "N").astype(int)
        df["estado_trabalho_missing"] = estado_trabalho.isna().astype(int)
        df["idade_bin"] = pd.cut(
            idade,
            bins=[-np.inf, 24, 35, 50, 65, np.inf],
            labels=["menor_25", "25_35", "35_50", "50_65", "maior_65"],
        ).astype("object")

        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].replace([np.inf, -np.inf], np.nan)
        return df
