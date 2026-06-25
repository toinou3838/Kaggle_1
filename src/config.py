from pathlib import Path


RANDOM_STATE = 42
TARGET_COLUMN = "inadimplente"
ID_COLUMN = "id_solicitante"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODELS_DIR = OUTPUT_DIR / "models"
SUBMISSIONS_DIR = OUTPUT_DIR / "submissions"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

TRAIN_PATH = DATA_DIR / "conjunto_de_treinamento.csv"
TEST_PATH = DATA_DIR / "conjunto_de_teste.csv"
SAMPLE_SUBMISSION_PATH = DATA_DIR / "exemplo_arquivo_respostas.csv"
DATA_DICTIONARY_PATH = DATA_DIR / "dicionario_de_dados.xlsx"

CATEGORICAL_FEATURES = [
    "produto_solicitado",
    "dia_vencimento",
    "forma_envio_solicitacao",
    "tipo_endereco",
    "sexo",
    "estado_civil",
    "grau_instrucao",
    "nacionalidade",
    "estado_onde_nasceu",
    "estado_onde_reside",
    "possui_telefone_residencial",
    "codigo_area_telefone_residencial",
    "tipo_residencia",
    "possui_telefone_celular",
    "possui_email",
    "possui_cartao_visa",
    "possui_cartao_mastercard",
    "possui_cartao_diners",
    "possui_cartao_amex",
    "possui_outros_cartoes",
    "qtde_contas_bancarias",
    "qtde_contas_bancarias_especiais",
    "possui_carro",
    "vinculo_formal_com_empresa",
    "estado_onde_trabalha",
    "possui_telefone_trabalho",
    "codigo_area_telefone_trabalho",
    "profissao",
    "ocupacao",
    "profissao_companheiro",
    "grau_instrucao_companheiro",
    "local_onde_reside",
    "local_onde_trabalha",
]

NUMERIC_FEATURES = [
    "idade",
    "qtde_dependentes",
    "meses_na_residencia",
    "renda_mensal_regular",
    "renda_extra",
    "valor_patrimonio_pessoal",
    "meses_no_trabalho",
]

DROP_DEFAULT = [
    "id_solicitante",
    "grau_instrucao",
    "possui_telefone_celular",
]

DROP_EXTENDED = [
    "id_solicitante",
    "grau_instrucao",
    "possui_telefone_celular",
    "qtde_contas_bancarias_especiais",
]

ENGINEERED_NUMERIC_FEATURES = [
    "renda_total",
    "tem_renda_extra",
    "tem_patrimonio",
    "log_renda_mensal_regular",
    "log_renda_extra",
    "log_renda_total",
    "log_valor_patrimonio_pessoal",
    "renda_por_dependente",
    "patrimonio_por_renda",
    "qtde_cartoes",
    "tem_algum_cartao",
    "estado_nascimento_igual_residencia",
    "estado_residencia_igual_trabalho",
    "local_reside_igual_trabalha",
    "tem_telefone_residencial",
    "tem_telefone_trabalho",
    "tem_vinculo_formal",
    "sexo_missing_ou_N",
    "estado_trabalho_missing",
]

ENGINEERED_CATEGORICAL_FEATURES = ["idade_bin"]

MAIN_CATEGORICAL_ANALYSIS = [
    "produto_solicitado",
    "forma_envio_solicitacao",
    "sexo",
    "estado_civil",
    "tipo_residencia",
    "ocupacao",
    "profissao",
]
