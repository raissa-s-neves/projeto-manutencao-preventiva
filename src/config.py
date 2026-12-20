from pathlib import Path

BASE_DIR = Path("/content/projeto_manutencao_preditiva_mlops")

RAW_DATA_PATH = BASE_DIR / "data/raw/dataset_manutencao_preditiva_mlops.csv"
PROCESSED_DATA_PATH = BASE_DIR / "data/processed/dados_processados.csv"
MODEL_PATH = BASE_DIR / "models/modelo_manutencao_v0_1_0.joblib"
METRICS_PATH = BASE_DIR / "reports/metrics_v0_1_0.json"
REGISTRY_PATH = BASE_DIR / "models/model_registry.json"

TARGET = "falha_7dias"
RANDOM_STATE = 42
COLUNAS_REMOVER = ["id_registro", "data_coleta", "maquina_id"]
