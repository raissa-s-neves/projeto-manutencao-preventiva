from pathlib import Path
import pandas as pd
from src.config import RAW_DATA_PATH, PROCESSED_DATA_PATH, COLUNAS_REMOVER, TARGET


def carregar_dados_brutos(caminho_csv: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not caminho_csv.exists():
        raise FileNotFoundError(f"Arquivo bruto nao encontrado em: {caminho_csv}")
    return pd.read_csv(caminho_csv, encoding="utf-8")


def validar_dados(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        raise ValueError("O dataset carregado esta vazio.")
    if TARGET not in df.columns:
        raise ValueError(f"Coluna alvo '{TARGET}' nao encontrada no dataset.")
    return df.copy()


def remover_duplicados(df: pd.DataFrame) -> pd.DataFrame:
    total_antes = len(df)
    df_sem_duplicados = df.drop_duplicates().reset_index(drop=True)
    removidos = total_antes - len(df_sem_duplicados)
    print(f"Linhas duplicadas removidas: {removidos}")
    return df_sem_duplicados


def salvar_dados_processados(df: pd.DataFrame, caminho_saida: Path = PROCESSED_DATA_PATH) -> Path:
    df_final = df.copy()
    colunas_existentes = [col for col in COLUNAS_REMOVER if col in df_final.columns]
    if colunas_existentes:
        df_final = df_final.drop(columns=colunas_existentes)

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(caminho_saida, index=False, encoding="utf-8")
    return caminho_saida


def executar_ingestao() -> pd.DataFrame:
    df_bruto = carregar_dados_brutos()
    df_validado = validar_dados(df_bruto)
    df_limpo = remover_duplicados(df_validado)
    caminho_salvo = salvar_dados_processados(df_limpo)
    print("Dados processados salvos em:", caminho_salvo)
    print("Formato final dos dados:", df_limpo.shape)
    return df_limpo


if __name__ == "__main__":
    executar_ingestao()
