from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Optional
import joblib
from fastapi import FastAPI, HTTPException
import pandas as pd
from pydantic import BaseModel, ConfigDict

BASE_DIR = Path("/content/projeto_manutencao_preditiva_mlops")
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import MODEL_PATH, REGISTRY_PATH

app = FastAPI(
    title="API de Manutencao Preditiva",
    version="0.1.0",
    description="API FastAPI para inferencia de risco de falha em 7 dias.",
)

class DadosMaquina(BaseModel):
    model_config = ConfigDict(extra="allow")

    setor: Optional[str] = None
    tipo_maquina: Optional[str] = None
    turno: Optional[str] = None
    idade_maquina_anos: Optional[float] = None
    dias_desde_manutencao: Optional[float] = None
    horas_operacao_acumuladas: Optional[float] = None
    temperatura_motor_c: Optional[float] = None
    vibracao_mm_s: Optional[float] = None
    corrente_motor_a: Optional[float] = None
    pressao_hidraulica_bar: Optional[float] = None
    rpm: Optional[float] = None
    nivel_lubrificacao_pct: Optional[float] = None
    umidade_ambiente_pct: Optional[float] = None
    ruido_db: Optional[float] = None
    carga_percentual: Optional[float] = None
    falhas_ultimos_30d: Optional[int] = None
    experiencia_operador_anos: Optional[float] = None

class RespostaPredicao(BaseModel):
    classe_prevista: int
    descricao: str
    probabilidade_falha: Optional[float]
    model_version: str
    features_usadas: list[str]
    timestamp: str

def obter_versao_modelo() -> str:
    if REGISTRY_PATH.exists():
        try:
            dados_registro = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            if isinstance(dados_registro, dict) and "model_version" in dados_registro:
                return str(dados_registro["model_version"])
            if isinstance(dados_registro, list) and dados_registro:
                ultima = dados_registro[-1]
                if isinstance(ultima, dict) and "model_version" in ultima:
                    return str(ultima["model_version"])
        except Exception:
            pass
    return "v0.1.0"

def carregar_modelo(caminho_modelo: Path = MODEL_PATH):
    if not caminho_modelo.exists():
        return None
    return joblib.load(caminho_modelo)

modelo_carregado = carregar_modelo()
versao_modelo = obter_versao_modelo()

@app.get("/")
def raiz() -> dict[str, Any]:
    return {
        "mensagem": "API de Manutencao Preditiva ativa",
        "model_version": versao_modelo,
        "rotas": ["/", "/health", "/predict"],
    }

@app.get("/health")
def saude() -> dict[str, Any]:
    return {
        "status": "ok",
        "modelo_carregado": modelo_carregado is not None,
        "caminho_modelo": str(MODEL_PATH),
        "model_version": versao_modelo,
    }

@app.post("/predict", response_model=RespostaPredicao)
def prever(payload: DadosMaquina) -> RespostaPredicao:
    if modelo_carregado is None:
        raise HTTPException(
            status_code=503,
            detail=f"Modelo nao encontrado em {MODEL_PATH}. Execute o treino antes de prever.",
        )

    dados_dict = payload.model_dump(exclude_none=False)
    df_entrada = pd.DataFrame([dados_dict])

    pred = int(modelo_carregado.predict(df_entrada)[0])
    prob_falha = None
    if hasattr(modelo_carregado, "predict_proba"):
        prob_falha = float(modelo_carregado.predict_proba(df_entrada)[0][1])

    descricao = (
        "Falha provavel nos proximos 7 dias"
        if pred == 1
        else "Operacao normal nos proximos 7 dias"
    )

    return RespostaPredicao(
        classe_prevista=pred,
        descricao=descricao,
        probabilidade_falha=prob_falha,
        model_version=versao_modelo,
        features_usadas=list(df_entrada.columns),
        timestamp=datetime.now().isoformat(),
    )
