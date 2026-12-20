from datetime import datetime
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from src.config import BASE_DIR, PROCESSED_DATA_PATH, MODEL_PATH, METRICS_PATH, TARGET, RANDOM_STATE

METRICAS_MODELO_PATH = BASE_DIR / "reports/metricas_modelo.json"


def avaliar_modelo(
    caminho_modelo: Path = MODEL_PATH,
    caminho_dados: Path = PROCESSED_DATA_PATH,
    caminho_saida: Path = METRICAS_MODELO_PATH,
) -> dict:
    if not caminho_modelo.exists():
        raise FileNotFoundError(f"Modelo nao encontrado em: {caminho_modelo}")
    if not caminho_dados.exists():
        raise FileNotFoundError(f"Dados processados nao encontrados em: {caminho_dados}")

    df = pd.read_csv(caminho_dados, encoding="utf-8")
    if TARGET not in df.columns:
        raise ValueError(f"Coluna alvo '{TARGET}' nao encontrada em {caminho_dados}")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    stratify = y if y.nunique() > 1 else None
    _, X_teste, _, y_teste = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    modelo = joblib.load(caminho_modelo)
    y_pred = modelo.predict(X_teste)

    roc_auc = None
    if hasattr(modelo, "predict_proba") and y_teste.nunique() > 1:
        prob_pos = modelo.predict_proba(X_teste)[:, 1]
        roc_auc = float(roc_auc_score(y_teste, prob_pos))

    metricas = {
        "timestamp": datetime.now().isoformat(),
        "modelo": str(caminho_modelo),
        "acuracia": float(accuracy_score(y_teste, y_pred)),
        "precisao": float(precision_score(y_teste, y_pred, zero_division=0)),
        "revocacao": float(recall_score(y_teste, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_teste, y_pred, zero_division=0)),
        "roc_auc": roc_auc,
        "matriz_confusao": confusion_matrix(y_teste, y_pred).tolist(),
    }

    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    caminho_saida.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")

    print("Metricas salvas em:", caminho_saida)
    print(json.dumps(metricas, indent=2, ensure_ascii=False))
    return metricas


if __name__ == "__main__":
    avaliar_modelo()
