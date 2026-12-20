from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import PROCESSED_DATA_PATH, MODEL_PATH, TARGET, RANDOM_STATE


def carregar_dados_processados(caminho_csv: Path = PROCESSED_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    if not caminho_csv.exists():
        raise FileNotFoundError(f"Arquivo processado nao encontrado em: {caminho_csv}")
    df = pd.read_csv(caminho_csv, encoding="utf-8")
    if TARGET not in df.columns:
        raise ValueError(f"Coluna alvo '{TARGET}' nao encontrada em {caminho_csv}")
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def criar_pipeline(X: pd.DataFrame) -> Pipeline:
    colunas_categoricas = X.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()
    colunas_numericas = [col for col in X.columns if col not in colunas_categoricas]

    preprocessador = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                colunas_numericas,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                colunas_categoricas,
            ),
        ]
    )

    modelo = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)

    return Pipeline(
        steps=[
            ("preprocessador", preprocessador),
            ("modelo", modelo),
        ]
    )


def treinar_e_salvar_modelo(caminho_modelo: Path = MODEL_PATH) -> Pipeline:
    X, y = carregar_dados_processados()
    stratify = y if y.nunique() > 1 else None
    X_treino, _, y_treino, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )

    pipeline = criar_pipeline(X_treino)
    pipeline.fit(X_treino, y_treino)

    caminho_modelo.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, caminho_modelo)
    print("Modelo treinado e salvo em:", caminho_modelo)
    return pipeline


if __name__ == "__main__":
    treinar_e_salvar_modelo()
