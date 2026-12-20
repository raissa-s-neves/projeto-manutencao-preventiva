from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_rota_raiz():
    response = client.get("/")
    assert response.status_code == 200
    dados = response.json()
    assert isinstance(dados, dict)


def test_rota_health():
    response = client.get("/health")
    assert response.status_code == 200
    dados = response.json()
    assert dados.get("modelo_carregado") is True


def test_rota_predict():
    payload = {
        "setor": "usinagem",
        "tipo_maquina": "Torno CNC",
        "turno": "A",
        "idade_maquina_anos": 5.0,
        "dias_desde_manutencao": 45.0,
        "horas_operacao_acumuladas": 12000.0,
        "temperatura_motor_c": 88.5,
        "vibracao_mm_s": 4.2,
        "corrente_motor_a": 18.0,
        "pressao_hidraulica_bar": 140.0,
        "rpm": 1800.0,
        "nivel_lubrificacao_pct": 65.0,
        "umidade_ambiente_pct": 55.0,
        "ruido_db": 78.0,
        "carga_percentual": 82.0,
        "falhas_ultimos_30d": 1,
        "experiencia_operador_anos": 4.0,
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    dados = response.json()
    assert "classe_prevista" in dados
    assert "probabilidade_falha" in dados
