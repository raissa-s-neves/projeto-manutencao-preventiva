# Projeto de Manutencao Preditiva com MLOps

Solucao modularizada de Machine Learning e MLOps desenvolvida para antecipar falhas em maquinarios criticos nos proximos 7 dias para a *Industria 4.0 Solucoes S.A.* (unidade de Guarulhos).

## Contexto e Objetivo
Transformar o experimento inicial em notebook em um pipeline estruturado, reprodutivel e pronto para integracao com API e conteinerizacao, cobrindo ingestao de dados, preparacao, treinamento, avaliacao de metricas, versionamento e inferencia.

## Estrutura do Projeto
- `api/main.py`: aplicacao FastAPI com rotas `/`, `/health` e `/predict`.
- `data/raw/`: base bruta (`dataset_manutencao_preditiva_mlops.csv`).
- `data/processed/`: base processada gerada pela ingestao (`dados_processados.csv`).
- `models/`: artefatos de modelo salvo e registro de versao.
- `reports/`: metricas avaliadas e relatorios do modelo.
- `src/`: configuracoes (`config.py`), ingestao (`ingest.py`), treino (`train.py`) e avaliacao (`evaluate.py`).
- `tests/`: testes automatizados do projeto.
- `Dockerfile`, `.gitignore` e `.dockerignore`: conteinerizacao e controle de arquivos ignorados.

## Instalacao
Instale as dependencias listadas no `requirements.txt` no ambiente Python:

```bash
pip install -r requirements.txt
```

## Execucao dos Scripts
Execute os modulos a partir da raiz do projeto (`/content/projeto_manutencao_preditiva_mlops`):

```bash
python -m src.ingest
python -m src.train
python -m src.evaluate
```

## Execucao da API
Suba o servico com o `uvicorn` apontando para a aplicacao FastAPI em `api.main:app`:

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Rotas principais:
- `GET /`: status inicial da API e versao do modelo.
- `GET /health`: verificacao de saude e estado do carregamento do modelo.
- `POST /predict`: envio de dados da maquina para inferencia de risco de falha em 7 dias.

## Docker
Para construir a imagem e rodar o container na porta 8000:

```bash
docker build -t manutencao-preditiva-api .
docker run -p 8000:8000 manutencao-preditiva-api
```
