# CryptoView — API (FastAPI)

Endpoints (rodar a partir da pasta `CryptoAnalisePI3`):

- `GET /health` — status básico
- `GET /top?limit=10` — top N moedas por market cap
- `GET /history/{coin_id}?days=90` — histórico de preços
- `GET /indicators/{coin_id}?days=90` — histórico com indicadores técnicos
- `GET /analysis/{coin_id}?days=90&fg_days=30` — estatísticas e sinal consolidado
- `GET /compare?coins=bitcoin,ethereum&days=30` — desempenho e correlação
- `GET /fear_greed?days=30` — Fear & Greed histórico

Como executar:

1. Instale dependências (recomendo criar um virtualenv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Rodar o servidor:

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Exemplo de uso:

```bash
curl "http://127.0.0.1:8000/analysis/bitcoin?days=90"
```

Observações:

- A API reutiliza as classes existentes em `crypto_analise.py`.
- Endpoints devolvem JSON (séries convertidas em listas de registros).
- Imagens/PDFs não são servidos diretamente por padrão; posso adicionar se desejar.
