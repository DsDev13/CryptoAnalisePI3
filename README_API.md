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

Testando localmente com Flutter:

- Android Emulator: `http://10.0.2.2:8000`
- iOS Simulator / Flutter Desktop: `http://127.0.0.1:8000`
- Aparelho físico: use o IP da máquina na mesma rede, por exemplo `http://192.168.0.100:8000`

URLs úteis para o app:

- `GET /price?coins=bitcoin` — cotação atual de 1 ou mais moedas
- `GET /price?coins=bitcoin,ethereum` — cotação atual de várias moedas
- `GET /history/bitcoin?days=1` — histórico recente / último preço
- `GET /chart/bitcoin?type=dashboard&days=90` — gráfico PNG direto (dashboard, fear_greed, comparative, correlation)
- `GET /report/bitcoin?days=90` — inicia geração de relatório em PDF e retorna job_id + URLs de status/download
- `GET /report/status/{job_id}` — consulta o status do PDF
- `GET /report/download/{job_id}` — baixa o PDF quando estiver pronto

Exemplo de uso:

```bash
curl "http://127.0.0.1:8000/analysis/bitcoin?days=90"
```

Observações:

- A API reutiliza as classes existentes em `crypto_analise.py`.
- Endpoints devolvem JSON (séries convertidas em listas de registros).
- Imagens/PDFs não são servidos diretamente por padrão; posso adicionar se desejar.
