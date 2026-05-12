from fastapi.testclient import TestClient
import pandas as pd
import numpy as np
import api as api_module
from api import app


def make_df(days=30):
    idx = pd.date_range(end=pd.Timestamp.today(), periods=days, freq='D')
    precio = np.linspace(100.0, 200.0, days)
    volume = np.linspace(1000.0, 2000.0, days)
    market_cap = precio * 1e6
    df = pd.DataFrame({"preco": precio, "volume": volume, "market_cap": market_cap}, index=idx)
    return df


def test_health():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json().get("status") == "ok"


def test_top(monkeypatch):
    df_top = pd.DataFrame([
        {"coin_id": "bitcoin", "nome": "Bitcoin", "simbolo": "BTC", "preco": 100.0}
    ])
    monkeypatch.setattr(api_module.client, "get_top_moedas", lambda limit=10: df_top)
    client = TestClient(app)
    r = client.get("/top?limit=1")
    assert r.status_code == 200
    js = r.json()
    assert js["count"] == 1
    assert js["items"][0]["coin_id"] == "bitcoin"


def test_analysis(monkeypatch):
    df = make_df(30)
    monkeypatch.setattr(api_module.client, "get_historico", lambda coin_id, dias=30: df)
    df_fg = pd.DataFrame({"valor": [42]}, index=[pd.Timestamp.today()])
    monkeypatch.setattr(api_module.client, "get_fear_greed", lambda dias=30: df_fg)

    # Patch the signal generator to avoid dependency on full indicator calculation
    monkeypatch.setattr(api_module.sinais, "analisar", lambda df, fg_index=None: {
        "sinal": "TEST", "pontuacao": 0, "maximo": 8, "detalhes": [],
        "preco_atual": float(df["preco"].iloc[-1]),
        "rsi_atual": None, "data": df.index[-1].strftime("%d/%m/%Y")
    })

    client = TestClient(app)
    r = client.get("/analysis/bitcoin?days=30")
    assert r.status_code == 200
    js = r.json()
    assert js["coin_id"] == "bitcoin"
    assert "stats" in js
    assert "signal" in js
