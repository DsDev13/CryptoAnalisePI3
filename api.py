from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi.encoders import jsonable_encoder
import math

from crypto_analise import (
    CoinGeckoClient,
    IndicadoresTecnicos,
    AnaliseEstatistica,
    GeradorSinais,
)

app = FastAPI(title="CryptoView API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = CoinGeckoClient()
indicadores = IndicadoresTecnicos()
estatistica = AnaliseEstatistica()
sinais = GeradorSinais()


def _df_to_records(df: pd.DataFrame) -> List[dict]:
    if df is None or df.empty:
        return []
    d = df.copy()
    d = d.reset_index()
    for col in d.columns:
        if np.issubdtype(d[col].dtype, np.datetime64):
            d[col] = d[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    d = d.where(pd.notnull(d), None)
    return d.to_dict(orient="records")


def _sanitize(obj):
    """Recursively replace NaN/Inf with None and convert numpy types to native."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/top")
def top(limit: int = 10):
    try:
        df = client.get_top_moedas(limit=limit)
        return jsonable_encoder({"count": len(df), "items": df.to_dict(orient="records")})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/history/{coin_id}")
def history(coin_id: str, days: int = 90):
    try:
        df = client.get_historico(coin_id, dias=days)
        return jsonable_encoder({"coin_id": coin_id, "days": days, "history": _df_to_records(df)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/indicators/{coin_id}")
def indicators(coin_id: str, days: int = 90):
    try:
        df = client.get_historico(coin_id, dias=days)
        df = indicadores.todos(df)
        return jsonable_encoder({"coin_id": coin_id, "days": days, "data": _df_to_records(df)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/analysis/{coin_id}")
def analysis(coin_id: str, days: int = 90, fg_days: int = 30):
    try:
        df = client.get_historico(coin_id, dias=days)
        df = indicadores.todos(df)
        stats = estatistica.estatisticas_descritivas(df)
        df_fg = client.get_fear_greed(dias=fg_days)
        fg_atual = int(df_fg["valor"].iloc[-1]) if not df_fg.empty else None
        resultado = sinais.analisar(df, fg_index=fg_atual)
        resp = {
            "coin_id": coin_id,
            "days": days,
            "stats": stats,
            "signal": resultado,
            "last_row": _df_to_records(df.tail(1))[0] if not df.empty else {},
        }
        resp = jsonable_encoder(resp)
        return _sanitize(resp)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/compare")
def compare(coins: str, days: int = 30):
    try:
        coin_ids = [c.strip() for c in coins.split(",") if c.strip()]
        dfs = {}
        for cid in coin_ids:
            df = client.get_historico(cid, dias=days)
            df = indicadores.todos(df)
            dfs[cid] = df

        perf = estatistica.desempenho_comparativo(dfs).to_dict(orient="index")
        corr = estatistica.correlacao(dfs).round(4).to_dict()
        return jsonable_encoder({"coins": coin_ids, "days": days, "performance": perf, "correlation": corr})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/fear_greed")
def fear_greed(days: int = 30):
    try:
        df = client.get_fear_greed(dias=days)
        return jsonable_encoder({"days": days, "data": _df_to_records(df)})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Leave default exception handling to FastAPI/Starlette.


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
