from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from typing import List, Optional

import os
import uuid
import threading
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from fastapi.encoders import jsonable_encoder
import math

# Desabilitar modo interativo do Matplotlib (evita tkinter errors em servidor)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()

from crypto_analise import (
    CoinGeckoClient,
    IndicadoresTecnicos,
    AnaliseEstatistica,
    GeradorSinais,
    exportar_relatorio_pdf,
    grafico_dashboard,
    grafico_fear_greed,
    grafico_comparativo,
    grafico_correlacao,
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

PDF_JOBS_DIR = "pdf_reports"
os.makedirs(PDF_JOBS_DIR, exist_ok=True)
pdf_jobs_lock = threading.Lock()
pdf_jobs = {}


def _report_output_path(job_id: str) -> str:
    return os.path.join(PDF_JOBS_DIR, f"relatorio_{job_id}.pdf")


def _register_pdf_job(coin_id: str, days: int, fg_days: int) -> dict:
    job_id = uuid.uuid4().hex
    now = datetime.now(timezone.utc).isoformat()
    info = {
        "job_id": job_id,
        "coin_id": coin_id,
        "days": days,
        "fg_days": fg_days,
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "pdf_path": _report_output_path(job_id),
        "error": None,
    }
    with pdf_jobs_lock:
        pdf_jobs[job_id] = info
    return info


def _get_pdf_job(job_id: str) -> Optional[dict]:
    with pdf_jobs_lock:
        job = pdf_jobs.get(job_id)
        return dict(job) if job else None


def _find_latest_job_by_coin(coin_id: str) -> Optional[dict]:
    with pdf_jobs_lock:
        jobs = [j for j in pdf_jobs.values() if j.get("coin_id") == coin_id]
        if not jobs:
            return None
        # escolher o mais recente pelo created_at
        jobs_sorted = sorted(jobs, key=lambda x: x.get("created_at", ""), reverse=True)
        return dict(jobs_sorted[0])


def _update_pdf_job(job_id: str, **kwargs):
    with pdf_jobs_lock:
        job = pdf_jobs.get(job_id)
        if not job:
            return
        for key, value in kwargs.items():
            if value is not None:
                job[key] = value
        job["updated_at"] = datetime.utcnow().isoformat() + "Z"


def _build_report_status(job_id: str, request: Request) -> dict:
    job = _get_pdf_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job de relatório não encontrado")

    return {
        "job_id": job["job_id"],
        "coin_id": job["coin_id"],
        "days": job["days"],
        "fg_days": job["fg_days"],
        "status": job["status"],
        "created_at": job["created_at"],
        "updated_at": job["updated_at"],
        "error": job["error"],
        "status_url": str(request.url_for("report_status", job_id=job_id)),
        "download_url": str(request.url_for("download_report", job_id=job_id)),
        "ready": job["status"] == "success",
    }


def _generate_pdf_report(job_id: str, coin_id: str, days: int, fg_days: int):
    _update_pdf_job(job_id, status="running")
    try:
        df = client.get_historico(coin_id, dias=days)
        df = indicadores.todos(df)
        stats = estatistica.estatisticas_descritivas(df)
        df_fg = client.get_fear_greed(dias=fg_days)
        fg_atual = int(df_fg["valor"].iloc[-1]) if not df_fg.empty else None
        resultado = sinais.analisar(df, fg_index=fg_atual)

        imagens = []
        img_dash = grafico_dashboard(df, coin_id.upper(), "BRL")
        if img_dash:
            imagens.append(img_dash)

        img_fg = grafico_fear_greed(df_fg)
        if img_fg:
            imagens.append(img_fg)

        moedas_comp = ["bitcoin", "ethereum", "solana"]
        simbolos_comp = ["BTC", "ETH", "SOL"]
        dfs_comp = {}
        for cid, simbolo in zip(moedas_comp, simbolos_comp):
            df_c = client.get_historico(cid, dias=30)
            df_c = indicadores.todos(df_c)
            dfs_comp[simbolo] = df_c

        img_comp = grafico_comparativo(dfs_comp, dias=30)
        if img_comp:
            imagens.append(img_comp)

        mat_corr = estatistica.correlacao(dfs_comp)
        img_corr = grafico_correlacao(mat_corr)
        if img_corr:
            imagens.append(img_corr)

        pdf_path = _report_output_path(job_id)
        output_path = exportar_relatorio_pdf(coin_id.upper(), resultado, stats, imagens, output_path=pdf_path)
        if not output_path or not os.path.exists(pdf_path):
            raise Exception("Falha ao gerar relatório em PDF")

        _update_pdf_job(job_id, status="success", pdf_path=pdf_path)
    except Exception as e:
        _update_pdf_job(job_id, status="failed", error=str(e))
        print(f"Erro na geração do relatório {job_id}: {e}")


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


@app.get("/price")
def price(coins: str = "bitcoin"):
    try:
        coin_ids = [c.strip() for c in coins.split(",") if c.strip()]
        data = client.get_preco_atual(coin_ids)
        return jsonable_encoder({"coins": coin_ids, "prices": _sanitize(data)})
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


@app.api_route("/report/{coin_id}", methods=["GET", "HEAD"]) 
def report(coin_id: str, days: int = 90, fg_days: int = 30,
           request: Request = None):
    """
    Endpoint de verificação/recuperação do relatório.
    - Se existir job de relatório bem-sucedido: retorna o PDF (200)
    - Se existir job pendente/executando: retorna 202
    - Se não existir job: retorna 404
    Suporta HEAD para checagens rápidas.
    """
    try:
        job = _find_latest_job_by_coin(coin_id)
        if not job:
            raise HTTPException(status_code=404, detail="Relatório não encontrado")

        if job["status"] == "success":
            pdf_path = job.get("pdf_path")
            if not pdf_path or not os.path.exists(pdf_path):
                raise HTTPException(status_code=500, detail="Arquivo PDF não encontrado")
            if request and request.method == "HEAD":
                return JSONResponse(status_code=status.HTTP_200_OK, content={
                    "job_id": job["job_id"],
                    "status": job["status"],
                })
            return FileResponse(pdf_path, media_type="application/pdf",
                                filename=os.path.basename(pdf_path))

        if job["status"] in ["pending", "running"]:
            return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={
                "job_id": job["job_id"],
                "status": job["status"],
                "status_url": str(request.url_for("report_status", job_id=job["job_id"])) if request else None,
            })

        # failed or other
        raise HTTPException(status_code=500, detail=f"Falha na geração do relatório: {job.get('error')}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-report/{coin_id}")
def generate_report(coin_id: str, days: int = 90, fg_days: int = 30,
                    background_tasks: BackgroundTasks = None,
                    request: Request = None):
    """
    Solicita a geração de um relatório PDF para `coin_id` de forma assíncrona.
    Retorna 202 Accepted com `job_id` e URLs para status/download.
    """
    try:
        job = _register_pdf_job(coin_id, days, fg_days)
        if background_tasks is not None:
            background_tasks.add_task(_generate_pdf_report,
                                      job["job_id"], coin_id, days, fg_days)

        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={
            "detail": "Relatório solicitado. Verifique o status.",
            "job_id": job["job_id"],
            "status_url": str(request.url_for("report_status", job_id=job["job_id"])) if request else None,
            "download_url": str(request.url_for("download_report", job_id=job["job_id"])) if request else None,
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/report/status/{job_id}", name="report_status")
def report_status(job_id: str, request: Request):
    status_payload = _build_report_status(job_id, request)
    return JSONResponse(status_code=status.HTTP_200_OK, content=status_payload)


@app.get("/report/download/{job_id}", name="download_report")
def download_report(job_id: str):
    job = _get_pdf_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job de relatório não encontrado")

    if job["status"] == "success":
        if not os.path.exists(job["pdf_path"]):
            raise HTTPException(status_code=500, detail="Arquivo PDF não encontrado")
        return FileResponse(job["pdf_path"], media_type="application/pdf",
                            filename=os.path.basename(job["pdf_path"]))

    if job["status"] in ["pending", "running"]:
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content={
            "job_id": job_id,
            "status": job["status"],
            "detail": "Relatório ainda está sendo gerado. Tente novamente em alguns segundos.",
        })

    raise HTTPException(status_code=500, detail=f"Falha na geração do relatório: {job['error']}")


@app.get("/chart/{coin_id}")
def chart(coin_id: str, type: str = "dashboard", days: int = 90):
    """
    Retorna gráfico PNG diretamente.
    Tipos disponíveis: dashboard, fear_greed, comparative, correlation
    """
    try:
        if type == "dashboard":
            df = client.get_historico(coin_id, dias=days)
            df = indicadores.todos(df)
            img_path = grafico_dashboard(df, coin_id.upper(), "BRL")

        elif type == "fear_greed":
            df_fg = client.get_fear_greed(dias=days)
            img_path = grafico_fear_greed(df_fg)

        elif type == "comparative":
            moedas_comp = ["bitcoin", "ethereum", "solana"]
            simbolos_comp = ["BTC", "ETH", "SOL"]
            dfs_comp = {}
            for cid, simbolo in zip(moedas_comp, simbolos_comp):
                df_c = client.get_historico(cid, dias=days)
                df_c = indicadores.todos(df_c)
                dfs_comp[simbolo] = df_c
            img_path = grafico_comparativo(dfs_comp, dias=days)

        elif type == "correlation":
            moedas_comp = ["bitcoin", "ethereum", "solana"]
            simbolos_comp = ["BTC", "ETH", "SOL"]
            dfs_comp = {}
            for cid, simbolo in zip(moedas_comp, simbolos_comp):
                df_c = client.get_historico(cid, dias=days)
                df_c = indicadores.todos(df_c)
                dfs_comp[simbolo] = df_c
            mat_corr = estatistica.correlacao(dfs_comp)
            img_path = grafico_correlacao(mat_corr)

        else:
            raise HTTPException(status_code=400, detail=f"Tipo de gráfico inválido: {type}")

        if not os.path.exists(img_path):
            raise Exception(f"Gráfico não foi gerado: {img_path}")

        return FileResponse(img_path, media_type="image/png",
                            filename=f"{type}_{coin_id}_{days}days.png")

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
    import  uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
