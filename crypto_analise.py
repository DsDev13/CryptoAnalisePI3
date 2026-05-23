"""
╔══════════════════════════════════════════════════════════════╗
║         CRYPTOVIEW — ANÁLISE DE CRIPTOMOEDAS                ║
║         Ciência de Dados | API CoinGecko + Alternative.me   ║
╠══════════════════════════════════════════════════════════════╣
║  Instale as dependências:                                    ║
║    pip install requests pandas numpy matplotlib reportlab    ║
║                                                              ║
║  Execute:                                                    ║
║    python crypto_analysis.py                                 ║
╚══════════════════════════════════════════════════════════════╝
"""

import os
import time
import math
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
from datetime import datetime
from typing import Optional


# ══════════════════════════════════════════════════════════════
# CONFIGURAÇÕES GERAIS
# ══════════════════════════════════════════════════════════════

BASE_URL     = "https://api.coingecko.com/api/v3"
FNG_URL      = "https://api.alternative.me/fng/"
MOEDA_REF    = "brl"          # moeda de referência (brl | usd | eur)
SIMBOLO_REF  = "R$"
DIAS_PADRAO  = 90             # período padrão de análise

# Paleta dark — mantém consistência visual em todos os gráficos
COR = {
    "fundo":    "#0D1117",
    "surface":  "#161B22",
    "borda":    "#21262D",
    "texto":    "#C9D1D9",
    "texto2":   "#8B949E",
    "azul":     "#58A6FF",
    "verde":    "#3FB950",
    "vermelho": "#F85149",
    "laranja":  "#F0883E",
    "roxo":     "#D2A8FF",
    "amarelo":  "#E3B341",
}

# Moedas disponíveis para análise
MOEDAS = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "BNB":  "binancecoin",
    "SOL":  "solana",
    "ADA":  "cardano",
    "XRP":  "ripple",
    "DOT":  "polkadot",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "MATIC":"matic-network",
}


# ══════════════════════════════════════════════════════════════
# 1. CLIENTE DA API
# ══════════════════════════════════════════════════════════════

class CoinGeckoClient:
    """
    Cliente para a API pública da CoinGecko.
    Sem necessidade de chave de API no plano gratuito.
    Limite: ~50 requisições/minuto.
    """

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "Accept": "application/json",
            "User-Agent": "CryptoView/1.0",
        })

    def _get(self, endpoint: str, params: dict = None) -> dict:
        """Requisição GET com retry automático em caso de rate limit."""
        url = f"{BASE_URL}/{endpoint}"
        for tentativa in range(3):
            try:
                r = self.session.get(url, params=params, timeout=15)
                if r.status_code == 429:
                    espera = 60 * (tentativa + 1)
                    print(f"  ⏳ Rate limit. Aguardando {espera}s...")
                    time.sleep(espera)
                    continue
                r.raise_for_status()
                return r.json()
            except requests.exceptions.Timeout:
                print(f"  ⚠ Timeout na tentativa {tentativa + 1}/3")
                time.sleep(5)
            except requests.exceptions.RequestException as e:
                raise Exception(f"Erro de conexão: {e}")
        raise Exception("Falha após 3 tentativas.")

    # ── Endpoints ──────────────────────────────────────────────

    def get_preco_atual(self, coin_ids: list, vs_currency: str = MOEDA_REF) -> dict:
        """Preço atual, variação 24h, volume e market cap de uma lista de moedas."""
        return self._get("simple/price", {
            "ids":              ",".join(coin_ids),
            "vs_currencies":    vs_currency,
            "include_24hr_change":  "true",
            "include_24hr_vol":     "true",
            "include_market_cap":   "true",
        })

    def get_historico(self, coin_id: str, dias: int = DIAS_PADRAO,
                      vs_currency: str = MOEDA_REF) -> pd.DataFrame:
        """
        Histórico diário de preço, volume e market cap.

        Retorna DataFrame indexado por data com colunas:
            preco | volume | market_cap
        """
        data = self._get(f"coins/{coin_id}/market_chart", {
            "vs_currency": vs_currency,
            "days":        dias,
            "interval":    "daily",
        })
        df = pd.DataFrame(data["prices"], columns=["ts", "preco"])
        df["volume"]     = [v[1] for v in data["total_volumes"]]
        df["market_cap"] = [m[1] for m in data["market_caps"]]
        df.index = pd.to_datetime(df["ts"], unit="ms")
        df.index.name = "data"
        return df.drop("ts", axis=1)

    def get_top_moedas(self, limit: int = 10,
                       vs_currency: str = MOEDA_REF) -> pd.DataFrame:
        """Top N moedas por capitalização de mercado."""
        data = self._get("coins/markets", {
            "vs_currency": vs_currency,
            "order":       "market_cap_desc",
            "per_page":    limit,
            "page":        1,
            "sparkline":   "false",
            "price_change_percentage": "7d",
        })
        df = pd.DataFrame(data)[[
            "id", "name", "symbol", "current_price",
            "price_change_percentage_24h", "price_change_percentage_7d_in_currency",
            "market_cap", "total_volume", "high_24h", "low_24h",
            "circulating_supply",
        ]]
        df.columns = [
            "coin_id", "nome", "simbolo", "preco",
            "variacao_24h", "variacao_7d",
            "market_cap", "volume_24h", "maxima_24h", "minima_24h",
            "supply_circulante",
        ]
        df["simbolo"] = df["simbolo"].str.upper()
        return df.reset_index(drop=True)

    def get_info_moeda(self, coin_id: str) -> dict:
        """Informações detalhadas de uma moeda (descrição, links, ATH, etc.)."""
        data = self._get(f"coins/{coin_id}", {
            "localization":   "false",
            "tickers":        "false",
            "market_data":    "true",
            "community_data": "false",
        })
        md = data.get("market_data", {})
        return {
            "nome":        data.get("name"),
            "simbolo":     data.get("symbol", "").upper(),
            "descricao":   data.get("description", {}).get("pt", "")
                           or data.get("description", {}).get("en", ""),
            "ath":         md.get("ath", {}).get(MOEDA_REF),
            "ath_data":    md.get("ath_date", {}).get(MOEDA_REF),
            "atl":         md.get("atl", {}).get(MOEDA_REF),
            "rank":        data.get("market_cap_rank"),
            "supply_total":md.get("total_supply"),
            "supply_max":  md.get("max_supply"),
        }

    def get_fear_greed(self, dias: int = 30) -> pd.DataFrame:
        """
        Fear & Greed Index histórico (Alternative.me).
        0 = medo extremo | 100 = ganância extrema
        """
        try:
            r = requests.get(f"{FNG_URL}?limit={dias}", timeout=10)
            data = r.json()["data"]
            df = pd.DataFrame(data)[["timestamp", "value", "value_classification"]]
            df.columns = ["timestamp", "valor", "classificacao"]
            df["valor"] = df["valor"].astype(int)
            df.index = pd.to_datetime(df["timestamp"].astype(int), unit="s")
            df.index.name = "data"
            return df.drop("timestamp", axis=1).sort_index()
        except Exception:
            return pd.DataFrame(columns=["valor", "classificacao"])


# ══════════════════════════════════════════════════════════════
# 2. INDICADORES TÉCNICOS
# ══════════════════════════════════════════════════════════════

class IndicadoresTecnicos:
    """
    Calcula indicadores de análise técnica sobre um DataFrame de preços.
    Todos os métodos são estáticos e retornam o DataFrame com novas colunas.
    """

    @staticmethod
    def sma(df: pd.DataFrame, periodo: int, col: str = "preco") -> pd.DataFrame:
        """Média Móvel Simples — suaviza ruído de curto prazo."""
        df[f"sma_{periodo}"] = df[col].rolling(periodo).mean()
        return df

    @staticmethod
    def ema(df: pd.DataFrame, periodo: int, col: str = "preco") -> pd.DataFrame:
        """Média Móvel Exponencial — dá mais peso aos preços recentes."""
        df[f"ema_{periodo}"] = df[col].ewm(span=periodo, adjust=False).mean()
        return df

    @staticmethod
    def rsi(df: pd.DataFrame, periodo: int = 14, col: str = "preco") -> pd.DataFrame:
        """
        RSI — Índice de Força Relativa (0–100).
        < 30 = sobrevendido (possível compra)
        > 70 = sobrecomprado (possível venda)
        """
        delta = df[col].diff()
        ganho = delta.clip(lower=0).ewm(alpha=1 / periodo, adjust=False).mean()
        perda = (-delta.clip(upper=0)).ewm(alpha=1 / periodo, adjust=False).mean()
        rs = ganho / perda.replace(0, np.nan)
        df["rsi"] = 100 - (100 / (1 + rs))
        return df

    @staticmethod
    def macd(df: pd.DataFrame, rapido: int = 12, lento: int = 26,
             sinal: int = 9, col: str = "preco") -> pd.DataFrame:
        """
        MACD — Convergência/Divergência de Médias Móveis.
        Cruzamento MACD acima da linha de sinal = tendência de alta.
        Cruzamento abaixo = tendência de baixa.
        """
        ema_r = df[col].ewm(span=rapido, adjust=False).mean()
        ema_l = df[col].ewm(span=lento,  adjust=False).mean()
        df["macd_linha"]     = ema_r - ema_l
        df["macd_sinal"]     = df["macd_linha"].ewm(span=sinal, adjust=False).mean()
        df["macd_histograma"]= df["macd_linha"] - df["macd_sinal"]
        return df

    @staticmethod
    def bollinger(df: pd.DataFrame, periodo: int = 20,
                  desvios: float = 2.0, col: str = "preco") -> pd.DataFrame:
        """
        Bandas de Bollinger.
        Preço na banda inferior + RSI baixo = zona de compra potencial.
        Preço na banda superior + RSI alto  = zona de venda potencial.
        Largura crescente = aumento de volatilidade.
        """
        media = df[col].rolling(periodo).mean()
        std   = df[col].rolling(periodo).std()
        df["boll_medio"]    = media
        df["boll_superior"] = media + desvios * std
        df["boll_inferior"] = media - desvios * std
        df["boll_largura"]  = (df["boll_superior"] - df["boll_inferior"]) / media
        df["boll_posicao"]  = (df[col] - df["boll_inferior"]) / (
            df["boll_superior"] - df["boll_inferior"]
        )
        return df

    @staticmethod
    def atr(df: pd.DataFrame, periodo: int = 14) -> pd.DataFrame:
        """
        ATR — Average True Range.
        Mede a volatilidade média do período.
        Quanto maior o ATR, mais volátil está o ativo.
        """
        high  = df["preco"].rolling(2).max()
        low   = df["preco"].rolling(2).min()
        close = df["preco"].shift(1)
        tr = pd.concat([high - low,
                         (high - close).abs(),
                         (low  - close).abs()], axis=1).max(axis=1)
        df["atr"] = tr.rolling(periodo).mean()
        return df

    @staticmethod
    def obv(df: pd.DataFrame) -> pd.DataFrame:
        """
        OBV — On-Balance Volume.
        Relaciona volume com direção do preço.
        OBV subindo com preço = confirmação de alta.
        OBV divergindo do preço = possível reversão.
        """
        direcao = np.sign(df["preco"].diff()).fillna(0)
        df["obv"] = (direcao * df["volume"]).cumsum()
        return df

    @staticmethod
    def retorno_log(df: pd.DataFrame, col: str = "preco") -> pd.DataFrame:
        """Retorno logarítmico diário — padrão em finanças quantitativas."""
        df["retorno_log"] = np.log(df[col] / df[col].shift(1))
        return df

    @staticmethod
    def volatilidade_anualizada(df: pd.DataFrame,
                                 janela: int = 30) -> pd.DataFrame:
        """Volatilidade histórica anualizada (desvio padrão dos retornos × √252)."""
        if "retorno_log" not in df.columns:
            df = IndicadoresTecnicos.retorno_log(df)
        df["volatilidade"] = df["retorno_log"].rolling(janela).std() * np.sqrt(252)
        return df

    @staticmethod
    def todos(df: pd.DataFrame) -> pd.DataFrame:
        """Aplica todos os indicadores de uma vez."""
        df = IndicadoresTecnicos.sma(df, 20)
        df = IndicadoresTecnicos.sma(df, 50)
        df = IndicadoresTecnicos.ema(df, 12)
        df = IndicadoresTecnicos.ema(df, 26)
        df = IndicadoresTecnicos.rsi(df)
        df = IndicadoresTecnicos.macd(df)
        df = IndicadoresTecnicos.bollinger(df)
        df = IndicadoresTecnicos.atr(df)
        df = IndicadoresTecnicos.obv(df)
        df = IndicadoresTecnicos.retorno_log(df)
        df = IndicadoresTecnicos.volatilidade_anualizada(df)
        return df


# ══════════════════════════════════════════════════════════════
# 3. ANÁLISE ESTATÍSTICA
# ══════════════════════════════════════════════════════════════

class AnaliseEstatistica:
    """
    Análises quantitativas sobre séries de preço.
    Útil para a parte de ciência de dados do projeto.
    """

    @staticmethod
    def estatisticas_descritivas(df: pd.DataFrame) -> dict:
        """Resumo estatístico completo da série de preços."""
        p = df["preco"]
        retornos = df.get("retorno_log", p.pct_change())
        return {
            "preco_atual":      round(p.iloc[-1], 2),
            "preco_minimo":     round(p.min(), 2),
            "preco_maximo":     round(p.max(), 2),
            "preco_medio":      round(p.mean(), 2),
            "desvio_padrao":    round(p.std(), 2),
            "mediana":          round(p.median(), 2),
            "variacao_periodo": round(((p.iloc[-1] / p.iloc[0]) - 1) * 100, 2),
            "retorno_medio_diario": round(retornos.mean() * 100, 4),
            "volatilidade_diaria":  round(retornos.std() * 100, 4),
            "volatilidade_anual":   round(retornos.std() * np.sqrt(252) * 100, 2),
            "sharpe_simples":   round(
                retornos.mean() / retornos.std() * np.sqrt(252), 2
            ) if retornos.std() != 0 else 0,
            "max_drawdown":     round(AnaliseEstatistica._max_drawdown(p) * 100, 2),
            "assimetria":       round(float(retornos.skew()), 4),
            "curtose":          round(float(retornos.kurtosis()), 4),
        }

    @staticmethod
    def _max_drawdown(serie: pd.Series) -> float:
        """Maior queda percentual do pico ao vale no período."""
        pico_acumulado = serie.cummax()
        drawdown = (serie - pico_acumulado) / pico_acumulado
        return float(drawdown.min())

    @staticmethod
    def correlacao(dfs: dict) -> pd.DataFrame:
        """
        Matriz de correlação entre múltiplas moedas.
        dfs: {'BTC': df_btc, 'ETH': df_eth, ...}
        """
        retornos = {}
        for simbolo, df in dfs.items():
            if "retorno_log" in df.columns:
                retornos[simbolo] = df["retorno_log"]
            else:
                retornos[simbolo] = np.log(df["preco"] / df["preco"].shift(1))
        return pd.DataFrame(retornos).corr().round(4)

    @staticmethod
    def detectar_anomalias(df: pd.DataFrame,
                            limiar: float = 2.5) -> pd.DataFrame:
        """
        Detecta dias com variação de preço anormalmente alta.
        Usa z-score: valor > limiar desvios padrão = anomalia.
        """
        if "retorno_log" not in df.columns:
            df = IndicadoresTecnicos.retorno_log(df)
        ret = df["retorno_log"]
        zscore = (ret - ret.mean()) / ret.std()
        mask = zscore.abs() > limiar
        anomalias = df.loc[mask.fillna(False)].copy()
        anomalias["zscore"] = zscore[mask].round(3)
        anomalias["variacao"] = (ret[mask] * 100).round(2)
        return anomalias[["preco", "variacao", "zscore"]].sort_values(
            "zscore", key=abs, ascending=False
        )

    @staticmethod
    def desempenho_comparativo(dfs: dict) -> pd.DataFrame:
        """
        Compara o desempenho percentual de múltiplas moedas.
        Normaliza todas para base 100 no início do período.
        """
        resultado = {}
        for simbolo, df in dfs.items():
            base = df["preco"].iloc[0]
            resultado[simbolo] = {
                "variacao_%":         round(((df["preco"].iloc[-1] / base) - 1) * 100, 2),
                "preco_inicial":      round(base, 2),
                "preco_final":        round(df["preco"].iloc[-1], 2),
                "volatilidade_anual": round(
                    np.log(df["preco"] / df["preco"].shift(1)).std() * np.sqrt(252) * 100, 2
                ),
                "max_drawdown_%":     round(
                    AnaliseEstatistica._max_drawdown(df["preco"]) * 100, 2
                ),
            }
        return pd.DataFrame(resultado).T


# ══════════════════════════════════════════════════════════════
# 4. GERADOR DE SINAIS
# ══════════════════════════════════════════════════════════════

class GeradorSinais:
    """
    Combina indicadores técnicos para produzir sinais de compra/venda.

    AVISO: Estes sinais são educativos e não constituem
    recomendação financeira. O mercado de criptomoedas é
    altamente volátil e imprevisível.
    """

    @staticmethod
    def analisar(df: pd.DataFrame, fg_index: Optional[int] = None) -> dict:
        """
        Analisa o último ponto do DataFrame e retorna um relatório completo.

        Pontuação: -8 (forte venda) a +8 (forte compra)

        Parâmetros:
            df        — DataFrame com indicadores já calculados
            fg_index  — Fear & Greed Index atual (0–100), opcional
        """
        ultimo = df.dropna(subset=["rsi", "macd_linha"]).iloc[-1]
        anteriores = df.dropna(subset=["rsi", "macd_linha"]).iloc[-5:]
        pontuacao = 0
        detalhes = []

        # ── RSI ────────────────────────────────────────────────
        rsi = ultimo.get("rsi")
        if rsi is not None:
            if rsi < 25:
                detalhes.append(("RSI", "FORTE COMPRA", f"RSI={rsi:.1f} — sobrevendido extremo"))
                pontuacao += 2
            elif rsi < 35:
                detalhes.append(("RSI", "COMPRA", f"RSI={rsi:.1f} — sobrevendido (<35)"))
                pontuacao += 1
            elif rsi > 75:
                detalhes.append(("RSI", "FORTE VENDA", f"RSI={rsi:.1f} — sobrecomprado extremo"))
                pontuacao -= 2
            elif rsi > 65:
                detalhes.append(("RSI", "VENDA", f"RSI={rsi:.1f} — sobrecomprado (>65)"))
                pontuacao -= 1
            else:
                detalhes.append(("RSI", "NEUTRO", f"RSI={rsi:.1f} — zona neutra (35–65)"))

        # ── MACD ───────────────────────────────────────────────
        if "macd_histograma" in df.columns and len(anteriores) >= 2:
            hist_atual  = anteriores["macd_histograma"].iloc[-1]
            hist_ant    = anteriores["macd_histograma"].iloc[-2]
            macd_linha  = anteriores["macd_linha"].iloc[-1]

            cruzou_alta  = hist_atual > 0 and hist_ant <= 0
            cruzou_baixa = hist_atual < 0 and hist_ant >= 0

            if cruzou_alta:
                detalhes.append(("MACD", "FORTE COMPRA", "Cruzamento altista — histograma virou positivo"))
                pontuacao += 2
            elif cruzou_baixa:
                detalhes.append(("MACD", "FORTE VENDA", "Cruzamento baixista — histograma virou negativo"))
                pontuacao -= 2
            elif hist_atual > 0 and macd_linha > 0:
                detalhes.append(("MACD", "COMPRA", f"Histograma positivo e crescendo ({hist_atual:+.2f})"))
                pontuacao += 1
            elif hist_atual < 0 and macd_linha < 0:
                detalhes.append(("MACD", "VENDA", f"Histograma negativo ({hist_atual:+.2f})"))
                pontuacao -= 1
            else:
                detalhes.append(("MACD", "NEUTRO", f"Histograma: {hist_atual:+.2f}"))

        # ── Médias Móveis ──────────────────────────────────────
        if "sma_20" in df.columns and "sma_50" in df.columns:
            preco = ultimo["preco"]
            s20   = ultimo["sma_20"]
            s50   = ultimo["sma_50"]

            if preco > s20 > s50:
                detalhes.append(("Médias Móveis", "COMPRA",
                                 f"Preço > SMA20 > SMA50 — tendência de alta"))
                pontuacao += 1
            elif preco < s20 < s50:
                detalhes.append(("Médias Móveis", "VENDA",
                                 f"Preço < SMA20 < SMA50 — tendência de baixa"))
                pontuacao -= 1
            elif s20 > s50:
                detalhes.append(("Médias Móveis", "COMPRA FRACA",
                                 f"SMA20 > SMA50 mas preço abaixo da SMA20"))
                pontuacao += 0
            else:
                detalhes.append(("Médias Móveis", "NEUTRO",
                                 f"Sem tendência clara entre as médias"))

        # ── Bollinger Bands ────────────────────────────────────
        if "boll_posicao" in df.columns:
            pos = ultimo.get("boll_posicao", 0.5)
            largura = ultimo.get("boll_largura", 0)

            if pos < 0.1:
                detalhes.append(("Bollinger", "FORTE COMPRA",
                                 f"Preço abaixo da banda inferior (posição: {pos:.0%})"))
                pontuacao += 2
            elif pos < 0.25:
                detalhes.append(("Bollinger", "COMPRA",
                                 f"Preço próximo à banda inferior ({pos:.0%})"))
                pontuacao += 1
            elif pos > 0.9:
                detalhes.append(("Bollinger", "FORTE VENDA",
                                 f"Preço acima da banda superior ({pos:.0%})"))
                pontuacao -= 2
            elif pos > 0.75:
                detalhes.append(("Bollinger", "VENDA",
                                 f"Preço próximo à banda superior ({pos:.0%})"))
                pontuacao -= 1
            else:
                detalhes.append(("Bollinger", "NEUTRO",
                                 f"Preço no meio das bandas ({pos:.0%}) | largura: {largura:.2%}"))

        # ── Fear & Greed ───────────────────────────────────────
        if fg_index is not None:
            if fg_index < 20:
                detalhes.append(("Fear & Greed", "COMPRA",
                                 f"Índice={fg_index} — medo extremo (historicamente bom p/ compra)"))
                pontuacao += 1
            elif fg_index > 80:
                detalhes.append(("Fear & Greed", "VENDA",
                                 f"Índice={fg_index} — ganância extrema (cautela)"))
                pontuacao -= 1
            else:
                detalhes.append(("Fear & Greed", "NEUTRO",
                                 f"Índice={fg_index} — sentimento moderado"))

        # ── Classificação final ────────────────────────────────
        if pontuacao >= 6:
            sinal = "FORTE COMPRA"
        elif pontuacao >= 3:
            sinal = "COMPRA"
        elif pontuacao <= -6:
            sinal = "FORTE VENDA"
        elif pontuacao <= -3:
            sinal = "VENDA"
        else:
            sinal = "NEUTRO"

        return {
            "sinal":       sinal,
            "pontuacao":   pontuacao,
            "maximo":      8,
            "detalhes":    detalhes,
            "preco_atual": round(float(ultimo["preco"]), 2),
            "rsi_atual":   round(float(rsi), 1) if rsi is not None else None,
            "data":        df.index[-1].strftime("%d/%m/%Y"),
        }


# ══════════════════════════════════════════════════════════════
# 5. VISUALIZAÇÕES
# ══════════════════════════════════════════════════════════════

def _aplicar_estilo(ax, cor_fundo=COR["surface"]):
    """Aplica o estilo dark padrão a um Axes."""
    ax.set_facecolor(cor_fundo)
    ax.tick_params(colors=COR["texto"], labelsize=8)
    ax.yaxis.grid(True, color=COR["borda"], linewidth=0.4, alpha=0.8)
    ax.xaxis.grid(True, color=COR["borda"], linewidth=0.2, alpha=0.4)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(COR["borda"])


def grafico_dashboard(df: pd.DataFrame, simbolo: str = "BTC",
                       moeda: str = "BRL", salvar: bool = True) -> str:
    """
    Dashboard completo com 5 painéis:
      1. Preço + SMA + Bollinger Bands
      2. Volume colorido por direção
      3. RSI com zonas de sobrecompra/venda
      4. MACD com histograma
      5. Volatilidade histórica anualizada
    """
    fig = plt.figure(figsize=(15, 18), facecolor=COR["fundo"])
    gs  = gridspec.GridSpec(
        5, 1, figure=fig,
        height_ratios=[3, 1, 1.2, 1.2, 1],
        hspace=0.04,
    )
    axes = [fig.add_subplot(gs[i]) for i in range(5)]
    for ax in axes:
        _aplicar_estilo(ax)

    titulo = (f"Dashboard Técnico — {simbolo}/{moeda}  |  "
              f"{df.index[0].strftime('%d/%m/%Y')} → "
              f"{df.index[-1].strftime('%d/%m/%Y')}")
    fig.suptitle(titulo, color=COR["texto"], fontsize=13, fontweight="bold", y=0.99)

    # ── Painel 1: Preço ──────────────────────────────────────
    ax1 = axes[0]
    ax1.plot(df.index, df["preco"], color=COR["azul"], lw=1.8,
             label="Preço", zorder=5)

    if "sma_20" in df.columns:
        ax1.plot(df.index, df["sma_20"], color=COR["laranja"],
                 lw=1, ls="--", alpha=0.85, label="SMA 20")
    if "sma_50" in df.columns:
        ax1.plot(df.index, df["sma_50"], color=COR["roxo"],
                 lw=1, ls="--", alpha=0.85, label="SMA 50")
    if "boll_superior" in df.columns:
        ax1.fill_between(df.index, df["boll_inferior"], df["boll_superior"],
                         alpha=0.07, color=COR["azul"])
        ax1.plot(df.index, df["boll_superior"], color=COR["azul"], lw=0.5, alpha=0.4)
        ax1.plot(df.index, df["boll_inferior"], color=COR["azul"], lw=0.5, alpha=0.4,
                 label="Bollinger")

    ax1.set_ylabel(f"Preço ({moeda})", color=COR["texto2"], fontsize=9)
    ax1.legend(loc="upper left", fontsize=8, facecolor=COR["borda"],
               edgecolor=COR["borda"], labelcolor=COR["texto"])
    ax1.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"R${x:,.0f}" if moeda == "BRL" else f"${x:,.0f}")
    )

    # ── Painel 2: Volume ─────────────────────────────────────
    ax2 = axes[1]
    cores_vol = [
        COR["verde"] if df["preco"].iloc[i] >= df["preco"].iloc[i - 1]
        else COR["vermelho"]
        for i in range(len(df))
    ]
    ax2.bar(df.index, df["volume"], color=cores_vol, alpha=0.65, width=0.8)
    ax2.set_ylabel("Volume", color=COR["texto2"], fontsize=9)
    ax2.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x / 1e9:.1f}B")
    )

    # ── Painel 3: RSI ─────────────────────────────────────────
    ax3 = axes[2]
    if "rsi" in df.columns:
        ax3.plot(df.index, df["rsi"], color=COR["laranja"], lw=1.3, label="RSI(14)")
        ax3.axhline(70, color=COR["vermelho"], lw=0.8, ls="--", alpha=0.7)
        ax3.axhline(30, color=COR["verde"],    lw=0.8, ls="--", alpha=0.7)
        ax3.fill_between(df.index, df["rsi"], 70, where=df["rsi"] >= 70,
                         alpha=0.12, color=COR["vermelho"])
        ax3.fill_between(df.index, df["rsi"], 30, where=df["rsi"] <= 30,
                         alpha=0.12, color=COR["verde"])
        ax3.set_ylim(0, 100)
        ax3.set_ylabel("RSI", color=COR["texto2"], fontsize=9)
        ax3.text(df.index[-1], 72, "Sobrecomprado", color=COR["vermelho"],
                 fontsize=7, va="bottom", ha="right")
        ax3.text(df.index[-1], 28, "Sobrevendido",  color=COR["verde"],
                 fontsize=7, va="top",    ha="right")

    # ── Painel 4: MACD ────────────────────────────────────────
    ax4 = axes[3]
    if "macd_linha" in df.columns:
        ax4.plot(df.index, df["macd_linha"],  color=COR["azul"],    lw=1.3, label="MACD")
        ax4.plot(df.index, df["macd_sinal"],  color=COR["laranja"], lw=1,
                 ls="--", label="Sinal")
        cores_hist = [
            COR["verde"] if v >= 0 else COR["vermelho"]
            for v in df["macd_histograma"]
        ]
        ax4.bar(df.index, df["macd_histograma"], color=cores_hist, alpha=0.5, width=0.8)
        ax4.axhline(0, color=COR["borda"], lw=0.5)
        ax4.set_ylabel("MACD", color=COR["texto2"], fontsize=9)
        ax4.legend(loc="upper left", fontsize=8, facecolor=COR["borda"],
                   edgecolor=COR["borda"], labelcolor=COR["texto"])

    # ── Painel 5: Volatilidade ────────────────────────────────
    ax5 = axes[4]
    if "volatilidade" in df.columns:
        vol = df["volatilidade"].dropna() * 100
        ax5.plot(df.index, df["volatilidade"].reindex(df.index) * 100,
                 color=COR["amarelo"], lw=1.2, label="Volatilidade anual (%)")
        ax5.fill_between(df.index,
                         df["volatilidade"].reindex(df.index) * 100, 0,
                         alpha=0.1, color=COR["amarelo"])
        ax5.set_ylabel("Vol. %", color=COR["texto2"], fontsize=9)
        ax5.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    # ── Eixo X: apenas no último painel ──────────────────────
    for ax in axes[:-1]:
        ax.set_xticklabels([])
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=30, color=COR["texto"])

    plt.tight_layout(rect=[0, 0, 1, 0.985])

    nome = f"dashboard_{simbolo.lower()}_{moeda.lower()}.png"
    if salvar:
        plt.savefig(nome, dpi=150, bbox_inches="tight", facecolor=COR["fundo"])
        print(f"  💾 Salvo: {nome}")
    plt.show()
    return nome


def grafico_comparativo(dfs: dict, dias: int = 30,
                         moeda: str = "BRL", salvar: bool = True) -> str:
    """
    Gráfico comparativo de desempenho normalizado (base 100).
    dfs: {'BTC': df_btc, 'ETH': df_eth, ...}
    """
    cores = [COR["azul"], COR["verde"], COR["laranja"],
             COR["roxo"], COR["vermelho"], COR["amarelo"]]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9),
                                    facecolor=COR["fundo"],
                                    gridspec_kw={"height_ratios": [2, 1]})
    _aplicar_estilo(ax1)
    _aplicar_estilo(ax2)
    fig.suptitle(f"Desempenho Comparativo — Últimos {dias} Dias (base 100)",
                 color=COR["texto"], fontsize=12, fontweight="bold")

    for i, (simbolo, df) in enumerate(dfs.items()):
        cor = cores[i % len(cores)]
        norm = (df["preco"] / df["preco"].iloc[0]) * 100
        ax1.plot(df.index, norm, color=cor, lw=1.8, label=simbolo)

        if "retorno_log" in df.columns:
            vol = df["retorno_log"].rolling(7).std() * np.sqrt(252) * 100
            ax2.plot(df.index, vol, color=cor, lw=1.2, alpha=0.8, label=f"{simbolo} vol.")

    ax1.axhline(100, color=COR["borda"], lw=0.8, ls="--")
    ax1.set_ylabel("Performance (%)", color=COR["texto2"], fontsize=10)
    ax1.legend(facecolor=COR["borda"], edgecolor=COR["borda"],
               labelcolor=COR["texto"], fontsize=10)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    ax2.set_ylabel("Volatilidade 7d (%)", color=COR["texto2"], fontsize=9)
    ax2.legend(facecolor=COR["borda"], edgecolor=COR["borda"],
               labelcolor=COR["texto"], fontsize=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))

    plt.tight_layout()
    nome = f"comparativo_{'_'.join(dfs.keys()).lower()}.png"
    if salvar:
        plt.savefig(nome, dpi=150, bbox_inches="tight", facecolor=COR["fundo"])
        print(f"  💾 Salvo: {nome}")
    plt.show()
    return nome


def grafico_correlacao(matriz: pd.DataFrame, salvar: bool = True) -> str:
    """Heatmap da matriz de correlação entre moedas."""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor=COR["fundo"])
    _aplicar_estilo(ax)

    n = len(matriz)
    im = ax.imshow(matriz.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(matriz.columns, color=COR["texto"], fontsize=10)
    ax.set_yticklabels(matriz.index,   color=COR["texto"], fontsize=10)

    for i in range(n):
        for j in range(n):
            val = matriz.iloc[i, j]
            cor_txt = "black" if 0.3 < val < 0.7 else "white"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=9, color=cor_txt, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlação de Retornos entre Criptomoedas",
                 color=COR["texto"], fontsize=12, pad=12)
    plt.tight_layout()

    nome = "correlacao.png"
    if salvar:
        plt.savefig(nome, dpi=150, bbox_inches="tight", facecolor=COR["fundo"])
        print(f"  💾 Salvo: {nome}")
    plt.show()
    return nome


def grafico_fear_greed(df_fg: pd.DataFrame, salvar: bool = True) -> str:
    """Gráfico histórico do Fear & Greed Index."""
    if df_fg.empty:
        print("  ⚠ Dados do Fear & Greed não disponíveis.")
        return ""

    fig, ax = plt.subplots(figsize=(12, 4), facecolor=COR["fundo"])
    _aplicar_estilo(ax)

    cores_fg = df_fg["valor"].apply(
        lambda v: COR["vermelho"] if v < 25
        else COR["laranja"] if v < 50
        else COR["verde"] if v < 75
        else COR["amarelo"]
    )
    ax.bar(df_fg.index, df_fg["valor"], color=cores_fg, alpha=0.8, width=0.8)
    ax.axhline(50, color=COR["borda"], lw=0.8, ls="--")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Fear & Greed Index", color=COR["texto2"])
    ax.set_title("Fear & Greed Index — Histórico 30 dias",
                 color=COR["texto"], fontsize=11)

    for zona, val, cor in [("Medo extremo", 12, COR["vermelho"]),
                             ("Ganância extrema", 88, COR["verde"])]:
        ax.text(df_fg.index[-1], val, zona, color=cor,
                fontsize=8, ha="right", va="center")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    plt.tight_layout()

    nome = "fear_greed.png"
    if salvar:
        plt.savefig(nome, dpi=150, bbox_inches="tight", facecolor=COR["fundo"])
        print(f"  💾 Salvo: {nome}")
    plt.show()
    return nome


# ══════════════════════════════════════════════════════════════
# 6. RELATÓRIOS
# ══════════════════════════════════════════════════════════════

def _sep(char: str = "═", n: int = 62) -> str:
    return char * n


def imprimir_cabecalho():
    print(f"\n{_sep()}")
    print("  CRYPTOVIEW — Análise de Criptomoedas")
    print(f"  Gerado em: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    print(_sep())


def imprimir_top_moedas(df: pd.DataFrame):
    """Tabela formatada com as top moedas no terminal."""
    print(f"\n{_sep()}")
    print("  TOP CRIPTOMOEDAS — Market Cap")
    print(_sep())
    print(f"  {'#':<4} {'Moeda':<16} {'Preço':>14} {'24h':>8} {'7d':>8} {'Mkt Cap':>14}")
    print(_sep("─"))
    for i, row in df.iterrows():
        v24  = row.get("variacao_24h", 0) or 0
        v7   = row.get("variacao_7d", 0) or 0
        s24  = "▲" if v24 >= 0 else "▼"
        s7   = "▲" if v7  >= 0 else "▼"
        mc   = row["market_cap"]
        mc_s = f"{mc/1e12:.2f}T" if mc >= 1e12 else f"{mc/1e9:.1f}B"
        print(
            f"  {i+1:<4} {row['nome']:<16} "
            f"R${row['preco']:>12,.2f} "
            f" {s24}{abs(v24):>5.1f}%"
            f" {s7}{abs(v7):>5.1f}%"
            f"  R${mc_s:>8}"
        )
    print(_sep())


def imprimir_analise(simbolo: str, resultado: dict, estatisticas: dict):
    """Relatório detalhado de análise técnica no terminal."""
    print(f"\n{_sep()}")
    print(f"  ANÁLISE TÉCNICA — {simbolo}")
    print(_sep())
    print(f"  Data:           {resultado['data']}")
    print(f"  Preço atual:    R$ {resultado['preco_atual']:>12,.2f}")
    if resultado["rsi_atual"]:
        print(f"  RSI atual:      {resultado['rsi_atual']:.1f}")
    print(f"  Pontuação:      {resultado['pontuacao']:+d} / {resultado['maximo']}")

    emoji = {
        "FORTE COMPRA": "🟢", "COMPRA": "🟡",
        "NEUTRO": "⚪",
        "VENDA": "🟠", "FORTE VENDA": "🔴",
    }.get(resultado["sinal"], "⚪")
    print(f"\n  Sinal geral:    {emoji}  {resultado['sinal']}")

    print(f"\n{_sep('─')}")
    print("  INDICADORES")
    print(_sep("─"))
    for ind, sinal, desc in resultado["detalhes"]:
        icone = {"COMPRA": "⬆", "FORTE COMPRA": "⬆⬆",
                 "VENDA": "⬇", "FORTE VENDA": "⬇⬇",
                 "NEUTRO": "➡"}.get(sinal, "➡")
        print(f"  {icone} {ind:<18} {sinal:<16} {desc}")

    print(f"\n{_sep('─')}")
    print("  ESTATÍSTICAS DO PERÍODO")
    print(_sep("─"))
    itens = [
        ("Variação no período",   f"{estatisticas['variacao_periodo']:+.2f}%"),
        ("Preço mínimo",          f"R$ {estatisticas['preco_minimo']:,.2f}"),
        ("Preço máximo",          f"R$ {estatisticas['preco_maximo']:,.2f}"),
        ("Volatilidade anual",    f"{estatisticas['volatilidade_anual']:.2f}%"),
        ("Max. Drawdown",         f"{estatisticas['max_drawdown']:+.2f}%"),
        ("Sharpe (simplificado)", f"{estatisticas['sharpe_simples']:.2f}"),
        ("Retorno médio diário",  f"{estatisticas['retorno_medio_diario']:+.4f}%"),
    ]
    for label, valor in itens:
        print(f"  {label:<28} {valor}")

    print(f"\n{_sep()}")
    print("  ⚠  Análise educativa. Não é recomendação financeira.")
    print(_sep())


def imprimir_anomalias(simbolo: str, df_anomalias: pd.DataFrame):
    """Exibe dias com variações anormais detectadas."""
    if df_anomalias.empty:
        print(f"\n  ✅ Nenhuma anomalia detectada para {simbolo} no período.")
        return
    print(f"\n{_sep()}")
    print(f"  ANOMALIAS DETECTADAS — {simbolo} (z-score > 2.5)")
    print(_sep())
    print(f"  {'Data':<14} {'Preço':>14} {'Variação':>10} {'Z-score':>9}")
    print(_sep("─"))
    for data, row in df_anomalias.iterrows():
        seta = "▲" if row["variacao"] > 0 else "▼"
        print(
            f"  {data.strftime('%d/%m/%Y'):<14}"
            f"  R${row['preco']:>12,.2f}"
            f"  {seta} {abs(row['variacao']):>6.2f}%"
            f"  {row['zscore']:>+8.2f}"
        )
    print(_sep())


def imprimir_comparativo(df_comp: pd.DataFrame):
    """Tabela de desempenho comparativo entre moedas."""
    print(f"\n{_sep()}")
    print("  COMPARATIVO DE DESEMPENHO")
    print(_sep())
    print(f"  {'Moeda':<8} {'Variação':>10} {'Vol. Anual':>12} {'Max Drawdown':>14}")
    print(_sep("─"))
    for simbolo, row in df_comp.iterrows():
        s = "▲" if row["variacao_%"] >= 0 else "▼"
        print(
            f"  {simbolo:<8}"
            f"  {s} {abs(row['variacao_%']):>7.2f}%"
            f"   {row['volatilidade_anual']:>8.2f}%"
            f"    {row['max_drawdown_%']:>+8.2f}%"
        )
    print(_sep())


def exportar_csv(df: pd.DataFrame, simbolo: str) -> str:
    """Exporta o DataFrame com todos os indicadores para CSV."""
    nome = f"historico_{simbolo.lower()}.csv"
    df.to_csv(nome, float_format="%.4f", date_format="%Y-%m-%d")
    print(f"  💾 CSV exportado: {nome}")
    return nome


def exportar_relatorio_pdf(
    simbolo: str,
    resultado: dict,
    estatisticas: dict,
    imagens: list,
    output_path: Optional[str] = None,
) -> str:
    """
    Gera relatório em PDF com análise completa.
    Requer: pip install reportlab
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.lib import colors
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer,
            Table, TableStyle, Image as RLImage,
        )
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
    except ImportError:
        print("  ⚠  reportlab não instalado. Execute: pip install reportlab")
        return ""

    nome = output_path or f"relatorio_{simbolo.lower()}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
    if output_path:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
    doc  = SimpleDocTemplate(nome, pagesize=A4,
                              topMargin=2*cm, bottomMargin=2*cm,
                              leftMargin=2*cm, rightMargin=2*cm)
    styles = getSampleStyleSheet()

    # Estilos customizados
    titulo_style = ParagraphStyle(
        "titulo", parent=styles["Title"],
        fontSize=22, textColor=colors.HexColor("#0D1117"),
        spaceAfter=6,
    )
    subtitulo_style = ParagraphStyle(
        "sub", parent=styles["Normal"],
        fontSize=11, textColor=colors.HexColor("#8B949E"),
        spaceAfter=18,
    )
    secao_style = ParagraphStyle(
        "secao", parent=styles["Heading2"],
        fontSize=13, textColor=colors.HexColor("#161B22"),
        spaceBefore=14, spaceAfter=8,
    )
    aviso_style = ParagraphStyle(
        "aviso", parent=styles["Normal"],
        fontSize=9, textColor=colors.HexColor("#854F0B"),
        backColor=colors.HexColor("#FAEEDA"),
        borderPad=8, spaceBefore=10,
    )

    conteudo = []

    # Cabeçalho
    conteudo.append(Paragraph(f"Análise Técnica — {simbolo}/BRL", titulo_style))
    conteudo.append(Paragraph(
        f"Gerado em {datetime.now().strftime('%d/%m/%Y às %H:%M')}  |  CryptoView",
        subtitulo_style,
    ))

    # Sinal geral
    sinal = resultado["sinal"]
    cor_sinal = {
        "FORTE COMPRA": "#3FB950", "COMPRA": "#56D364",
        "NEUTRO": "#8B949E",
        "VENDA": "#F0883E", "FORTE VENDA": "#F85149",
    }.get(sinal, "#8B949E")

    conteudo.append(Paragraph("Sinal Consolidado", secao_style))
    dados_sinal = [
        ["Sinal", "Pontuação", "Preço", "RSI", "Data"],
        [
            sinal,
            f"{resultado['pontuacao']:+d}/{resultado['maximo']}",
            f"R$ {resultado['preco_atual']:,.2f}",
            f"{resultado['rsi_atual']:.1f}" if resultado["rsi_atual"] else "—",
            resultado["data"],
        ],
    ]
    tabela_sinal = Table(dados_sinal, colWidths=[4*cm, 3*cm, 4*cm, 2.5*cm, 3.5*cm])
    tabela_sinal.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#161B22")),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 10),
        ("ALIGN",         (0, 0), (-1, -1), "CENTER"),
        ("BACKGROUND",    (0, 1), (0, 1), colors.HexColor(cor_sinal)),
        ("TEXTCOLOR",     (0, 1), (0, 1), colors.white),
        ("FONTNAME",      (0, 1), (0, 1), "Helvetica-Bold"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [colors.HexColor("#F6F8FA"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")),
        ("TOPPADDING",    (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    conteudo.append(tabela_sinal)
    conteudo.append(Spacer(1, 0.4*cm))

    # Detalhes dos indicadores
    conteudo.append(Paragraph("Detalhamento dos Indicadores", secao_style))
    linhas_ind = [["Indicador", "Sinal", "Descrição"]]
    for ind, sig, desc in resultado["detalhes"]:
        linhas_ind.append([ind, sig, desc])
    tab_ind = Table(linhas_ind, colWidths=[4*cm, 4*cm, 9*cm])
    tab_ind.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#161B22")),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
         [colors.HexColor("#F6F8FA"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    conteudo.append(tab_ind)
    conteudo.append(Spacer(1, 0.4*cm))

    # Estatísticas
    conteudo.append(Paragraph("Estatísticas do Período", secao_style))
    linhas_est = [["Métrica", "Valor"]]
    mapeamento = [
        ("Variação no período",   f"{estatisticas['variacao_periodo']:+.2f}%"),
        ("Preço mínimo",          f"R$ {estatisticas['preco_minimo']:,.2f}"),
        ("Preço máximo",          f"R$ {estatisticas['preco_maximo']:,.2f}"),
        ("Preço médio",           f"R$ {estatisticas['preco_medio']:,.2f}"),
        ("Volatilidade anual",    f"{estatisticas['volatilidade_anual']:.2f}%"),
        ("Máximo Drawdown",       f"{estatisticas['max_drawdown']:+.2f}%"),
        ("Sharpe (simplificado)", f"{estatisticas['sharpe_simples']:.2f}"),
        ("Retorno médio diário",  f"{estatisticas['retorno_medio_diario']:+.4f}%"),
        ("Assimetria (skewness)", f"{estatisticas['assimetria']:.4f}"),
        ("Curtose (kurtosis)",    f"{estatisticas['curtose']:.4f}"),
    ]
    linhas_est.extend(mapeamento)
    tab_est = Table(linhas_est, colWidths=[9*cm, 8*cm])
    tab_est.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#161B22")),
        ("TEXTCOLOR",     (0, 0), (-1, 0), colors.white),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1),
         [colors.HexColor("#F6F8FA"), colors.white]),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    conteudo.append(tab_est)

    # Imagens dos gráficos
    for img_path in imagens:
        if os.path.exists(img_path):
            conteudo.append(Spacer(1, 0.6*cm))
            conteudo.append(RLImage(img_path, width=17*cm, height=10*cm))

    # Aviso legal
    conteudo.append(Spacer(1, 0.5*cm))
    conteudo.append(Paragraph(
        "⚠ AVISO: Esta análise é produzida por algoritmos com fins educativos e não "
        "constitui recomendação de investimento. O mercado de criptomoedas é altamente "
        "volátil. Consulte um profissional financeiro antes de tomar decisões.",
        aviso_style,
    ))

    doc.build(conteudo)
    print(f"  💾 Relatório PDF: {nome}")
    return nome


# ══════════════════════════════════════════════════════════════
# 7. PROGRAMA PRINCIPAL
# ══════════════════════════════════════════════════════════════

def main():
    imprimir_cabecalho()

    client     = CoinGeckoClient()
    indicadores= IndicadoresTecnicos()
    sinais     = GeradorSinais()
    estatistica= AnaliseEstatistica()

    # ── Configurações da análise ──────────────────────────────
    MOEDA_PRINCIPAL = "bitcoin"
    SIMBOLO         = "BTC"
    DIAS            = 90
    MOEDAS_COMP     = ["bitcoin", "ethereum", "solana"]
    SIMBOLOS_COMP   = ["BTC", "ETH", "SOL"]

    # ═══════════════════════════════════════════════════════════
    # ETAPA 1 — Ranking de mercado
    # ═══════════════════════════════════════════════════════════
    print("\n📊 Etapa 1/5 — Buscando ranking de mercado...")
    try:
        df_top = client.get_top_moedas(limit=10)
        imprimir_top_moedas(df_top)
    except Exception as e:
        print(f"  ⚠ Erro: {e}")

    time.sleep(2)

    # ═══════════════════════════════════════════════════════════
    # ETAPA 2 — Análise técnica da moeda principal
    # ═══════════════════════════════════════════════════════════
    print(f"\n📈 Etapa 2/5 — Análise técnica do {SIMBOLO} ({DIAS} dias)...")
    df_btc   = None
    resultado = None
    stats     = None
    imagens   = []

    try:
        df_btc = client.get_historico(MOEDA_PRINCIPAL, dias=DIAS)
        df_btc = indicadores.todos(df_btc)
        stats  = estatistica.estatisticas_descritivas(df_btc)

        # Fear & Greed Index
        print("  😨 Buscando Fear & Greed Index...")
        df_fg   = client.get_fear_greed(dias=30)
        fg_atual= int(df_fg["valor"].iloc[-1]) if not df_fg.empty else None

        resultado = sinais.analisar(df_btc, fg_index=fg_atual)
        imprimir_analise(SIMBOLO, resultado, stats)

        # Anomalias
        anomalias = estatistica.detectar_anomalias(df_btc)
        imprimir_anomalias(SIMBOLO, anomalias)

        # Exportar CSV
        exportar_csv(df_btc, SIMBOLO)

    except Exception as e:
        print(f"  ⚠ Erro na análise: {e}")

    time.sleep(2)

    # ═══════════════════════════════════════════════════════════
    # ETAPA 3 — Gráfico dashboard
    # ═══════════════════════════════════════════════════════════
    print(f"\n🎨 Etapa 3/5 — Gerando dashboard do {SIMBOLO}...")
    if df_btc is not None:
        try:
            img_dash = grafico_dashboard(df_btc, SIMBOLO, "BRL")
            imagens.append(img_dash)
        except Exception as e:
            print(f"  ⚠ Erro no gráfico: {e}")

    # Fear & Greed histórico
    try:
        df_fg = client.get_fear_greed(dias=30)
        img_fg = grafico_fear_greed(df_fg)
        imagens.append(img_fg)
    except Exception as e:
        print(f"  ⚠ Fear & Greed: {e}")

    time.sleep(2)

    # ═══════════════════════════════════════════════════════════
    # ETAPA 4 — Análise comparativa entre moedas
    # ═══════════════════════════════════════════════════════════
    print(f"\n🔄 Etapa 4/5 — Comparando {', '.join(SIMBOLOS_COMP)}...")
    dfs_comp = {}
    try:
        for coin_id, simbolo in zip(MOEDAS_COMP, SIMBOLOS_COMP):
            print(f"  ↳ Buscando {simbolo}...")
            df_c = client.get_historico(coin_id, dias=30)
            df_c = indicadores.todos(df_c)
            dfs_comp[simbolo] = df_c
            time.sleep(1.5)

        # Comparativo de desempenho
        df_perf = estatistica.desempenho_comparativo(dfs_comp)
        imprimir_comparativo(df_perf)

        # Matriz de correlação
        mat_corr = estatistica.correlacao(dfs_comp)
        print(f"\n  Matriz de correlação:")
        print(mat_corr.to_string())

        # Gráficos
        img_comp = grafico_comparativo(dfs_comp, dias=30)
        imagens.append(img_comp)
        img_corr = grafico_correlacao(mat_corr)
        imagens.append(img_corr)

    except Exception as e:
        print(f"  ⚠ Erro na comparação: {e}")

    # ═══════════════════════════════════════════════════════════
    # ETAPA 5 — Exportar relatório PDF
    # ═══════════════════════════════════════════════════════════
    print("\n📄 Etapa 5/5 — Exportando relatório PDF...")
    if resultado and stats:
        try:
            exportar_relatorio_pdf(SIMBOLO, resultado, stats, imagens)
        except Exception as e:
            print(f"  ⚠ Erro no PDF: {e}")

    # ── Resumo final ──────────────────────────────────────────
    print(f"\n{_sep()}")
    print("  ✅ Análise concluída!")
    print(f"  Arquivos gerados na pasta: {os.getcwd()}")
    for img in imagens:
        if os.path.exists(img):
            print(f"    • {img}")
    csv_path = f"historico_{SIMBOLO.lower()}.csv"
    if os.path.exists(csv_path):
        print(f"    • {csv_path}")
    print(_sep())
    print("  ⚠  Análise educativa — não é recomendação financeira.")
    print(_sep())


if __name__ == "__main__":
    main()
