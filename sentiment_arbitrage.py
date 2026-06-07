"""Sentiment + momentum system with GARCH volatility forecasting.

v3 – full corrected version
============================
Fixes vs v2
-----------
1. GARCH(1,1) integration replacing simple rolling-std vol targeting
   - Rolling out-of-sample refits for backtest (no lookahead)
   - 1-day-ahead live forecast using full available history
2. Fixed exec_engine NameError (was crashing before first order)
3. Fixed kill switch: real daily P&L + drawdown from persisted state
4. MIN_KELLY floor kept from v2 (prevents all-zero weights)
5. Diagnostic prints kept from v2

Required packages
-----------------
pip install arch transformers torch yfinance requests alpaca-py matplotlib pandas numpy

The `arch` library is optional; if absent the system falls back to
rolling standard deviation for vol targeting and logs a warning.
Set USE_GARCH = False in CONFIG to skip it intentionally.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from bisect import bisect_right
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import yfinance as yf
from transformers import pipeline

# Optional: arch library for GARCH
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    arch_model = None
    ARCH_AVAILABLE = False

# Optional: Alpaca SDK
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderType
    from alpaca.data.historical.stock import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest, StockLatestBarRequest
    from alpaca.data.timeframe import TimeFrame
except Exception:
    TradingClient = None
    MarketOrderRequest = None
    LimitOrderRequest = None
    OrderSide = None
    TimeInForce = None
    OrderType = None
    StockHistoricalDataClient = None
    StockBarsRequest = None
    StockLatestBarRequest = None
    TimeFrame = None


# =========================================================
# CONFIG
# =========================================================
TICKERS = ["NVDA", "AAPL", "MSFT"]
INITIAL_CAPITAL = 100_000.0
START_DATE = "2022-01-01"
END_DATE = "2024-12-31"

NEWS_CSV_PATH = "news_dataset.csv"
MARKET_TIMEZONE = "America/New_York"

TRADING_MODE = "backtest"
LIVE_POLL_SECONDS = int(os.getenv("LIVE_POLL_SECONDS", "300"))
LIVE_NEWS_LOOKBACK_MINUTES = int(os.getenv("LIVE_NEWS_LOOKBACK_MINUTES", "180"))
LIVE_HISTORY_DAYS = int(os.getenv("LIVE_HISTORY_DAYS", "365"))

# Alpaca config
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_PAPER = os.getenv("ALPACA_PAPER", "true").lower() == "true"

# Execution / costs
TRANSACTION_COST = 0.0008
SLIPPAGE = 0.0007
SPREAD_BUFFER = 0.0005
COST_PER_TURNOVER = TRANSACTION_COST + SLIPPAGE + SPREAD_BUFFER

# Risk
TARGET_PORTFOLIO_VOL = 0.10
MAX_SINGLE_NAME_WEIGHT = 0.35
MAX_GROSS_EXPOSURE = 1.00
MAX_KELLY_FRACTION = 0.75
MIN_KELLY = 0.05          # floor so system doesn't go fully flat in neutral regimes
MAX_DAILY_LOSS = 0.03
MAX_DRAWDOWN = 0.15
MAX_TURNOVER = 1.00

# Signal lookbacks
LOOKBACK_VOL = 20
LOOKBACK_RET = 60
LOOKBACK_SENTIMENT = 5
TREND_FAST = 20
TREND_SLOW = 50
TREND_LONG = 200
REBALANCE_EVERY_N_DAYS = 1

# GARCH config
USE_GARCH = True          # set False to use rolling std instead (faster, no arch dependency)
GARCH_MIN_OBS = 126       # minimum trading days before GARCH is fitted (~6 months)
GARCH_REFIT_EVERY = 20    # refit model every N days in backtest to avoid lookahead

LOG_FILE = "trading.log"
STATE_FILE = "portfolio_state.json"
FINBERT_MODEL = "ProsusAI/finbert"


# =========================================================
# LOGGING
# =========================================================
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("sentiment_system")

if not ARCH_AVAILABLE and USE_GARCH:
    logger.warning(
        "USE_GARCH=True but 'arch' library not found. "
        "Run: pip install arch  — falling back to rolling std."
    )


# =========================================================
# DATA STRUCTURES
# =========================================================
@dataclass
class Order:
    ticker: str
    target_weight: float
    current_weight: float
    delta_weight: float
    qty: float
    side: str
    confidence: float
    client_order_id: str


@dataclass
class PortfolioResult:
    equity: pd.Series
    daily_returns: pd.Series
    weights: pd.DataFrame
    metrics: Dict[str, float]
    per_ticker_frames: Dict[str, pd.DataFrame]


# =========================================================
# UTILITIES
# =========================================================
def make_client_order_id(ticker: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"{ticker}-{stamp}-{uuid.uuid4().hex[:8]}"


def safe_float(x, default=np.nan) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _extract_bar_close(bar_obj) -> float:
    if isinstance(bar_obj, dict):
        for key in ("close", "c", "last", "price"):
            if key in bar_obj:
                return float(bar_obj[key])
    for key in ("close", "c", "last", "price"):
        if hasattr(bar_obj, key):
            return float(getattr(bar_obj, key))
    raise ValueError("Could not extract close price from bar object")


# =========================================================
# STATE STORE
# =========================================================
class StateStore:
    def __init__(self, path: str = STATE_FILE):
        self.path = path

    def load(self) -> Dict:
        if not os.path.exists(self.path):
            return {}
        with open(self.path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save(self, state: Dict) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)


# =========================================================
# GARCH VOLATILITY FUNCTIONS
# =========================================================
def compute_garch_vol_series(
    returns: pd.Series,
    min_obs: int = GARCH_MIN_OBS,
    refit_every: int = GARCH_REFIT_EVERY,
) -> pd.Series:
    """
    Compute a series of rolling 1-day-ahead GARCH(1,1) annualised vol forecasts.

    Each forecast at position i is computed using only data through i-1,
    so there is NO lookahead bias. The model is refit every `refit_every`
    trading days to balance accuracy against computation time.

    Falls back to 20-day rolling std wherever GARCH cannot be computed
    (early history before min_obs, or if arch raises an exception).

    Parameters
    ----------
    returns     : Daily return series (not percentages).
    min_obs     : Minimum observations before first GARCH fit.
    refit_every : How often to refit the model (in trading days).

    Returns
    -------
    pd.Series of annualised vol forecasts, same index as `returns`.
    """
    vol_series = pd.Series(np.nan, index=returns.index)

    if not ARCH_AVAILABLE or not USE_GARCH:
        fallback = returns.rolling(LOOKBACK_VOL).std() * np.sqrt(252)
        return fallback.rename("garch_vol")

    # Work only on valid (non-NaN) returns
    valid_returns = returns.dropna()

    last_fit_idx = -refit_every   # force a fit on the first eligible row
    last_fit = None

    for i in range(min_obs, len(valid_returns)):
        # Refit if enough new data has arrived since the last fit
        if (i - last_fit_idx) >= refit_every or last_fit is None:
            r_slice = valid_returns.iloc[:i] * 100  # arch expects % returns
            try:
                model = arch_model(r_slice, vol="Garch", p=1, q=1, rescale=False)
                last_fit = model.fit(disp="off")
                last_fit_idx = i
            except Exception as exc:
                logger.warning(f"GARCH refit failed at step {i}: {exc}")
                last_fit = None

        if last_fit is not None:
            try:
                # 1-step-ahead forecast using the model fitted on data[:i]
                fc = last_fit.forecast(horizon=1, reindex=False)
                daily_var = float(fc.variance.iloc[-1, 0])
                # Convert from (% return)^2 to annualised decimal vol
                annualised_vol = np.sqrt(daily_var / 10_000) * np.sqrt(252)
                vol_series.loc[valid_returns.index[i]] = annualised_vol
            except Exception as exc:
                logger.warning(f"GARCH forecast failed at step {i}: {exc}")

    # Fill early NaN rows with rolling std fallback
    fallback = returns.rolling(LOOKBACK_VOL).std() * np.sqrt(252)
    vol_series = vol_series.fillna(fallback)

    return vol_series.rename("garch_vol")


def forecast_garch_vol_single(returns: pd.Series) -> float:
    """
    Fit GARCH(1,1) on the full returns history and return a single
    1-day-ahead annualised vol forecast.

    Used in live / paper mode to get the freshest possible vol estimate
    at signal generation time. Falls back to 20-day rolling std.

    Parameters
    ----------
    returns : Daily return series (not percentages).

    Returns
    -------
    float : Annualised vol forecast.
    """
    r = returns.dropna()
    fallback_vol = float(r.tail(LOOKBACK_VOL).std() * np.sqrt(252))

    if not ARCH_AVAILABLE or not USE_GARCH or len(r) < GARCH_MIN_OBS:
        return fallback_vol

    try:
        r_pct = r * 100
        model = arch_model(r_pct, vol="Garch", p=1, q=1, rescale=False)
        fit = model.fit(disp="off")
        fc = fit.forecast(horizon=1, reindex=False)
        daily_var = float(fc.variance.iloc[-1, 0])
        return float(np.sqrt(daily_var / 10_000) * np.sqrt(252))
    except Exception as exc:
        logger.warning(f"Live GARCH forecast failed: {exc}; using rolling std fallback")
        return fallback_vol


# =========================================================
# FEEDS
# =========================================================
class NewsFeedBase(ABC):
    @abstractmethod
    def get_news(self, tickers: List[str], lookback_minutes: int = 180) -> pd.DataFrame:
        raise NotImplementedError


class MarketDataFeedBase(ABC):
    @abstractmethod
    def get_history(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        raise NotImplementedError

    @abstractmethod
    def get_latest_prices(self, tickers: List[str]) -> Dict[str, float]:
        raise NotImplementedError


class YFinanceNewsFeed(NewsFeedBase):
    def get_news(self, tickers: List[str], lookback_minutes: int = 180) -> pd.DataFrame:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=lookback_minutes)
        rows = []

        for ticker in tickers:
            try:
                items = getattr(yf.Ticker(ticker), "news", []) or []
                for item in items[:20]:
                    ts = item.get("providerPublishTime")
                    title = item.get("title") or item.get("headline")
                    if not ts or not title:
                        continue
                    dt = pd.to_datetime(int(ts), unit="s", utc=True)
                    if dt >= cutoff:
                        rows.append(
                            {
                                "timestamp": dt,
                                "ticker": ticker.upper(),
                                "headline": str(title),
                            }
                        )
            except Exception as exc:
                logger.warning(f"yfinance news fallback failed for {ticker}: {exc}")

        if not rows:
            return pd.DataFrame(columns=["timestamp", "ticker", "headline", "sentiment_score"])

        return pd.DataFrame(rows)


class YFinanceHistoricalFeed(MarketDataFeedBase):
    def get_history(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No historical data for {ticker}")
        out = df[["Close"]].rename(columns={"Close": "price"}).copy()
        out.index = pd.to_datetime(out.index)
        out["ret"] = out["price"].pct_change()
        return out.dropna()

    def get_latest_prices(self, tickers: List[str]) -> Dict[str, float]:
        prices = {}
        for t in tickers:
            df = yf.download(t, period="5d", auto_adjust=True, progress=False)
            if df.empty:
                raise ValueError(f"No recent price data for {t}")
            # Handle possible MultiIndex columns (yfinance >= 0.2)
            if isinstance(df.columns, pd.MultiIndex):
                close_series = df.xs('Close', axis=1, level=0, drop_level=True).iloc[:, 0]
            else:
                close_series = df["Close"]
            prices[t] = float(close_series.iloc[-1].item())
        return prices

class AlpacaMarketDataFeed(MarketDataFeedBase, NewsFeedBase):
    """Real-time market data and news through Alpaca."""

    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        if StockHistoricalDataClient is None:
            raise ImportError("alpaca-py is not installed. Run: pip install alpaca-py")
        if not api_key or not secret_key:
            raise ValueError("Alpaca API key and secret key are required.")
        self.api_key = api_key
        self.secret_key = secret_key
        self.paper = paper
        self.data_client = StockHistoricalDataClient(api_key, secret_key)

    def get_history(self, ticker: str, start: str, end: str) -> pd.DataFrame:
        req = StockBarsRequest(
            symbol_or_symbols=ticker,
            timeframe=TimeFrame.Day,
            start=pd.Timestamp(start).to_pydatetime(),
            end=pd.Timestamp(end).to_pydatetime(),
        )
        bars = self.data_client.get_stock_bars(req)
        df = bars.df.copy()
        if isinstance(df.index, pd.MultiIndex):
            try:
                df = df.xs(ticker)
            except Exception:
                df = df.reset_index()
                if "symbol" in df.columns:
                    df = df[df["symbol"] == ticker].set_index("timestamp")
        if "close" not in df.columns and "Close" in df.columns:
            df = df.rename(columns={"Close": "close"})
        if "close" not in df.columns:
            raise ValueError(f"Could not find close data for {ticker}")
        out = pd.DataFrame({"price": df["close"]})
        out.index = pd.to_datetime(out.index).tz_localize(None)
        out["ret"] = out["price"].pct_change()
        return out.dropna()

    def get_latest_prices(self, tickers: List[str]) -> Dict[str, float]:
        req = StockLatestBarRequest(symbol_or_symbols=tickers)
        bars = self.data_client.get_stock_latest_bar(req)
        prices: Dict[str, float] = {}
        for t in tickers:
            bar = None
            if isinstance(bars, dict):
                bar = bars.get(t)
            elif hasattr(bars, t):
                bar = getattr(bars, t)
            elif hasattr(bars, "data"):
                bar = bars.data.get(t)
            if bar is None:
                continue
            prices[t] = _extract_bar_close(bar)
        if not prices:
            raise ValueError("No latest Alpaca prices returned")
        return prices

    def get_news(self, tickers: List[str], lookback_minutes: int = 180) -> pd.DataFrame:
        if not self.api_key or not self.secret_key:
            return pd.DataFrame(columns=["timestamp", "ticker", "headline", "sentiment_score"])

        url = "https://data.alpaca.markets/v1beta1/news"
        end = datetime.now(timezone.utc)
        start = end - timedelta(minutes=lookback_minutes)
        headers = {
            "APCA-API-KEY-ID": self.api_key,
            "APCA-API-SECRET-KEY": self.secret_key,
        }
        params = {
            "symbols": ",".join(tickers),
            "limit": 50,
            "sort": "desc",
            "include_content": "false",
            "exclude_contentless": "true",
            "start": start.isoformat(),
            "end": end.isoformat(),
        }
        r = requests.get(url, headers=headers, params=params, timeout=15)
        r.raise_for_status()
        payload = r.json()

        items = payload.get("news", payload if isinstance(payload, list) else [])
        rows = []
        for item in items:
            ts = item.get("created_at") or item.get("updated_at") or item.get("published_at")
            headline = item.get("headline") or item.get("title")
            symbols = item.get("symbols") or []
            if isinstance(symbols, str):
                symbols = [s.strip().upper() for s in symbols.split(",") if s.strip()]
            if not ts or not headline or not symbols:
                continue
            for sym in symbols:
                if sym.upper() in {t.upper() for t in tickers}:
                    rows.append(
                        {
                            "timestamp": pd.to_datetime(ts, utc=True, errors="coerce"),
                            "ticker": sym.upper(),
                            "headline": str(headline),
                        }
                    )

        news = pd.DataFrame(rows)
        if news.empty:
            return pd.DataFrame(columns=["timestamp", "ticker", "headline", "sentiment_score"])
        return news.dropna(subset=["timestamp", "ticker", "headline"])


# =========================================================
# SENTIMENT
# =========================================================
def load_sentiment_model():
    logger.info("Loading FinBERT")
    return pipeline("sentiment-analysis", model=FINBERT_MODEL)


def score_news_sentiment(news_df: pd.DataFrame, model) -> pd.DataFrame:
    if news_df.empty:
        return news_df.assign(sentiment_score=pd.Series(dtype=float))

    headlines = news_df["headline"].astype(str).tolist()
    results = model(headlines, truncation=True)

    scores = []
    for r in results:
        label = str(r["label"]).lower()
        conf = safe_float(r["score"], 0.0)
        if label == "positive":
            scores.append(conf)
        elif label == "negative":
            scores.append(-conf)
        else:
            scores.append(0.0)

    out = news_df.copy()
    out["sentiment_score"] = scores
    return out


def align_news_to_prices(news_df: pd.DataFrame, price_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Map each news item to the NEXT trading day to avoid lookahead leakage."""
    if news_df.empty:
        return pd.DataFrame(columns=["date", "ticker", "sentiment_score"])

    trading_days = pd.DatetimeIndex(pd.to_datetime(price_index).normalize())
    aligned_rows = []

    for _, row in news_df.iterrows():
        ts = pd.Timestamp(row["timestamp"])
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        ts_ny = ts.tz_convert(MARKET_TIMEZONE).tz_localize(None).normalize()

        idx = bisect_right(list(trading_days), ts_ny)
        if idx >= len(trading_days):
            continue
        assigned = trading_days[idx]

        aligned_rows.append(
            {
                "date": assigned,
                "ticker": row["ticker"],
                "sentiment_score": safe_float(row["sentiment_score"], 0.0),
            }
        )

    aligned = pd.DataFrame(aligned_rows)
    if aligned.empty:
        return pd.DataFrame(columns=["date", "ticker", "sentiment_score"])

    aligned["date"] = pd.to_datetime(aligned["date"]).dt.normalize()
    return aligned


# =========================================================
# FEATURES / SIGNALS
# =========================================================
def build_feature_frame(
    price_df: pd.DataFrame,
    aligned_news_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build the full feature frame for one ticker.

    GARCH vol is computed here via compute_garch_vol_series(), which
    uses rolling out-of-sample refits so there is no lookahead bias.
    The resulting `garch_vol` column is then lagged by one day before
    being used in generate_target_weights(), matching the same lag
    convention applied to all other predictors.
    """
    df = price_df.copy()
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()

    # Sentiment
    if aligned_news_df.empty:
        df["sentiment_score"] = 0.0
    else:
        daily_sent = aligned_news_df.groupby("date")["sentiment_score"].mean()
        df["sentiment_score"] = daily_sent.reindex(df.index).fillna(0.0)

    # Price-based features
    df["mom_5"] = df["price"].pct_change(5)
    df["mom_20"] = df["price"].pct_change(20)
    df["sma_fast"] = df["price"].rolling(TREND_FAST).mean()
    df["sma_slow"] = df["price"].rolling(TREND_SLOW).mean()
    df["sma_long"] = df["price"].rolling(TREND_LONG).mean()

    df["trend_fast_slow"] = (df["sma_fast"] > df["sma_slow"]).astype(int)
    df["trend_slow_long"] = (df["sma_slow"] > df["sma_long"]).astype(int)

    df["sentiment_5d"] = df["sentiment_score"].rolling(LOOKBACK_SENTIMENT).mean()

    # Simple rolling vol (kept as a fallback reference)
    df["vol_20"] = df["ret"].rolling(LOOKBACK_VOL).std() * np.sqrt(252)
    df["vol_60"] = df["ret"].rolling(LOOKBACK_RET).std() * np.sqrt(252)

    # GARCH vol — rolling out-of-sample forecasts
    # This is the key improvement: each forecast is made using only
    # data available up to the previous day.
    garch_label = "garch" if (USE_GARCH and ARCH_AVAILABLE) else "rolling_std"
    logger.info(f"Computing vol series using {garch_label} method...")
    df["garch_vol"] = compute_garch_vol_series(df["ret"])

    # Lag all predictors by one day (trading decision uses yesterday's info)
    lag_cols = [
        "mom_5", "mom_20",
        "trend_fast_slow", "trend_slow_long",
        "sentiment_5d",
        "vol_20", "vol_60",
        "garch_vol",          # <-- lagged GARCH forecast used for vol targeting
    ]
    for col in lag_cols:
        df[f"{col}_lag1"] = df[col].shift(1)

    return df.dropna().copy()


def _zscore(s: pd.Series, window: int = 60) -> pd.Series:
    mean = s.rolling(window).mean()
    std = s.rolling(window).std().replace(0, np.nan)
    return (s - mean) / std


def generate_target_weights(
    df: pd.DataFrame,
    target_vol: float = TARGET_PORTFOLIO_VOL,
    live_garch_vol: Optional[float] = None,
) -> pd.DataFrame:
    """
    Compute per-row target portfolio weights.

    Parameters
    ----------
    df             : Feature frame from build_feature_frame().
    target_vol     : Annualised volatility target (default 10%).
    live_garch_vol : If provided (live/paper mode), overrides the
                     lagged GARCH vol on the last row with a fresh
                     single-point forecast computed outside this function.
                     This removes the extra day of lag in live mode.
    """
    out = df.copy()

    # Z-scored momentum and sentiment signals
    out["mom_5_z"] = _zscore(out["mom_5_lag1"], 60)
    out["mom_20_z"] = _zscore(out["mom_20_lag1"], 60)
    out["sent_z"] = _zscore(out["sentiment_5d_lag1"], 60)

    # Composite alpha score (logistic → participation weight)
    out["alpha_score"] = (
        0.35 * out["mom_5_z"].fillna(0.0)
        + 0.25 * out["mom_20_z"].fillna(0.0)
        + 0.25 * out["trend_fast_slow_lag1"].fillna(0.0)
        + 0.15 * out["sent_z"].fillna(0.0)
    )
    out["participation"] = 1.0 / (1.0 + np.exp(-out["alpha_score"]))

    # Kelly fraction (floored at MIN_KELLY so the system doesn't go fully flat)
    out["exp_ret_annual"] = out["ret"].shift(1).rolling(LOOKBACK_RET, min_periods=1).mean() * 252
    out["exp_ret_annual"] = out["exp_ret_annual"].fillna(0.0)
    out["var_annual"] = (out["ret"].shift(1).rolling(LOOKBACK_RET).std() ** 2) * 252
    out["kelly_raw"] = out["exp_ret_annual"] / out["var_annual"].replace(0, np.nan)
    out["kelly"] = (
        out["kelly_raw"]
        .clip(lower=MIN_KELLY, upper=MAX_KELLY_FRACTION)
        .fillna(MIN_KELLY)
    )

    # Vol targeting: use GARCH lag-1 vol; optionally override last row for live
    out["forecast_vol"] = out["garch_vol_lag1"].replace(0, np.nan).ffill()

    if live_garch_vol is not None and live_garch_vol > 0:
        # In live mode, replace the last row's forecast with the freshest estimate
        out.iloc[-1, out.columns.get_loc("forecast_vol")] = live_garch_vol

    out["vol_target_scale"] = (
        (target_vol / out["forecast_vol"])
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(0.0, 3.0)
    )

    # Final weight: participation × kelly × vol_scale, capped per name
    out["target_weight_raw"] = out["participation"] * out["kelly"] * out["vol_target_scale"]
    out["target_weight"] = out["target_weight_raw"].clip(0.0, MAX_SINGLE_NAME_WEIGHT)

    # De-risk by 50% when the long-term trend is bearish
    out.loc[
        out["trend_slow_long_lag1"].fillna(0) == 0,
        "target_weight",
    ] *= 0.5

    return out


# =========================================================
# METRICS
# =========================================================
def annualized_return(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if r.empty:
        return np.nan
    equity = (1 + r).cumprod()
    years = len(r) / 252.0
    if years <= 0:
        return np.nan
    total_return = float(equity.iloc[-1] - 1.0)
    return (1.0 + total_return) ** (1.0 / years) - 1.0


def sharpe_ratio(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return np.nan
    return np.sqrt(252) * r.mean() / r.std()


def sortino_ratio(daily_returns: pd.Series) -> float:
    r = daily_returns.dropna()
    downside = r[r < 0]
    dd_std = downside.std()
    if len(r) < 2 or pd.isna(dd_std) or dd_std == 0:
        return np.nan
    return np.sqrt(252) * r.mean() / dd_std


def max_drawdown(equity: pd.Series) -> float:
    dd = equity / equity.cummax() - 1.0
    return float(dd.min()) if len(dd) else np.nan


def calmar_ratio(equity: pd.Series) -> float:
    eq = equity.dropna()
    if len(eq) < 2:
        return np.nan
    rets = eq.pct_change().dropna()
    ann_ret = annualized_return(rets)
    mdd = abs(max_drawdown(eq))
    if not np.isfinite(ann_ret) or mdd == 0:
        return np.nan
    return ann_ret / mdd


def print_metrics(metrics: Dict[str, float]):
    print("\n=== PERFORMANCE ===")
    for k, v in metrics.items():
        if pd.isna(v):
            print(f"{k:>15}: nan")
        elif "equity" in k:
            print(f"{k:>15}: ${v:,.2f}")
        elif "return" in k or "vol" in k or "drawdown" in k:
            print(f"{k:>15}: {v:.2%}")
        else:
            print(f"{k:>15}: {v:.3f}")


# =========================================================
# BROKERS
# =========================================================
class BrokerBase(ABC):
    @abstractmethod
    def get_cash(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def get_positions(self) -> Dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def get_account_equity(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def is_market_open(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def submit_order(self, order: Order, price: float) -> None:
        raise NotImplementedError

    @abstractmethod
    def cancel_all_orders(self) -> None:
        raise NotImplementedError


class PaperBroker(BrokerBase):
    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.cash = float(initial_capital)
        self.positions: Dict[str, float] = {t: 0.0 for t in TICKERS}
        self.last_prices: Dict[str, float] = {}

    def get_cash(self) -> float:
        return self.cash

    def get_positions(self) -> Dict[str, float]:
        return dict(self.positions)

    def get_account_equity(self) -> float:
        eq = self.cash
        for t, qty in self.positions.items():
            px = self.last_prices.get(t, 0.0)
            eq += qty * px
        return float(eq)

    def is_market_open(self) -> bool:
        return True

    def cancel_all_orders(self) -> None:
        return None

    def submit_order(self, order: Order, price: float) -> None:
        if order.qty <= 0:
            return

        if order.side == "BUY":
            fill = price * (1 + SLIPPAGE)
            signed_qty = abs(order.qty)
        elif order.side == "SELL":
            fill = price * (1 - SLIPPAGE)
            signed_qty = -abs(order.qty)
        else:
            return

        notional = abs(signed_qty) * fill
        self.positions[order.ticker] = self.positions.get(order.ticker, 0.0) + signed_qty
        self.cash -= signed_qty * fill
        self.cash -= notional * TRANSACTION_COST
        logger.info(
            f"PAPER_FILL {order.ticker} side={order.side} qty={signed_qty:.4f} "
            f"price={fill:.2f} client_order_id={order.client_order_id}"
        )

    def mark_prices(self, prices: Dict[str, float]) -> None:
        self.last_prices.update(prices)


class AlpacaBroker(BrokerBase):
    """Live broker adapter for Alpaca (paper or live)."""

    def __init__(self, api_key: str, secret_key: str, paper: bool = True):
        if TradingClient is None:
            raise ImportError("alpaca-py is not installed. Run: pip install alpaca-py")
        self.trading = TradingClient(api_key, secret_key, paper=paper)
        self.paper = paper

    def get_cash(self) -> float:
        account = self.trading.get_account()
        return safe_float(
            getattr(account, "cash", None),
            safe_float(getattr(account, "buying_power", None), 0.0),
        )

    def get_account_equity(self) -> float:
        account = self.trading.get_account()
        return safe_float(getattr(account, "equity", None), 0.0)

    def get_positions(self) -> Dict[str, float]:
        pos = {}
        for p in self.trading.get_all_positions():
            pos[str(p.symbol).upper()] = safe_float(getattr(p, "qty", None), 0.0)
        return pos

    def is_market_open(self) -> bool:
        clock = self.trading.get_clock()
        return bool(getattr(clock, "is_open", False))

    def cancel_all_orders(self) -> None:
        try:
            self.trading.cancel_orders()
        except Exception as exc:
            logger.warning(f"Failed to cancel orders: {exc}")

    def submit_order(self, order: Order, price: float) -> None:
        side_enum = OrderSide.BUY if order.side == "BUY" else OrderSide.SELL

        if order.side == "BUY":
            limit_price = price * (1 + max(0.001, SLIPPAGE * 2))
        else:
            limit_price = price * (1 - max(0.001, SLIPPAGE * 2))

        req = LimitOrderRequest(
            symbol=order.ticker,
            qty=round(abs(order.qty), 6),
            side=side_enum,
            time_in_force=TimeInForce.DAY,
            limit_price=round(limit_price, 2),
            client_order_id=order.client_order_id,
            type=OrderType.LIMIT,
        )
        self.trading.submit_order(req)
        logger.info(
            f"ALPACA_ORDER {order.ticker} side={order.side} qty={order.qty:.4f} "
            f"limit={limit_price:.2f} client_order_id={order.client_order_id}"
        )


# =========================================================
# PORTFOLIO CONSTRUCTION
# =========================================================
def prepare_universe(
    tickers: List[str],
    start: str,
    end: str,
    news_df: pd.DataFrame,
    finbert_model,
    historical_feed: MarketDataFeedBase,
) -> Dict[str, pd.DataFrame]:
    per_ticker = {}
    for ticker in tickers:
        print(f"  Processing {ticker}...")
        price = historical_feed.get_history(ticker, start, end)

        ticker_news = (
            news_df[news_df["ticker"] == ticker].copy()
            if not news_df.empty
            else pd.DataFrame()
        )
        if not ticker_news.empty:
            ticker_news = score_news_sentiment(ticker_news, finbert_model)
            aligned = align_news_to_prices(ticker_news, price.index)
        else:
            aligned = pd.DataFrame(columns=["date", "ticker", "sentiment_score"])

        feats = build_feature_frame(price, aligned)
        feats = generate_target_weights(feats)
        per_ticker[ticker] = feats

    return per_ticker


def simulate_portfolio(per_ticker_frames: Dict[str, pd.DataFrame]) -> PortfolioResult:
    common_index = None
    for df in per_ticker_frames.values():
        common_index = df.index if common_index is None else common_index.intersection(df.index)

    if common_index is None or len(common_index) < 5:
        raise ValueError("Not enough overlapping history to simulate.")

    common_index = common_index.sort_values()
    price_rets = pd.DataFrame(index=common_index)
    target_w = pd.DataFrame(index=common_index)

    for ticker, df in per_ticker_frames.items():
        price_rets[ticker] = df.reindex(common_index)["ret"]
        target_w[ticker] = df.reindex(common_index)["target_weight"].fillna(0.0)

    # Scale down if gross exceeds MAX_GROSS_EXPOSURE
    gross = target_w.abs().sum(axis=1).replace(0, np.nan)
    scale = (MAX_GROSS_EXPOSURE / gross).clip(upper=1.0).fillna(0.0)
    target_w = target_w.mul(scale, axis=0)

    rebalance_flag = pd.Series(False, index=common_index)
    rebalance_flag.iloc[::REBALANCE_EVERY_N_DAYS] = True

    portfolio_daily = []
    realized_weights = []
    current_w = pd.Series(0.0, index=target_w.columns)
    equity = INITIAL_CAPITAL
    equity_curve = []

    for dt in common_index:
        todays_ret = price_rets.loc[dt].fillna(0.0)
        gross_pnl = float((current_w * todays_ret).sum())

        target_today = target_w.loc[dt].fillna(0.0) if rebalance_flag.loc[dt] else current_w
        turnover = float((target_today - current_w).abs().sum())
        trading_cost = turnover * COST_PER_TURNOVER

        daily_port_ret = gross_pnl - trading_cost
        equity *= (1.0 + daily_port_ret)

        portfolio_daily.append(daily_port_ret)
        realized_weights.append(current_w.copy())
        equity_curve.append(equity)
        current_w = target_today.copy()

    daily_returns = pd.Series(portfolio_daily, index=common_index, name="portfolio_return")
    equity_series = pd.Series(equity_curve, index=common_index, name="equity")
    weights_df = pd.DataFrame(realized_weights, index=common_index)

    metrics = {
        "annual_return": annualized_return(daily_returns),
        "annual_vol": float(daily_returns.std() * np.sqrt(252)) if len(daily_returns) else np.nan,
        "sharpe": sharpe_ratio(daily_returns),
        "sortino": sortino_ratio(daily_returns),
        "calmar": calmar_ratio(equity_series),
        "max_drawdown": max_drawdown(equity_series),
        "final_equity": float(equity_series.iloc[-1]),
    }

    return PortfolioResult(
        equity=equity_series,
        daily_returns=daily_returns,
        weights=weights_df,
        metrics=metrics,
        per_ticker_frames=per_ticker_frames,
    )


def benchmark_buy_and_hold(per_ticker_frames: Dict[str, pd.DataFrame]) -> pd.Series:
    common_index = None
    for df in per_ticker_frames.values():
        common_index = df.index if common_index is None else common_index.intersection(df.index)
    common_index = common_index.sort_values()

    rets = pd.DataFrame(index=common_index)
    for ticker, df in per_ticker_frames.items():
        rets[ticker] = df.reindex(common_index)["ret"]

    bh_ret = rets.mean(axis=1).fillna(0.0)
    bh_equity = (1.0 + bh_ret).cumprod() * INITIAL_CAPITAL
    bh_equity.name = "buy_and_hold"
    return bh_equity


def plot_results(
    result: PortfolioResult,
    benchmark: Optional[pd.Series] = None,
    outfile: str = "portfolio_results.png",
):
    equity = result.equity
    drawdown = equity / equity.cummax() - 1.0

    fig, axs = plt.subplots(3, 1, figsize=(14, 14))

    # Equity
    axs[0].plot(equity.index, equity, label="Strategy (GARCH vol targeting)", linewidth=1.5)
    if benchmark is not None:
        axs[0].plot(benchmark.index, benchmark, label="Equal-Weight Buy & Hold", linestyle="--", linewidth=1.2)
    axs[0].set_title("Sentiment + Momentum Portfolio (GARCH Vol Targeting)")
    axs[0].set_ylabel("Portfolio Value ($)")
    axs[0].legend()
    axs[0].grid(True, alpha=0.3)

    # Drawdown
    axs[1].fill_between(drawdown.index, drawdown, 0, alpha=0.6, color="red")
    axs[1].set_title("Portfolio Drawdown")
    axs[1].set_ylabel("Drawdown")
    axs[1].grid(True, alpha=0.3)

    # GARCH vol series for each ticker
    for ticker, df in result.per_ticker_frames.items():
        if "garch_vol" in df.columns:
            axs[2].plot(df.index, df["garch_vol"], label=f"{ticker} GARCH vol", linewidth=1.0)
    axs[2].set_title("GARCH Annualised Vol Forecast per Ticker")
    axs[2].set_ylabel("Annualised Vol")
    axs[2].set_xlabel("Date")
    axs[2].legend()
    axs[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outfile, dpi=150, bbox_inches="tight")
    print(f"Saved chart -> {outfile}")


# =========================================================
# RISK / ORDER MANAGEMENT
# =========================================================
class RiskManager:
    def __init__(
        self,
        max_single_name_weight: float = MAX_SINGLE_NAME_WEIGHT,
        max_gross_exposure: float = MAX_GROSS_EXPOSURE,
        max_daily_loss: float = MAX_DAILY_LOSS,
        max_drawdown_limit: float = MAX_DRAWDOWN,
        max_turnover: float = MAX_TURNOVER,
    ):
        self.max_single_name_weight = max_single_name_weight
        self.max_gross_exposure = max_gross_exposure
        self.max_daily_loss = max_daily_loss
        self.max_drawdown_limit = max_drawdown_limit
        self.max_turnover = max_turnover
        self.kill_switch = False

    def enforce_weights(self, target_weights: Dict[str, float]) -> Dict[str, float]:
        clipped = {
            k: float(np.clip(v, 0.0, self.max_single_name_weight))
            for k, v in target_weights.items()
        }
        gross = sum(abs(v) for v in clipped.values())
        if gross > self.max_gross_exposure and gross > 0:
            scale = self.max_gross_exposure / gross
            clipped = {k: v * scale for k, v in clipped.items()}
        return clipped

    def cap_turnover(
        self,
        current_weights: Dict[str, float],
        target_weights: Dict[str, float],
    ) -> Dict[str, float]:
        turnover = sum(
            abs(target_weights.get(k, 0.0) - current_weights.get(k, 0.0))
            for k in set(current_weights) | set(target_weights)
        )
        if turnover <= self.max_turnover:
            return target_weights
        scale = self.max_turnover / turnover
        return {
            k: current_weights.get(k, 0.0)
            + (target_weights.get(k, 0.0) - current_weights.get(k, 0.0)) * scale
            for k in set(current_weights) | set(target_weights)
        }

    def should_halt(
        self,
        daily_pnl_pct: float,
        drawdown_pct: float,
        missing_data: bool = False,
    ) -> bool:
        if missing_data:
            logger.warning("Kill switch: missing data")
            self.kill_switch = True
        if daily_pnl_pct <= -self.max_daily_loss:
            logger.warning(
                f"Kill switch: daily loss {daily_pnl_pct:.2%} exceeded limit {-self.max_daily_loss:.2%}"
            )
            self.kill_switch = True
        if drawdown_pct <= -self.max_drawdown_limit:
            logger.warning(
                f"Kill switch: drawdown {drawdown_pct:.2%} exceeded limit {-self.max_drawdown_limit:.2%}"
            )
            self.kill_switch = True
        return self.kill_switch


class ExecutionEngine:
    def __init__(self, broker: BrokerBase, risk: RiskManager):
        self.broker = broker
        self.risk = risk

    def build_orders(
        self,
        current_weights: Dict[str, float],
        target_weights: Dict[str, float],
        equity: float,
        prices: Dict[str, float],
        confidence: Optional[Dict[str, float]] = None,
    ) -> List[Order]:
        confidence = confidence or {}
        orders: List[Order] = []

        for ticker in sorted(set(current_weights) | set(target_weights)):
            cur = float(current_weights.get(ticker, 0.0))
            tgt = float(target_weights.get(ticker, 0.0))
            delta = tgt - cur
            if abs(delta) < 1e-4:
                continue

            px = prices.get(ticker)
            if px is None or px <= 0:
                continue

            qty = abs((delta * equity) / px)
            if qty < 1e-6:
                continue

            side = "BUY" if delta > 0 else "SELL"
            orders.append(
                Order(
                    ticker=ticker,
                    target_weight=tgt,
                    current_weight=cur,
                    delta_weight=delta,
                    qty=qty,
                    side=side,
                    confidence=float(confidence.get(ticker, 0.0)),
                    client_order_id=make_client_order_id(ticker),
                )
            )
        return orders

    def execute_orders(self, orders: List[Order], prices: Dict[str, float]) -> None:
        for order in orders:
            price = prices.get(order.ticker)
            if price is None or price <= 0:
                logger.warning(f"Skipping {order.ticker}: invalid price")
                continue
            self.broker.submit_order(order, price)


def current_weights_from_positions(
    positions: Dict[str, float],
    prices: Dict[str, float],
    equity: float,
) -> Dict[str, float]:
    if equity <= 0:
        return {t: 0.0 for t in prices}
    return {t: (positions.get(t, 0.0) * prices[t]) / equity for t in prices}


def reconcile(
    portfolio_target: Dict[str, float],
    positions: Dict[str, float],
    prices: Dict[str, float],
    equity: float,
) -> Dict[str, float]:
    actual = current_weights_from_positions(positions, prices, equity)
    return {
        t: float(portfolio_target.get(t, 0.0) - actual.get(t, 0.0))
        for t in set(portfolio_target) | set(actual)
    }


# =========================================================
# LIVE SIGNALS
# =========================================================
def build_live_features(
    ticker: str,
    market_feed: MarketDataFeedBase,
    news_feed: NewsFeedBase,
    finbert_model,
) -> Tuple[pd.DataFrame, float]:
    """
    Build feature frame for one ticker in live/paper mode.

    Returns
    -------
    feats          : Full feature frame with generate_target_weights applied.
    live_garch_vol : Fresh 1-day-ahead GARCH vol forecast using all history.
                     This is passed back to generate_target_weights to
                     replace the lagged vol on the last row, removing the
                     extra day of lag that would otherwise exist in live mode.
    """
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=LIVE_HISTORY_DAYS)).strftime("%Y-%m-%d")
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")

    price = market_feed.get_history(ticker, start, end)
    news = news_feed.get_news([ticker], lookback_minutes=LIVE_NEWS_LOOKBACK_MINUTES)

    if not news.empty:
        news = score_news_sentiment(news, finbert_model)
        aligned = align_news_to_prices(news, price.index)
    else:
        aligned = pd.DataFrame(columns=["date", "ticker", "sentiment_score"])

    feats = build_feature_frame(price, aligned)

    # Compute a fresh, single-point GARCH forecast using all available returns.
    # This uses data through the most recent close and is the best possible
    # vol estimate for today's trading decision.
    live_garch_vol = forecast_garch_vol_single(feats["ret"])

    # Re-run weight generation with the fresh vol injected on the last row
    feats = generate_target_weights(feats, live_garch_vol=live_garch_vol)

    return feats, live_garch_vol


def get_latest_live_signals(
    tickers: List[str],
    market_feed: MarketDataFeedBase,
    news_feed: NewsFeedBase,
    finbert_model,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, pd.DataFrame]]:
    target_weights: Dict[str, float] = {}
    confidence: Dict[str, float] = {}
    feature_frames: Dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        feats, live_garch_vol = build_live_features(ticker, market_feed, news_feed, finbert_model)
        feature_frames[ticker] = feats
        last = feats.iloc[-1]

        # Diagnostic — tells you exactly why each weight is what it is
        # Extract all scalars safely (avoid FutureWarning)
        diag_kelly        = last["kelly"].item()
        diag_part         = last["participation"].item()
        diag_garch_lag1   = last["garch_vol_lag1"].item()
        diag_vol_scale    = last["vol_target_scale"].item()
        diag_exp_ret      = last["exp_ret_annual"].item()
        diag_alpha        = last["alpha_score"].item()
        diag_target_w     = last["target_weight"].item()
        diag_garch_live   = float(live_garch_vol)  # already a float, but safe

        print(
            f"[{ticker}] "
            f"kelly={diag_kelly:.4f}  "
            f"participation={diag_part:.4f}  "
            f"garch_vol(live)={diag_garch_live:.4f}  "
            f"garch_vol(lag1)={diag_garch_lag1:.4f}  "
            f"vol_scale={diag_vol_scale:.4f}  "
            f"exp_ret={diag_exp_ret:.4f}  "
            f"alpha_score={diag_alpha:.4f}  "
            f"target_weight={diag_target_w:.4f}"
        )

        target_weights[ticker] = diag_target_w
        confidence[ticker]     = diag_part

    return target_weights, confidence, feature_frames


# =========================================================
# MAIN LOOPS
# =========================================================
def run_backtest():
    print("Loading FinBERT...")
    finbert = load_sentiment_model()
    historical_feed = YFinanceHistoricalFeed()

    if not os.path.exists(NEWS_CSV_PATH):
        raise FileNotFoundError(
            f"Missing {NEWS_CSV_PATH}. "
            "Create a CSV with columns: timestamp, ticker, headline"
        )

    news_df = pd.read_csv(NEWS_CSV_PATH)
    news_df["timestamp"] = pd.to_datetime(news_df["timestamp"], utc=True, errors="coerce")
    news_df["ticker"] = news_df["ticker"].astype(str).str.upper().str.strip()
    news_df["headline"] = news_df["headline"].astype(str).str.strip()
    news_df = news_df.dropna(subset=["timestamp", "ticker", "headline"])

    print(f"Building universe for {TICKERS} [{START_DATE} → {END_DATE}]...")
    if USE_GARCH and ARCH_AVAILABLE:
        print(
            f"GARCH rolling refits every {GARCH_REFIT_EVERY} days "
            f"(min obs = {GARCH_MIN_OBS}). This may take a minute."
        )

    per_ticker = prepare_universe(TICKERS, START_DATE, END_DATE, news_df, finbert, historical_feed)
    result = simulate_portfolio(per_ticker)
    benchmark = benchmark_buy_and_hold(per_ticker)

    print_metrics(result.metrics)
    plot_results(result, benchmark=benchmark)
    print("Backtest complete.")


def run_paper_or_live():
    print("Loading FinBERT...")
    finbert = load_sentiment_model()
    state_store = StateStore()
    risk = RiskManager()

    alpaca_ready = bool(ALPACA_API_KEY and ALPACA_SECRET_KEY)

    if TRADING_MODE == "paper":
        broker: BrokerBase = PaperBroker(INITIAL_CAPITAL)

        if alpaca_ready:
            market_feed: MarketDataFeedBase = AlpacaMarketDataFeed(
                ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=True
            )
            news_feed: NewsFeedBase = market_feed
            logger.info("Paper mode: Alpaca market data + news")
        else:
            market_feed = YFinanceHistoricalFeed()
            news_feed = YFinanceNewsFeed()
            logger.info("Paper mode: yfinance fallback (no Alpaca keys)")

    else:
        if not alpaca_ready:
            raise ValueError("Set ALPACA_API_KEY / ALPACA_SECRET_KEY before live mode.")
        broker = AlpacaBroker(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=ALPACA_PAPER)
        market_feed = AlpacaMarketDataFeed(ALPACA_API_KEY, ALPACA_SECRET_KEY, paper=ALPACA_PAPER)
        news_feed = market_feed

    # Load persisted state for real kill-switch tracking
    last_state = state_store.load()
    if last_state:
        logger.info("Loaded previous state from disk")

    while True:
        try:
            if not broker.is_market_open():
                logger.info("Market closed; waiting")
                if TRADING_MODE == "paper":
                    break
                time.sleep(LIVE_POLL_SECONDS)
                continue

            # ── 1. Prices & mark-to-market ──────────────────────────────
            latest_prices = market_feed.get_latest_prices(TICKERS)

            if hasattr(broker, "mark_prices"):
                broker.mark_prices(latest_prices)

            equity_before = broker.get_account_equity()
            if equity_before <= 0:
                equity_before = INITIAL_CAPITAL

            positions = broker.get_positions()
            current_w = current_weights_from_positions(positions, latest_prices, equity_before)

            # ── 2. Signals ───────────────────────────────────────────────
            target_weights, confidence, _frames = get_latest_live_signals(
                TICKERS, market_feed, news_feed, finbert
            )

            if all(w == 0.0 for w in target_weights.values()):
                logger.info("All target weights are zero — market regime unfavourable; no trades.")

            # ── 3. Risk filters ──────────────────────────────────────────
            target_weights = risk.enforce_weights(target_weights)
            target_weights = risk.cap_turnover(current_w, target_weights)

            # ── 4. Build & submit orders ─────────────────────────────────
            # FIX: exec_engine was missing in v2 (caused NameError crash)
            exec_engine = ExecutionEngine(broker, risk)

            broker.cancel_all_orders()

            orders = exec_engine.build_orders(
                current_weights=current_w,
                target_weights=target_weights,
                equity=equity_before,
                prices=latest_prices,
                confidence=confidence,
            )

            for order in orders:
                logger.info(
                    {
                        "ticker": order.ticker,
                        "side": order.side,
                        "qty": round(order.qty, 6),
                        "target_weight": round(order.target_weight, 6),
                        "current_weight": round(order.current_weight, 6),
                        "delta_weight": round(order.delta_weight, 6),
                        "confidence": round(order.confidence, 6),
                        "client_order_id": order.client_order_id,
                    }
                )
                broker.submit_order(order, latest_prices[order.ticker])

            # ── 5. Post-trade reconciliation ─────────────────────────────
            positions_after = broker.get_positions()
            equity_after = broker.get_account_equity()
            diffs = reconcile(target_weights, positions_after, latest_prices, equity_after)

            # ── 6. Real kill-switch computation ──────────────────────────
            # FIX: v1 and v2 hard-coded these as 0.0, so risk guards never fired.
            prev_equity = float(last_state.get("equity", equity_before))
            peak_equity = float(
                max(last_state.get("peak_equity", INITIAL_CAPITAL), equity_after)
            )

            daily_pnl_pct = (equity_after - prev_equity) / max(prev_equity, 1.0)
            drawdown_pct = (equity_after - peak_equity) / max(peak_equity, 1.0)

            logger.info(
                f"equity={equity_after:.2f}  prev={prev_equity:.2f}  "
                f"peak={peak_equity:.2f}  daily_pnl={daily_pnl_pct:.4%}  "
                f"drawdown={drawdown_pct:.4%}"
            )

            # ── 7. Persist state ─────────────────────────────────────────
            new_state = {
                "mode": TRADING_MODE,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "equity": equity_after,
                "peak_equity": peak_equity,
                "cash": broker.get_cash(),
                "positions": positions_after,
                "prices": latest_prices,
                "target_weights": target_weights,
                "weight_diffs": diffs,
                "daily_pnl_pct": daily_pnl_pct,
                "drawdown_pct": drawdown_pct,
            }
            state_store.save(new_state)
            last_state = new_state

            logger.info(
                f"saved_state equity={equity_after:.2f} "
                f"cash={broker.get_cash():.2f} "
                f"positions={positions_after}"
            )

            # ── 8. Kill switch ───────────────────────────────────────────
            if risk.should_halt(daily_pnl_pct=daily_pnl_pct, drawdown_pct=drawdown_pct):
                logger.warning("Kill switch activated — flattening portfolio")
                broker.cancel_all_orders()
                flat_orders = exec_engine.build_orders(
                    current_weights=current_weights_from_positions(
                        broker.get_positions(), latest_prices, broker.get_account_equity()
                    ),
                    target_weights={t: 0.0 for t in TICKERS},
                    equity=broker.get_account_equity(),
                    prices=latest_prices,
                )
                exec_engine.execute_orders(flat_orders, latest_prices)
                break

            if TRADING_MODE == "paper":
                break

            time.sleep(LIVE_POLL_SECONDS)

        except KeyboardInterrupt:
            print("Stopped by user.")
            break
        except Exception as exc:
            logger.exception(f"Live loop error: {exc}")
            print(f"Error: {exc}")
            break


def main():
    print("=" * 72)
    print("SENTIMENT + MOMENTUM PORTFOLIO SYSTEM  (v3 – GARCH)")
    print(f"MODE        = {TRADING_MODE.upper()}")
    print(f"GARCH       = {'enabled' if (USE_GARCH and ARCH_AVAILABLE) else 'disabled (rolling std fallback)'}")
    print(f"MIN_KELLY   = {MIN_KELLY}")
    print("=" * 72)

    if TRADING_MODE == "backtest":
        run_backtest()
    elif TRADING_MODE in {"paper", "live"}:
        if TRADING_MODE == "live" and not ALPACA_API_KEY:
            raise ValueError("Set ALPACA_API_KEY / ALPACA_SECRET_KEY before live mode.")
        run_paper_or_live()
    else:
        raise ValueError("TRADING_MODE must be backtest, paper, or live")

    print("Done.")


if __name__ == "__main__":
    main()