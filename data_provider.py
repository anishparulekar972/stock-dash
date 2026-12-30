import os
from functools import lru_cache
import pandas as pd
import requests
import yfinance as yf


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")


@lru_cache(maxsize=128)
def get_history(ticker: str, period: str = "2y", provider: str = "auto") -> pd.DataFrame:
    sym = ticker.strip().upper()
    td_key = os.getenv("TWELVEDATA_API_KEY")
    av_key = os.getenv("ALPHAVANTAGE_API_KEY")

    if provider == "twelvedata" or (provider == "auto" and td_key and not sym.endswith((".NS", ".BO"))):
        df = _fetch_twelvedata(sym, period, td_key)
        if not df.empty:
            return df

    if provider == "alphavantage" or (provider == "auto" and av_key and not sym.endswith((".NS", ".BO"))):
        df = _fetch_alphavantage(sym, av_key)
        if not df.empty:
            return df

    raw = yf.Ticker(sym).history(period=period)
    return _normalize_ohlcv(raw) if raw is not None and not raw.empty else pd.DataFrame()


def _fetch_twelvedata(symbol: str, period: str, api_key: str) -> pd.DataFrame:
    size_map = {"1y": 260, "2y": 520, "5y": 1300}
    resp = requests.get(
        "https://api.twelvedata.com/time_series",
        params={"symbol": symbol, "interval": "1day", "outputsize": size_map.get(period, 520), "apikey": api_key},
        timeout=15,
    )
    data = resp.json() if resp.ok else {}
    values = data.get("values") or []
    if not values:
        return pd.DataFrame()
    df = pd.DataFrame(values)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    return _normalize_ohlcv(df)


def _fetch_alphavantage(symbol: str, api_key: str) -> pd.DataFrame:
    resp = requests.get(
        "https://www.alphavantage.co/query",
        params={"function": "TIME_SERIES_DAILY", "symbol": symbol, "outputsize": "full", "apikey": api_key},
        timeout=15,
    )
    data = resp.json() if resp.ok else {}
    series = data.get("Time Series (Daily)") or {}
    if not series:
        return pd.DataFrame()
    rows = []
    for dt, vals in series.items():
        rows.append(
            {
                "Date": dt,
                "Open": float(vals["1. open"]),
                "High": float(vals["2. high"]),
                "Low": float(vals["3. low"]),
                "Close": float(vals["4. close"]),
                "Volume": float(vals["5. volume"]),
            }
        )
    df = pd.DataFrame(rows).set_index("Date")
    return _normalize_ohlcv(df)