import base64
import io
import re
from pathlib import Path
import pandas as pd
import yfinance as yf

CACHE_DIR = Path("cache")
OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


def load_cached_history(ticker: str, period: str, ttl_hours: int = 24) -> pd.DataFrame:
    CACHE_DIR.mkdir(exist_ok=True)
    safe_sym = re.sub(r"[^A-Za-z0-9_-]", "_", ticker.strip().upper())
    path = CACHE_DIR / f"{safe_sym}_{period}.csv"

    if path.exists() and (pd.Timestamp.now().timestamp() - path.stat().st_mtime) < ttl_hours * 3600:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index).tz_localize(None)
        return df.sort_index()

    raw = yf.Ticker(ticker.strip().upper()).history(period=period)
    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()[OHLCV_COLS].dropna(how="all")
    df.to_csv(path)
    return df


def parse_uploaded_csv(contents: str) -> pd.DataFrame:
    _, b64 = contents.split(",", 1)
    raw = pd.read_csv(io.StringIO(base64.b64decode(b64).decode("utf-8-sig")))
    cols = {c.lower().strip(): c for c in raw.columns}

    date_col = next((cols[k] for k in ("date", "datetime", "timestamp") if k in cols), raw.columns[0])
    raw[date_col] = pd.to_datetime(raw[date_col])
    raw = raw.set_index(date_col).sort_index()
    raw.index = pd.to_datetime(raw.index).tz_localize(None)

    close = pd.to_numeric(raw[cols["close"]], errors="coerce") if "close" in cols else pd.Series(dtype=float)
    out = pd.DataFrame(index=raw.index)
    out["Close"] = close
    for col in ("Open", "High", "Low"):
        key = col.lower()
        out[col] = pd.to_numeric(raw[cols[key]], errors="coerce") if key in cols else close
    out["Volume"] = (
        pd.to_numeric(raw[cols["volume"]], errors="coerce").fillna(0)
        if "volume" in cols
        else 0.0
    )
    return out[OHLCV_COLS].dropna(subset=["Close"])