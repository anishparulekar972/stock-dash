import numpy as np
import pandas as pd


def compute_risk_metrics(returns: pd.Series, trading_days: int = 252) -> dict:
    r = returns.dropna()
    if r.empty:
        return {
            "ann_return": np.nan,
            "ann_vol": np.nan,
            "sharpe": np.nan,
            "max_drawdown": np.nan,
            "win_rate": np.nan,
        }

    equity = (1.0 + r).cumprod()
    drawdown = (equity / equity.cummax()) - 1.0

    ann_return = float(equity.iloc[-1] ** (trading_days / max(len(r), 1)) - 1.0)
    ann_vol = float(r.std() * np.sqrt(trading_days))
    sharpe = float((r.mean() / r.std()) * np.sqrt(trading_days)) if r.std() > 0 else np.nan
    max_drawdown = float(drawdown.min())
    win_rate = float((r > 0).mean() * 100.0)

    return {
        "ann_return": ann_return * 100.0,
        "ann_vol": ann_vol * 100.0,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown * 100.0,
        "win_rate": win_rate,
    }


def drawdown_series(returns: pd.Series) -> pd.Series:
    r = returns.dropna()
    if r.empty:
        return pd.Series(dtype=float)
    equity = (1.0 + r).cumprod()
    return ((equity / equity.cummax()) - 1.0) * 100.0


def format_compact_number(val, prefix: str = "") -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    num = float(val)
    abs_num = abs(num)
    if abs_num >= 1e12:
        return f"{prefix}{num / 1e12:.2f}T"
    if abs_num >= 1e9:
        return f"{prefix}{num / 1e9:.2f}B"
    if abs_num >= 1e7:
        return f"{prefix}{num / 1e7:.2f}Cr"
    if abs_num >= 1e5:
        return f"{prefix}{num / 1e5:.2f}L"
    return f"{prefix}{num:,.2f}"