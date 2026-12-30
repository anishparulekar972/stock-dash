import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(close: pd.Series, benchmark: pd.Series | None = None):
    ret = close.pct_change()
    X = pd.DataFrame(index=close.index)

    for lag in range(1, 6):
        X[f"lag_{lag}"] = ret.shift(lag)

    X["vol_5"] = ret.shift(1).rolling(5).std()
    X["vol_20"] = ret.shift(1).rolling(20).std()
    X["ema_ratio_10"] = (close.shift(1) / close.shift(1).ewm(span=10).mean()) - 1
    X["ema_ratio_20"] = (close.shift(1) / close.shift(1).ewm(span=20).mean()) - 1
    X["rsi_14"] = _compute_rsi(close.shift(1), 14) / 100.0

    if benchmark is not None and len(benchmark) > 20:
        b_ret = benchmark.reindex(close.index).ffill().pct_change()
        X["bench_lag_1"] = b_ret.shift(1)
        X["bench_lag_5"] = b_ret.shift(1).rolling(5).mean()

    data = X.copy()
    data["target"] = ret
    data = data.dropna()
    return ret.dropna(), data.drop(columns=["target"]), data["target"]


def _new_model():
    return HistGradientBoostingRegressor(
        max_iter=150,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=42,
        loss="squared_error",
    )


def walk_forward_backtest(close: pd.Series, benchmark: pd.Series | None = None):
    _, X, y = build_features(close, benchmark)
    if len(X) < 60:
        empty = pd.Series(dtype=float)
        return {
            "mae_model": np.nan,
            "mae_base": np.nan,
            "dir_acc": np.nan,
            "oos_df": pd.DataFrame(),
            "strat_curve": empty,
            "bh_curve": empty,
        }

    model_err, base_err, dir_hits, total = [], [], 0, 0
    oos_rows = []

    for tr, te in TimeSeriesSplit(n_splits=5).split(X):
        model = _new_model().fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        actual = y.iloc[te]

        model_err.append(mean_absolute_error(actual.values, pred))
        base_err.append(mean_absolute_error(actual.values, np.zeros_like(actual.values)))
        dir_hits += int(np.sum(np.sign(pred) == np.sign(actual.values)))
        total += len(actual)

        signal = (pred > 0).astype(float)
        strat_ret = signal * actual.values
        for dt, r_actual, r_strat, p_val, sig in zip(
            actual.index, actual.values, strat_ret, pred, signal
        ):
            oos_rows.append(
                {
                    "date": dt,
                    "actual": float(r_actual),
                    "pred": float(p_val),
                    "signal": float(sig),
                    "strat_ret": float(r_strat),
                }
            )

    oos_df = pd.DataFrame(oos_rows).set_index("date").sort_index()
    oos_df = oos_df[~oos_df.index.duplicated(keep="last")]

    strat_curve = (1.0 + oos_df["strat_ret"]).cumprod() * 100.0
    bh_curve = (1.0 + oos_df["actual"]).cumprod() * 100.0

    return {
        "mae_model": float(np.mean(model_err)),
        "mae_base": float(np.mean(base_err)),
        "dir_acc": (dir_hits / total) * 100.0,
        "oos_df": oos_df,
        "strat_curve": strat_curve,
        "bh_curve": bh_curve,
    }


def forecast(close: pd.Series, days: int, benchmark: pd.Series | None = None):
    _, X, y = build_features(close, benchmark)
    model_mid = _new_model().fit(X, y)

    train_resid_std = float(np.std(y - model_mid.predict(X)))
    if not np.isfinite(train_resid_std) or train_resid_std == 0:
        train_resid_std = float(close.pct_change().dropna().std())

    hist_close = close.copy()
    last_bench_1 = X["bench_lag_1"].iloc[-1] if "bench_lag_1" in X.columns else None
    last_bench_5 = X["bench_lag_5"].iloc[-1] if "bench_lag_5" in X.columns else None

    dates = pd.bdate_range(close.index[-1], periods=days + 1)[1:]
    mid_prices, low_prices, high_prices = [], [], []
    cum_price = float(close.iloc[-1])

    for step, dt in enumerate(dates, start=1):
        ret_s = hist_close.pct_change().dropna()
        row = {f"lag_{i}": float(ret_s.iloc[-i]) for i in range(1, 6)}
        row["vol_5"] = float(ret_s.tail(5).std())
        row["vol_20"] = float(ret_s.tail(20).std())
        row["ema_ratio_10"] = float(hist_close.iloc[-1] / hist_close.ewm(span=10).mean().iloc[-1] - 1)
        row["ema_ratio_20"] = float(hist_close.iloc[-1] / hist_close.ewm(span=20).mean().iloc[-1] - 1)
        row["rsi_14"] = float(_compute_rsi(hist_close, 14).iloc[-1] / 100.0)
        if last_bench_1 is not None:
            row["bench_lag_1"] = float(last_bench_1)
            row["bench_lag_5"] = float(last_bench_5)

        pred_r = float(model_mid.predict(pd.DataFrame([row], columns=X.columns))[0])
        cum_price *= 1.0 + pred_r
        hist_close.loc[dt] = cum_price

        band = 1.28 * train_resid_std * np.sqrt(step)
        mid_prices.append(cum_price)
        low_prices.append(cum_price * (1.0 - band))
        high_prices.append(cum_price * (1.0 + band))

    return pd.DataFrame(
        {"forecast": mid_prices, "lower": low_prices, "upper": high_prices},
        index=dates,
    )