# Stock Dash

An interactive Plotly Dash web application for exploring Indian (NSE) and US equities, running walk-forward out-of-sample backtests, inspecting risk metrics, and comparing peers—with 24-hour disk caching and offline CSV upload support.

## Features

- **Overview & Forecast Tab**
  - Candlestick and line charts with a volume subplot and automatic currency formatting (`₹` for `.NS`/`.BO` tickers, `$` for US tickers).
  - Toggleable overlays: **EMA 20**, **EMA 50**, and **Bollinger Bands**.
  - Recursive multi-step forecast (`HistGradientBoostingRegressor` with lag returns, rolling volatility, EMA ratios, RSI, and benchmark return features) plus a shaded `p10–p90` uncertainty range.
  - Baseline-gated warning banner whenever walk-forward MAE trails the no-change baseline.
- **Backtest & Risk Tab**
  - 5-fold `TimeSeriesSplit` walk-forward evaluation (`MAE`, directional accuracy, and signal-vs-buy-and-hold equity curve).
  - Out-of-sample drawdown chart and comparison table (annualized return, annualized volatility, Sharpe ratio, max drawdown, and positive-day win rate).
- **Fundamentals & Comparison Tab**
  - Company metadata strip (sector, market cap, trailing/forward P/E, P/B, dividend yield, 52-week range) with safe fallbacks.
  - Normalized performance (`Base = 100`) against `^NSEI` or `^GSPC` and a daily return correlation heatmap.
- **Caching & Offline Mode**
  - 24-hour local CSV disk cache under `cache/` to reduce repeated Yahoo Finance pulls.
  - **Upload CSV** and **Clear CSV** controls to run analysis offline across all tabs.

## Project Structure

```text
stock-dash/
├── app.py              # Dash layout, callbacks, tabs, and Plotly figures
├── model.py            # Feature engineering, walk-forward CV, and forecasting
├── analytics.py        # Risk metrics, drawdown series, and number formatting
├── storage.py          # 24-hour disk cache and CSV upload parser
└── assets/
    └── styles.css      # App styling
```

## Setup & Run

1. Clone the repository and enter the project folder:
   ```bash
   git clone git@github.com:anishparulekar972/stock-dash.git
   cd stock-dash
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   # macOS / Linux
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install dash plotly pandas numpy yfinance scikit-learn
   ```
4. Start the app:
   ```bash
   python app.py
   ```
   Open the local URL shown in the terminal (typically `http://127.0.0.1:8050/`).

## Notes & Limitations

- **Not financial advice:** Short-term equity return forecasting is inherently noisy; treat model outputs and backtests as exploratory/educational.
- **Data source caveats:** Live market data and fundamentals are fetched via `yfinance` (unofficial endpoints), so some metadata fields may return `N/A` or experience rate limits.
- **Git hygiene:** Keep `cache/`, `venv/`, and `__pycache__/` in `.gitignore`.
