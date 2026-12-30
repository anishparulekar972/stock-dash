import io
from functools import lru_cache
from dash import Dash, Input, Output, State, ctx, dcc, html
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf

from analytics import compute_risk_metrics, drawdown_series, format_compact_number
from model import forecast, walk_forward_backtest
from storage import load_cached_history, parse_uploaded_csv

app = Dash(__name__)
server = app.server

PRESETS = ["TCS.NS", "RELIANCE.NS", "INFY.NS", "AAPL", "MSFT", "NVDA"]
PRESET_MAP = {t.replace(".", "_"): t for t in PRESETS}


def field(label, control):
    return html.Div([html.Label(label), control], className="field")


@lru_cache(maxsize=64)
def fetch_fundamentals(ticker: str) -> dict:
    t = yf.Ticker(ticker)
    info, fast = {}, {}
    try:
        info = t.info or {}
    except Exception:
        pass
    try:
        fast = dict(t.fast_info) if t.fast_info is not None else {}
    except Exception:
        pass

    return {
        "name": info.get("shortName") or info.get("longName") or ticker,
        "sector": info.get("sector") or "N/A",
        "market_cap": info.get("marketCap") or fast.get("market_cap"),
        "pe": info.get("trailingPE"),
        "forward_pe": info.get("forwardPE"),
        "pb": info.get("priceToBook"),
        "div_yield": (info.get("dividendYield") * 100.0) if info.get("dividendYield") else None,
        "high_52w": info.get("fiftyTwoWeekHigh") or fast.get("year_high"),
        "low_52w": info.get("fiftyTwoWeekLow") or fast.get("year_low"),
    }


def benchmark_for(ticker: str) -> str:
    return "^NSEI" if ticker.endswith((".NS", ".BO")) else "^GSPC"


def currency_symbol(ticker: str) -> str:
    return "₹" if ticker.endswith((".NS", ".BO")) else "$"


app.layout = html.Div(
    [
        dcc.Store(id="csv-store"),
        html.Div(
            [
                html.H1("Stock Dash"),
                html.P(
                    "Price trends, walk-forward backtests, risk metrics, and peer comparisons",
                    className="subtitle",
                ),
            ],
            className="header",
        ),
        html.Div(
            [
                html.Div(
                    [
                        field("Ticker (NSE: .NS / US)", dcc.Input(id="ticker", value="TCS.NS")),
                        field(
                            "Training history",
                            dcc.Dropdown(["1y", "2y", "5y"], "2y", id="period", clearable=False),
                        ),
                        field(
                            "Forecast days",
                            dcc.Input(id="days", type="number", value=7, min=1, max=30),
                        ),
                        field(
                            "Chart style",
                            dcc.Dropdown(
                                ["Candlestick", "Line"],
                                "Candlestick",
                                id="chart-type",
                                clearable=False,
                            ),
                        ),
                        html.Button("Analyse", id="btn", n_clicks=0),
                    ],
                    className="controls",
                ),
                html.Div(
                    [
                        html.Span("Quick picks:", className="chip-label"),
                        *[
                            html.Button(
                                t,
                                id=f"chip-{t.replace('.', '_')}",
                                className="chip",
                                n_clicks=0,
                            )
                            for t in PRESETS
                        ],
                        dcc.Upload(
                            id="csv-upload",
                            children=html.Button("Upload CSV", type="button", className="chip"),
                            accept=".csv",
                        ),
                        html.Button("Clear CSV", id="clear-csv", type="button", className="chip ghost"),
                        dcc.Checklist(
                            id="overlays",
                            options=[
                                {"label": "EMA 20", "value": "ema20"},
                                {"label": "EMA 50", "value": "ema50"},
                                {"label": "Bollinger Bands", "value": "bb"},
                            ],
                            value=["ema20"],
                            inline=True,
                            className="overlays",
                        ),
                    ],
                    className="toolbar",
                ),
            ],
            className="card",
        ),
        dcc.Loading(
            [
                html.Div(id="status-banner"),
                html.Div(id="score", className="metrics"),
                dcc.Tabs(
                    id="tabs",
                    value="tab-overview",
                    className="tabs",
                    children=[
                        dcc.Tab(label="Overview & Forecast", value="tab-overview"),
                        dcc.Tab(label="Backtest & Risk", value="tab-backtest"),
                        dcc.Tab(label="Fundamentals & Comparison", value="tab-compare"),
                    ],
                ),
                html.Div(id="tab-content"),
            ]
        ),
    ],
    className="container",
)


@app.callback(
    Output("ticker", "value"),
    [Input(f"chip-{t.replace('.', '_')}", "n_clicks") for t in PRESETS],
    prevent_initial_call=True,
)
def pick_preset(*_):
    triggered = ctx.triggered_id
    if triggered and triggered.startswith("chip-"):
        return PRESET_MAP.get(triggered.removeprefix("chip-"), "TCS.NS")
    return "TCS.NS"


@app.callback(
    Output("csv-store", "data"),
    Output("status-banner", "children"),
    Input("csv-upload", "contents"),
    Input("clear-csv", "n_clicks"),
    State("csv-upload", "filename"),
    prevent_initial_call=True,
)
def handle_csv(contents, _, filename):
    if ctx.triggered_id == "clear-csv":
        return None, html.Div("Cleared CSV. Using 24-hour disk cache / Yahoo Finance.", className="warn")
    if not contents:
        return None, []
    try:
        df = parse_uploaded_csv(contents)
    except Exception as exc:
        return None, html.Div(f"Could not parse CSV '{filename}': {exc}", className="error")
    if len(df) < 100:
        return None, html.Div(
            f"'{filename}' needs at least 100 rows with a Close column.", className="error"
        )
    payload = df.reset_index().to_json(date_format="iso", orient="split")
    return payload, html.Div(f"Loaded offline CSV: {filename}", className="warn")


@app.callback(
    Output("score", "children"),
    Output("status-banner", "children", allow_duplicate=True),
    Output("tab-content", "children"),
    Input("btn", "n_clicks"),
    Input("csv-store", "data"),
    Input("tabs", "value"),
    Input("chart-type", "value"),
    Input("overlays", "value"),
    State("ticker", "value"),
    State("period", "value"),
    State("days", "value"),
    prevent_initial_call="initial_duplicate",
)
def render_dashboard(_, csv_data, active_tab, chart_type, overlays, ticker, period, days):
    sym = (ticker or "").strip().upper() or "TCS.NS"
    days = int(days) if days and 1 <= int(days) <= 30 else None
    if not days:
        return [], html.Div("Please enter forecast days between 1 and 30.", className="error"), None

    using_csv = bool(csv_data)
    try:
        if using_csv:
            raw = pd.read_json(io.StringIO(csv_data), orient="split")
            df = raw.set_index(raw.columns[0])
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df.sort_index()
        else:
            df = load_cached_history(sym, period)
    except Exception as exc:
        return [], html.Div(f"Could not load data for {sym}: {exc}", className="error"), None

    if df is None or len(df) < 100:
        return (
            [],
            html.Div(
                f"Not enough history found for '{sym}'. Use .NS for NSE stocks, valid US tickers, or upload a CSV.",
                className="error",
            ),
            None,
        )

    close = df["Close"]
    bench_sym = benchmark_for(sym)
    bench_df = pd.DataFrame() if using_csv else load_cached_history(bench_sym, period)
    bench_close = bench_df["Close"] if not bench_df.empty else None
    cur = "CSV " if using_csv else currency_symbol(sym)

    bt = walk_forward_backtest(close, bench_close)
    fc = forecast(close, days, bench_close)
    risk = compute_risk_metrics(close.pct_change())

    change_pct = (fc["forecast"].iloc[-1] / close.iloc[-1] - 1) * 100
    delta_cls = "pos" if change_pct >= 0 else "neg"
    beats_base = bt["mae_model"] < bt["mae_base"]
    err_note = "beats baseline" if beats_base else "trails baseline (use caution)"

    score_cards = [
        html.Div(
            [html.Span("Last close"), html.H3(f"{cur}{close.iloc[-1]:,.2f}"), html.Small(sym)],
            className="card",
        ),
        html.Div(
            [
                html.Span(f"{days}-day forecast"),
                html.H3(f"{change_pct:+.2f}%", className=delta_cls),
                html.Small(f"{cur}{fc['forecast'].iloc[-1]:,.2f}"),
            ],
            className="card",
        ),
        html.Div(
            [
                html.Span("Model MAE / Dir. Acc."),
                html.H3(f"{bt['mae_model']:.4f} · {bt['dir_acc']:.1f}%"),
                html.Small(f"vs {bt['mae_base']:.4f} ({err_note})"),
            ],
            className="card",
        ),
        html.Div(
            [
                html.Span("Sharpe / Max DD"),
                html.H3(f"{risk['sharpe']:.2f} · {risk['max_drawdown']:.1f}%"),
                html.Small(f"Ann. vol: {risk['ann_vol']:.1f}%"),
            ],
            className="card",
        ),
    ]

    banner_parts = []
    if using_csv:
        banner_parts.append(html.Div("Source: Uploaded CSV (offline mode).", className="warn"))
    if not beats_base:
        banner_parts.append(
            html.Div(
                "Forecast note: Walk-forward MAE currently trails the no-change baseline; treat directional calls as exploratory.",
                className="warn",
            )
        )

    if active_tab == "tab-overview":
        view = df.tail(180)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.78, 0.22],
        )

        if chart_type == "Candlestick":
            fig.add_trace(
                go.Candlestick(
                    x=view.index,
                    open=view["Open"],
                    high=view["High"],
                    low=view["Low"],
                    close=view["Close"],
                    name=sym,
                    increasing_line_color="#10b981",
                    decreasing_line_color="#ef4444",
                ),
                row=1,
                col=1,
            )
        else:
            fig.add_trace(
                go.Scatter(x=view.index, y=view["Close"], name="Close", line=dict(color="#4f46e5", width=2.4)),
                row=1,
                col=1,
            )

        if "ema20" in (overlays or []):
            fig.add_trace(
                go.Scatter(
                    x=view.index,
                    y=close.ewm(span=20).mean().tail(180),
                    name="EMA 20",
                    line=dict(color="#f59e0b", width=1.6),
                ),
                row=1,
                col=1,
            )
        if "ema50" in (overlays or []):
            fig.add_trace(
                go.Scatter(
                    x=view.index,
                    y=close.ewm(span=50).mean().tail(180),
                    name="EMA 50",
                    line=dict(color="#0ea5e9", width=1.6),
                ),
                row=1,
                col=1,
            )
        if "bb" in (overlays or []):
            sma = close.rolling(20).mean().tail(180)
            std = close.rolling(20).std().tail(180)
            fig.add_trace(
                go.Scatter(
                    x=view.index,
                    y=sma + 2 * std,
                    line=dict(color="#94a3b8", width=1, dash="dash"),
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=view.index,
                    y=sma - 2 * std,
                    name="Bollinger Band",
                    fill="tonexty",
                    fillcolor="rgba(148, 163, 184, 0.12)",
                    line=dict(color="#94a3b8", width=1, dash="dash"),
                ),
                row=1,
                col=1,
            )

        anchor = pd.DataFrame(
            {"forecast": [close.iloc[-1]], "lower": [close.iloc[-1]], "upper": [close.iloc[-1]]},
            index=[close.index[-1]],
        )
        fc_plot = pd.concat([anchor, fc])
        fig.add_trace(
            go.Scatter(x=fc_plot.index, y=fc_plot["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=fc_plot.index,
                y=fc_plot["lower"],
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.16)",
                line=dict(width=0),
                name="p10–p90 range",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=fc_plot.index,
                y=fc_plot["forecast"],
                name="Forecast",
                line=dict(color="#10b981", width=2.8, dash="dot"),
            ),
            row=1,
            col=1,
        )

        vol_colors = ["#10b981" if c >= o else "#ef4444" for c, o in zip(view["Close"], view["Open"])]
        fig.add_trace(
            go.Bar(x=view.index, y=view["Volume"], marker_color=vol_colors, name="Volume", opacity=0.6),
            row=2,
            col=1,
        )
        fig.update_layout(
            template="plotly_white",
            hovermode="x unified",
            height=580,
            xaxis_rangeslider_visible=False,
            margin=dict(l=40, r=20, t=40, b=30),
            legend=dict(orientation="h", y=1.08),
        )
        content = html.Div([dcc.Graph(figure=fig)], className="card")

    elif active_tab == "tab-backtest":
        oos_df = bt["oos_df"]
        strat_risk = compute_risk_metrics(oos_df["strat_ret"]) if not oos_df.empty else {}
        bh_risk = compute_risk_metrics(oos_df["actual"]) if not oos_df.empty else {}

        eq_fig = go.Figure()
        eq_fig.add_trace(
            go.Scatter(x=bt["strat_curve"].index, y=bt["strat_curve"], name="Signal Strategy", line=dict(color="#4f46e5", width=2.4))
        )
        eq_fig.add_trace(
            go.Scatter(x=bt["bh_curve"].index, y=bt["bh_curve"], name="Buy & Hold", line=dict(color="#64748b", width=2, dash="dash"))
        )
        eq_fig.update_layout(
            template="plotly_white",
            title="Walk-Forward Out-of-Sample Equity Curve (Base = 100)",
            hovermode="x unified",
            height=380,
            margin=dict(l=40, r=20, t=48, b=30),
        )

        dd_fig = go.Figure()
        dd_fig.add_trace(
            go.Scatter(
                x=drawdown_series(oos_df["strat_ret"]).index,
                y=drawdown_series(oos_df["strat_ret"]),
                name="Strategy Drawdown %",
                fill="tozeroy",
                line=dict(color="#ef4444", width=1.6),
            )
        )
        dd_fig.add_trace(
            go.Scatter(
                x=drawdown_series(oos_df["actual"]).index,
                y=drawdown_series(oos_df["actual"]),
                name="Buy & Hold Drawdown %",
                line=dict(color="#94a3b8", width=1.4, dash="dot"),
            )
        )
        dd_fig.update_layout(
            template="plotly_white",
            title="Out-of-Sample Drawdown (%)",
            hovermode="x unified",
            height=280,
            margin=dict(l=40, r=20, t=44, b=30),
        )

        summary_table = html.Table(
            [
                html.Thead(html.Tr([html.Th("Metric"), html.Th("Signal Strategy"), html.Th("Buy & Hold")])),
                html.Tbody(
                    [
                        html.Tr([html.Td("Annualized Return"), html.Td(f"{strat_risk.get('ann_return', 0):.1f}%"), html.Td(f"{bh_risk.get('ann_return', 0):.1f}%")]),
                        html.Tr([html.Td("Annualized Volatility"), html.Td(f"{strat_risk.get('ann_vol', 0):.1f}%"), html.Td(f"{bh_risk.get('ann_vol', 0):.1f}%")]),
                        html.Tr([html.Td("Sharpe Ratio"), html.Td(f"{strat_risk.get('sharpe', 0):.2f}"), html.Td(f"{bh_risk.get('sharpe', 0):.2f}")]),
                        html.Tr([html.Td("Max Drawdown"), html.Td(f"{strat_risk.get('max_drawdown', 0):.1f}%"), html.Td(f"{bh_risk.get('max_drawdown', 0):.1f}%")]),
                        html.Tr([html.Td("Positive Days"), html.Td(f"{strat_risk.get('win_rate', 0):.1f}%"), html.Td(f"{bh_risk.get('win_rate', 0):.1f}%")]),
                    ]
                ),
            ],
            className="table",
        )
        content = html.Div(
            [
                html.Div([dcc.Graph(figure=eq_fig)], className="card"),
                html.Div([dcc.Graph(figure=dd_fig)], className="card"),
                html.Div([summary_table], className="card"),
            ],
            className="stack",
        )

    else:
        sym_cur = currency_symbol(sym)
        fund = fetch_fundamentals(sym)
        fund_items = [
            ("Company", fund["name"]),
            ("Sector", fund["sector"]),
            ("Market Cap", format_compact_number(fund["market_cap"], sym_cur)),
            ("Trailing P/E", f"{fund['pe']:.2f}" if fund["pe"] else "N/A"),
            ("Forward P/E", f"{fund['forward_pe']:.2f}" if fund["forward_pe"] else "N/A"),
            ("P/B Ratio", f"{fund['pb']:.2f}" if fund["pb"] else "N/A"),
            ("Div. Yield", f"{fund['div_yield']:.2f}%" if fund["div_yield"] else "N/A"),
            (
                "52W Range",
                f"{sym_cur}{fund['low_52w']:,.2f} – {sym_cur}{fund['high_52w']:,.2f}"
                if fund["high_52w"] and fund["low_52w"]
                else "N/A",
            ),
        ]
        fund_grid = html.Div(
            [html.Div([html.Span(k), html.Strong(v)], className="kv") for k, v in fund_items],
            className="kv-grid",
        )

        peers = [sym, bench_sym] + [p for p in PRESETS if p != sym][:3]
        series_map = {}
        for p in peers:
            try:
                pdf = close if (p == sym and using_csv) else load_cached_history(p, period)["Close"]
                if pdf is not None and not pdf.empty:
                    series_map[p] = pdf
            except Exception:
                continue

        price_df = pd.DataFrame(series_map).dropna(how="all").ffill()
        norm_df = (price_df / price_df.iloc[0]) * 100.0 if not price_df.empty else pd.DataFrame()

        comp_fig = go.Figure()
        for col in norm_df.columns:
            comp_fig.add_trace(go.Scatter(x=norm_df.index, y=norm_df[col], name=col, mode="lines"))
        comp_fig.update_layout(
            template="plotly_white",
            title=f"Normalized Performance vs Benchmark ({bench_sym}, Base = 100)",
            hovermode="x unified",
            height=380,
            margin=dict(l=40, r=20, t=48, b=30),
        )

        corr = price_df.pct_change().dropna().corr() if len(price_df) > 20 else pd.DataFrame()
        corr_fig = go.Figure(
            data=go.Heatmap(
                z=corr.values if not corr.empty else [],
                x=list(corr.columns),
                y=list(corr.index),
                colorscale="RdBu",
                zmid=0,
                text=corr.round(2).values if not corr.empty else [],
                texttemplate="%{text}",
            )
        )
        corr_fig.update_layout(
            template="plotly_white",
            title="Daily Return Correlation Matrix",
            height=360,
            margin=dict(l=60, r=20, t=48, b=40),
        )

        content = html.Div(
            [
                html.Div([fund_grid], className="card"),
                html.Div([dcc.Graph(figure=comp_fig)], className="card"),
                html.Div([dcc.Graph(figure=corr_fig)], className="card"),
            ],
            className="stack",
        )

    return score_cards, banner_parts, content


if __name__ == "__main__":
    app.run(debug=True)