# Public
My public repository

# Quantitative Trading Research

A personal collection of tools and notebooks for developing, backtesting,
and validating systematic trading strategies on cryptocurrency perpetual
futures data. Built using LLM-assisted development.

---

## What's Here

| File | What it does |
|---|---|
| `simplified_notebook.ipynb` | Main research notebook — signal → backtest → WFO in one place |
| `linear_model_robust.ipynb` | Linear model pipeline with walk-forward validation |
| `agent.py` + `template_runtime.py` + `Script_template.py` | Automated strategy generation agent (Telegram-controlled) |
| `analyze_nt_wfo_grid.py` | Analyses NinjaTrader WFO grid CSV exports |

---

## simplified_notebook.ipynb

The active research notebook. You define a strategy in a single cell (Cell 3), and the rest runs automatically.

**How it works:**
- **Cell 1** — Global config: timeframe, capital, fees per coin, vol-target %, OOS cutoff date, WFO settings
- **Cell 2** — Data loader: auto-discovers `.parquet` OHLCV files, loads funding rates, applies IS/OOS split
- **Cell 3** — ★ Strategy cell: the only cell you edit. Define `build_indicators()`, `compute_signal()`, `run_signal_on_frame()`. The engine expects `signal` (+1 / -1 / 0) and `stop_price`
- **Cell 4** — Engine: Carver-style volatility targeting, 1-bar execution lag, per-side fees, Binance funding rate costs
- **Cell 5** — Sanity run: default params across all coins, pooled equity check
- **Cell 6** — WFO engine: rolling walk-forward, per-coin parameter selection, multiprocessing support
- **Cell 7** — Parameter analysis: how often each param value was selected, avg OOS Sharpe per value
- **Cell 8** — Equity charts: stitched OOS curve, normalised vs vol-targeted B&H, per-coin breakdown, WFE

**Key design decisions:**
- No lookahead: signal at bar `t` uses only data through bar `t-1`; position goes live at bar `t+1`
- Vol targeting: position sized so daily cash P&L volatility = `ANNUAL_VOL_TARGET_PCT / sqrt(365) * CAPITAL`
- WFO fitness options: Sharpe (default), net PnL, or PnL/avg-drawdown
- Multiprocessing uses `spawn` start method — safe on Windows and in Jupyter

**Requires:** `.parquet` OHLCV files named `{SYMBOL}_{TIMEFRAME}.parquet` (e.g. `BTCUSDT_4h.parquet`). Funding rate files optional (`{SYMBOL}_Funding.parquet`).

---

## linear_model_robust.ipynb

The most analytically rigorous notebook. Trains regularized linear models (Ridge/Lasso) to predict forward returns from engineered features, with proper walk-forward validation throughout.

**Includes:**
- Feature engineering from OHLCV + funding rate data
- `StandardScaler + Ridge/Lasso` scikit-learn pipeline
- Walk-forward cross-validation (no in-sample leakage)
- Robustness checks across multiple assets and regularisation strengths
- Performance decomposition: IS vs OOS, per-asset and pooled

**Requires:** same `.parquet` data format as above.

---

## The 3-Script Agent (`agent.py` + `template_runtime.py` + `Script_template.py`)

An autonomous strategy generation pipeline controlled via Telegram. You describe a trading idea in plain language; the agent generates, validates, and backtests Python strategies automatically.

**Architecture:**
You (Telegram) → agent.py → LLM (OpenRouter API) → fills Script_template.py markers
↓
template_runtime.py runs backtest
↓
Results sent back to Telegram

**What `agent.py` does:**
- Telegram bot interface (only responds to your user ID)
- Renders your idea into a structured prompt, calls an LLM via OpenRouter
- Validates the generated Python (compilation check + required marker presence)
- Runs the backtest subprocess with a configurable timeout
- On failure: extracts the error, sends a correction hint back to the LLM, retries up to 5×
- Automatically generates indicator and trigger mutations of each accepted base strategy
- Persists all job state to JSON — interrupted jobs resume automatically on restart

**What `Script_template.py` does:**
- Defines the scaffold that the LLM fills in via marker-delimited blocks:
  - `<<<BEGIN_IDEA_DESCRIPTION>>>` — strategy description
  - `<<<BEGIN_PARAM_GRID>>>` — parameter sweep values
  - `<<<BEGIN_INDICATOR_BLOCK>>>` — indicator calculation code
  - `<<<BEGIN_ENTRY_BLOCK>>>` — signal/entry logic code
- Market regimes: 6 states (ranging/weak trend/strong trend × low/high vol)

**What `template_runtime.py` does:**
- The backtesting engine that generated strategies are run against
- Regime detection, signal evaluation, IS/OOS split, result reporting

**Requires:** `TELEGRAM_BOT_TOKEN`, `TELEGRAM_ALLOWED_USER_ID`, `OPENROUTER_API_KEY` environment variables. Will not run without them. Market data in `.parquet` format.

---

## analyze_nt_wfo_grid.py

Takes a CSV exported from NinjaTrader's walk-forward optimizer and performs statistical analysis: aggregates IS vs OOS performance across parameter combinations, flags overfitted parameter sets, and outputs ranked tables and charts.

**Requires:** NinjaTrader 8 WFO grid export CSV.

---

## Stack

- Python 3.10+, Jupyter
- pandas, numpy, scikit-learn, matplotlib
- python-telegram-bot
- pyarrow (Parquet I/O)
- Data: Binance perpetuals OHLCV (self-sourced, not included)

---

## Notes

- Data files are not included. Scripts show structure and methodology, not runnable demos.
- The agent requires API keys to run. Read the code to understand the architecture.
- Built using LLM-assisted development (prompt engineering + iteration). Code reflects
  research workflow and system design, not traditional software engineering.
