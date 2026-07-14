# Public
My public repository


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
