from pathlib import Path
from datetime import datetime
from itertools import product
from multiprocessing import cpu_count, get_context
import inspect
import json
import re

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy


BAR_MINUTES = 60
STARTING_CASH = 1_000_000
DEFAULT_ORDER_SIZE_FRACTION = 0.99
MIN_VALID_PRICE = 1e-8
FORCE_CLOSE_EOD = False

IS_FRACTION = 0.60

DAILY_ATR_PERIOD = 14
ATR_MULT_CATASTROPHIC = 2.5

REGIME_CLASSIFICATION_ENABLED = True
REGIME_ADX_PERIOD = 14
REGIME_ATR_PERIOD = 14
REGIME_ATR_PERCENTILE_WINDOW = 100
REGIME_ADX_RANGING_MAX = 25.0
REGIME_ADX_WEAK_TREND_MAX = 40.0
REGIME_ATR_PERCENTILE_LOW_MAX = 33.333333
REGIME_ATR_PERCENTILE_MED_MAX = 66.666667
REGIME_UNKNOWN_LABEL = "unknown"

DAILY_ATR_EXIT_FAMILIES = [
    {"name": "DATR14_1p0x2p0", "mode": "daily_atr_bracket", "stop_mult": 1.0, "target_mult": 2.0},
    {"name": "DATR14_1p5x3p0", "mode": "daily_atr_bracket", "stop_mult": 1.5, "target_mult": 3.0},
    {"name": "DATR14_2p0x4p0", "mode": "daily_atr_bracket", "stop_mult": 2.0, "target_mult": 4.0},
]

TIME_EXIT_FAMILIES = [
    {"name": "TIME_3D", "mode": "time", "hold_minutes": 4320},
    {"name": "TIME_7D", "mode": "time", "hold_minutes": 10080},
    {"name": "TIME_1D", "mode": "time", "hold_minutes": 1440},
]

EXIT_FAMILIES = TIME_EXIT_FAMILIES + DAILY_ATR_EXIT_FAMILIES

CRYPTO_INSTRUMENTS = {
    "BTCUSDT": {"round_trip_fixed_pct": 0.0013},
    "ETHUSDT": {"round_trip_fixed_pct": 0.0015},
    "SOLUSDT": {"round_trip_fixed_pct": 0.0017},
}

FUNDING_PENALTY_PER_8H = 0.0002

INSTRUMENTS = {
    "BTC_1H": {"file": "BTCUSDT_1h.parquet", "symbol": "BTCUSDT", "bar_minutes": 60},
    "BTC_4H": {"file": "BTCUSDT_4h.parquet", "symbol": "BTCUSDT", "bar_minutes": 240},
    "ETH_1H": {"file": "ETHUSDT_1h.parquet", "symbol": "ETHUSDT", "bar_minutes": 60},
    "ETH_4H": {"file": "ETHUSDT_4h.parquet", "symbol": "ETHUSDT", "bar_minutes": 240},
    "SOL_1H": {"file": "SOLUSDT_1h.parquet", "symbol": "SOLUSDT", "bar_minutes": 60},
    "SOL_4H": {"file": "SOLUSDT_4h.parquet", "symbol": "SOLUSDT", "bar_minutes": 240},
}

RESULTS_DIRNAME = "results"

_BT_KWARGS = {
    "cash": STARTING_CASH,
    "commission": 0.0,
    "trade_on_close": True,
    "exclusive_orders": True,
}
try:
    if "finalize_trades" in inspect.signature(Backtest.__init__).parameters:
        _BT_KWARGS["finalize_trades"] = True
except Exception:
    pass

_DATA_SPLITS = {}
_ACTIVE_STRATEGY_CLS = None


def _coerce_window(n, minimum: int = 1) -> int:
    try:
        n = int(float(n))
    except Exception:
        n = minimum
    return max(minimum, n)


def _to_1d_float_array(values):
    return np.asarray(values, dtype=float).reshape(-1)


def _ind_to_numpy(x) -> np.ndarray:
    """Convert a backtesting _Indicator (or any array-like) to a plain 1-D float numpy array.
    Use this inside self.I() lambdas instead of calling .values on indicators."""
    if isinstance(x, np.ndarray):
        return x.astype(float)
    if hasattr(x, "_data"):          # backtesting _Indicator
        return np.asarray(x._data, dtype=float)
    try:
        return np.asarray(x, dtype=float).reshape(-1)
    except Exception:
        return np.full(1, np.nan)


def _coerce_numeric(value, default=0):
    try:
        num = float(value)
    except Exception:
        return default
    return int(num) if float(num).is_integer() else num


def safe_positive_price(value):
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None
    if not np.isfinite(value):
        return None
    return max(MIN_VALID_PRICE, value)


def _normalize_regime_label(value) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or REGIME_UNKNOWN_LABEL


def normalize_entry_param_grid(param_grid) -> dict:
    out = {}
    if not isinstance(param_grid, dict):
        param_grid = {}
    for key in ("p1", "p2", "p3", "p4"):
        raw_values = param_grid.get(key, [0])
        if isinstance(raw_values, (pd.Series, np.ndarray, tuple)):
            raw_values = list(raw_values)
        elif not isinstance(raw_values, list):
            raw_values = [raw_values]
        clean = []
        for value in raw_values:
            coerced = _coerce_numeric(value, default=None)
            if coerced is None:
                continue
            clean.append(coerced)
        if not clean:
            clean = [0]
        out[key] = list(dict.fromkeys(clean))
    return out


def standardize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {}
    cols_lower = {c.lower(): c for c in df.columns}
    wanted = {
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "datetime": "Datetime",
        "date_time": "Datetime",
        "timestamp": "Datetime",
    }
    for low_name, proper_name in wanted.items():
        if low_name in cols_lower:
            rename_map[cols_lower[low_name]] = proper_name

    df = df.rename(columns=rename_map)

    if not isinstance(df.index, pd.DatetimeIndex):
        if "Datetime" in df.columns:
            df["Datetime"] = pd.to_datetime(df["Datetime"], utc=False)
            df = df.set_index("Datetime")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Data must have a DatetimeIndex or a Datetime column.")

    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df


def true_range(high, low, close):
    high_s = pd.Series(high, dtype=float)
    low_s = pd.Series(low, dtype=float)
    close_s = pd.Series(close, dtype=float)
    prev_close = close_s.shift(1)
    tr = pd.concat(
        [
            high_s - low_s,
            (high_s - prev_close).abs(),
            (low_s - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def compute_shifted_daily_atr(df: pd.DataFrame, n: int) -> pd.Series:
    n = _coerce_window(n)
    date_key = pd.Series(df.index.normalize(), index=df.index, name="DateKey")
    daily = (
        df.assign(DateKey=date_key)
        .groupby("DateKey")
        .agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
        )
    )
    daily_tr = true_range(daily["High"], daily["Low"], daily["Close"])
    daily_atr = daily_tr.rolling(n).mean().shift(1)
    mapped = date_key.map(daily_atr)
    mapped.index = df.index
    return mapped.astype(float)


def compute_bar_atr(df: pd.DataFrame, n: int) -> pd.Series:
    n = _coerce_window(n)
    tr = true_range(df["High"], df["Low"], df["Close"])
    return tr.rolling(n).mean().astype(float)


def compute_adx(high, low, close, n):
    n = _coerce_window(n)
    high_s = pd.Series(high, dtype=float)
    low_s = pd.Series(low, dtype=float)
    close_s = pd.Series(close, dtype=float)

    up_move = high_s.diff()
    down_move = -low_s.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=high_s.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=high_s.index,
        dtype=float,
    )

    tr = true_range(high_s, low_s, close_s)
    atr = tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

    plus_dm_sm = plus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    minus_dm_sm = minus_dm.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

    plus_di = 100.0 * plus_dm_sm / atr.replace(0, np.nan)
    minus_di = 100.0 * minus_dm_sm / atr.replace(0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return adx.astype(float)


def rolling_percentile_rank(series: pd.Series, window: int, min_valid: int | None = None) -> pd.Series:
    window = _coerce_window(window)
    s = pd.Series(series, dtype=float)
    arr = s.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    min_valid = max(10, window // 2) if min_valid is None else _coerce_window(min_valid)

    for i in range(len(arr)):
        if not np.isfinite(arr[i]):
            continue
        start = max(0, i - window + 1)
        w = arr[start : i + 1]
        valid = w[np.isfinite(w)]
        if valid.size < min_valid:
            continue
        out[i] = 100.0 * float(np.mean(valid <= arr[i]))

    return pd.Series(out, index=s.index, dtype=float)


def classify_trend_bucket(adx_value) -> str:
    try:
        adx_value = float(adx_value)
    except Exception:
        return "unknown"
    if not np.isfinite(adx_value):
        return "unknown"
    if adx_value < REGIME_ADX_RANGING_MAX:
        return "ranging"
    if adx_value <= REGIME_ADX_WEAK_TREND_MAX:
        return "weak_trend"
    return "strong_trend"


def classify_vol_bucket(atr_percentile_value) -> str:
    try:
        atr_percentile_value = float(atr_percentile_value)
    except Exception:
        return "unknown"
    if not np.isfinite(atr_percentile_value):
        return "unknown"
    return "low_vol" if atr_percentile_value < REGIME_ATR_PERCENTILE_SPLIT else "high_vol"


def combine_regime_label(trend_bucket: str, vol_bucket: str) -> str:
    trend_bucket = _normalize_regime_label(trend_bucket)
    vol_bucket = _normalize_regime_label(vol_bucket)
    if trend_bucket == "unknown" or vol_bucket == "unknown":
        return REGIME_UNKNOWN_LABEL
    label = f"{trend_bucket}_{vol_bucket}"
    return label if label in set(REGIME_ORDER) else REGIME_UNKNOWN_LABEL


def add_regime_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if not REGIME_CLASSIFICATION_ENABLED:
        out["RegimeADX"] = np.nan
        out["RegimeATR"] = np.nan
        out["RegimeATRPercentile"] = np.nan
        out["RegimeTrendBucket"] = REGIME_UNKNOWN_LABEL
        out["RegimeVolBucket"] = REGIME_UNKNOWN_LABEL
        out["RegimeLabel"] = REGIME_UNKNOWN_LABEL
        return out

    regime_atr = compute_bar_atr(out, REGIME_ATR_PERIOD)
    regime_adx = compute_adx(out["High"], out["Low"], out["Close"], REGIME_ADX_PERIOD)
    regime_atr_pct = rolling_percentile_rank(regime_atr, REGIME_ATR_PERCENTILE_WINDOW)

    trend_bucket = regime_adx.apply(classify_trend_bucket)
    vol_bucket = regime_atr_pct.apply(classify_vol_bucket)
    regime_label = pd.Series(
        [combine_regime_label(t, v) for t, v in zip(trend_bucket, vol_bucket)],
        index=out.index,
        dtype=object,
    )

    out["RegimeADX"] = regime_adx.astype(float)
    out["RegimeATR"] = regime_atr.astype(float)
    out["RegimeATRPercentile"] = regime_atr_pct.astype(float)
    out["RegimeTrendBucket"] = trend_bucket.astype(object)
    out["RegimeVolBucket"] = vol_bucket.astype(object)
    out["RegimeLabel"] = regime_label.astype(object)
    return out


def add_force_close_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if FORCE_CLOSE_EOD:
        current_day = pd.Series(out.index.normalize(), index=out.index)
        next_day = current_day.shift(-1)
        out["ForceClose"] = ((current_day != next_day) | next_day.isna()).astype(float)
    else:
        out["ForceClose"] = 0.0
    return out


def resolve_base_dir(anchor_file) -> Path:
    here = Path(anchor_file).resolve().parent
    candidate_dirs = [here, *here.parents]
    instrument_files = [spec["file"] for spec in INSTRUMENTS.values()]
    for candidate in candidate_dirs:
        if any((candidate / filename).exists() for filename in instrument_files):
            return candidate
    return here


def load_and_prepare_data(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = standardize_ohlcv_columns(df)
    df["DailyATR"] = compute_shifted_daily_atr(df, DAILY_ATR_PERIOD)
    df = add_regime_columns(df)
    return df


def split_dataframe_is_oos(df: pd.DataFrame):
    if df.empty:
        return df.copy(), df.copy()

    unique_days = pd.Index(df.index.normalize().unique()).sort_values()

    if len(unique_days) < 2:
        split_idx = max(1, int(len(df) * IS_FRACTION))
        split_idx = min(split_idx, len(df) - 1)
        df_is = df.iloc[:split_idx].copy()
        df_oos = df.iloc[split_idx:].copy()
    else:
        split_day_pos = int(np.floor(len(unique_days) * IS_FRACTION))
        split_day_pos = min(max(split_day_pos, 1), len(unique_days) - 1)
        split_day = unique_days[split_day_pos]
        is_mask = df.index.normalize() < split_day
        oos_mask = ~is_mask
        df_is = df.loc[is_mask].copy()
        df_oos = df.loc[oos_mask].copy()

        if df_is.empty or df_oos.empty:
            split_idx = max(1, int(len(df) * IS_FRACTION))
            split_idx = min(split_idx, len(df) - 1)
            df_is = df.iloc[:split_idx].copy()
            df_oos = df.iloc[split_idx:].copy()

    df_is = add_force_close_flag(df_is)
    df_oos = add_force_close_flag(df_oos)
    return df_is, df_oos


def passthrough(x):
    return _to_1d_float_array(x)


def sma(values, n):
    n = _coerce_window(n)
    return pd.Series(values, dtype=float).rolling(n).mean().to_numpy()


def ema(values, n):
    n = _coerce_window(n)
    return pd.Series(values, dtype=float).ewm(span=n, adjust=False).mean().to_numpy()


def highest(values, n):
    n = _coerce_window(n)
    return pd.Series(values, dtype=float).rolling(n).max().to_numpy()


def lowest(values, n):
    n = _coerce_window(n)
    return pd.Series(values, dtype=float).rolling(n).min().to_numpy()


def rsi(values, n):
    n = _coerce_window(n)
    s = pd.Series(values, dtype=float)
    delta = s.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.ewm(alpha=1 / n, adjust=False).mean()
    ma_down = down.ewm(alpha=1 / n, adjust=False).mean()
    rs = ma_up / ma_down.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).to_numpy()


def _last_two_values(x):
    if np.isscalar(x):
        v = float(x)
        return np.array([v, v], dtype=float)
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size < 2:
        return None
    arr = arr[-2:]
    if not np.all(np.isfinite(arr)):
        return None
    return arr


def crossover(a, b):
    a2 = _last_two_values(a)
    b2 = _last_two_values(b)
    if a2 is None or b2 is None:
        return False
    return bool(a2[-2] <= b2[-2] and a2[-1] > b2[-1])


def crossunder(a, b):
    a2 = _last_two_values(a)
    b2 = _last_two_values(b)
    if a2 is None or b2 is None:
        return False
    return bool(a2[-2] >= b2[-2] and a2[-1] < b2[-1])


def iter_param_combos(param_grid: dict):
    clean_grid = normalize_entry_param_grid(param_grid)
    keys = ["p1", "p2", "p3", "p4"]
    for combo in product(*[clean_grid[k] for k in keys]):
        yield dict(zip(keys, combo))


def build_parameter_combo_key(params: dict) -> str:
    return "|".join(f"{k}={_coerce_numeric(params.get(k, 0), 0)}" for k in ("p1", "p2", "p3", "p4"))


def get_col(df: pd.DataFrame, name: str) -> str:
    lookup = {c.lower(): c for c in df.columns}
    key = name.lower()
    if key not in lookup:
        raise KeyError(f"Column '{name}' not found in DataFrame columns: {list(df.columns)}")
    return lookup[key]


def calculate_funding_penalty(entry_datetime, exit_datetime, notional_value):
    holding_time_delta = pd.to_datetime(exit_datetime) - pd.to_datetime(entry_datetime)
    holding_hours = holding_time_delta.total_seconds() / 3600.0
    holding_hours = max(0.0, holding_hours)
    epochs_held = holding_hours / 8.0
    return notional_value * (FUNDING_PENALTY_PER_8H * epochs_held)


def annotate_trades_with_regimes(trades: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()

    out = trades.copy()
    lower_lookup = {c.lower(): c for c in out.columns}
    if "entrytime" not in lower_lookup:
        return out

    entry_time_col = lower_lookup["entrytime"]
    exit_time_col = lower_lookup.get("exittime")

    regime_df = df[
        [
            "RegimeLabel",
            "RegimeTrendBucket",
            "RegimeVolBucket",
            "RegimeADX",
            "RegimeATRPercentile",
        ]
    ].copy()

    entry_times = pd.to_datetime(out[entry_time_col], errors="coerce")
    out["Entry_Regime_Label"] = entry_times.map(regime_df["RegimeLabel"]).fillna(REGIME_UNKNOWN_LABEL)
    out["Entry_Regime_Trend"] = entry_times.map(regime_df["RegimeTrendBucket"]).fillna("unknown")
    out["Entry_Regime_Volatility"] = entry_times.map(regime_df["RegimeVolBucket"]).fillna("unknown")
    out["Entry_Regime_ADX"] = entry_times.map(regime_df["RegimeADX"]).astype(float)
    out["Entry_Regime_ATRPercentile"] = entry_times.map(regime_df["RegimeATRPercentile"]).astype(float)

    if exit_time_col:
        exit_times = pd.to_datetime(out[exit_time_col], errors="coerce")
        out["Exit_Regime_Label"] = exit_times.map(regime_df["RegimeLabel"]).fillna(REGIME_UNKNOWN_LABEL)
        out["Exit_Regime_Trend"] = exit_times.map(regime_df["RegimeTrendBucket"]).fillna("unknown")
        out["Exit_Regime_Volatility"] = exit_times.map(regime_df["RegimeVolBucket"]).fillna("unknown")
        out["Exit_Regime_ADX"] = exit_times.map(regime_df["RegimeADX"]).astype(float)
        out["Exit_Regime_ATRPercentile"] = exit_times.map(regime_df["RegimeATRPercentile"]).astype(float)

    return out


def add_crypto_trade_pnl_columns(trades: pd.DataFrame, symbol_key: str) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()

    out = trades.copy()
    size_col = get_col(out, "Size")
    entry_price_col = get_col(out, "EntryPrice")
    exit_price_col = get_col(out, "ExitPrice")
    entry_time_col = get_col(out, "EntryTime")
    exit_time_col = get_col(out, "ExitTime")

    size = pd.to_numeric(out[size_col], errors="coerce").fillna(0.0).astype(float)
    entry_price = pd.to_numeric(out[entry_price_col], errors="coerce").astype(float)
    exit_price = pd.to_numeric(out[exit_price_col], errors="coerce").astype(float)
    entry_time = pd.to_datetime(out[entry_time_col])
    exit_time = pd.to_datetime(out[exit_time_col])

    units = size.abs()
    is_long = size > 0

    gross_pnl = np.where(
        is_long,
        (exit_price - entry_price) * units,
        (entry_price - exit_price) * units,
    )

    notional_entry = entry_price * units
    notional_exit = exit_price * units
    avg_notional = (notional_entry + notional_exit) / 2.0

    fixed_friction_pct = CRYPTO_INSTRUMENTS[INSTRUMENTS[symbol_key]["symbol"]]["round_trip_fixed_pct"]
    fixed_fee = avg_notional * fixed_friction_pct

    holding_hours = (exit_time - entry_time).dt.total_seconds() / 3600.0
    holding_hours = holding_hours.clip(lower=0.0)
    funding_fee = notional_entry * (FUNDING_PENALTY_PER_8H * (holding_hours / 8.0))

    out["GrossPnL_Crypto"] = gross_pnl
    out["FixedFee_Crypto"] = fixed_fee
    out["FundingFee_Crypto"] = funding_fee
    out["NetPnL_Crypto"] = gross_pnl - fixed_fee - funding_fee
    return out


def compute_profit_factor(trades: pd.DataFrame) -> float:
    if trades.empty:
        return np.nan
    pnl_col = "NetPnL_Crypto" if "NetPnL_Crypto" in trades.columns else get_col(trades, "PnL")
    gross_profit = trades.loc[trades[pnl_col] > 0, pnl_col].sum()
    gross_loss = -trades.loc[trades[pnl_col] < 0, pnl_col].sum()
    if gross_loss == 0:
        return np.inf if gross_profit > 0 else np.nan
    return float(gross_profit / gross_loss)


def compute_max_dd_from_trades(trades: pd.DataFrame) -> float:
    if trades.empty:
        return 0.0
    pnl_col = "NetPnL_Crypto" if "NetPnL_Crypto" in trades.columns else get_col(trades, "PnL")
    sorted_trades = trades.sort_values("ExitTime") if "ExitTime" in trades.columns else trades
    eq = sorted_trades[pnl_col].cumsum().astype(float)
    eq_with_zero = pd.Series(np.r_[0.0, eq.values])
    dd = eq_with_zero.cummax() - eq_with_zero
    return float(dd.max())


def compute_sortino_from_trades(trades: pd.DataFrame, capital_base: float) -> float:
    if trades.empty:
        return np.nan
    pnl_col = "NetPnL_Crypto" if "NetPnL_Crypto" in trades.columns else get_col(trades, "PnL")
    returns = trades[pnl_col].astype(float) / capital_base
    downside = returns[returns < 0]
    if len(downside) == 0:
        return np.inf if returns.mean() > 0 else np.nan
    downside_std = downside.std(ddof=0)
    if downside_std == 0:
        return np.inf if returns.mean() > 0 else np.nan
    return float(returns.mean() / downside_std)


def compute_avg_minutes_in_trade(trades: pd.DataFrame) -> float:
    if trades.empty:
        return np.nan

    lower_lookup = {c.lower(): c for c in trades.columns}
    if "entrytime" in lower_lookup and "exittime" in lower_lookup:
        entry_col = lower_lookup["entrytime"]
        exit_col = lower_lookup["exittime"]
        durations = (pd.to_datetime(trades[exit_col]) - pd.to_datetime(trades[entry_col])).dt.total_seconds() / 60.0
        durations = durations.replace([np.inf, -np.inf], np.nan).dropna()
        return float(durations.mean()) if not durations.empty else np.nan

    if "entrybar" in lower_lookup and "exitbar" in lower_lookup:
        entry_col = lower_lookup["entrybar"]
        exit_col = lower_lookup["exitbar"]
        durations = (trades[exit_col].astype(float) - trades[entry_col].astype(float)) * BAR_MINUTES
        durations = durations.replace([np.inf, -np.inf], np.nan).dropna()
        return float(durations.mean()) if not durations.empty else np.nan

    return np.nan


def summarize_trades(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {
            "ProfitFactor": np.nan,
            "MaxDD": 0.0,
            "NetProfit": 0.0,
            "Trades": 0,
            "WinningTrades": 0,
            "LosingTrades": 0,
            "AvgTrade": np.nan,
            "Sortino": np.nan,
            "AvgMinutesInTrade": np.nan,
            "GrossProfit": 0.0,
            "GrossLoss": 0.0,
        }

    pnl_col = "NetPnL_Crypto" if "NetPnL_Crypto" in trades.columns else get_col(trades, "PnL")
    pnl = pd.to_numeric(trades[pnl_col], errors="coerce").fillna(0.0).astype(float)

    gross_profit = float(pnl[pnl > 0].sum())
    gross_loss = float(-pnl[pnl < 0].sum())
    net_profit = float(pnl.sum())
    num_trades = int(len(trades))
    winning_trades = int((pnl > 0).sum())
    losing_trades = int((pnl < 0).sum())

    return {
        "ProfitFactor": compute_profit_factor(trades),
        "MaxDD": compute_max_dd_from_trades(trades),
        "NetProfit": net_profit,
        "Trades": num_trades,
        "WinningTrades": winning_trades,
        "LosingTrades": losing_trades,
        "AvgTrade": float(net_profit / num_trades) if num_trades > 0 else np.nan,
        "Sortino": compute_sortino_from_trades(trades, STARTING_CASH),
        "AvgMinutesInTrade": compute_avg_minutes_in_trade(trades),
        "GrossProfit": gross_profit,
        "GrossLoss": gross_loss,
    }


def make_backtest(df: pd.DataFrame, strategy_cls) -> Backtest:
    bt_df = df.select_dtypes(exclude=["object", "category"]).copy()
    try:
        return Backtest(bt_df, strategy_cls, **_BT_KWARGS)
    except TypeError:
        kwargs = dict(_BT_KWARGS)
        kwargs.pop("finalize_trades", None)
        return Backtest(bt_df, strategy_cls, **kwargs)


def run_single_combo(
    df: pd.DataFrame,
    symbol_key: str,
    params: dict,
    exit_spec: dict,
    candle_minutes: int,
    strategy_cls,
) -> tuple[dict, pd.DataFrame]:
    bt = make_backtest(df, strategy_cls)
    kwargs = dict(params)

    if exit_spec["mode"] == "time":
        kwargs.update(
            {
                "exit_family": exit_spec["name"],
                "hold_bars": max(1, int(exit_spec["hold_minutes"] // candle_minutes)),
                "datr_stop_mult": 0.0,
                "datr_target_mult": 0.0,
            }
        )
    elif exit_spec["mode"] == "daily_atr_bracket":
        kwargs.update(
            {
                "exit_family": exit_spec["name"],
                "hold_bars": 0,
                "datr_stop_mult": float(exit_spec["stop_mult"]),
                "datr_target_mult": float(exit_spec["target_mult"]),
            }
        )
    else:
        raise ValueError(f"Unknown exit mode: {exit_spec['mode']}")

    stats = bt.run(**kwargs)
    trades = stats["_trades"].copy() if "_trades" in stats else pd.DataFrame()

    if not trades.empty:
        trades = add_crypto_trade_pnl_columns(trades, symbol_key)
        trades = annotate_trades_with_regimes(trades, df)

    return summarize_trades(trades), trades


def _oos_years(df_window: pd.DataFrame) -> float:
    if df_window.empty:
        return 1.0
    return max((df_window.index[-1] - df_window.index[0]).days / 365.25, 1.0 / 365.25)


def clean_idea_description(text: str) -> str:
    cleaned = " ".join(str(text).split()).strip()
    return cleaned if cleaned else "Unspecified trading idea"


def slugify_filename(text: str, max_len: int = 80) -> str:
    text = clean_idea_description(text).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    text = re.sub(r"-+", "-", text)
    if not text:
        text = "unspecified-trading-idea"
    return text[:max_len].rstrip("-")


def move_columns_to_end(df: pd.DataFrame, columns_to_end) -> pd.DataFrame:
    existing_tail = [c for c in columns_to_end if c in df.columns]
    front = [c for c in df.columns if c not in existing_tail]
    return df[front + existing_tail]


def extract_indicator_tags(source: str) -> str:
    match = re.search(
        r"# <<<BEGIN_INDICATOR_BLOCK>>>\s*\n(.*?)\n\s*# <<<END_INDICATOR_BLOCK>>>",
        source,
        flags=re.S,
    )
    if not match:
        return "ind-noind"

    active_lines = []
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and stripped != "pass":
            active_lines.append(line)

    active_block = "\n".join(active_lines)
    names = re.findall(r"self\.ind_([A-Za-z0-9_]+)\s*=", active_block)

    seen = []
    for n in names:
        if n not in seen:
            seen.append(n)

    tag = re.sub(r"[^A-Za-z0-9_]+", "-", "ind-" + "-".join(seen[:5])).strip("-").lower()
    return tag if tag != "ind-" else "ind-noind"


# ===================== PATCH: 2 CSV OUTPUTS =====================
REGIME_ATR_PERCENTILE_SPLIT = 50.0
OVERALL_MIN_TRADES = 100
OOS_MIN_TRADES = 40
REGIME_MIN_TRADES = 40
OOS_DEGRADATION_WARN_PCT = 35.0
OOS_DEGRADATION_BAD_PCT = 60.0
TOP5_TRADE_SHARE_WARN_PCT = 50.0
TOP5_TRADE_SHARE_BAD_PCT = 70.0
BEST_REGIME_SHARE_WARN_PCT = 50.0
BEST_REGIME_SHARE_BAD_PCT = 70.0
REGIME_ORDER = [
    "ranging_low_vol",
    "ranging_high_vol",
    "weak_trend_low_vol",
    "weak_trend_high_vol",
    "strong_trend_low_vol",
    "strong_trend_high_vol",
]


def _resolve_strategy_cls():
    candidates = []
    for obj in globals().values():
        if isinstance(obj, type) and issubclass(obj, Strategy) and obj is not Strategy:
            candidates.append(obj)
    if not candidates:
        raise RuntimeError("No Strategy subclass found in runtime file.")
    return candidates[-1]


def _safe_float(x, default=np.nan):
    try:
        x = float(x)
    except Exception:
        return default
    return x if np.isfinite(x) else default


def _pct_of_cash(value) -> float:
    return float(value) / float(STARTING_CASH) * 100.0


def _profit_factor_from_gp_gl(gross_profit: float, gross_loss: float) -> float:
    gp = _safe_float(gross_profit, 0.0)
    gl = _safe_float(gross_loss, 0.0)
    if gl <= 0:
        return np.inf if gp > 0 else np.nan
    return gp / gl


def _oos_degradation_pct(is_metric: float, oos_metric: float) -> float:
    is_metric = _safe_float(is_metric)
    oos_metric = _safe_float(oos_metric)
    if not np.isfinite(is_metric) or is_metric <= 0 or not np.isfinite(oos_metric):
        return np.nan
    return max(0.0, (is_metric - oos_metric) / abs(is_metric) * 100.0)


def _share_pct(numerator: float, denominator: float) -> float:
    numerator = _safe_float(numerator, 0.0)
    denominator = _safe_float(denominator, 0.0)
    if denominator <= 0:
        return np.nan
    return 100.0 * numerator / denominator


def _top5_trade_pnl_share_pct(trades: pd.DataFrame) -> float:
    if trades.empty:
        return np.nan
    pnl_col = "NetPnL_Crypto" if "NetPnL_Crypto" in trades.columns else get_col(trades, "PnL")
    pnl = pd.to_numeric(trades[pnl_col], errors="coerce").fillna(0.0).astype(float)
    winners = pnl[pnl > 0].sort_values(ascending=False)
    total_positive = float(winners.sum())
    if total_positive <= 0:
        return np.nan
    return 100.0 * float(winners.head(5).sum()) / total_positive


def _flag_from_share(value: float, warn: float, bad: float) -> str:
    if not np.isfinite(value):
        return "N/A"
    if value >= bad:
        return "BAD"
    if value >= warn:
        return "WARN"
    return "OK"


def _build_merged_regime_rows(trades: pd.DataFrame, symbol_key: str, params: dict, exit_spec: dict, candle_minutes: int):
    if trades.empty:
        return []
    needed = ["Entry_Regime_Label", "Entry_Regime_Trend", "Entry_Regime_Volatility"]
    if any(c not in trades.columns for c in needed):
        return []
    spec = INSTRUMENTS[symbol_key]
    base_symbol = spec["symbol"]
    round_trip_fixed_pct = float(CRYPTO_INSTRUMENTS[base_symbol]["round_trip_fixed_pct"])
    param_combo = build_parameter_combo_key(params)
    rows = []
    grouped = trades.groupby(["Entry_Regime_Label", "Entry_Regime_Trend", "Entry_Regime_Volatility"], dropna=False)
    for (regime_label, regime_trend, regime_volatility), g in grouped:
        if str(regime_label) not in set(REGIME_ORDER):
            continue
        summary = summarize_trades(g)
        rows.append({
            "Symbol": symbol_key,
            "BaseSymbol": base_symbol,
            "BarMinutes": candle_minutes,
            "File": spec["file"],
            "ExitFamily": exit_spec["name"],
            "ExitMode": exit_spec["mode"],
            "ExitHoldMinutes": int(exit_spec.get("hold_minutes", 0) or 0),
            "ExitStopMult": float(exit_spec.get("stop_mult", 0.0) or 0.0),
            "ExitTargetMult": float(exit_spec.get("target_mult", 0.0) or 0.0),
            "Exit_Type": exit_spec["name"],
            "Parameter_Combo": param_combo,
            "ATRPeriod": DAILY_ATR_PERIOD,
            "ATRCatastrophicMult": ATR_MULT_CATASTROPHIC,
            "RoundTripFixedPct": round_trip_fixed_pct,
            "FundingPenaltyPer8H": FUNDING_PENALTY_PER_8H,
            "Regime_Label": str(regime_label),
            "Regime_Trend": str(regime_trend),
            "Regime_Volatility": str(regime_volatility),
            "Trades": int(summary["Trades"]),
            "WinningTrades": int(summary["WinningTrades"]),
            "LosingTrades": int(summary["LosingTrades"]),
            "ProfitFactor": summary["ProfitFactor"],
            "MaxDD": _pct_of_cash(summary["MaxDD"]),
            "NetProfit": summary["NetProfit"],
            "ReturnPct": _pct_of_cash(summary["NetProfit"]),
            "AvgTrade": summary["AvgTrade"],
            "Sortino": summary["Sortino"],
            "AvgMinutesInTrade": summary["AvgMinutesInTrade"],
            "GrossProfit": summary["GrossProfit"],
            "GrossLoss": summary["GrossLoss"],
        })
    return rows


def _profile_class_from_regimes(regime_df_variant: pd.DataFrame) -> str:
    trusted = regime_df_variant[regime_df_variant["trusted"] == True].copy()
    if trusted.empty or len(trusted) < 3:
        return "inconclusive"
    strong = trusted[(trusted["ProfitFactor"] > 1.0) & (trusted["AvgTrade"] > 0)]
    weak = trusted[(trusted["ProfitFactor"] < 1.0) & (trusted["AvgTrade"] <= 0)]
    if len(strong) >= 4 and len(weak) <= 1:
        return "all_weather"
    high_vol = strong[strong["Regime_Volatility"] == "high_vol"]
    low_vol = strong[strong["Regime_Volatility"] == "low_vol"]
    ranging = strong[strong["Regime_Trend"] == "ranging"]
    weak_tr = strong[strong["Regime_Trend"] == "weak_trend"]
    strong_tr = strong[strong["Regime_Trend"] == "strong_trend"]
    if len(high_vol) >= len(strong) * 0.67 and len(strong) >= 2:
        return "high_vol_specialist"
    if len(low_vol) >= len(strong) * 0.67 and len(strong) >= 2:
        return "low_vol_specialist"
    if len(ranging) >= len(strong) * 0.67 and len(strong) >= 2:
        return "ranging_specialist"
    if len(weak_tr) >= len(strong) * 0.67 and len(strong) >= 2:
        return "weak_trend_specialist"
    if len(strong_tr) >= len(strong) * 0.67 and len(strong) >= 2:
        return "strong_trend_specialist"
    if len(strong) <= 2:
        return "fragile"
    return "mixed"


def _initial_status_row(row: pd.Series):
    fail_reasons = []
    if row["overall_trades"] <= OVERALL_MIN_TRADES:
        fail_reasons.append("too_few_total_trades")
    if row["oos_trades"] < OOS_MIN_TRADES:
        fail_reasons.append("too_few_oos_trades")
    if not (np.isfinite(row["is_pf"]) and row["is_pf"] > 1.0):
        fail_reasons.append("is_pf_le_1")
    if not (np.isfinite(row["oos_pf"]) and row["oos_pf"] > 1.0):
        fail_reasons.append("oos_pf_le_1")
    if not (np.isfinite(row["oos_expectancy"]) and row["oos_expectancy"] > 0):
        fail_reasons.append("oos_expectancy_le_0")
    if fail_reasons:
        return "RED", "FAIL", fail_reasons[0]
    warnings = []
    if np.isfinite(row["oos_degradation_pct"]) and row["oos_degradation_pct"] >= OOS_DEGRADATION_BAD_PCT:
        warnings.append("high_oos_decay")
    elif np.isfinite(row["oos_degradation_pct"]) and row["oos_degradation_pct"] >= OOS_DEGRADATION_WARN_PCT:
        warnings.append("warn_oos_decay")
    if row["trusted_regimes"] < 3:
        warnings.append("low_regime_coverage")
    if row["trade_concentration_flag"] == "BAD":
        warnings.append("trade_concentration")
    if row["regime_concentration_flag"] == "BAD":
        warnings.append("regime_concentration")
    if warnings:
        return "YELLOW", "BORDERLINE", warnings[0]
    return "GREEN", "PASS", ""


def _add_parameter_robustness(overall_df: pd.DataFrame) -> pd.DataFrame:
    if overall_df.empty:
        return overall_df
    grid = normalize_entry_param_grid(globals().get("ENTRY_PARAM_GRID", {}))
    value_to_idx = {k: {v: i for i, v in enumerate(grid.get(k, [0]))} for k in ("p1", "p2", "p3", "p4")}
    status_lookup = {}
    for _, row in overall_df.iterrows():
        key = (row["Symbol"], row["ExitFamily"], row["p1"], row["p2"], row["p3"], row["p4"])
        status_lookup[key] = row["status"]
    nearby_pass_count = []
    nearby_total_count = []
    nearby_pass_rate = []
    flags = []
    for _, row in overall_df.iterrows():
        vals = {k: row[k] for k in ("p1", "p2", "p3", "p4")}
        neighbors = []
        for p in ("p1", "p2", "p3", "p4"):
            arr = grid.get(p, [vals[p]])
            idx_map = value_to_idx[p]
            if vals[p] not in idx_map:
                continue
            idx = idx_map[vals[p]]
            for delta in (-1, 1):
                j = idx + delta
                if 0 <= j < len(arr):
                    n = vals.copy()
                    n[p] = arr[j]
                    neighbors.append((row["Symbol"], row["ExitFamily"], n["p1"], n["p2"], n["p3"], n["p4"]))
        neighbors = list(dict.fromkeys(neighbors))
        total = len(neighbors)
        passed = sum(1 for n in neighbors if status_lookup.get(n) == "PASS")
        rate = (passed / total) if total > 0 else np.nan
        if total == 0:
            flag = "N/A"
        elif passed >= 2 and rate >= 0.60:
            flag = "ROBUST"
        elif passed >= 1:
            flag = "MIXED"
        else:
            flag = "FRAGILE"
        nearby_pass_count.append(passed)
        nearby_total_count.append(total)
        nearby_pass_rate.append(rate)
        flags.append(flag)
    overall_df["nearby_pass_count"] = nearby_pass_count
    overall_df["nearby_total_count"] = nearby_total_count
    overall_df["nearby_pass_rate"] = nearby_pass_rate
    overall_df["parameter_robustness_flag"] = flags
    downgrade = (overall_df["status"] == "PASS") & (overall_df["parameter_robustness_flag"] == "FRAGILE")
    overall_df.loc[downgrade, "status_light"] = "YELLOW"
    overall_df.loc[downgrade, "status"] = "BORDERLINE"
    overall_df.loc[downgrade & overall_df["fail_reason"].eq(""), "fail_reason"] = "fragile_parameter_surface"
    return overall_df


def _build_overall_and_regime_frames(task_rows, idea_description: str, idea_slug: str):
    overall_df = pd.DataFrame([{k: v for k, v in row.items() if k != "_MergedRegimeRows"} for row in task_rows])
    regime_rows = []
    for row in task_rows:
        regime_rows.extend(row.get("_MergedRegimeRows", []))
    regime_detail = pd.DataFrame(regime_rows)
    if overall_df.empty:
        overall_cols = [
            "status_light","status","fail_reason","variant_name","params","overall_trades","is_trades","oos_trades",
            "coverage_score","overall_pf","is_pf","oos_pf","oos_degradation_pct","overall_expectancy","is_expectancy",
            "oos_expectancy","overall_return_pct","is_return_pct","oos_return_pct","overall_max_dd_pct","oos_max_dd_pct",
            "trade_concentration_flag","top5_trade_pnl_share_pct","regime_concentration_flag","best_regime_pnl_share_pct",
            "parameter_robustness_flag","nearby_pass_count","nearby_total_count","nearby_pass_rate","profile_class",
            "Symbol","BaseSymbol","BarMinutes","ExitFamily","ExitMode","ExitHoldMinutes","ExitStopMult","ExitTargetMult",
            "p1","p2","p3","p4","IdeaDescription","IdeaSlug"
        ]
        regime_cols = [
            "regime_order","regime","status_light","status","trusted","eligible_param_count","median_regime_trades",
            "min_regime_trades","pooled_pass_rate","median_pf","median_expectancy","median_return_pct","median_max_dd_pct",
            "pnl_share_pct","confidence","comment","IdeaDescription","IdeaSlug"
        ]
        return pd.DataFrame(columns=overall_cols), pd.DataFrame(columns=regime_cols)

    overall_df["overall_trades"] = overall_df["IS_Trades"] + overall_df["OOS_Trades"]
    overall_df["is_trades"] = overall_df["IS_Trades"]
    overall_df["oos_trades"] = overall_df["OOS_Trades"]
    overall_df["overall_pf"] = overall_df["Overall_ProfitFactor"]
    overall_df["is_pf"] = overall_df["IS_ProfitFactor"]
    overall_df["oos_pf"] = overall_df["OOS_ProfitFactor"]
    overall_df["overall_expectancy"] = overall_df["Overall_AvgTrade"]
    overall_df["is_expectancy"] = overall_df["IS_AvgTrade"]
    overall_df["oos_expectancy"] = overall_df["OOS_AvgTrade"]
    overall_df["overall_return_pct"] = overall_df["Overall_ReturnPct"]
    overall_df["is_return_pct"] = overall_df["IS_ReturnPct"]
    overall_df["oos_return_pct"] = overall_df["OOS_ReturnPct"]
    overall_df["overall_max_dd_pct"] = overall_df["Overall_MaxDD_Pct"]
    overall_df["oos_max_dd_pct"] = overall_df["OOS_MaxDD_Pct"]
    overall_df["oos_degradation_pct"] = overall_df.apply(lambda r: _oos_degradation_pct(r["IS_ProfitFactor"], r["OOS_ProfitFactor"]), axis=1)
    overall_df["trade_concentration_flag"] = overall_df["Top5TradePnLSharePct"].apply(lambda v: _flag_from_share(v, TOP5_TRADE_SHARE_WARN_PCT, TOP5_TRADE_SHARE_BAD_PCT))
    overall_df["top5_trade_pnl_share_pct"] = overall_df["Top5TradePnLSharePct"]
    overall_df["regime_concentration_flag"] = overall_df["BestRegimePnLSharePct"].apply(lambda v: _flag_from_share(v, BEST_REGIME_SHARE_WARN_PCT, BEST_REGIME_SHARE_BAD_PCT))
    overall_df["best_regime_pnl_share_pct"] = overall_df["BestRegimePnLSharePct"]
    overall_df["params"] = overall_df["Parameter_Combo"]
    overall_df["variant_name"] = overall_df.apply(lambda r: f"{r['Symbol']}__{r['ExitFamily']}__{r['Parameter_Combo']}", axis=1)

    if regime_detail.empty:
        overall_df["trusted_regimes"] = 0
        overall_df["coverage_score"] = "0/6"
        overall_df["profile_class"] = "inconclusive"
    else:
        regime_detail["trusted"] = regime_detail["Trades"] > REGIME_MIN_TRADES
        trusted_counts = regime_detail.groupby(["Symbol","ExitFamily","Parameter_Combo"], dropna=False)["trusted"].sum().reset_index(name="trusted_regimes")
        overall_df = overall_df.merge(trusted_counts, how="left", on=["Symbol","ExitFamily","Parameter_Combo"])
        overall_df["trusted_regimes"] = overall_df["trusted_regimes"].fillna(0).astype(int)
        overall_df["coverage_score"] = overall_df["trusted_regimes"].astype(str) + "/6"
        profiles = []
        for _, row in overall_df.iterrows():
            subset = regime_detail[
                (regime_detail["Symbol"] == row["Symbol"]) &
                (regime_detail["ExitFamily"] == row["ExitFamily"]) &
                (regime_detail["Parameter_Combo"] == row["Parameter_Combo"])
            ].copy()
            profiles.append(_profile_class_from_regimes(subset))
        overall_df["profile_class"] = profiles

    statuses = overall_df.apply(_initial_status_row, axis=1, result_type="expand")
    overall_df[["status_light","status","fail_reason"]] = statuses
    overall_df = _add_parameter_robustness(overall_df)

    overall_df["IdeaDescription"] = idea_description
    overall_df["IdeaSlug"] = idea_slug

    left_cols = [
        "status_light","status","fail_reason","variant_name","params","overall_trades","is_trades","oos_trades","coverage_score",
        "overall_pf","is_pf","oos_pf","oos_degradation_pct","overall_expectancy","is_expectancy","oos_expectancy",
        "overall_return_pct","is_return_pct","oos_return_pct","overall_max_dd_pct","oos_max_dd_pct",
        "trade_concentration_flag","top5_trade_pnl_share_pct","regime_concentration_flag","best_regime_pnl_share_pct",
        "parameter_robustness_flag","nearby_pass_count","nearby_total_count","nearby_pass_rate","profile_class"
    ]
    keep_cols = left_cols + [
        "Symbol","BaseSymbol","BarMinutes","ExitFamily","ExitMode","ExitHoldMinutes","ExitStopMult","ExitTargetMult",
        "p1","p2","p3","p4","IdeaDescription","IdeaSlug"
    ]
    overall_df = overall_df[keep_cols].sort_values(
        by=["status_light","overall_pf","oos_pf","overall_return_pct"],
        ascending=[True, False, False, False],
        na_position="last",
    ).reset_index(drop=True)

    eligible = overall_df[overall_df["overall_trades"] > OVERALL_MIN_TRADES][["Symbol","ExitFamily","params"]].copy()
    eligible = eligible.rename(columns={"params":"Parameter_Combo"})

    if regime_detail.empty or eligible.empty:
        regime_profile = pd.DataFrame(columns=[
            "regime_order","regime","status_light","status","trusted","eligible_param_count","median_regime_trades",
            "min_regime_trades","pooled_pass_rate","median_pf","median_expectancy","median_return_pct","median_max_dd_pct",
            "pnl_share_pct","confidence","comment","IdeaDescription","IdeaSlug"
        ])
        return overall_df, regime_profile

    eligible_regimes = regime_detail.merge(eligible, how="inner", on=["Symbol","ExitFamily","Parameter_Combo"])
    eligible_regimes = eligible_regimes.copy()
    eligible_regimes["trusted"] = eligible_regimes["Trades"] > REGIME_MIN_TRADES
    total_positive_regime_net = eligible_regimes.loc[eligible_regimes["NetProfit"] > 0, "NetProfit"].sum()
    pooled_rows = []
    for idx, regime in enumerate(REGIME_ORDER, start=1):
        g = eligible_regimes[(eligible_regimes["Regime_Label"] == regime) & (eligible_regimes["trusted"] == True)].copy()
        if g.empty:
            pooled_rows.append({
                "regime_order": idx,
                "regime": regime,
                "status_light": "WHITE",
                "status": "INSUFFICIENT_DATA",
                "trusted": False,
                "eligible_param_count": 0,
                "median_regime_trades": np.nan,
                "min_regime_trades": np.nan,
                "pooled_pass_rate": np.nan,
                "median_pf": np.nan,
                "median_expectancy": np.nan,
                "median_return_pct": np.nan,
                "median_max_dd_pct": np.nan,
                "pnl_share_pct": np.nan,
                "confidence": "LOW",
                "comment": "insufficient sample",
            })
            continue
        eligible_param_count = int(len(g))
        pooled_pass_rate = float(((g["ProfitFactor"] > 1.0) & (g["AvgTrade"] > 0)).mean())
        median_pf = float(g["ProfitFactor"].median()) if len(g) else np.nan
        median_expectancy = float(g["AvgTrade"].median()) if len(g) else np.nan
        median_return = float(g["ReturnPct"].median()) if len(g) else np.nan
        median_dd = float(g["MaxDD"].median()) if len(g) else np.nan
        median_trades = float(g["Trades"].median()) if len(g) else np.nan
        min_trades = float(g["Trades"].min()) if len(g) else np.nan
        pnl_share_pct = _share_pct(g.loc[g["NetProfit"] > 0, "NetProfit"].sum(), total_positive_regime_net)
        if eligible_param_count >= 8 and median_trades >= 80:
            confidence = "HIGH"
        elif eligible_param_count >= 4 and median_trades >= REGIME_MIN_TRADES:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"
        if pooled_pass_rate >= 0.60 and np.isfinite(median_pf) and median_pf > 1.0 and np.isfinite(median_expectancy) and median_expectancy > 0:
            status_light, status, comment = "GREEN", "STRONG", "good regime"
        elif pooled_pass_rate >= 0.35 and np.isfinite(median_pf) and median_pf >= 0.95:
            status_light, status, comment = "YELLOW", "MIXED", "mixed regime"
        else:
            status_light, status, comment = "RED", "WEAK", "weak regime"
        pooled_rows.append({
            "regime_order": idx,
            "regime": regime,
            "status_light": status_light,
            "status": status,
            "trusted": True,
            "eligible_param_count": eligible_param_count,
            "median_regime_trades": median_trades,
            "min_regime_trades": min_trades,
            "pooled_pass_rate": pooled_pass_rate,
            "median_pf": median_pf,
            "median_expectancy": median_expectancy,
            "median_return_pct": median_return,
            "median_max_dd_pct": median_dd,
            "pnl_share_pct": pnl_share_pct,
            "confidence": confidence,
            "comment": comment,
        })
    regime_profile = pd.DataFrame(pooled_rows)
    regime_profile["IdeaDescription"] = idea_description
    regime_profile["IdeaSlug"] = idea_slug
    return overall_df, regime_profile


# FIX: strategy_cls is now passed as the 4th element of every task tuple
# so multiprocessing workers never need to read _ACTIVE_STRATEGY_CLS from a global.
def _run_task(task):
    symbol_key, params, exit_spec, strategy_cls = task
    if strategy_cls is None:
        raise RuntimeError("No active strategy class set for runtime worker.")
    spec = INSTRUMENTS[symbol_key]
    candle_minutes = int(spec["bar_minutes"])
    base_symbol = spec["symbol"]
    round_trip_fixed_pct = float(CRYPTO_INSTRUMENTS[base_symbol]["round_trip_fixed_pct"])
    df_is, df_oos = _DATA_SPLITS[symbol_key]

    res_is, trades_is = run_single_combo(df_is, symbol_key, params, exit_spec, candle_minutes, strategy_cls)
    res_oos, trades_oos = run_single_combo(df_oos, symbol_key, params, exit_spec, candle_minutes, strategy_cls)
    trades_all = pd.concat([trades_is, trades_oos], ignore_index=True) if (not trades_is.empty or not trades_oos.empty) else pd.DataFrame()
    res_all = summarize_trades(trades_all)
    merged_regime_rows = _build_merged_regime_rows(trades_all, symbol_key, params, exit_spec, candle_minutes)

    top5_share = _top5_trade_pnl_share_pct(trades_all)
    positive_regime_net = sum(max(0.0, float(r["NetProfit"])) for r in merged_regime_rows)
    best_regime_net = max([max(0.0, float(r["NetProfit"])) for r in merged_regime_rows] + [0.0])
    best_regime_share = _share_pct(best_regime_net, positive_regime_net)

    return {
        "Symbol": symbol_key,
        "BaseSymbol": base_symbol,
        "BarMinutes": candle_minutes,
        "File": spec["file"],
        "ExitFamily": exit_spec["name"],
        "ExitMode": exit_spec["mode"],
        "ExitHoldMinutes": int(exit_spec.get("hold_minutes", 0) or 0),
        "ExitStopMult": float(exit_spec.get("stop_mult", 0.0) or 0.0),
        "ExitTargetMult": float(exit_spec.get("target_mult", 0.0) or 0.0),
        "Parameter_Combo": build_parameter_combo_key(params),
        "ATRPeriod": DAILY_ATR_PERIOD,
        "ATRCatastrophicMult": ATR_MULT_CATASTROPHIC,
        "RoundTripFixedPct": round_trip_fixed_pct,
        "FundingPenaltyPer8H": FUNDING_PENALTY_PER_8H,
        "RegimeClassificationEnabled": REGIME_CLASSIFICATION_ENABLED,
        "IS_ProfitFactor": res_is["ProfitFactor"],
        "OOS_ProfitFactor": res_oos["ProfitFactor"],
        "Overall_ProfitFactor": res_all["ProfitFactor"],
        "IS_MaxDD_Pct": _pct_of_cash(res_is["MaxDD"]),
        "OOS_MaxDD_Pct": _pct_of_cash(res_oos["MaxDD"]),
        "Overall_MaxDD_Pct": _pct_of_cash(res_all["MaxDD"]),
        "IS_NetProfit": res_is["NetProfit"],
        "OOS_NetProfit": res_oos["NetProfit"],
        "Overall_NetProfit": res_all["NetProfit"],
        "IS_ReturnPct": _pct_of_cash(res_is["NetProfit"]),
        "OOS_ReturnPct": _pct_of_cash(res_oos["NetProfit"]),
        "Overall_ReturnPct": _pct_of_cash(res_all["NetProfit"]),
        "IS_Trades": res_is["Trades"],
        "OOS_Trades": res_oos["Trades"],
        "Overall_Trades": res_all["Trades"],
        "IS_AvgTrade": res_is["AvgTrade"],
        "OOS_AvgTrade": res_oos["AvgTrade"],
        "Overall_AvgTrade": res_all["AvgTrade"],
        "IS_Sortino": res_is["Sortino"],
        "OOS_Sortino": res_oos["Sortino"],
        "Overall_Sortino": res_all["Sortino"],
        "Top5TradePnLSharePct": top5_share,
        "BestRegimePnLSharePct": best_regime_share,
        "_MergedRegimeRows": merged_regime_rows,
        **params,
    }


def main_runtime(template_file=None, strategy_cls=None, idea_description=None, entry_param_grid=None, **kwargs):
    global _DATA_SPLITS, _ACTIVE_STRATEGY_CLS

    template_file = template_file or __file__
    idea_description = clean_idea_description(
        idea_description if idea_description is not None else globals().get("IDEA_DESCRIPTION", "Unspecified trading idea")
    )
    entry_param_grid = normalize_entry_param_grid(
        entry_param_grid if entry_param_grid is not None else globals().get("ENTRY_PARAM_GRID", {})
    )

    base_dir = resolve_base_dir(template_file)
    results_dir = base_dir / RESULTS_DIRNAME
    results_dir.mkdir(parents=True, exist_ok=True)

    idea_slug = slugify_filename(idea_description)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    _ACTIVE_STRATEGY_CLS = strategy_cls or _resolve_strategy_cls()

    # FIX: skip missing files gracefully; bail out early if no data at all
    _DATA_SPLITS = {}
    for symbol_key, spec in INSTRUMENTS.items():
        path = base_dir / spec["file"]
        if not path.exists():
            print(f"Skipping {symbol_key} - missing file: {path}")
            continue
        df = load_and_prepare_data(path)
        _DATA_SPLITS[symbol_key] = split_dataframe_is_oos(df)

    if not _DATA_SPLITS:
        print("No data processed. Ensure your parquet files are in the directory.")
        return

    # FIX: pass strategy_cls inside each task so spawn workers receive it directly
    tasks = []
    clean_grid = normalize_entry_param_grid(entry_param_grid)
    for symbol_key in _DATA_SPLITS.keys():
        for params in iter_param_combos(clean_grid):
            for exit_spec in EXIT_FAMILIES:
                tasks.append((symbol_key, params, exit_spec, _ACTIVE_STRATEGY_CLS))

    n_proc = max(1, min(cpu_count(), 8))
    if n_proc == 1 or len(tasks) <= 1:
        task_rows = [_run_task(task) for task in tasks]
    else:
        try:
            # Use "fork" on Linux — workers inherit the populated _DATA_SPLITS global.
            # Fall back to sequential if pool fails for any reason.
            ctx = get_context("fork")
            with ctx.Pool(processes=n_proc) as pool:
                task_rows = pool.map(_run_task, tasks)
        except Exception:
            task_rows = [_run_task(task) for task in tasks]

    overall_summary, regime_profile = _build_overall_and_regime_frames(task_rows, idea_description, idea_slug)

    out_overall = results_dir / f"{timestamp}_{idea_slug}_overall_summary.csv"
    out_regimes = results_dir / f"{timestamp}_{idea_slug}_regime_profile.csv"
    overall_summary.to_csv(out_overall, index=False)
    regime_profile.to_csv(out_regimes, index=False)

    print("\n=== OVERALL SUMMARY ===\n")
    if overall_summary.empty:
        print("No summary rows available.")
    else:
        cols = [c for c in ["status_light","status","variant_name","overall_trades","oos_trades","overall_pf","oos_pf","coverage_score","profile_class"] if c in overall_summary.columns]
        print(overall_summary[cols].head(25).to_string(index=False))

    print("\n=== REGIME LIGHTS ===\n")
    if regime_profile.empty:
        print("No regime profile rows available.")
    else:
        emoji_map = {"GREEN": "🟢", "YELLOW": "🟡", "RED": "🔴", "WHITE": "⚪"}
        light_line = " | ".join(f"{r.regime}:{emoji_map.get(r.status_light, '⚪')}" for r in regime_profile.itertuples())
        print(light_line)
        print(regime_profile[["regime","status_light","status","eligible_param_count","median_regime_trades","median_pf","median_expectancy","confidence"]].to_string(index=False))

    print(f"\nSaved pass/fail summary                 -> {out_overall}")
    print(f"Saved regime profile                    -> {out_regimes}")


if __name__ == "__main__":
    main_runtime()