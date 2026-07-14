import os
import re
import glob
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


# -----------------------------
# Config
# -----------------------------
FOLDER = r"A:\Python Trading\WFO\Exports"  # <-- set to your Strategy Analyzer export folder
PATTERN = "NinjaTrader Grid *.csv"
ENCODING = "utf-8-sig"
SHOW_PLOTS = False  # True = pop up plot windows (optional)


# -----------------------------
# Helpers
# -----------------------------
def find_latest_file(folder: str, pattern: str) -> str:
    paths = glob.glob(os.path.join(folder, pattern))
    if not paths:
        raise FileNotFoundError(f"No files found matching {pattern} in {folder}")
    return max(paths, key=os.path.getmtime)


def to_float(x):
    """Parse numbers like -131948.52, ($1,234.56), 1,234.56, blanks."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() == "nan":
        return np.nan
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1]
    s = re.sub(r"[$€£,]", "", s)
    try:
        val = float(s)
    except ValueError:
        return np.nan
    return -val if neg else val


def to_int(x):
    v = to_float(x)
    if np.isnan(v):
        return np.nan
    return int(round(v))


def guess_col(df, contains_any, exact_any=()):
    cols = list(df.columns)
    for e in exact_any:
        if e in cols:
            return e
    for c in cols:
        cl = c.lower()
        if any(substr.lower() in cl for substr in contains_any):
            return c
    return None


def camel_split(s: str) -> list:
    s = s.strip()
    if not s:
        return []
    s = re.sub(r"\s+", " ", s)
    s = s.strip("()").strip()
    s2 = re.sub(r"(?<=[a-z0-9\)\]])(?=[A-Z])", " ", s)
    s2 = re.sub(r"[_;,]", " ", s2)
    parts = [p.strip() for p in s2.split(" ") if p.strip()]
    return parts


def parse_parameters_cell(cell: str) -> dict:
    """
    NT cell often looks like:
      '1/5/1/True/... (ParamAParamBParamC...)'
    Returns dict param_name -> value_as_string.
    Falls back to Val0..ValN if names cannot be mapped reliably.
    """
    if cell is None or (isinstance(cell, float) and np.isnan(cell)):
        return {}
    s = str(cell).strip()
    if not s:
        return {}

    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", s)
    if m:
        values_part = m.group(1).strip()
        names_part = m.group(2).strip()
    else:
        values_part = s
        names_part = ""

    values = [v.strip() for v in values_part.split("/")]
    names_raw = camel_split(names_part)

    names_clean = []
    for t in names_raw:
        if t in ["Secondary"]:
            continue
        if t.lower() in ["(secondary)", "secondary)"]:
            continue
        names_clean.append(t)

    # Best-effort mapping when counts are roughly similar
    if len(names_clean) >= 3 and abs(len(names_clean) - len(values)) <= 5:
        n = min(len(names_clean), len(values))
        return {names_clean[i]: values[i] for i in range(n)}

    return {f"Val{i}": values[i] for i in range(len(values))}


def max_drawdown(equity: np.ndarray) -> float:
    if len(equity) == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    return float(dd.min())


def longest_streak(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for v in mask:
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def entropy_of_series(s: pd.Series) -> float:
    vc = s.value_counts(dropna=False)
    p = (vc / vc.sum()).to_numpy()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def avg_run_length(s: pd.Series) -> float:
    vals = s.astype(str).fillna("NaN").to_list()
    if not vals:
        return 0.0
    runs = []
    cur = 1
    for i in range(1, len(vals)):
        if vals[i] == vals[i - 1]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return float(np.mean(runs))


# -----------------------------
# Main
# -----------------------------
def main():
    latest = find_latest_file(FOLDER, PATTERN)
    csv_base = os.path.splitext(os.path.basename(latest))[0]

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(os.path.dirname(latest), f"{csv_base}__analysis__{run_stamp}")
    os.makedirs(run_dir, exist_ok=True)

    df = pd.read_csv(latest, encoding=ENCODING)
    df.columns = [c.strip() for c in df.columns]

    # Robust column detection (order can change, new columns can be inserted)
    col_instr = guess_col(df, contains_any=["instrument"], exact_any=("Instrument",))
    col_params = guess_col(df, contains_any=["parameters"], exact_any=("Parameters",))
    col_start = guess_col(df, contains_any=["start date"], exact_any=("Start date",))
    col_end = guess_col(df, contains_any=["end date"], exact_any=("End date",))
    col_pnl = guess_col(df, contains_any=["total net profit", "net profit"], exact_any=("Total net profit",))
    col_trades = guess_col(df, contains_any=["total # of trades", "# of trades", "trades"], exact_any=("Total # of trades",))
    col_gp = guess_col(df, contains_any=["gross profit"], exact_any=("Gross profit",))
    col_gl = guess_col(df, contains_any=["gross loss"], exact_any=("Gross loss",))

    required = [col_params, col_start, col_end, col_pnl]
    if any(c is None for c in required):
        raise ValueError(f"Missing required columns. Found columns: {df.columns.tolist()}")

    # Combined summary row: Instrument filled, Parameters blank
    combined_mask = (
        df[col_instr].notna()
        & df[col_instr].astype(str).str.strip().ne("")
        & (df[col_params].isna() | df[col_params].astype(str).str.strip().eq(""))
    )
    combined_row = df[combined_mask].head(1)

    # OOS period rows start after that combined row
    oos_df = df[~combined_mask].copy()
    oos_df["StartDT"] = pd.to_datetime(oos_df[col_start], errors="coerce")
    oos_df["EndDT"] = pd.to_datetime(oos_df[col_end], errors="coerce")
    oos_df = oos_df[oos_df["StartDT"].notna() & oos_df["EndDT"].notna()].copy()
    oos_df = oos_df.sort_values("StartDT").reset_index(drop=True)

    # Parse numerics
    oos_df["PeriodPnL"] = oos_df[col_pnl].apply(to_float)
    oos_df["PeriodPnL_filled"] = oos_df["PeriodPnL"].fillna(0.0)

    if col_trades is not None:
        oos_df["Trades"] = oos_df[col_trades].apply(to_int)
    else:
        oos_df["Trades"] = np.nan

    oos_df["Trades0"] = oos_df["Trades"].fillna(0).astype(int)
    oos_df["NoTrade"] = (oos_df["Trades0"] == 0)
    oos_df["Days"] = (oos_df["EndDT"] - oos_df["StartDT"]).dt.total_seconds() / 86400.0

    # Gross profit / loss if present
    oos_df["GrossProfit"] = oos_df[col_gp].apply(to_float) if col_gp is not None else np.nan
    oos_df["GrossLoss"] = oos_df[col_gl].apply(to_float) if col_gl is not None else np.nan  # often negative in NT

    # Equity curve (period-resolution)
    oos_df["Equity"] = oos_df["PeriodPnL_filled"].cumsum()

    equity = oos_df["Equity"].to_numpy()
    period_pnl = oos_df["PeriodPnL_filled"].to_numpy()

    # Metrics
    periods = int(len(oos_df))
    total_pnl = float(period_pnl.sum())
    win_rate = float((period_pnl > 0).mean()) if periods else 0.0
    mdd = max_drawdown(equity)

    gross_profit = float(period_pnl[period_pnl > 0].sum())
    gross_loss = float(-period_pnl[period_pnl < 0].sum())
    pf_period = (gross_profit / gross_loss) if gross_loss > 0 else np.inf

    avg_pnl = float(period_pnl.mean()) if periods else 0.0
    std_pnl = float(period_pnl.std(ddof=1)) if periods > 1 else 0.0
    sharpe_like = (avg_pnl / std_pnl) * np.sqrt(252) if std_pnl > 0 else np.nan

    downside = period_pnl[period_pnl < 0]
    downside_std = float(downside.std(ddof=1)) if len(downside) > 1 else 0.0
    sortino_like = (avg_pnl / downside_std) * np.sqrt(252) if downside_std > 0 else np.nan

    no_trade_pct = float(oos_df["NoTrade"].mean()) if periods else 0.0
    max_consec_no_trade = longest_streak(oos_df["NoTrade"].to_numpy())
    max_consec_loss = longest_streak((period_pnl < 0))
    max_consec_win = longest_streak((period_pnl > 0))

    trades_total = int(oos_df["Trades0"].sum())
    active_periods = int((~oos_df["NoTrade"]).sum())
    avg_trades_active = float(oos_df.loc[~oos_df["NoTrade"], "Trades0"].mean()) if active_periods else 0.0
    pnl_per_trade = float(total_pnl / trades_total) if trades_total > 0 else np.nan

    # Rolling PnL
    for w in [5, 10, 20]:
        oos_df[f"RollPnL_{w}"] = oos_df["PeriodPnL_filled"].rolling(w).sum() if periods >= w else np.nan

    # Best/worst periods
    top_n = min(10, periods)
    best_periods = oos_df.nlargest(top_n, "PeriodPnL_filled")[["StartDT", "EndDT", "PeriodPnL_filled", "Trades0", col_params]]
    worst_periods = oos_df.nsmallest(top_n, "PeriodPnL_filled")[["StartDT", "EndDT", "PeriodPnL_filled", "Trades0", col_params]]

    # Parameters wide
    param_dicts = oos_df[col_params].apply(parse_parameters_cell)
    all_param_names = sorted({k for d in param_dicts for k in d.keys()})
    params_wide = pd.DataFrame([{k: d.get(k, np.nan) for k in all_param_names} for d in param_dicts])

    nunique = params_wide.nunique(dropna=True)
    changing_params = nunique[nunique > 1].index.tolist()
    frozen_params = nunique[nunique <= 1].index.tolist()

    # Param churn
    param_churn_rows = []
    for p in changing_params:
        s = params_wide[p].astype(str)
        churn = float((s != s.shift(1)).mean()) if len(s) > 1 else 0.0
        ent = entropy_of_series(s)
        runlen = avg_run_length(s)
        param_churn_rows.append({
            "Parameter": p,
            "Entropy": ent,
            "ChangeRate": churn,
            "AvgRunLength": runlen,
            "UniqueValues": int(s.nunique(dropna=False))
        })
    churn_df = pd.DataFrame(param_churn_rows).sort_values(["Entropy", "ChangeRate"], ascending=False) if param_churn_rows else pd.DataFrame()

    # --- Profit factor per parameter-value (THIS IS THE NEW PIECE) ---
    param_value_pf_rows = []
    for p in changing_params:
        values = params_wide[p].astype(str)

        tmp = pd.DataFrame({
            "Parameter": p,
            "Value": values,
            "PeriodPnL": oos_df["PeriodPnL_filled"],
            "Trades": oos_df["Trades0"],
            "NoTrade": oos_df["NoTrade"],
            "GP": oos_df["GrossProfit"],
            "GL": oos_df["GrossLoss"],
        })

        def agg_pf(g):
            n = len(g)

            # Preferred: use GrossProfit/GrossLoss if populated
            gp = float(np.nansum(g["GP"].to_numpy()))
            gl = float(np.nansum(g["GL"].to_numpy()))  # often negative
            gl_abs = abs(gl)

            # Fallback if GP/GL are missing/blank: derive from PeriodPnL
            if (not np.isfinite(gp) and not np.isfinite(gl)) or (gp == 0.0 and gl == 0.0 and g["GP"].isna().all() and g["GL"].isna().all()):
                pnl = g["PeriodPnL"].to_numpy(dtype=float)
                gp = float(pnl[pnl > 0].sum())
                gl_abs = float(-pnl[pnl < 0].sum())

            pf = (gp / gl_abs) if gl_abs > 0 else np.inf

            pnl_total = float(g["PeriodPnL"].sum())
            win_rate = float((g["PeriodPnL"] > 0).mean()) if n else 0.0
            no_trade = int(g["NoTrade"].sum())

            return pd.Series({
                "Count": int(n),
                "ProfitFactor": float(pf),
                "TotalPnL": pnl_total,
                "MeanPnL": float(g["PeriodPnL"].mean()) if n else 0.0,
                "MedianPnL": float(g["PeriodPnL"].median()) if n else 0.0,
                "WinRatePeriods": win_rate,
                "NoTradePeriods": no_trade,
                "TradesTotal": int(g["Trades"].sum()),
            })

        out = tmp.groupby(["Parameter", "Value"], dropna=False).apply(agg_pf).reset_index()
        param_value_pf_rows.append(out)

    param_value_pf_df = pd.concat(param_value_pf_rows, ignore_index=True) if param_value_pf_rows else pd.DataFrame()

    # Combo stats (changing-only)
    if changing_params:
        combo_key = params_wide[changing_params].astype(str).agg("|".join, axis=1)
        combo_stats = (
            pd.DataFrame({
                "Combo": combo_key,
                "PeriodPnL": oos_df["PeriodPnL_filled"].values,
                "Trades": oos_df["Trades0"].values,
                "NoTrade": oos_df["NoTrade"].values
            })
            .groupby("Combo", dropna=False)
            .agg(
                Count=("PeriodPnL", "size"),
                TotalPnL=("PeriodPnL", "sum"),
                MeanPnL=("PeriodPnL", "mean"),
                MedianPnL=("PeriodPnL", "median"),
                WinRate=("PeriodPnL", lambda x: float((x > 0).mean())),
                NoTradePeriods=("NoTrade", lambda x: int(pd.Series(x).sum())),
                TradesTotal=("Trades", "sum"),
            )
            .sort_values("TotalPnL", ascending=False)
            .reset_index()
        )
    else:
        combo_stats = pd.DataFrame()

    # -----------------------------
    # Write outputs
    # -----------------------------
    oos_export_cols = ["StartDT", "EndDT", "Days", "PeriodPnL_filled", "Trades0", "NoTrade", "Equity", "RollPnL_5", "RollPnL_10", "RollPnL_20"]
    oos_df[oos_export_cols].to_csv(os.path.join(run_dir, f"{csv_base}__oos_periods.csv"), index=False)

    oos_df.loc[oos_df["NoTrade"], ["StartDT", "EndDT", "PeriodPnL_filled", "Trades0", col_params]].to_csv(
        os.path.join(run_dir, f"{csv_base}__no_trade_periods.csv"), index=False
    )

    best_periods.to_csv(os.path.join(run_dir, f"{csv_base}__best_periods.csv"), index=False)
    worst_periods.to_csv(os.path.join(run_dir, f"{csv_base}__worst_periods.csv"), index=False)

    if not churn_df.empty:
        churn_df.to_csv(os.path.join(run_dir, f"{csv_base}__param_churn.csv"), index=False)

    if not param_value_pf_df.empty:
        param_value_pf_df.to_csv(os.path.join(run_dir, f"{csv_base}__param_value_profit_factor.csv"), index=False)

    if not combo_stats.empty:
        combo_stats.to_csv(os.path.join(run_dir, f"{csv_base}__combo_stats.csv"), index=False)

    # Metrics TXT
    metrics_path = os.path.join(run_dir, f"{csv_base}__metrics.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write(f"Source file: {latest}\n")
        f.write(f"Run folder:  {run_dir}\n")
        f.write(f"Generated:   {datetime.now().isoformat(sep=' ', timespec='seconds')}\n\n")

        if len(combined_row):
            f.write("Combined row (as exported by NT):\n")
            f.write(combined_row.to_string(index=False))
            f.write("\n\n")

        f.write("OOS period-level stitched metrics (computed from OOS rows):\n")
        f.write(f"Periods:                     {periods}\n")
        f.write(f"TotalPnL:                    {total_pnl:.2f}\n")
        f.write(f"AvgPnL/Period:               {avg_pnl:.2f}\n")
        f.write(f"WinRate (periods):           {win_rate*100:.2f}%\n")
        f.write(f"ProfitFactor (period-level): {pf_period:.3f}\n")
        f.write(f"MaxDrawdown (period equity): {mdd:.2f}\n")
        f.write(f"Sharpe-like (period pnl):    {sharpe_like:.3f}\n")
        f.write(f"Sortino-like (period pnl):   {sortino_like:.3f}\n\n")

        f.write("Activity / reliability:\n")
        f.write(f"Total trades (sum periods):  {trades_total}\n")
        f.write(f"Active periods:              {active_periods}\n")
        f.write(f"No-trade periods:            {periods - active_periods}\n")
        f.write(f"No-trade %:                  {no_trade_pct*100:.2f}%\n")
        f.write(f"Avg trades / active period:  {avg_trades_active:.2f}\n")
        f.write(f"PnL per trade (approx):      {pnl_per_trade:.4f}\n\n")

        f.write("Streaks (period-level):\n")
        f.write(f"Max consecutive losing periods:  {max_consec_loss}\n")
        f.write(f"Max consecutive winning periods: {max_consec_win}\n")
        f.write(f"Max consecutive no-trade periods:{max_consec_no_trade}\n\n")

        f.write(f"Changing params: {len(changing_params)}\n")
        f.write(f"Frozen params:   {len(frozen_params)}\n")

    # -----------------------------
    # PDF report
    # -----------------------------
    pdf_path = os.path.join(run_dir, f"{csv_base}__report.pdf")
    with PdfPages(pdf_path) as pdf:
        # Summary page
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle(f"WFO Grid Report | {csv_base}", fontsize=16)
        text = []
        text.append(f"Source: {os.path.basename(latest)}")
        text.append(f"Generated: {datetime.now().isoformat(sep=' ', timespec='seconds')}")
        text.append("")
        text.append("OOS period-level stitched metrics:")
        text.append(f"  Periods: {periods}")
        text.append(f"  TotalPnL: {total_pnl:.2f}")
        text.append(f"  WinRate (periods): {win_rate*100:.2f}%")
        text.append(f"  PF (period-level): {pf_period:.3f}")
        text.append(f"  MaxDD (period equity): {mdd:.2f}")
        text.append(f"  Sharpe-like: {sharpe_like:.3f}")
        text.append(f"  Sortino-like: {sortino_like:.3f}")
        text.append("")
        text.append("Activity / reliability:")
        text.append(f"  Total trades: {trades_total}")
        text.append(f"  No-trade %: {no_trade_pct*100:.2f}%")
        text.append(f"  Max consecutive no-trade periods: {max_consec_no_trade}")
        text.append(f"  Max consecutive losing periods: {max_consec_loss}")
        text.append("")
        text.append("Parameter churn (top):")
        if not churn_df.empty:
            for _, r in churn_df.head(8).iterrows():
                text.append(
                    f"  {r['Parameter']}: Entropy {r['Entropy']:.2f}, ChangeRate {r['ChangeRate']:.2f}, "
                    f"AvgRun {r['AvgRunLength']:.2f}, Unique {r['UniqueValues']}"
                )
        else:
            text.append("  (No changing params detected)")
        plt.axis("off")
        plt.text(0.02, 0.95, "\n".join(text), va="top", family="monospace", fontsize=10)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Equity curve
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(oos_df["StartDT"], oos_df["Equity"], linewidth=2)
        ax.set_title("WFO OOS Equity (period-resolution)")
        ax.set_xlabel("Start date")
        ax.set_ylabel("Cumulative PnL")
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Rolling PnL
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(oos_df["StartDT"], oos_df["RollPnL_5"], label="Rolling 5", linewidth=1.6)
        ax.plot(oos_df["StartDT"], oos_df["RollPnL_10"], label="Rolling 10", linewidth=1.6)
        ax.axhline(0, color="black", linewidth=1, alpha=0.4)
        ax.set_title("Rolling OOS PnL (period-resolution)")
        ax.set_xlabel("Start date")
        ax.set_ylabel("Rolling sum PnL")
        ax.legend()
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Histogram of period PnL
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.hist(oos_df["PeriodPnL_filled"], bins=40)
        ax.set_title("Distribution of OOS Period PnL")
        ax.set_xlabel("Period PnL")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # NEW: For each parameter, bar chart = Profit Factor per chosen value (top 12 by frequency)
        TOP_N = 12
        PF_CAP = 10.0  # visualization cap only (CSV remains uncapped)

        for p in changing_params:
            # choose top values by frequency so it's "literally what the old chart shows" but with PF
            freq = params_wide[p].astype(str).value_counts(dropna=False).head(TOP_N)
            vals = freq.index.astype(str).tolist()

            if param_value_pf_df.empty:
                continue

            sub = param_value_pf_df[(param_value_pf_df["Parameter"] == p) & (param_value_pf_df["Value"].astype(str).isin(vals))].copy()
            sub["Value"] = sub["Value"].astype(str)
            sub = sub.set_index("Value").reindex(vals).reset_index()  # align to freq order

            y = sub["ProfitFactor"].to_numpy(dtype=float)
            y_plot = np.where(np.isfinite(y), np.minimum(y, PF_CAP), PF_CAP)

            fig, ax = plt.subplots(figsize=(12, 4))
            ax.bar(sub["Value"], y_plot)

            ax.set_title(f"Chosen value Profit Factor (top {TOP_N} by frequency) for {p}")
            ax.set_xlabel("Value")
            ax.set_ylabel(f"Profit Factor (capped at {PF_CAP} for display)")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(True, axis="y", alpha=0.3)

            for i, (n, pf, yp) in enumerate(zip(sub["Count"].fillna(0).to_numpy(), y, y_plot)):
                label_pf = "∞" if not np.isfinite(pf) else f"{pf:.2f}"
                ax.text(i, yp, f"n={int(n)}\nPF={label_pf}", ha="center", va="bottom", fontsize=8)

            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

            # Regime map (unchanged)
            s = params_wide[p].astype(str)
            cats = pd.Categorical(s)
            fig, ax = plt.subplots(figsize=(12, 3))
            ax.scatter(oos_df["StartDT"], cats.codes, s=18)
            ax.set_yticks(range(len(cats.categories)))
            if len(cats.categories) > 25:
                step = max(1, len(cats.categories) // 25)
                keep = list(range(0, len(cats.categories), step))
                ax.set_yticks(keep)
                ax.set_yticklabels([str(cats.categories[i]) for i in keep])
            else:
                ax.set_yticklabels([str(c) for c in cats.categories])
            ax.set_title(f"Regime map (chosen value over time): {p}")
            ax.set_xlabel("Start date")
            ax.set_ylabel("Value")
            ax.grid(True, alpha=0.2)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    # Optional standalone equity PNG
    equity_png = os.path.join(run_dir, f"{csv_base}__equity.png")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(oos_df["StartDT"], oos_df["Equity"], linewidth=2)
    ax.set_title("WFO OOS Equity (period-resolution)")
    ax.set_xlabel("Start date")
    ax.set_ylabel("Cumulative PnL")
    ax.grid(True, alpha=0.3)
    fig.savefig(equity_png, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)

    print("Done.")
    print(f"Analyzed:   {latest}")
    print(f"Run folder: {run_dir}")
    print(f"Report:     {pdf_path}")


if __name__ == "__main__":
    main()
