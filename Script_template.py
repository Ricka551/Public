import numpy as np
import pandas as pd
from backtesting.lib import crossover, crossunder
from template_runtime import (
    Strategy,
    BAR_MINUTES,
    TIME_EXIT_FAMILIES,
    ATR_MULT_CATASTROPHIC,
    DEFAULT_ORDER_SIZE_FRACTION,
    FORCE_CLOSE_EOD,
    normalize_entry_param_grid,
    passthrough,
    safe_positive_price,
    main_runtime,
    sma,
    ema,
    rsi,
    highest,
    lowest,
    true_range,
    compute_bar_atr,
    _ind_to_numpy,
)


# <<<BEGIN_IDEA_DESCRIPTION>>>
IDEA_DESCRIPTION = "Unspecified trading idea"
# <<<END_IDEA_DESCRIPTION>>>


# <<<BEGIN_PARAM_GRID>>>
ENTRY_PARAM_GRID = {
    "p1": [0],
    "p2": [0],
    "p3": [0],
    "p4": [0],
}
# <<<END_PARAM_GRID>>>


# <<<BEGIN_CUSTOM_FUNCTIONS>>>
# <<<END_CUSTOM_FUNCTIONS>>>


ENTRY_PARAM_GRID = normalize_entry_param_grid(ENTRY_PARAM_GRID)


class StrategyTemplate(Strategy):
    p1, p2, p3, p4 = 0, 0, 0, 0
    exit_family = TIME_EXIT_FAMILIES[0]["name"]
    hold_bars = max(1, TIME_EXIT_FAMILIES[0]["hold_minutes"] // BAR_MINUTES)
    datr_stop_mult = 0.0
    datr_target_mult = 0.0
    atr_mult_catastrophic = ATR_MULT_CATASTROPHIC


    def init(self):
        self.ind_daily_atr = self.I(passthrough, self.data.DailyATR, plot=False)
        self.ind_force_close = self.I(passthrough, self.data.ForceClose, plot=False)
        self.ind_regime_adx = self.I(passthrough, self.data.RegimeADX, plot=False)
        self.ind_regime_atr_pct = self.I(passthrough, self.data.RegimeATRPercentile, plot=False)


        # <<<BEGIN_INDICATOR_BLOCK>>>
        pass
        # <<<END_INDICATOR_BLOCK>>>


    def _get_atr(self):
        atr_value = float(self.ind_daily_atr[-1])
        if not np.isfinite(atr_value) or atr_value <= 0:
            return np.nan
        return atr_value


    def _uses_datr_exit(self):
        return str(self.exit_family).upper().startswith("DATR")


    def enter_long(self):
        price = float(self.data.Close[-1])
        atr_value = self._get_atr()
        if not np.isfinite(atr_value) or price <= 0:
            return


        catastrophic_dist = float(self.atr_mult_catastrophic * atr_value)
        sl_price = price - catastrophic_dist
        tp_price = None


        if self._uses_datr_exit():
            bracket_sl = price - self.datr_stop_mult * atr_value
            sl_price = max(sl_price, bracket_sl)
            tp_price = price + self.datr_target_mult * atr_value


        sl_price = safe_positive_price(sl_price)
        tp_price = safe_positive_price(tp_price)


        if sl_price is not None and sl_price < price:
            self.buy(
                size=DEFAULT_ORDER_SIZE_FRACTION,
                sl=sl_price,
                tp=tp_price,
                tag="LONG",
            )


    def enter_short(self):
        price = float(self.data.Close[-1])
        atr_value = self._get_atr()
        if not np.isfinite(atr_value) or price <= 0:
            return


        catastrophic_dist = float(self.atr_mult_catastrophic * atr_value)
        sl_price = price + catastrophic_dist
        tp_price = None


        if self._uses_datr_exit():
            bracket_sl = price + self.datr_stop_mult * atr_value
            sl_price = min(sl_price, bracket_sl)
            tp_price = price - self.datr_target_mult * atr_value


        sl_price = safe_positive_price(sl_price)
        tp_price = safe_positive_price(tp_price)


        if sl_price is not None and sl_price > price:
            self.sell(
                size=DEFAULT_ORDER_SIZE_FRACTION,
                sl=sl_price,
                tp=tp_price,
                tag="SHORT",
            )


    def next(self):
        if FORCE_CLOSE_EOD and self.ind_force_close[-1] > 0.5:
            if self.position:
                for trade in list(self.trades):
                    trade.close()
            return


        if str(self.exit_family).upper().startswith("TIME"):
            exit_submitted = False
            for trade in list(self.trades):
                bars_open = (len(self.data.Close) - 1) - trade.entry_bar
                if bars_open >= self.hold_bars:
                    trade.close()
                    exit_submitted = True
            if exit_submitted:
                return


        if self.position:
            return


        if not np.isfinite(self.ind_daily_atr[-1]) or self.ind_daily_atr[-1] <= 0:
            return


        # <<<BEGIN_ENTRY_BLOCK>>>
        pass
        # <<<END_ENTRY_BLOCK>>>


if __name__ == "__main__":
    main_runtime(
        template_file=__file__,
        strategy_cls=StrategyTemplate,
        idea_description=IDEA_DESCRIPTION,
        entry_param_grid=ENTRY_PARAM_GRID,
    )