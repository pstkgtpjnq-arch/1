"""
Gold Engine V6.1 — Full multi-logic institutional system.
Translates all PineScript logic: structure detection, 5 entry modules,
2-gate scoring system, and signal generation.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional, List

from config import Config
from core.indicators import compute_all
from modules.session_intel import compute_session_columns, compute_asian_range, compute_round_numbers
from core.quant import QuantEngine, detect_divergence


@dataclass
class Signal:
    """A generated trading signal."""
    direction: str          # "LONG" or "SHORT"
    bar_index: int
    timestamp: pd.Timestamp
    price: float
    quality: str            # "A+ SNIPER", "A STRONG", "B VALID", "C WEAK"

    # Scores
    struct_score: int = 0
    confirm_score: int = 0
    net_score: int = 0
    total_score: int = 0

    # Reasons
    struct_reasons: str = ""
    confirm_reasons: str = ""
    active_modules: str = ""

    # Risk levels
    sl: float = 0.0
    tp1: float = 0.0
    tp2: float = 0.0
    rr1: float = 0.0
    rr2: float = 0.0

    # Sizing
    lot_size: float = 0.0

    # Context
    session: str = ""
    regime: str = ""
    vol_state: str = ""

    # Quality extras
    confluence_count: int = 0   # number of confluent factors
    squeeze_firing:   bool = False  # squeeze momentum released on this bar


class GoldEngine:
    """
    The core analysis engine — processes bars through the full V6.1 pipeline.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.signals: List[Signal] = []
        self._reset_state()

    def _reset_state(self):
        """Reset all stateful tracking variables. Call before each analyze() run
        to prevent state contamination between walk-forward folds / optimizer runs."""
        # Swing tracking
        self.last_swing_high: float = np.nan
        self.last_swing_low:  float = np.nan
        self.prev_swing_high: float = np.nan
        self.prev_swing_low:  float = np.nan
        self.last_sh_bar: int = 0
        self.last_sl_bar: int = 0

        # Order blocks
        self.bull_ob_top: float = np.nan
        self.bull_ob_bot: float = np.nan
        self.bull_ob_bar: int   = 0
        self.bear_ob_top: float = np.nan
        self.bear_ob_bot: float = np.nan
        self.bear_ob_bar: int   = 0

        # FVG
        self.fvg_bull_top: float = np.nan
        self.fvg_bull_bot: float = np.nan
        self.fvg_bear_top: float = np.nan
        self.fvg_bear_bot: float = np.nan

        # Anti-overtrading
        self.last_direction:  int  = 0
        self.last_signal_bar: int  = 0
        self.signals_this_kz: int  = 0
        self.was_in_kz:       bool = False

        # Macro context
        self._macro_ctx: dict = {}

    def reset(self):
        """Public alias — call this between walk-forward folds or optimizer runs."""
        self._reset_state()

    def analyze(self, df: pd.DataFrame,
                htf_df: Optional[pd.DataFrame] = None,
                macro_df: Optional[pd.DataFrame] = None,
                daily_levels: Optional[dict] = None,
                macro_context: Optional[dict] = None) -> pd.DataFrame:
        """
        Run the full V6.1 analysis pipeline on a DataFrame.
        Returns df with all indicator + signal columns.

        Args:
            daily_levels: dict from DailyWeeklyLevels.get() with
                          daily_open, weekly_open, prev_day_high/low keys.
        """
        if df.empty or len(df) < 60:
            return df

        # Reset stateful trackers so each analyze() starts clean.
        # This is essential for walk-forward correctness and optimizer isolation.
        self._reset_state()

        # Step 1: Compute all indicators
        df = compute_all(df, self.cfg.structure, self.cfg.momentum,
                         self.cfg.trend, self.cfg.volume)

        # Step 2: Session intelligence
        df = compute_session_columns(df)
        if self.cfg.gold.use_asian_bias:
            df = compute_asian_range(df)
        if self.cfg.gold.use_round_nums:
            df = compute_round_numbers(df, self.cfg.gold.round_proximity)

        # Step 3: Structure detection (swings, OBs, FVGs, BOS)
        df = self._detect_structure(df)

        # Step 4: HTF alignment
        if htf_df is not None and not htf_df.empty and self.cfg.mtf.use_mtf:
            df = self._merge_htf(df, htf_df, macro_df)

        # Step 4b: Inject daily/weekly open levels
        if daily_levels:
            d_open  = daily_levels.get("daily_open", 0)
            w_open  = daily_levels.get("weekly_open", 0)
            pd_hi   = daily_levels.get("prev_day_high", 0)
            pd_lo   = daily_levels.get("prev_day_low", 0)
            df["daily_open"]      = d_open  if d_open  else np.nan
            df["weekly_open"]     = w_open  if w_open  else np.nan
            df["prev_day_high"]   = pd_hi   if pd_hi   else np.nan
            df["prev_day_low"]    = pd_lo   if pd_lo   else np.nan
            if d_open:
                df["above_daily_open"]  = df["close"] > d_open
                df["below_daily_open"]  = df["close"] < d_open
            if w_open:
                df["above_weekly_open"] = df["close"] > w_open
                df["below_weekly_open"] = df["close"] < w_open

        # Step 4c: Quantitative analysis (divergence + large trades + VPIN)
        if not hasattr(self, "_quant"):
            self._quant = QuantEngine(hurst_window=60, vp_lookback=200)
        df = self._quant.analyze(df)

        # Store macro context for Gate 2 use
        self._macro_ctx = macro_context or {}

        # Step 5: Entry modules
        df = self._run_entry_modules(df)

        # Step 6: Gate 1 — Structure validation
        df = self._gate1_structure(df)

        # Step 7: Gate 2 — Confirmation scoring (now includes divergence + daily levels)
        df = self._gate2_confirmation(df)

        # Step 8: Signal generation with anti-overtrading
        df = self._generate_signals(df)

        # Defragment DataFrame (many column insertions cause fragmentation)
        return df.copy()

    # ─────────────────────────────────────────────────────────
    # STRUCTURE DETECTION
    # ─────────────────────────────────────────────────────────
    def _detect_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        lb = self.cfg.structure.swing_lb
        ob_lb = self.cfg.structure.ob_lookback

        h = df["high"].values
        l = df["low"].values
        c = df["close"].values
        o = df["open"].values

        n = len(df)

        # Arrays for results
        is_sh = np.zeros(n, dtype=bool)
        is_sl = np.zeros(n, dtype=bool)
        bos_bull = np.zeros(n, dtype=bool)
        bos_bear = np.zeros(n, dtype=bool)
        in_bull_ob = np.zeros(n, dtype=bool)
        in_bear_ob = np.zeros(n, dtype=bool)
        bull_fvg = np.zeros(n, dtype=bool)
        bear_fvg = np.zeros(n, dtype=bool)
        in_bull_fvg = np.zeros(n, dtype=bool)
        in_bear_fvg = np.zeros(n, dtype=bool)

        swing_high_arr = np.full(n, np.nan)
        swing_low_arr = np.full(n, np.nan)

        for i in range(lb * 2, n):
            # Fractal swing detection
            window = 2 * lb + 1
            start = i - lb * 2
            seg_h = h[start:start + window]
            seg_l = l[start:start + window]

            if h[i - lb] == seg_h.max():
                is_sh[i] = True
                self.prev_swing_high = self.last_swing_high
                self.last_swing_high = h[i - lb]
                self.last_sh_bar = i - lb

            if l[i - lb] == seg_l.min():
                is_sl[i] = True
                self.prev_swing_low = self.last_swing_low
                self.last_swing_low = l[i - lb]
                self.last_sl_bar = i - lb

            swing_high_arr[i] = self.last_swing_high
            swing_low_arr[i] = self.last_swing_low

            # Break of Structure
            if not np.isnan(self.last_swing_high):
                if c[i] > self.last_swing_high and c[i-1] <= self.last_swing_high:
                    bos_bull[i] = True
            if not np.isnan(self.last_swing_low):
                if c[i] < self.last_swing_low and c[i-1] >= self.last_swing_low:
                    bos_bear[i] = True

            # Order Block Detection
            atr_val = df["atr"].iloc[i] if "atr" in df.columns else 1.0
            disp_thresh = atr_val * 1.5

            if (c[i] - o[i]) > disp_thresh and c[i] > o[i]:  # Bull displacement
                if i > 0 and c[i-1] < o[i-1]:  # Previous was bearish
                    self.bull_ob_top = o[i-1]
                    self.bull_ob_bot = c[i-1]
                    self.bull_ob_bar = i - 1

            if (o[i] - c[i]) > disp_thresh and c[i] < o[i]:  # Bear displacement
                if i > 0 and c[i-1] > o[i-1]:  # Previous was bullish
                    self.bear_ob_top = c[i-1]
                    self.bear_ob_bot = o[i-1]
                    self.bear_ob_bar = i - 1

            # Check if in OB zone
            if not np.isnan(self.bull_ob_top) and (i - self.bull_ob_bar) < ob_lb:
                if l[i] <= self.bull_ob_top and c[i] >= self.bull_ob_bot:
                    in_bull_ob[i] = True
                if c[i] < self.bull_ob_bot:  # Invalidated
                    self.bull_ob_top = np.nan

            if not np.isnan(self.bear_ob_top) and (i - self.bear_ob_bar) < ob_lb:
                if h[i] >= self.bear_ob_bot and c[i] <= self.bear_ob_top:
                    in_bear_ob[i] = True
                if c[i] > self.bear_ob_top:  # Invalidated
                    self.bear_ob_top = np.nan

            # FVG Detection
            if i >= 2:
                if l[i] > h[i-2] and c[i] > o[i]:
                    bull_fvg[i] = True
                    self.fvg_bull_top = l[i]
                    self.fvg_bull_bot = h[i-2]
                if h[i] < l[i-2] and c[i] < o[i]:
                    bear_fvg[i] = True
                    self.fvg_bear_top = l[i-2]
                    self.fvg_bear_bot = h[i]

            if not np.isnan(self.fvg_bull_top):
                if l[i] <= self.fvg_bull_top and c[i] >= self.fvg_bull_bot:
                    in_bull_fvg[i] = True
            if not np.isnan(self.fvg_bear_top):
                if h[i] >= self.fvg_bear_bot and c[i] <= self.fvg_bear_top:
                    in_bear_fvg[i] = True

        # Batch-assign all structure columns at once to avoid DataFrame fragmentation
        new_cols = {
            "is_swing_high":  is_sh,
            "is_swing_low":   is_sl,
            "last_swing_high": swing_high_arr,
            "last_swing_low":  swing_low_arr,
            "bos_bull":       bos_bull,
            "bos_bear":       bos_bear,
            "in_bull_ob":     in_bull_ob,
            "in_bear_ob":     in_bear_ob,
            "bull_fvg":       bull_fvg,
            "bear_fvg":       bear_fvg,
            "in_bull_fvg":    in_bull_fvg,
            "in_bear_fvg":    in_bear_fvg,
        }
        df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        # CHoCH — depends on previous columns
        df["choch_bull"] = df["bos_bull"] & (df["ema_fast"].shift(1) < df["ema_mid"].shift(1))
        df["choch_bear"] = df["bos_bear"] & (df["ema_fast"].shift(1) > df["ema_mid"].shift(1))
        df = df.copy()  # final defragment

        return df

    # ─────────────────────────────────────────────────────────
    # HTF MERGE
    # ─────────────────────────────────────────────────────────
    def _merge_htf(self, df: pd.DataFrame,
                   htf_df: pd.DataFrame,
                   macro_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Merge higher-timeframe data via forward-fill."""
        from core.indicators import ema as calc_ema, rsi as calc_rsi

        if not htf_df.empty:
            htf_ema_m = calc_ema(htf_df["close"], self.cfg.structure.ema_mid)
            htf_ema_s = calc_ema(htf_df["close"], self.cfg.structure.ema_slow)
            htf_rsi_val = calc_rsi(htf_df["close"], self.cfg.momentum.rsi_len)

            htf_data = pd.DataFrame({
                "htf_ema_m": htf_ema_m,
                "htf_ema_s": htf_ema_s,
                "htf_rsi": htf_rsi_val,
            }, index=htf_df.index)

            df = df.join(htf_data, how="left")
            for col in ["htf_ema_m", "htf_ema_s", "htf_rsi"]:
                df[col] = df[col].ffill()

            df["htf_bull"] = (df["close"] > df["htf_ema_m"]) & (df["htf_ema_m"] > df["htf_ema_s"])
            df["htf_bear"] = (df["close"] < df["htf_ema_m"]) & (df["htf_ema_m"] < df["htf_ema_s"])
            df["htf_rsi_bull"] = (df["htf_rsi"] > 45) & (df["htf_rsi"] < 70)
            df["htf_rsi_bear"] = (df["htf_rsi"] < 55) & (df["htf_rsi"] > 30)
        else:
            for col in ["htf_bull", "htf_bear", "htf_rsi_bull", "htf_rsi_bear"]:
                df[col] = False

        if macro_df is not None and not macro_df.empty:
            macro_ema_val = calc_ema(macro_df["close"], self.cfg.structure.ema_slow)
            macro_data = pd.DataFrame({"macro_ema": macro_ema_val}, index=macro_df.index)
            df = df.join(macro_data, how="left")
            df["macro_ema"] = df["macro_ema"].ffill()
            df["macro_trend_bull"] = df["close"] > df["macro_ema"]
            df["macro_trend_bear"] = df["close"] < df["macro_ema"]
        else:
            df["macro_trend_bull"] = True  # Default bullish bias for gold 2026
            df["macro_trend_bear"] = False

        return df

    # ─────────────────────────────────────────────────────────
    # ENTRY MODULES (5 diverse logics)
    # ─────────────────────────────────────────────────────────
    def _run_entry_modules(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        mod_bull = np.zeros(n, dtype=int)
        mod_bear = np.zeros(n, dtype=int)
        mod_bull_names = [""] * n
        mod_bear_names = [""] * n

        c = df["close"].values
        o = df["open"].values
        h = df["high"].values
        l = df["low"].values
        atr_v = df["atr"].values

        for i in range(20, n):
            mb = 0
            mbn = ""
            mbe = 0
            mben = ""

            # ① LIQUIDITY SWEEP & RECLAIM
            if self.cfg.modules.use_liquidity_sweep:
                sh = df["last_swing_high"].iloc[i]
                sl_val = df["last_swing_low"].iloc[i]

                if not np.isnan(sl_val):
                    if l[i] < sl_val and c[i] > sl_val and c[i] > o[i] and (c[i] - l[i]) > atr_v[i] * 0.5:
                        mb += 4
                        mbn += "①LIQ "
                if not np.isnan(sh):
                    if h[i] > sh and c[i] < sh and c[i] < o[i] and (h[i] - c[i]) > atr_v[i] * 0.5:
                        mbe += 4
                        mben += "①LIQ "

            # ② FIBONACCI GOLDEN ZONE
            if self.cfg.modules.use_fibonacci_zone:
                sh = df["last_swing_high"].iloc[i]
                sl_val = df["last_swing_low"].iloc[i]
                psh = self.prev_swing_high if not np.isnan(self.prev_swing_high) else sh
                psl = self.prev_swing_low if not np.isnan(self.prev_swing_low) else sl_val

                if not np.isnan(sh) and not np.isnan(psl):
                    bull_range = sh - psl
                    if bull_range > atr_v[i] * 2:
                        fib_618 = sh - bull_range * 0.618
                        fib_786 = sh - bull_range * 0.786
                        if c[i] <= fib_618 and c[i] >= fib_786 and df["candle_bull"].iloc[i]:
                            mb += 4
                            mbn += "②FIB "

                if not np.isnan(sl_val) and not np.isnan(psh):
                    bear_range = psh - sl_val
                    if bear_range > atr_v[i] * 2:
                        fib_618 = sl_val + bear_range * 0.618
                        fib_786 = sl_val + bear_range * 0.786
                        if c[i] >= fib_618 and c[i] <= fib_786 and df["candle_bear"].iloc[i]:
                            mbe += 4
                            mben += "②FIB "

            # ③ MOMENTUM IGNITION
            if self.cfg.modules.use_momentum_ignition:
                bb_w = df["bb_width"].iloc[i-1] if i > 0 else 0
                bb_wma = df["bb_width_ma"].iloc[i-1] if i > 0 else 1
                squeeze = bb_w < bb_wma * 0.8 if bb_wma > 0 else False

                recent_range = max(h[max(0,i-4):i+1]) - min(l[max(0,i-4):i+1])
                compressed = recent_range < atr_v[i] * 3

                squeeze_state = squeeze or compressed

                if squeeze_state and df["bull_displacement"].iloc[i] and c[i] > df["bb_upper"].iloc[i] and df["vol_spike"].iloc[i]:
                    mb += 5
                    mbn += "③IGN "
                if squeeze_state and df["bear_displacement"].iloc[i] and c[i] < df["bb_lower"].iloc[i] and df["vol_spike"].iloc[i]:
                    mbe += 5
                    mben += "③IGN "

            # ④ TREND CONTINUATION PULLBACK
            if self.cfg.modules.use_trend_continuation:
                if (df["ema_bull_stack"].iloc[i] and df["strong_trend"].iloc[i] and
                    df["uptrend_dmi"].iloc[i] and df["near_ema_m"].iloc[i]):
                    if (df["bull_pin"].iloc[i] or df["bull_engulf"].iloc[i] or
                        (c[i] > o[i] and l[i] <= df["ema_mid"].iloc[i] * 1.001 and c[i] > df["ema_mid"].iloc[i])):
                        mb += 4
                        mbn += "④TREND "

                if (df["ema_bear_stack"].iloc[i] and df["strong_trend"].iloc[i] and
                    df["downtrend_dmi"].iloc[i] and df["near_ema_m"].iloc[i]):
                    if (df["bear_pin"].iloc[i] or df["bear_engulf"].iloc[i] or
                        (c[i] < o[i] and h[i] >= df["ema_mid"].iloc[i] * 0.999 and c[i] < df["ema_mid"].iloc[i])):
                        mbe += 4
                        mben += "④TREND "

            # ⑤ VOLATILITY EXPANSION (News/Tariff Spike)
            if self.cfg.modules.use_volatility_expansion:
                bar_range = h[i] - l[i]
                avg_range_5 = np.mean([h[j] - l[j] for j in range(max(0, i-19), i+1)]) if i >= 1 else bar_range
                vol_expansion = bar_range > avg_range_5 * 2.0 and df["vol_spike"].iloc[i]

                if vol_expansion:
                    v_recovery_bull = (c[i] - l[i]) > bar_range * 0.7 and c[i] > o[i]
                    v_recovery_bear = (h[i] - c[i]) > bar_range * 0.7 and c[i] < o[i]

                    body_v = abs(c[i] - o[i])
                    spike_bull = c[i] > o[i] and body_v > bar_range * 0.6 and df["rvol"].iloc[i] > 2.0
                    spike_bear = c[i] < o[i] and body_v > bar_range * 0.6 and df["rvol"].iloc[i] > 2.0

                    if v_recovery_bull or spike_bull:
                        mb += 4
                        mbn += "⑤VOLX "
                    if v_recovery_bear or spike_bear:
                        mbe += 4
                        mben += "⑤VOLX "

            mod_bull[i] = mb
            mod_bear[i] = mbe
            mod_bull_names[i] = mbn
            mod_bear_names[i] = mben

        df["module_bull_score"] = mod_bull
        df["module_bear_score"] = mod_bear
        df["active_module_bull"] = mod_bull_names
        df["active_module_bear"] = mod_bear_names

        return df

    # ─────────────────────────────────────────────────────────
    # GATE 1: STRUCTURE
    # ─────────────────────────────────────────────────────────
    def _gate1_structure(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        sb = np.zeros(n, dtype=int)
        sbe = np.zeros(n, dtype=int)

        for i in range(n):
            bull = 0
            bear = 0

            if df["in_bull_ob"].iloc[i]: bull += 3
            if df["in_bear_ob"].iloc[i]: bear += 3
            if df["in_bull_fvg"].iloc[i]: bull += 2
            if df["in_bear_fvg"].iloc[i]: bear += 2
            if df["bos_bull"].iloc[i]: bull += 2
            if df["bos_bear"].iloc[i]: bear += 2
            if df["choch_bull"].iloc[i]: bull += 3
            if df["choch_bear"].iloc[i]: bear += 3
            if df["sfp_bull"].iloc[i]: bull += 3
            if df["sfp_bear"].iloc[i]: bear += 3

            # S/R confluence
            sr_bull = sum([df["near_ema_m"].iloc[i], df["near_ema_s"].iloc[i], df["at_bb_low"].iloc[i]])
            if sr_bull >= 2: bull += 2
            sr_bear = sum([df["near_ema_m"].iloc[i], df["near_ema_s"].iloc[i], df["at_bb_up"].iloc[i]])
            if sr_bear >= 2: bear += 2

            # Absorption
            if df["absorption_bull"].iloc[i] and (df["near_ema_m"].iloc[i] or df["near_ema_s"].iloc[i] or df["at_bb_low"].iloc[i]):
                bull += 2
            if df["absorption_bear"].iloc[i] and (df["near_ema_m"].iloc[i] or df["near_ema_s"].iloc[i] or df["at_bb_up"].iloc[i]):
                bear += 2

            # Module scores count as structure
            bull += df["module_bull_score"].iloc[i]
            bear += df["module_bear_score"].iloc[i]

            sb[i] = bull
            sbe[i] = bear

        df["struct_bull_score"] = sb
        df["struct_bear_score"] = sbe

        thresh = 4 if self.cfg.scoring.require_structure else 0
        df["gate1_bull"] = df["struct_bull_score"] >= thresh
        df["gate1_bear"] = df["struct_bear_score"] >= thresh

        return df

    # ─────────────────────────────────────────────────────────
    # GATE 2: CONFIRMATION SCORING
    # ─────────────────────────────────────────────────────────
    def _gate2_confirmation(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        cb = np.zeros(n, dtype=int)
        cbe = np.zeros(n, dtype=int)

        for i in range(n):
            bull = 0
            bear = 0

            # RSI
            rsi_v = df["rsi"].iloc[i]
            if rsi_v < 35: bull += 2
            elif rsi_v < 45 and rsi_v > (df["rsi"].iloc[i-1] if i > 0 else 50): bull += 1
            if rsi_v > 65: bear += 2
            elif rsi_v > 55 and rsi_v < (df["rsi"].iloc[i-1] if i > 0 else 50): bear += 1

            # MFI
            mfi_v = df["mfi"].iloc[i]
            if mfi_v < 25: bull += 2
            if mfi_v > 75: bear += 2

            # MACD
            if df["macd_cross_bull"].iloc[i]: bull += 2
            elif df["macd_bull"].iloc[i] and df["macd_hist_growing"].iloc[i]: bull += 1
            if df["macd_cross_bear"].iloc[i]: bear += 2
            elif df["macd_bear"].iloc[i] and df["macd_hist_growing"].iloc[i]: bear += 1

            # Stochastic
            if df["stoch_bull_cross"].iloc[i] or df["stoch_oversold"].iloc[i]: bull += 1
            if df["stoch_bear_cross"].iloc[i] or df["stoch_overbought"].iloc[i]: bear += 1

            # EMA Stack
            if df["ema_bull_stack"].iloc[i]: bull += 2
            if df["ema_bear_stack"].iloc[i]: bear += 2

            # ADX
            if df["strong_trend"].iloc[i] and df["adx_rising"].iloc[i]:
                if df["uptrend_dmi"].iloc[i]: bull += 2
                elif df["downtrend_dmi"].iloc[i]: bear += 2
            elif df["strong_trend"].iloc[i]:
                if df["uptrend_dmi"].iloc[i]: bull += 1
                elif df["downtrend_dmi"].iloc[i]: bear += 1

            # Market regime
            if df["market_regime"].iloc[i] == "TRENDING":
                if df["uptrend_dmi"].iloc[i]: bull += 1
                elif df["downtrend_dmi"].iloc[i]: bear += 1

            # Volume
            if df["vol_confirms_bull"].iloc[i] and df["vol_spike"].iloc[i]: bull += 2
            elif df["vol_confirms_bull"].iloc[i]: bull += 1
            if df["vol_confirms_bear"].iloc[i] and df["vol_spike"].iloc[i]: bear += 2
            elif df["vol_confirms_bear"].iloc[i]: bear += 1

            # VWAP
            if self.cfg.volume.use_vwap and "vwap" in df.columns:
                vwap_v = df["vwap"].iloc[i]
                if df["close"].iloc[i] > vwap_v:
                    if i > 0 and df["close"].iloc[i-1] <= vwap_v: bull += 2
                    else: bull += 1
                if df["close"].iloc[i] < vwap_v:
                    if i > 0 and df["close"].iloc[i-1] >= vwap_v: bear += 2
                    else: bear += 1

            # HTF
            if self.cfg.mtf.use_mtf:
                if "htf_bull" in df.columns:
                    if df["htf_bull"].iloc[i] and df["htf_rsi_bull"].iloc[i]: bull += 2
                    elif df["htf_bull"].iloc[i]: bull += 1
                    if df["htf_bear"].iloc[i] and df["htf_rsi_bear"].iloc[i]: bear += 2
                    elif df["htf_bear"].iloc[i]: bear += 1

                if "macro_trend_bull" in df.columns:
                    if df["macro_trend_bull"].iloc[i]: bull += 1
                    if df["macro_trend_bear"].iloc[i]: bear += 1

            # Asian bias
            if self.cfg.gold.use_asian_bias and "daily_bias" in df.columns:
                bias = df["daily_bias"].iloc[i]
                if bias == 1: bull += 2
                if bias == -1: bear += 2

            # Candle patterns
            if self.cfg.scoring.use_candle_patterns:
                if df["candle_bull"].iloc[i]: bull += 2
                if df["candle_bear"].iloc[i]: bear += 2

            # Round numbers
            if self.cfg.gold.use_round_nums and "near_round_number" in df.columns:
                if df["near_round_number"].iloc[i]:
                    nr = df["nearest_round"].iloc[i] if "nearest_round" in df.columns else 0
                    if df["close"].iloc[i] > nr: bull += 1
                    else: bear += 1

            # Daily / Weekly open levels (institutional reference)
            c_now = df["close"].iloc[i]
            if "above_daily_open" in df.columns:
                if df["above_daily_open"].iloc[i]:  bull += 1
                if df["below_daily_open"].iloc[i]:  bear += 1
            if "above_weekly_open" in df.columns:
                if df["above_weekly_open"].iloc[i]: bull += 1
                if df["below_weekly_open"].iloc[i]: bear += 1
            # Previous day high/low as S/R
            if "prev_day_high" in df.columns:
                pdh = df["prev_day_high"].iloc[i]
                pdl = df["prev_day_low"].iloc[i]
                atr_v = df["atr"].iloc[i] if "atr" in df.columns else 1.0
                if pdh > 0 and abs(c_now - pdh) < atr_v * 0.5:
                    bear += 1   # near prev day high = resistance
                if pdl > 0 and abs(c_now - pdl) < atr_v * 0.5:
                    bull += 1   # near prev day low = support

            # Williams %R — more responsive overbought/oversold
            if "willr" in df.columns:
                wr_v = df["willr"].iloc[i]
                if df["willr_bull_cross"].iloc[i]:    bull += 3   # exits oversold = reversal
                elif df["willr_oversold"].iloc[i]:    bull += 1
                if df["willr_bear_cross"].iloc[i]:    bear += 3   # exits overbought = reversal
                elif df["willr_overbought"].iloc[i]:  bear += 1

            # Squeeze Momentum — explosive move detection
            if "squeeze_fire_bull" in df.columns:
                if df["squeeze_fire_bull"].iloc[i]:   bull += 3   # squeeze released bullish
                elif df["squeeze_bull_build"].iloc[i]: bull += 1  # building compression
            if "squeeze_fire_bear" in df.columns:
                if df["squeeze_fire_bear"].iloc[i]:   bear += 3   # squeeze released bearish
                elif df["squeeze_bear_build"].iloc[i]: bear += 1  # building compression

            # RSI / MACD / Stochastic divergence (+3 each, same as Pine Script)
            if "any_bull_div" in df.columns and df["any_bull_div"].iloc[i]:
                bull += 3
            if "any_bear_div" in df.columns and df["any_bear_div"].iloc[i]:
                bear += 3

            # VPIN (order flow toxicity) — high toxicity + directional = conviction
            if "vpin" in df.columns:
                vpin_v = df["vpin"].iloc[i]
                if vpin_v > 0.65:
                    if df["close"].iloc[i] > (df["close"].iloc[i-1] if i > 0 else df["close"].iloc[i]):
                        bull += 1
                    else:
                        bear += 1

            # Large institutional trades
            if "large_bull_trade" in df.columns and df["large_bull_trade"].iloc[i]:
                bull += 2
            if "large_bear_trade" in df.columns and df["large_bear_trade"].iloc[i]:
                bear += 2

            # Seasonality bias (intraday + monthly combined)
            if "seasonality_bias" in df.columns:
                seas = df["seasonality_bias"].iloc[i]
                if isinstance(seas, float) and seas == seas:  # not NaN
                    if seas > 0.5:  bull += 1
                    elif seas < -0.5: bear += 1

            # Macro context (DXY + risk mode — from daily macro data)
            # Weak dollar + risk-off = bullish gold context (+1 each when aligned)
            mctx = getattr(self, "_macro_ctx", {})
            if mctx:
                if mctx.get("dxy_bias") == "BEARISH":   bull += 1  # weak dollar = gold up
                if mctx.get("dxy_bias") == "BULLISH":   bear += 1  # strong dollar = gold pressure
                if mctx.get("risk_mode") == "RISK_OFF":  bull += 1  # safe haven demand
                if mctx.get("risk_mode") == "RISK_ON":   bear += 1  # less gold demand
                if mctx.get("real_rate_bias") == "BULLISH": bull += 1  # negative real rates
                if mctx.get("real_rate_bias") == "BEARISH": bear += 1  # high real rates pressure

            cb[i] = bull
            cbe[i] = bear

        # Session weight
        sw = df["session_weight"].values if "session_weight" in df.columns else np.ones(n)
        sw_capped = np.minimum(sw, 1.4)

        df["raw_confirm_bull"] = cb
        df["raw_confirm_bear"] = cbe
        df["final_bull_score"] = (cb * sw_capped).astype(int)
        df["final_bear_score"] = (cbe * sw_capped).astype(int)

        df["net_score"] = df["final_bull_score"] - df["final_bear_score"]

        min_cs = self.cfg.scoring.min_confirm_score
        min_ns = self.cfg.scoring.min_net_score

        df["gate2_bull"] = (df["final_bull_score"] >= min_cs) & (df["net_score"] >= min_ns)
        df["gate2_bear"] = (df["final_bear_score"] >= min_cs) & (df["net_score"] <= -min_ns)

        # Total scores
        df["total_bull"] = df["struct_bull_score"] + df["final_bull_score"]
        df["total_bear"] = df["struct_bear_score"] + df["final_bear_score"]

        return df

    # ─────────────────────────────────────────────────────────
    # SIGNAL GENERATION + ANTI-OVERTRADING
    # ─────────────────────────────────────────────────────────
    def _generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        long_sig  = np.zeros(n, dtype=bool)
        short_sig = np.zeros(n, dtype=bool)
        cooldown_rem = np.zeros(n, dtype=int)   # bars remaining in cooldown

        prot = self.cfg.protection

        for i in range(n):
            # Check if entering/exiting kill zone
            in_kz_now = df["in_kill_zone"].iloc[i] if "in_kill_zone" in df.columns else True
            if in_kz_now and not self.was_in_kz:
                self.signals_this_kz = 0
            self.was_in_kz = in_kz_now

            # Dynamic cooldown
            cd = prot.base_cooldown
            if prot.use_dynamic_cooldown:
                if df["is_high_vol"].iloc[i]: cd = int(cd * 0.6)
                elif df["is_low_vol"].iloc[i]: cd = int(cd * 1.5)

            # Filter checks
            bars_since = i - self.last_signal_bar if self.last_signal_bar > 0 else cd
            is_cooldown = bars_since < cd and self.last_signal_bar > 0
            cooldown_rem[i] = max(0, cd - bars_since) if is_cooldown else 0

            is_choppy = prot.strict_chop and df["market_regime"].iloc[i] == "CHOPPY"
            is_dead = prot.strict_lowvol and df["is_low_vol"].iloc[i] and not df["vol_spike"].iloc[i]
            kz_blocked = self.cfg.gold.use_killzones and not in_kz_now
            max_hit = self.signals_this_kz >= prot.max_signals_session
            vol_dry_block = df["vol_dry"].iloc[i] and not df["vol_spike"].iloc[i]

            raw_long  = df["gate1_bull"].iloc[i] and df["gate2_bull"].iloc[i]
            raw_short = df["gate1_bear"].iloc[i] and df["gate2_bear"].iloc[i]

            can_long  = (raw_long  and not is_choppy and not is_dead and not is_cooldown
                         and not kz_blocked and not max_hit and not vol_dry_block)
            can_short = (raw_short and not is_choppy and not is_dead and not is_cooldown
                         and not kz_blocked and not max_hit and not vol_dry_block)

            if prot.strict_repeats:
                if self.last_direction == 1:  can_long  = False
                if self.last_direction == -1: can_short = False

            # Resolve conflicts
            if can_long and can_short:
                if df["net_score"].iloc[i] > 0: can_short = False
                else: can_long = False

            if can_long:
                long_sig[i] = True
                self.last_direction = 1
                self.last_signal_bar = i
                self.signals_this_kz += 1
                cooldown_rem[i] = 0

            if can_short:
                short_sig[i] = True
                self.last_direction = -1
                self.last_signal_bar = i
                self.signals_this_kz += 1
                cooldown_rem[i] = 0

        df["long_signal"]     = long_sig
        df["short_signal"]    = short_sig
        df["cooldown_remaining"] = cooldown_rem   # sidebar uses this

        # Quality labels — ASCII only, no emoji (avoids encoding issues on some platforms)
        df["quality_long"] = np.where(
            df["total_bull"] >= 22, "A+ SNIPER",
            np.where(df["total_bull"] >= 17, "A STRONG",
                     np.where(df["total_bull"] >= 13, "B VALID", "C WEAK")))

        df["quality_short"] = np.where(
            df["total_bear"] >= 22, "A+ SNIPER",
            np.where(df["total_bear"] >= 17, "A STRONG",
                     np.where(df["total_bear"] >= 13, "B VALID", "C WEAK")))

        # Compute SL/TP for signals
        self._compute_risk_levels(df)

        return df

    def _compute_risk_levels(self, df: pd.DataFrame):
        """Compute SL and TP levels for each signal."""
        risk = self.cfg.risk
        df["sl_long"] = np.nan
        df["sl_short"] = np.nan
        df["tp1_long"] = np.nan
        df["tp2_long"] = np.nan
        df["tp1_short"] = np.nan
        df["tp2_short"] = np.nan

        entry   = df["close"].values
        atr_v   = df["atr"].values
        max_sl  = atr_v * risk.max_sl_atr_mult
        long_m  = df["long_signal"].values.astype(bool)
        short_m = df["short_signal"].values.astype(bool)

        # ── LONG SL/TP ──────────────────────────────────────────────────────
        swl = df["last_swing_low"].values
        use_struct_l = risk.use_struct_sl & ~np.isnan(swl)
        sl_long = np.where(use_struct_l, swl - atr_v * 0.3, entry - atr_v * risk.sl_mult)
        sl_long = np.maximum(sl_long, entry - max_sl)
        dist_l  = entry - sl_long
        df["sl_long"]  = np.where(long_m, sl_long, np.nan)
        df["tp1_long"] = np.where(long_m, entry + dist_l * risk.tp1_mult / risk.sl_mult, np.nan)
        df["tp2_long"] = np.where(long_m, entry + dist_l * risk.tp2_mult / risk.sl_mult, np.nan)

        # ── SHORT SL/TP ─────────────────────────────────────────────────────
        swh = df["last_swing_high"].values
        use_struct_s = risk.use_struct_sl & ~np.isnan(swh)
        sl_short = np.where(use_struct_s, swh + atr_v * 0.3, entry + atr_v * risk.sl_mult)
        sl_short = np.minimum(sl_short, entry + max_sl)
        dist_s   = sl_short - entry
        df["sl_short"]  = np.where(short_m, sl_short, np.nan)
        df["tp1_short"] = np.where(short_m, entry - dist_s * risk.tp1_mult / risk.sl_mult, np.nan)
        df["tp2_short"] = np.where(short_m, entry - dist_s * risk.tp2_mult / risk.sl_mult, np.nan)

    def get_latest_signal(self, df: pd.DataFrame) -> Optional[Signal]:
        """Extract the most recent signal from analyzed DataFrame."""
        if df.empty:
            return None

        last = df.iloc[-1]
        is_long = last.get("long_signal", False)
        is_short = last.get("short_signal", False)

        if not is_long and not is_short:
            return None

        direction = "LONG" if is_long else "SHORT"
        total = last["total_bull"] if is_long else last["total_bear"]

        # Count confluent factors (how many scored >0 in multiple categories)
        confluence = 0
        for col in ("in_bull_ob", "in_bull_fvg", "bos_bull", "choch_bull", "sfp_bull",
                    "ema_bull_stack", "strong_trend", "vol_spike", "candle_bull",
                    "macd_cross_bull", "stoch_bull_cross", "squeeze_fire_bull",
                    "willr_bull_cross", "any_bull_div", "large_bull_trade"):
            opposite = col.replace("bull", "bear")
            check_col = col if is_long else opposite
            if check_col in last.index and last.get(check_col, False):
                confluence += 1

        sq_col = "squeeze_fire_bull" if is_long else "squeeze_fire_bear"
        sq_firing = bool(last.get(sq_col, False))

        sl_v  = float(last.get("sl_long",  0) if is_long else last.get("sl_short",  0))
        tp1_v = float(last.get("tp1_long", 0) if is_long else last.get("tp1_short", 0))
        tp2_v = float(last.get("tp2_long", 0) if is_long else last.get("tp2_short", 0))

        rr1 = (abs(tp1_v - last["close"]) / abs(last["close"] - sl_v)
               if sl_v and tp1_v and sl_v != last["close"] else self.cfg.risk.tp1_mult / self.cfg.risk.sl_mult)
        rr2 = (abs(tp2_v - last["close"]) / abs(last["close"] - sl_v)
               if sl_v and tp2_v and sl_v != last["close"] else self.cfg.risk.tp2_mult / self.cfg.risk.sl_mult)

        return Signal(
            direction=direction,
            bar_index=len(df) - 1,
            timestamp=df.index[-1],
            price=last["close"],
            quality=last["quality_long"] if is_long else last["quality_short"],
            struct_score=int(last["struct_bull_score"] if is_long else last["struct_bear_score"]),
            confirm_score=int(last["final_bull_score"] if is_long else last["final_bear_score"]),
            net_score=int(last["net_score"]),
            total_score=int(total),
            active_modules=last.get("active_module_bull", "") if is_long else last.get("active_module_bear", ""),
            sl=sl_v, tp1=tp1_v, tp2=tp2_v,
            rr1=rr1, rr2=rr2,
            session=str(last.get("session_str", last.get("session_name", ""))),
            regime=last.get("market_regime", ""),
            vol_state=last.get("vol_state", ""),
            confluence_count=confluence,
            squeeze_firing=sq_firing,
        )

    def get_volume_profile(self):
        """Return the QuantEngine's VolumeProfile (or None if not yet analyzed)."""
        if hasattr(self, "_quant"):
            return self._quant.get_volume_profile()
        return None
