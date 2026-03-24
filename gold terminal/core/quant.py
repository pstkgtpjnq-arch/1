"""
Quantitative Analysis Engine for Gold Terminal V6.1.

Computes statistical and mathematical indicators:
  1. HURST EXPONENT        — trending (H>0.5) vs mean-reverting (H<0.5)
  2. Z-SCORE               — standard deviations from rolling mean (mean reversion)
  3. VOLUME PROFILE        — volume-at-price map (High Volume Nodes = key S/R)
  4. VOLATILITY PERCENTILE — where current ATR sits in 100-bar distribution
  5. LARGE TRADE DETECTOR  — unusual volume bars = institutional activity
  6. ORDER FLOW TOXICITY   — estimated PIN (Probability of Informed Trading)
  7. GOLD SEASONALITY      — historical intraday/monthly bias for gold
  8. FIBONACCI AUTO-LEVELS — key Fib retracements from detected swing legs
"""
import logging
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("gold_terminal")

# ─────────────────────────────────────────────────────────────────────────────
# 1. HURST EXPONENT
# ─────────────────────────────────────────────────────────────────────────────

def hurst_exponent(series: pd.Series, min_lag: int = 2, max_lag: int = 20) -> float:
    """
    Compute Hurst exponent using Rescaled Range (R/S) analysis.

    H > 0.55 → trending / persistent (momentum works)
    H < 0.45 → mean-reverting (fade moves)
    H ≈ 0.50 → random walk (no edge from trend/reversion alone)

    Returns NaN if insufficient data.
    """
    prices = series.dropna().values
    n = len(prices)
    if n < max_lag * 2:
        return np.nan

    returns = np.diff(np.log(prices + 1e-10))
    lags = range(min_lag, min(max_lag, n // 2))
    rs_vals = []

    for lag in lags:
        sub_returns = []
        for start in range(0, len(returns) - lag, lag):
            chunk = returns[start:start + lag]
            mean_r = chunk.mean()
            deviation = np.cumsum(chunk - mean_r)
            r = deviation.max() - deviation.min()
            s = chunk.std(ddof=1)
            if s > 0:
                sub_returns.append(r / s)
        if sub_returns:
            rs_vals.append((lag, np.mean(sub_returns)))

    if len(rs_vals) < 4:
        return np.nan

    lags_arr = np.log([x[0] for x in rs_vals])
    rs_arr   = np.log([x[1] for x in rs_vals])
    h = np.polyfit(lags_arr, rs_arr, 1)[0]
    return float(np.clip(h, 0.0, 1.0))


def rolling_hurst(series: pd.Series, window: int = 60, step: int = 5) -> pd.Series:
    """
    Rolling Hurst exponent computed every `step` bars for efficiency.
    Output is a Series aligned to `series.index`, forward-filled between steps.
    """
    result = pd.Series(np.nan, index=series.index)
    for i in range(window, len(series) + 1, step):
        h = hurst_exponent(series.iloc[i - window:i])
        result.iloc[i - 1] = h
    return result.ffill()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Z-SCORE (MEAN REVERSION SIGNAL)
# ─────────────────────────────────────────────────────────────────────────────

def z_score(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Rolling z-score: how many standard deviations above/below rolling mean.
    |z| > 2 = statistically extreme = mean reversion expected.
    """
    mean = series.rolling(window).mean()
    std  = series.rolling(window).std().replace(0, np.nan)
    return (series - mean) / std


# ─────────────────────────────────────────────────────────────────────────────
# 3. VOLUME PROFILE (Lite — from OHLCV bars)
# ─────────────────────────────────────────────────────────────────────────────

class VolumeProfile:
    """
    Builds a price→volume map from recent OHLCV bars.
    Each bar's volume is distributed uniformly across its high-low range.
    High Volume Nodes (HVN) = institutional levels (support/resistance).
    Low Volume Nodes (LVN) = price voids (quick moves).
    """

    def __init__(self, bins: int = 50, lookback: int = 200):
        self.bins = bins
        self.lookback = lookback
        self._levels: List[Dict] = []   # [{price, volume, type}]
        self._poc: float = 0.0          # Point of Control (highest volume price)
        self._vah: float = 0.0          # Value Area High (70% of volume above)
        self._val: float = 0.0          # Value Area Low (70% of volume below)

    def compute(self, df: pd.DataFrame) -> "VolumeProfile":
        """
        Compute the volume profile from the last `lookback` bars.
        Returns self for chaining.
        """
        view = df.tail(self.lookback)
        if len(view) < 10:
            return self

        lo = view["low"].min()
        hi = view["high"].max()
        if hi <= lo:
            return self

        edges = np.linspace(lo, hi, self.bins + 1)
        bin_vol = np.zeros(self.bins)

        bar_lo_arr  = view["low"].values
        bar_hi_arr  = view["high"].values
        bar_vol_arr = view["volume"].values.astype(float) if "volume" in view.columns else np.ones(len(view))
        mask        = bar_vol_arr > 0

        lo_idx      = np.maximum(0, np.searchsorted(edges, bar_lo_arr, side="left") - 1)
        hi_idx      = np.minimum(self.bins - 1, np.searchsorted(edges, bar_hi_arr, side="right") - 1)
        n_bins_arr  = np.maximum(hi_idx - lo_idx + 1, 1)
        vpb         = np.where(mask, bar_vol_arr / n_bins_arr, 0.0)

        diff = np.zeros(self.bins + 1)
        np.add.at(diff, lo_idx[mask], vpb[mask])
        np.add.at(diff, hi_idx[mask] + 1, -vpb[mask])
        bin_vol = np.cumsum(diff[:-1])

        # Midpoints of each bin
        mids = (edges[:-1] + edges[1:]) / 2

        # Point of Control = price with most volume
        poc_idx = int(np.argmax(bin_vol))
        self._poc = float(mids[poc_idx])

        # Value Area: 70% of total volume centered around POC
        total_vol = bin_vol.sum()
        target = total_vol * 0.70
        va_vol = bin_vol[poc_idx]
        lo_ptr, hi_ptr = poc_idx, poc_idx
        while va_vol < target and (lo_ptr > 0 or hi_ptr < self.bins - 1):
            expand_lo = bin_vol[lo_ptr - 1] if lo_ptr > 0 else 0
            expand_hi = bin_vol[hi_ptr + 1] if hi_ptr < self.bins - 1 else 0
            if expand_lo >= expand_hi and lo_ptr > 0:
                lo_ptr -= 1
                va_vol += bin_vol[lo_ptr]
            elif hi_ptr < self.bins - 1:
                hi_ptr += 1
                va_vol += bin_vol[hi_ptr]
            else:
                break
        self._vah = float(mids[hi_ptr])
        self._val = float(mids[lo_ptr])

        # Build level list (HVN = top 20%, LVN = bottom 20%)
        threshold_hvn = np.percentile(bin_vol[bin_vol > 0], 80) if bin_vol.any() else 0
        threshold_lvn = np.percentile(bin_vol[bin_vol > 0], 20) if bin_vol.any() else 0

        self._levels = []
        for i, (mid, vol) in enumerate(zip(mids, bin_vol)):
            if vol >= threshold_hvn:
                self._levels.append({"price": float(mid), "volume": float(vol), "type": "HVN"})
            elif vol <= threshold_lvn and i > 0 and i < self.bins - 1:
                self._levels.append({"price": float(mid), "volume": float(vol), "type": "LVN"})

        return self

    @property
    def poc(self) -> float:
        return self._poc

    @property
    def vah(self) -> float:
        return self._vah

    @property
    def val(self) -> float:
        return self._val

    @property
    def levels(self) -> List[Dict]:
        return self._levels

    def nearest_hvn(self, price: float, n: int = 3) -> List[float]:
        """Return up to n HVN prices nearest to `price`."""
        hvns = [lv["price"] for lv in self._levels if lv["type"] == "HVN"]
        return sorted(hvns, key=lambda p: abs(p - price))[:n]

    def is_at_hvn(self, price: float, tolerance_atr: float = 0.5, atr: float = 1.0) -> bool:
        """True if price is within tolerance of any HVN (key S/R zone)."""
        tol = tolerance_atr * atr
        return any(abs(price - lv["price"]) <= tol
                   for lv in self._levels if lv["type"] == "HVN")

    def bookmap_rows(self, center: float, n_rows: int = 12,
                     price_step: float = 0.5) -> List[Dict]:
        """
        Return rows for bookmap display centered on current price.
        Each row: {price, volume, type, bar_str, is_poc, is_va}
        """
        if not self._levels:
            return []

        max_vol = max((lv["volume"] for lv in self._levels), default=1)
        prices = np.arange(center - price_step * n_rows,
                           center + price_step * n_rows,
                           price_step)

        # Build volume map
        vol_map = {}
        for lv in self._levels:
            # snap to nearest price row
            nearest = prices[np.argmin(np.abs(prices - lv["price"]))]
            vol_map[float(nearest)] = vol_map.get(float(nearest), 0) + lv["volume"]

        rows = []
        for p in sorted(prices, reverse=True):
            pf = float(p)
            vol = vol_map.get(pf, 0)
            bar_len = int((vol / max_vol) * 16) if max_vol > 0 else 0
            bar_str = "█" * bar_len + "░" * (16 - bar_len)
            rows.append({
                "price":   pf,
                "volume":  vol,
                "bar":     bar_str,
                "is_poc":  abs(pf - self._poc) < price_step,
                "is_vah":  abs(pf - self._vah) < price_step,
                "is_val":  abs(pf - self._val) < price_step,
                "is_hvn":  vol > max_vol * 0.6,
            })
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# 4. VOLATILITY PERCENTILE
# ─────────────────────────────────────────────────────────────────────────────

def volatility_percentile(atr_series: pd.Series, window: int = 100) -> pd.Series:
    """
    For each bar, compute what percentile the current ATR is
    in the last `window` bars. 100 = highest vol seen, 0 = lowest.
    Used to size positions and filter entries.
    """
    def _pct(x):
        if len(x) < 5:
            return 50.0
        cur = x.iloc[-1]
        return float(np.sum(x.values <= cur) / len(x) * 100)

    return atr_series.rolling(window, min_periods=10).apply(_pct, raw=False)


# ─────────────────────────────────────────────────────────────────────────────
# 5. LARGE TRADE DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

def detect_large_trades(df: pd.DataFrame,
                        vol_mult: float = 3.0,
                        body_pct: float = 0.55,
                        window: int = 20) -> pd.DataFrame:
    """
    Detect bars with abnormally large volume + directional conviction.
    These represent institutional orders (block trades, algorithmic execution).

    Criteria:
      - volume > vol_mult × 20-bar average
      - body > body_pct × total range (conviction candle, not just whip)

    Adds columns:
      large_bull_trade: bool
      large_bear_trade: bool
      large_trade_vol:  float (volume in units)
    """
    df = df.copy()
    avg_vol = df["volume"].rolling(window, min_periods=5).mean()
    body    = (df["close"] - df["open"]).abs()
    rng     = (df["high"] - df["low"]).replace(0, np.nan)

    vol_spike  = df["volume"] > avg_vol * vol_mult
    conviction = body / rng > body_pct

    df["large_bull_trade"] = vol_spike & conviction & (df["close"] > df["open"])
    df["large_bear_trade"] = vol_spike & conviction & (df["close"] < df["open"])
    df["large_trade_vol"]  = df["volume"].where(vol_spike, 0)
    df["vol_vs_avg"]       = (df["volume"] / avg_vol.replace(0, np.nan)).fillna(1.0)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6. ORDER FLOW TOXICITY (simplified PIN model)
# ─────────────────────────────────────────────────────────────────────────────

def order_flow_toxicity(df: pd.DataFrame, window: int = 20) -> pd.Series:
    """
    Simplified PIN (Probability of Informed Trading) estimate.
    Uses the VPIN (Volume-Synchronized PIN) approximation.

    High VPIN > 0.6 → informed trading / toxic flow → directional move likely
    Low VPIN < 0.3  → uninformed / random flow

    Approximation from bar data:
      buy_volume ≈ volume × (close - low) / (high - low)
      sell_volume = volume - buy_volume
      imbalance = |buy - sell| / (buy + sell)
    """
    h   = df["high"]
    lo  = df["low"]
    rng = (h - lo).replace(0, np.nan)

    buy_frac  = ((df["close"] - lo) / rng).fillna(0.5)
    buy_vol   = df["volume"] * buy_frac
    sell_vol  = df["volume"] * (1 - buy_frac)
    imbalance = (buy_vol - sell_vol).abs() / df["volume"].replace(0, np.nan)

    return imbalance.rolling(window, min_periods=5).mean().fillna(0.5)


# ─────────────────────────────────────────────────────────────────────────────
# 7. RSI & MACD DIVERGENCE DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def detect_divergence(df: pd.DataFrame, swing_lb: int = 5) -> pd.DataFrame:
    """
    Detect RSI and MACD histogram divergence at swing points.

    Bullish divergence: price makes lower low, indicator makes higher low
    Bearish divergence: price makes higher high, indicator makes lower high

    Adds columns:
      rsi_bull_div, rsi_bear_div
      macd_bull_div, macd_bear_div
      stoch_bull_div, stoch_bear_div
      any_bull_div, any_bear_div  (True if any divergence detected)
    """
    df = df.copy()
    n = len(df)

    # Initialize output columns
    for col in ["rsi_bull_div", "rsi_bear_div",
                "macd_bull_div", "macd_bear_div",
                "stoch_bull_div", "stoch_bear_div"]:
        df[col] = False

    if n < swing_lb * 4 + 5:
        df["any_bull_div"] = False
        df["any_bear_div"] = False
        return df

    lows   = df["low"].values
    highs  = df["high"].values
    rsi_v  = df["rsi"].values if "rsi" in df.columns else np.full(n, 50.0)
    macd_h = df["macd_hist"].values if "macd_hist" in df.columns else np.zeros(n)
    stoch  = df["stoch_k"].values if "stoch_k" in df.columns else np.full(n, 50.0)

    # Find swing lows (local minima) and swing highs (local maxima)
    swing_low_idx  = []
    swing_high_idx = []

    for i in range(swing_lb, n - swing_lb):
        win_lo = lows[i - swing_lb:i + swing_lb + 1]
        win_hi = highs[i - swing_lb:i + swing_lb + 1]
        if lows[i] == win_lo.min():
            swing_low_idx.append(i)
        if highs[i] == win_hi.max():
            swing_high_idx.append(i)

    # ── Bullish divergence at swing lows ─────────────────────────────────────
    for k in range(1, len(swing_low_idx)):
        curr_i = swing_low_idx[k]
        prev_i = swing_low_idx[k - 1]

        price_lower_low = lows[curr_i] < lows[prev_i]  # price makes lower low

        if price_lower_low:
            # RSI divergence
            if rsi_v[curr_i] > rsi_v[prev_i]:        # RSI makes higher low
                df.iloc[curr_i, df.columns.get_loc("rsi_bull_div")] = True
            # MACD histogram divergence
            if macd_h[curr_i] > macd_h[prev_i]:
                df.iloc[curr_i, df.columns.get_loc("macd_bull_div")] = True
            # Stochastic divergence
            if stoch[curr_i] > stoch[prev_i] and stoch[curr_i] < 30:
                df.iloc[curr_i, df.columns.get_loc("stoch_bull_div")] = True

    # ── Bearish divergence at swing highs ────────────────────────────────────
    for k in range(1, len(swing_high_idx)):
        curr_i = swing_high_idx[k]
        prev_i = swing_high_idx[k - 1]

        price_higher_high = highs[curr_i] > highs[prev_i]  # price makes higher high

        if price_higher_high:
            # RSI divergence
            if rsi_v[curr_i] < rsi_v[prev_i]:         # RSI makes lower high
                df.iloc[curr_i, df.columns.get_loc("rsi_bear_div")] = True
            # MACD histogram divergence
            if macd_h[curr_i] < macd_h[prev_i]:
                df.iloc[curr_i, df.columns.get_loc("macd_bear_div")] = True
            # Stochastic divergence
            if stoch[curr_i] < stoch[prev_i] and stoch[curr_i] > 70:
                df.iloc[curr_i, df.columns.get_loc("stoch_bear_div")] = True

    df["any_bull_div"] = (df["rsi_bull_div"] | df["macd_bull_div"] | df["stoch_bull_div"])
    df["any_bear_div"] = (df["rsi_bear_div"] | df["macd_bear_div"] | df["stoch_bear_div"])
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 8. FIBONACCI AUTO-LEVELS
# ─────────────────────────────────────────────────────────────────────────────

def fibonacci_levels(swing_high: float, swing_low: float) -> Dict[str, float]:
    """
    Compute Fibonacci retracement and extension levels from a swing leg.
    Returns dict {label: price}.
    """
    if swing_high <= swing_low:
        return {}
    rng = swing_high - swing_low
    return {
        "100%":  swing_high,
        "78.6%": swing_high - rng * 0.786,
        "61.8%": swing_high - rng * 0.618,
        "50%":   swing_high - rng * 0.500,
        "38.2%": swing_high - rng * 0.382,
        "23.6%": swing_high - rng * 0.236,
        "0%":    swing_low,
        "Ext127%": swing_low  - rng * 0.272,
        "Ext161%": swing_low  - rng * 0.618,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 9. GOLD SEASONALITY
# ─────────────────────────────────────────────────────────────────────────────

# Historical intraday bias for gold (UTC hours) — empirical from market structure
# Based on typical institutional activity patterns
GOLD_INTRADAY_BIAS = {
    0:  +0.1,   # Early Asian — moderate
    1:  +0.1,
    2:  +0.3,   # Asian sweep zone starts
    3:  +0.3,
    4:  +0.2,
    5:  +0.1,
    6:  0.0,
    7:  +0.5,   # London open — strong directional
    8:  +0.6,
    9:  +0.4,
    10: +0.2,   # London fix
    11: 0.0,
    12: +0.1,
    13: +0.7,   # NY Overlap — highest volume/volatility
    14: +0.8,
    15: +0.6,   # NY PM fix
    16: +0.4,
    17: +0.3,
    18: 0.0,
    19: -0.1,   # NY late — fading
    20: -0.2,
    21: -0.1,
    22: 0.0,
    23: +0.1,
}

# Monthly seasonality (1=Jan ... 12=Dec) — gold tends to be strong in Jan, Aug-Sep
GOLD_MONTHLY_BIAS = {
    1: +0.6,   # January — new year allocation
    2: +0.3,
    3: -0.1,
    4: +0.1,
    5: -0.2,   # Sell in May
    6: -0.1,
    7: +0.2,
    8: +0.5,   # Summer flight to safety
    9: +0.6,   # Historically strongest month
    10: +0.1,
    11: -0.1,
    12: +0.3,  # Year-end positioning
}


def get_seasonality_bias(dt: Optional[datetime] = None) -> Dict:
    """Return current seasonality bias for gold."""
    if dt is None:
        dt = datetime.now(timezone.utc)
    hour  = dt.hour
    month = dt.month
    return {
        "intraday_bias": GOLD_INTRADAY_BIAS.get(hour, 0.0),
        "monthly_bias":  GOLD_MONTHLY_BIAS.get(month, 0.0),
        "combined":      GOLD_INTRADAY_BIAS.get(hour, 0.0) + GOLD_MONTHLY_BIAS.get(month, 0.0),
        "hour":          hour,
        "month":         month,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MASTER QUANT ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class QuantEngine:
    """
    Aggregates all quantitative analysis.
    Call `analyze(df)` after gold_engine runs to get enriched DataFrame + summary.
    """

    def __init__(self, hurst_window: int = 60, vp_lookback: int = 200,
                 vp_bins: int = 60):
        self.hurst_window = hurst_window
        self.volume_profile = VolumeProfile(bins=vp_bins, lookback=vp_lookback)
        self._summary: Dict = {}

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run all quant analysis on the analyzed DataFrame.
        Returns enriched DataFrame with additional columns.
        """
        if df.empty or len(df) < 30:
            return df

        df = df.copy()

        # 1. Z-score of close price
        df["z_score"] = z_score(df["close"], window=20)

        # 2. Volatility percentile
        if "atr" in df.columns:
            df["vol_percentile"] = volatility_percentile(df["atr"], window=100)

        # 3. Large trade detection
        df = detect_large_trades(df, vol_mult=3.0, body_pct=0.55)

        # 4. Order flow toxicity (VPIN proxy)
        df["vpin"] = order_flow_toxicity(df, window=20)

        # 5. Divergence detection
        df = detect_divergence(df, swing_lb=5)

        # 6. Hurst exponent (rolling, computed every 10 bars)
        if len(df) >= self.hurst_window:
            df["hurst"] = rolling_hurst(df["close"], window=self.hurst_window, step=10)
        else:
            df["hurst"] = np.nan

        # 7. Volume Profile
        self.volume_profile.compute(df)

        # 8. Seasonality
        if not df.empty:
            dt = df.index[-1]
            if hasattr(dt, "to_pydatetime"):
                dt = dt.to_pydatetime()
            season = get_seasonality_bias(dt)
            df["seasonality_bias"] = season["combined"]

        # Build summary
        last = df.iloc[-1]
        self._summary = {
            "z_score":       round(float(last.get("z_score", 0) or 0), 2),
            "vol_percentile":round(float(last.get("vol_percentile", 50) or 50), 0),
            "vpin":          round(float(last.get("vpin", 0.5) or 0.5), 2),
            "hurst":         round(float(last.get("hurst", 0.5) or 0.5), 2),
            "large_bull":    bool(last.get("large_bull_trade", False)),
            "large_bear":    bool(last.get("large_bear_trade", False)),
            "any_bull_div":  bool(last.get("any_bull_div", False)),
            "any_bear_div":  bool(last.get("any_bear_div", False)),
            "poc":           self.volume_profile.poc,
            "vah":           self.volume_profile.vah,
            "val":           self.volume_profile.val,
            "seasonality":   round(float(last.get("seasonality_bias", 0) or 0), 2),
        }

        return df

    def get_summary(self) -> Dict:
        return self._summary

    def get_volume_profile(self) -> VolumeProfile:
        return self.volume_profile

    def hurst_interpretation(self) -> str:
        h = self._summary.get("hurst", 0.5)
        if h > 0.6:  return "TRENDING"
        if h < 0.4:  return "MEAN-REVERTING"
        return "RANDOM"

    def market_state(self) -> Dict:
        """Combine quant signals into actionable market state."""
        z  = self._summary.get("z_score", 0)
        h  = self._summary.get("hurst",   0.5)
        vp = self._summary.get("vpin",    0.5)
        vl = self._summary.get("vol_percentile", 50)
        bd = self._summary.get("any_bull_div", False)
        sd = self._summary.get("any_bear_div", False)

        signals = []
        if h > 0.6:
            signals.append(("TREND MODE", "green"))
        elif h < 0.4:
            signals.append(("MEAN-REV MODE", "yellow"))

        if abs(z) > 2.0:
            direction = "OVERSOLD" if z < -2 else "OVERBOUGHT"
            signals.append((f"Z={z:.1f} {direction}", "cyan"))

        if vp > 0.65:
            signals.append(("HIGH TOXICITY", "red"))
        elif vp < 0.30:
            signals.append(("LOW TOXICITY", "dim"))

        if vl > 80:
            signals.append(("HIGH VOL%", "orange"))
        elif vl < 20:
            signals.append(("LOW VOL%", "blue"))

        if bd:
            signals.append(("BULL DIVERGENCE", "bright_green"))
        if sd:
            signals.append(("BEAR DIVERGENCE", "bright_red"))

        return {"signals": signals}
