"""
Technical Indicators — all calculations from PineScript V6.1 translated to Python.
Uses pandas + numpy for vectorized computation.
"""
import numpy as np
import pandas as pd
from typing import Tuple

from config import StructureConfig, MomentumConfig, TrendConfig, VolumeConfig


# ═══════════════════════════════════════════════════════════════
# CORE INDICATORS
# ═══════════════════════════════════════════════════════════════

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=1).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Average True Range using Wilder's smoothing (same as PineScript rma/RMA).
    ewm alpha=1/period matches Pine's ta.atr() exactly.
    """
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def mfi(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Money Flow Index."""
    typical = (df["high"] + df["low"] + df["close"]) / 3
    raw_mf = typical * df["volume"]
    delta = typical.diff()

    pos_flow = raw_mf.where(delta > 0, 0.0).rolling(period).sum()
    neg_flow = raw_mf.where(delta <= 0, 0.0).rolling(period).sum()

    mr = pos_flow / neg_flow.replace(0, np.nan)
    return 100 - (100 / (1 + mr))


def roc(series: pd.Series, period: int = 10) -> pd.Series:
    """Rate of Change."""
    prev = series.shift(period)
    return ((series - prev) / prev.replace(0, np.nan)) * 100


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
         ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """MACD line, signal line, histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    return macd_line, sig_line, hist


def stochastic(df: pd.DataFrame, k_period: int = 14,
               k_smooth: int = 3, d_smooth: int = 3
               ) -> Tuple[pd.Series, pd.Series]:
    """Stochastic %K and %D."""
    lowest_low = df["low"].rolling(k_period).min()
    highest_high = df["high"].rolling(k_period).max()
    denom = (highest_high - lowest_low).replace(0, np.nan)
    raw_k = 100 * (df["close"] - lowest_low) / denom
    k = raw_k.rolling(k_smooth).mean()
    d = k.rolling(d_smooth).mean()
    return k, d


def bollinger_bands(series: pd.Series, period: int = 20, mult: float = 2.0
                    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands: mid, upper, lower."""
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = mid + std * mult
    lower = mid - std * mult
    return mid, upper, lower


def adx_dmi(df: pd.DataFrame, period: int = 14
            ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """ADX with +DI and -DI."""
    high, low, close = df["high"], df["low"], df["close"]

    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0),
                        index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0),
                         index=df.index)

    atr_val = atr(df, period)

    plus_di = 100 * ema(plus_dm, period) / atr_val.replace(0, np.nan)
    minus_di = 100 * ema(minus_dm, period) / atr_val.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = ema(dx, period)

    return plus_di, minus_di, adx_val


def choppiness_index(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Choppiness Index — high = choppy, low = trending."""
    high_max = df["high"].rolling(period).max()
    low_min = df["low"].rolling(period).min()
    range_val = (high_max - low_min).replace(0, np.nan)

    atr_val = atr(df, period=1)  # Single-bar ATR (= true range)
    atr_sum = atr_val.rolling(period).sum()

    return 100 * np.log10(atr_sum / range_val) / np.log10(period)


def williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """
    Williams %R — faster and more reactive than RSI for intraday reversals.
    Range: -100 (oversold) to 0 (overbought).
    """
    hh = df["high"].rolling(period).max()
    ll = df["low"].rolling(period).min()
    denom = (hh - ll).replace(0, np.nan)
    return -100 * (hh - df["close"]) / denom


def keltner_channel(df: pd.DataFrame, period: int = 20, mult: float = 1.5
                    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Keltner Channel (EMA ± ATR×mult). Used for Squeeze detection."""
    mid   = ema(df["close"], period)
    a     = atr(df, period)
    return mid, mid + a * mult, mid - a * mult


def squeeze_momentum(df: pd.DataFrame, bb_len: int = 20, bb_mult: float = 2.0,
                     kc_len: int = 20, kc_mult: float = 1.5
                     ) -> Tuple[pd.Series, pd.Series]:
    """
    LazyBear Squeeze Momentum — detects BB inside KC (pre-explosive compression).
    Returns:
        squeeze_on: True when BB is inside KC (energy coiling)
        momentum:   Directional momentum magnitude
    """
    _, bb_up, bb_lo = bollinger_bands(df["close"], bb_len, bb_mult)
    _, kc_up, kc_lo = keltner_channel(df, kc_len, kc_mult)
    squeeze_on = (bb_up < kc_up) & (bb_lo > kc_lo)

    # Momentum: price relative to midpoint of (highest high + lowest low) and close average
    hh    = df["high"].rolling(kc_len).max()
    ll    = df["low"].rolling(kc_len).min()
    delta = df["close"] - (hh + ll) / 2
    mom   = ema(delta, kc_len)
    return squeeze_on, mom


def vwap(df: pd.DataFrame) -> pd.Series:
    """
    Session VWAP — resets at each UTC trading day (midnight).
    Critical for scalping: cumulative VWAP from bar-0 is meaningless
    for intraday levels.  Groups by date so each day starts fresh.
    """
    typical = (df["high"] + df["low"] + df["close"]) / 3
    tp_vol   = typical * df["volume"]

    # Group by calendar date (UTC) so VWAP resets each day
    if hasattr(df.index, "tz") and df.index.tz is not None:
        dates = df.index.date
    else:
        dates = pd.to_datetime(df.index).date

    date_series = pd.Series(dates, index=df.index)
    result = (tp_vol.groupby(date_series).cumsum() /
              df["volume"].groupby(date_series).cumsum().replace(0, np.nan))
    return result


# ═══════════════════════════════════════════════════════════════
# COMPUTE ALL INDICATORS (called by GoldEngine)
# ═══════════════════════════════════════════════════════════════

def compute_all(df: pd.DataFrame,
                struct_cfg: StructureConfig,
                mom_cfg: MomentumConfig,
                trend_cfg: TrendConfig,
                vol_cfg: VolumeConfig) -> pd.DataFrame:
    """
    Compute all indicators and add them as columns to df.
    Expects df with columns: open, high, low, close, volume
    """
    if df.empty or len(df) < 50:
        return df

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    # ── EMAs ──
    df["ema_fast"] = ema(c, struct_cfg.ema_fast)
    df["ema_mid"] = ema(c, struct_cfg.ema_mid)
    df["ema_slow"] = ema(c, struct_cfg.ema_slow)

    # ── Bollinger ──
    df["bb_mid"], df["bb_upper"], df["bb_lower"] = bollinger_bands(
        c, struct_cfg.bb_len, struct_cfg.bb_mult)

    # ── ATR ──
    df["atr"] = atr(df, 14)

    # ── EMA Stack ──
    df["ema_bull_stack"] = (df["ema_fast"] > df["ema_mid"]) & (df["ema_mid"] > df["ema_slow"])
    df["ema_bear_stack"] = (df["ema_fast"] < df["ema_mid"]) & (df["ema_mid"] < df["ema_slow"])

    # ── Proximity ──
    prox = df["atr"] * 0.8
    df["near_ema_m"] = ((c - df["ema_mid"]).abs() < prox) | ((l < df["ema_mid"]) & (h > df["ema_mid"]))
    df["near_ema_s"] = ((c - df["ema_slow"]).abs() < prox) | ((l < df["ema_slow"]) & (h > df["ema_slow"]))
    df["at_bb_low"] = l <= df["bb_lower"] + df["atr"] * 0.3
    df["at_bb_up"] = h >= df["bb_upper"] - df["atr"] * 0.3

    # ── RSI ──
    df["rsi"] = rsi(c, mom_cfg.rsi_len)

    # ── MFI ──
    if v.sum() > 0:
        df["mfi"] = mfi(df, mom_cfg.mfi_len)
    else:
        df["mfi"] = 50.0  # Neutral when no volume

    # ── ROC ──
    df["roc"] = roc(c, mom_cfg.roc_len)

    # ── MACD ──
    df["macd_line"], df["macd_signal"], df["macd_hist"] = macd(
        c, mom_cfg.macd_fast, mom_cfg.macd_slow, mom_cfg.macd_sig)

    df["macd_bull"] = df["macd_line"] > df["macd_signal"]
    df["macd_bear"] = df["macd_line"] < df["macd_signal"]
    df["macd_cross_bull"] = (~df["macd_bull"].shift(1).fillna(False)) & df["macd_bull"]
    df["macd_cross_bear"] = (~df["macd_bear"].shift(1).fillna(False)) & df["macd_bear"]
    df["macd_hist_growing"] = df["macd_hist"].abs() > df["macd_hist"].shift(1).abs()

    # ── Stochastic ──
    df["stoch_k"], df["stoch_d"] = stochastic(
        df, mom_cfg.stoch_len, mom_cfg.stoch_smooth_k, mom_cfg.stoch_smooth_d)

    df["stoch_oversold"] = (df["stoch_k"] < 20) & (df["stoch_d"] < 20)
    df["stoch_overbought"] = (df["stoch_k"] > 80) & (df["stoch_d"] > 80)
    df["stoch_bull_cross"] = (
        (df["stoch_k"] > df["stoch_d"]) &
        (df["stoch_k"].shift(1) <= df["stoch_d"].shift(1)) &
        (df["stoch_k"] < 50)
    )
    df["stoch_bear_cross"] = (
        (df["stoch_k"] < df["stoch_d"]) &
        (df["stoch_k"].shift(1) >= df["stoch_d"].shift(1)) &
        (df["stoch_k"] > 50)
    )

    # ── ADX / DMI ──
    df["di_plus"], df["di_minus"], df["adx"] = adx_dmi(df, trend_cfg.adx_len)
    df["strong_trend"] = df["adx"] > trend_cfg.adx_thresh
    df["adx_rising"] = df["adx"] > df["adx"].shift(1)
    df["uptrend_dmi"] = df["di_plus"] > df["di_minus"]
    df["downtrend_dmi"] = df["di_minus"] > df["di_plus"]

    # ── Choppiness ──
    df["choppiness"] = choppiness_index(df, trend_cfg.chop_len)
    df["market_regime"] = np.where(
        df["choppiness"] < trend_cfg.chop_low, "TRENDING",
        np.where(df["choppiness"] > trend_cfg.chop_high, "CHOPPY", "TRANSITION"))

    # ── Volume ──
    df["avg_vol"] = sma(v, vol_cfg.vol_ma_len)
    df["rvol"] = np.where(df["avg_vol"] > 0, v / df["avg_vol"], 1.0)
    df["vol_spike"] = df["rvol"] >= vol_cfg.rvol_thresh
    df["vol_climax"] = df["rvol"] >= vol_cfg.rvol_thresh * 2
    df["vol_dry"] = df["rvol"] < 0.6

    if vol_cfg.use_vwap and v.sum() > 0:
        df["vwap"] = vwap(df)
    else:
        df["vwap"] = c  # Neutral fallback

    # ── Candle Anatomy ──
    df["body"] = (c - o).abs()
    df["upper_wick"] = h - pd.concat([c, o], axis=1).max(axis=1)
    df["lower_wick"] = pd.concat([c, o], axis=1).min(axis=1) - l
    df["total_range"] = h - l

    # ── Candle Patterns ──
    bull_close = c > o
    bear_close = c < o
    prev_bear = c.shift(1) < o.shift(1)
    prev_bull = c.shift(1) > o.shift(1)

    df["bull_engulf"] = (bull_close & prev_bear &
                         (c > o.shift(1)) & (o < c.shift(1)) &
                         (df["body"] > df["body"].shift(1)))

    df["bear_engulf"] = (bear_close & prev_bull &
                         (c < o.shift(1)) & (o > c.shift(1)) &
                         (df["body"] > df["body"].shift(1)))

    df["bull_pin"] = ((df["lower_wick"] > df["body"] * 2) &
                      (df["lower_wick"] > df["upper_wick"] * 2) &
                      (df["total_range"] > df["atr"] * 0.5))

    df["bear_pin"] = ((df["upper_wick"] > df["body"] * 2) &
                      (df["upper_wick"] > df["lower_wick"] * 2) &
                      (df["total_range"] > df["atr"] * 0.5))

    df["inside_bar"] = (h < h.shift(1)) & (l > l.shift(1))
    df["ib_bull_break"] = df["inside_bar"].shift(1).fillna(False) & (c > h.shift(1))
    df["ib_bear_break"] = df["inside_bar"].shift(1).fillna(False) & (c < l.shift(1))

    df["candle_bull"] = df["bull_engulf"] | df["bull_pin"] | df["ib_bull_break"]
    df["candle_bear"] = df["bear_engulf"] | df["bear_pin"] | df["ib_bear_break"]

    # ── Volume confirms ──
    df["vol_confirms_bull"] = bull_close & (df["rvol"] > 1.0)
    df["vol_confirms_bear"] = bear_close & (df["rvol"] > 1.0)

    # ── Displacement ──
    df["bull_displacement"] = (c - o > df["atr"] * 1.5) & bull_close
    df["bear_displacement"] = (o - c > df["atr"] * 1.5) & bear_close

    # ── Absorption ──
    df["absorption_bull"] = (df["lower_wick"] > df["body"] * 1.5) & df["vol_spike"] & (c >= o)
    df["absorption_bear"] = (df["upper_wick"] > df["body"] * 1.5) & df["vol_spike"] & (c <= o)

    # ── SFP ──
    ll_10 = l.shift(1).rolling(10).min()
    hh_10 = h.shift(1).rolling(10).max()
    df["sfp_bull"] = (l < ll_10) & (c > ll_10) & bull_close
    df["sfp_bear"] = (h > hh_10) & (c < hh_10) & bear_close

    # ── Volatility state ──
    atr_ma = sma(df["atr"], 20)
    df["vol_ratio"] = df["atr"] / atr_ma.replace(0, np.nan)
    vol_pctl = df["atr"].rolling(100, min_periods=20).quantile(0.5)
    df["is_high_vol"] = df["atr"] > vol_pctl * 1.3
    df["is_low_vol"] = df["atr"] < vol_pctl * 0.7
    df["vol_state"] = np.where(df["is_high_vol"], "HIGH",
                               np.where(df["is_low_vol"], "LOW", "NORMAL"))

    # ── BB Width (for ignition module) ──
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan) * 100
    df["bb_width_ma"] = sma(df["bb_width"], 20)

    # ── Williams %R ──
    df["willr"]           = williams_r(df, 14)
    df["willr_oversold"]  = df["willr"] < -80
    df["willr_overbought"]= df["willr"] > -20
    df["willr_bull_cross"]= (df["willr"] > -80) & (df["willr"].shift(1) <= -80)  # exits oversold
    df["willr_bear_cross"]= (df["willr"] < -20) & (df["willr"].shift(1) >= -20)  # exits overbought

    # ── Squeeze Momentum (LazyBear) ──
    df["squeeze_on"], df["squeeze_mom"] = squeeze_momentum(df)
    sq_prev = df["squeeze_on"].shift(1).fillna(False)
    # Fire: squeeze released + momentum directional
    df["squeeze_fire_bull"] = ~df["squeeze_on"] & sq_prev & (df["squeeze_mom"] > 0)
    df["squeeze_fire_bear"] = ~df["squeeze_on"] & sq_prev & (df["squeeze_mom"] < 0)
    # Building: in squeeze + momentum growing
    df["squeeze_bull_build"] = df["squeeze_on"] & (df["squeeze_mom"] > 0) & (df["squeeze_mom"] > df["squeeze_mom"].shift(1))
    df["squeeze_bear_build"] = df["squeeze_on"] & (df["squeeze_mom"] < 0) & (df["squeeze_mom"] < df["squeeze_mom"].shift(1))

    # ── Trend Strength composite [0-1] ──
    chop_norm    = (62.0 - df["choppiness"].clip(38, 62)) / 24.0  # 1=trending, 0=choppy
    rvol_norm    = (df["rvol"] - 1.0).clip(0, 2) / 2.0
    adx_norm     = (df["adx"] / 50.0).clip(0, 1)
    df["trend_strength"] = (adx_norm * 0.4 + chop_norm.clip(0, 1) * 0.35 + rvol_norm * 0.25).clip(0, 1)

    return df
