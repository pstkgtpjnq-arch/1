"""
Session Intelligence — Kill zones, Asian range sweep, round numbers.
Gold-specific market microstructure awareness.
"""
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Optional

from utils.helpers import utc_hour_decimal


@dataclass
class SessionState:
    """Current session/kill zone state."""
    session_name: str = "OFF-HOURS"
    session_weight: float = 0.6
    in_kill_zone: bool = False

    # Asian range
    asian_high: float = 0.0
    asian_low: float = 0.0
    asian_high_swept: bool = False
    asian_low_swept: bool = False
    daily_bias: int = 0  # 1=bull, -1=bear, 0=none

    # Round numbers
    nearest_round: float = 0.0
    near_round_number: bool = False
    dist_to_round: float = 999.0


def classify_session(h_decimal: float) -> tuple:
    """
    Classify current UTC time into session/kill zone.
    Returns: (session_name, session_weight, in_kill_zone)
    """
    kz_asian_sweep = 2.0 <= h_decimal < 5.0
    kz_london_open = 7.0 <= h_decimal < 9.5
    kz_london_fix = 10.0 <= h_decimal < 10.75
    kz_ny_overlap = 13.0 <= h_decimal < 15.5
    kz_ny_pm_fix = 14.5 <= h_decimal < 15.25
    kz_ny_session = 15.5 <= h_decimal < 18.0
    asian_session = 0.0 <= h_decimal < 8.0

    in_kz = kz_london_open or kz_ny_overlap or kz_ny_session

    if kz_ny_overlap:
        return "▶ NY OVERLAP", 1.4, True
    elif kz_london_open:
        return "▶ LONDON OPEN", 1.3, True
    elif kz_ny_session:
        return "▶ NY SESSION", 1.2, True
    elif kz_london_fix:
        return "◆ LDN FIX", 1.1, False
    elif kz_ny_pm_fix:
        return "◆ NY FIX", 1.1, False
    elif kz_asian_sweep:
        return "◇ ASIAN SWEEP", 0.9, False
    elif asian_session:
        return "─ ASIAN", 0.7, False
    else:
        return "· OFF-HOURS", 0.6, False


def compute_session_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add session classification columns to DataFrame."""
    if df.empty:
        return df

    # Extract UTC hours
    if hasattr(df.index, 'hour'):
        hours = df.index.hour + df.index.minute / 60.0
    else:
        hours = pd.Series(0.0, index=df.index)

    df["kz_asian_sweep"] = (hours >= 2.0) & (hours < 5.0)
    df["kz_london_open"] = (hours >= 7.0) & (hours < 9.5)
    df["kz_london_fix"] = (hours >= 10.0) & (hours < 10.75)
    df["kz_ny_overlap"] = (hours >= 13.0) & (hours < 15.5)
    df["kz_ny_pm_fix"] = (hours >= 14.5) & (hours < 15.25)
    df["kz_ny_session"] = (hours >= 15.5) & (hours < 18.0)
    df["asian_session"] = (hours >= 0.0) & (hours < 8.0)
    df["london_session"] = (hours >= 7.0) & (hours < 16.0)
    df["ny_session"] = (hours >= 13.0) & (hours < 21.0)

    df["in_kill_zone"] = (df["kz_london_open"] | df["kz_ny_overlap"] | df["kz_ny_session"])

    # Session weight
    df["session_weight"] = np.where(
        df["kz_ny_overlap"], 1.4,
        np.where(df["kz_london_open"], 1.3,
                 np.where(df["kz_ny_session"], 1.2,
                          np.where(df["kz_london_fix"] | df["kz_ny_pm_fix"], 1.1,
                                   np.where(df["kz_asian_sweep"], 0.9,
                                            np.where(df["asian_session"], 0.7, 0.6))))))

    # Human-readable session name (used by web chart sidebar)
    df["session_str"] = np.where(df["kz_ny_overlap"],  "NY OVERLAP",
                        np.where(df["kz_london_open"], "LONDON OPEN",
                        np.where(df["kz_ny_session"],  "NY SESSION",
                        np.where(df["kz_london_fix"],  "LDN FIX",
                        np.where(df["kz_ny_pm_fix"],   "NY FIX",
                        np.where(df["kz_asian_sweep"], "ASIAN SWEEP",
                        np.where(df["asian_session"],  "ASIAN",
                                                       "OFF-HOURS")))))))
    return df


def compute_asian_range(df: pd.DataFrame) -> pd.DataFrame:
    """
    Track Asian session high/low and detect sweeps.
    Sets daily_bias column: 1 = bullish sweep, -1 = bearish sweep, 0 = none.
    """
    if df.empty:
        return df

    df["asian_high"] = np.nan
    df["asian_low"] = np.nan
    df["daily_bias"] = 0

    current_asian_high = np.nan
    current_asian_low = np.nan
    asian_high_swept = False
    asian_low_swept = False
    daily_bias = 0

    for i in range(len(df)):
        idx = df.index[i]
        h = df["high"].iloc[i]
        l = df["low"].iloc[i]
        c = df["close"].iloc[i]

        hour_dec = idx.hour + idx.minute / 60.0 if hasattr(idx, 'hour') else 0

        # Reset at midnight UTC
        if hour_dec < 0.1 and (i == 0 or df.index[i-1].day != idx.day if hasattr(idx, 'day') else False):
            current_asian_high = h
            current_asian_low = l
            asian_high_swept = False
            asian_low_swept = False
            daily_bias = 0

        # Build Asian range
        if 0.0 <= hour_dec < 8.0:
            if np.isnan(current_asian_high):
                current_asian_high = h
                current_asian_low = l
            else:
                current_asian_high = max(current_asian_high, h)
                current_asian_low = min(current_asian_low, l)

        # Detect sweeps after Asian session
        if hour_dec >= 8.0 and not np.isnan(current_asian_low):
            if not asian_low_swept and l < current_asian_low:
                asian_low_swept = True
            if asian_low_swept and c > current_asian_low and daily_bias == 0:
                daily_bias = 1

            if not asian_high_swept and h > current_asian_high:
                asian_high_swept = True
            if asian_high_swept and c < current_asian_high and daily_bias == 0:
                daily_bias = -1

        df.iloc[i, df.columns.get_loc("asian_high")] = current_asian_high
        df.iloc[i, df.columns.get_loc("asian_low")] = current_asian_low
        df.iloc[i, df.columns.get_loc("daily_bias")] = daily_bias

    return df


def compute_round_numbers(df: pd.DataFrame, proximity: float = 5.0) -> pd.DataFrame:
    """Detect proximity to round numbers ($50 increments for gold)."""
    if df.empty:
        return df

    c = df["close"]
    round_100 = np.floor(c / 100) * 100

    dist_100 = (c - round_100).abs()
    dist_50 = (c - (round_100 + 50)).abs()
    dist_200 = (c - (round_100 + 100)).abs()

    nearest = np.where(dist_100 < dist_50, round_100, round_100 + 50)
    df["nearest_round"] = nearest
    df["dist_to_round"] = np.minimum(dist_100, np.minimum(dist_50, dist_200))
    df["near_round_number"] = df["dist_to_round"] <= proximity

    return df


def get_current_session_state(close_price: float, proximity: float = 5.0) -> SessionState:
    """Get real-time session state for dashboard."""
    h = utc_hour_decimal()
    name, weight, in_kz = classify_session(h)

    # Round numbers
    r100 = int(close_price / 100) * 100
    dists = [abs(close_price - r100), abs(close_price - (r100 + 50)), abs(close_price - (r100 + 100))]
    candidates = [r100, r100 + 50, r100 + 100]
    min_idx = np.argmin(dists)

    return SessionState(
        session_name=name,
        session_weight=weight,
        in_kill_zone=in_kz,
        nearest_round=candidates[min_idx],
        near_round_number=dists[min_idx] <= proximity,
        dist_to_round=dists[min_idx],
    )
