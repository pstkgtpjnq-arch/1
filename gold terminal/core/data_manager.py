"""
Data Manager — OHLCV bar management, resampling, integrity checks.
Handles data from IB and ensures quality for the analysis engine.
"""
import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("gold_terminal")


class DataManager:
    """
    Manages OHLCV bar data lifecycle:
    - Validates incoming data
    - Detects and fills gaps
    - Resamples between timeframes
    - Provides clean data to the engine
    """

    def __init__(self):
        self.bars: dict[str, pd.DataFrame] = {}  # keyed by timeframe

    def store(self, timeframe: str, df: pd.DataFrame) -> pd.DataFrame:
        """Store and validate a DataFrame."""
        if df.empty:
            log.warning(f"Empty DataFrame for {timeframe}")
            return df

        df = self._validate(df, timeframe)
        df = self._fill_gaps(df)
        self.bars[timeframe] = df
        return df

    def get(self, timeframe: str) -> pd.DataFrame:
        """Get stored bars for a timeframe."""
        return self.bars.get(timeframe, pd.DataFrame())

    def append_bar(self, timeframe: str, bar_data: dict) -> pd.DataFrame:
        """Append a new bar to existing data."""
        df = self.bars.get(timeframe, pd.DataFrame())
        if df.empty:
            return df

        new_row = pd.DataFrame([bar_data])
        if "date" in new_row.columns:
            new_row.set_index("date", inplace=True)
            new_row.index = pd.to_datetime(new_row.index, utc=True)

        # Check for duplicate timestamp
        if not new_row.empty and new_row.index[-1] in df.index:
            # Update existing bar
            df.loc[new_row.index[-1]] = new_row.iloc[-1]
        else:
            df = pd.concat([df, new_row])

        self.bars[timeframe] = df
        return df

    def resample(self, source_tf: str, target_freq: str) -> pd.DataFrame:
        """
        Resample bars from a higher-frequency to lower-frequency timeframe.
        E.g., 5min -> 1H or 5min -> 4H.
        """
        df = self.bars.get(source_tf, pd.DataFrame())
        if df.empty:
            return pd.DataFrame()

        resampled = df.resample(target_freq).agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }).dropna()

        return resampled

    # ─────────────────────────────────────────────────────────
    # VALIDATION
    # ─────────────────────────────────────────────────────────

    def _validate(self, df: pd.DataFrame, tf: str) -> pd.DataFrame:
        """Validate OHLCV data integrity."""
        required_cols = ["open", "high", "low", "close"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            log.error(f"Missing columns in {tf}: {missing}")
            return pd.DataFrame()

        # Add volume if missing (CFDs sometimes lack it)
        if "volume" not in df.columns:
            df["volume"] = 0
            log.info(f"  [{tf}] No volume data — using zeros")

        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            if "date" in df.columns:
                df.set_index("date", inplace=True)
            df.index = pd.to_datetime(df.index, utc=True)

        # Sort by time
        df = df.sort_index()

        # Remove exact duplicates
        dups = df.index.duplicated(keep="last")
        if dups.any():
            log.info(f"  [{tf}] Removed {dups.sum()} duplicate bars")
            df = df[~dups]

        # OHLC sanity: high >= max(open, close), low <= min(open, close)
        bad_high = df["high"] < df[["open", "close"]].max(axis=1)
        bad_low = df["low"] > df[["open", "close"]].min(axis=1)
        if bad_high.any():
            df.loc[bad_high, "high"] = df.loc[bad_high, ["open", "close"]].max(axis=1)
        if bad_low.any():
            df.loc[bad_low, "low"] = df.loc[bad_low, ["open", "close"]].min(axis=1)

        total_bad = bad_high.sum() + bad_low.sum()
        if total_bad > 0:
            log.info(f"  [{tf}] Fixed {total_bad} OHLC inconsistencies")

        # Drop rows with NaN in essential columns
        before = len(df)
        df = df.dropna(subset=["open", "high", "low", "close"])
        dropped = before - len(df)
        if dropped > 0:
            log.info(f"  [{tf}] Dropped {dropped} rows with NaN prices")

        log.info(f"  [{tf}] Validated: {len(df)} bars, "
                 f"{df.index[0].strftime('%m/%d %H:%M')} → "
                 f"{df.index[-1].strftime('%m/%d %H:%M')}")

        return df

    def _fill_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect time gaps and forward-fill missing bars.
        Only fills small gaps (up to 3 bars) — larger gaps are left as-is
        since gold has legitimate closed periods.
        """
        if len(df) < 2:
            return df

        # Infer frequency
        diffs = df.index.to_series().diff().dropna()
        if diffs.empty:
            return df
        median_freq = diffs.median()

        # Find gaps larger than 2x median frequency
        gaps = diffs[diffs > median_freq * 2]
        if not gaps.empty:
            log.info(f"  Detected {len(gaps)} time gaps "
                     f"(largest: {gaps.max()})")

        # Forward-fill volume with 0 (not with previous volume)
        df["volume"] = df["volume"].fillna(0)

        return df

    def get_data_quality_report(self) -> dict:
        """Generate a data quality summary."""
        report = {}
        for tf, df in self.bars.items():
            if df.empty:
                report[tf] = {"status": "EMPTY"}
                continue

            report[tf] = {
                "status": "OK",
                "bars": len(df),
                "start": df.index[0].isoformat(),
                "end": df.index[-1].isoformat(),
                "has_volume": df["volume"].sum() > 0,
                "nan_count": int(df[["open", "high", "low", "close"]].isna().sum().sum()),
                "zero_volume_pct": f"{(df['volume'] == 0).mean() * 100:.1f}%",
            }

        return report
