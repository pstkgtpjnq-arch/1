"""
Multi-Source Free Market Data for Gold Terminal V6.1.

Aggregates macro context from multiple free sources:
  1. yfinance  — DXY, VIX, TLT, TNX, Silver, GLD, Oil, S&P 500
  2. FRED API  — Real rates, inflation breakeven, Fed funds (optional key)
  3. Derived   — Gold/Silver ratio, real rates, risk-on/off score

All data is DAILY frequency for macro context.
Primary 5m gold data stays on IB/yfinance GC=F pipeline.
"""
import logging
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger("gold_terminal")

# ── Ticker definitions ────────────────────────────────────────────────────────
MACRO_TICKERS = {
    "DXY":    "DX-Y.NYB",   # US Dollar Index — inverse correlation to gold
    "VIX":    "^VIX",        # CBOE Volatility — risk-off = gold up
    "TLT":    "TLT",         # 20yr Treasuries — safe haven flow
    "TNX":    "^TNX",        # 10Y yield — real rates pressure on gold
    "Silver": "SI=F",        # Silver futures — metal correlation
    "GLD":    "GLD",         # SPDR Gold ETF — volume/flows confirmation
    "Oil":    "CL=F",        # WTI Crude — commodity basket
    "SP500":  "^GSPC",       # S&P 500 — risk appetite
}

# FRED series codes (requires free API key at https://fred.stlouisfed.org/docs/api/)
FRED_SERIES = {
    "TIPS10Y":  "DFII10",        # 10Y real yield (TIPS)
    "BREAKEVEN":"T10YIE",        # 10Y inflation breakeven
    "DXY_FRED": "DTWEXBGS",     # Trade-weighted dollar
    "FED_RATE": "DFF",           # Effective Fed funds rate
}

# Correlation significance thresholds
CORR_STRONG = 0.60
CORR_MODERATE = 0.35


# ─────────────────────────────────────────────────────────────────────────────
# MACRO DATA FETCHER
# ─────────────────────────────────────────────────────────────────────────────

class MacroDataFetcher:
    """
    Downloads and caches macro market data from yfinance.
    Updates at most once per hour to avoid rate limiting.
    """

    def __init__(self, cache_minutes: int = 60):
        self._cache: Dict[str, pd.DataFrame] = {}
        self._last_fetch: Dict[str, float] = {}
        self._cache_secs = cache_minutes * 60
        self._macro_df: pd.DataFrame = pd.DataFrame()  # merged daily macro
        self._last_macro: float = 0.0
        self._fred_key: Optional[str] = None

    def set_fred_key(self, key: str):
        """Optional: set FRED API key for real rates data."""
        self._fred_key = key

    def fetch_macro(self, days: int = 30) -> pd.DataFrame:
        """
        Returns a daily DataFrame with columns:
          gold, DXY, VIX, TLT, TNX, Silver, GLD, Oil, SP500
          + derived: gold_silver_ratio, real_rate_proxy, risk_score
          + rolling 20d correlations with gold
        Cached for 1 hour.
        """
        now = time.time()
        if now - self._last_macro < self._cache_secs and not self._macro_df.empty:
            return self._macro_df

        try:
            import yfinance as yf
        except ImportError:
            log.warning("yfinance not installed — macro data unavailable")
            return pd.DataFrame()

        try:
            end = datetime.now(timezone.utc)
            start = end - timedelta(days=days + 5)

            tickers_to_fetch = {"Gold": "GC=F"} | MACRO_TICKERS
            data = {}
            for name, ticker in tickers_to_fetch.items():
                try:
                    df = yf.download(ticker, start=start, end=end,
                                     interval="1d", progress=False, auto_adjust=True)
                    if df.empty:
                        continue
                    # Handle MultiIndex columns
                    if isinstance(df.columns, pd.MultiIndex):
                        df.columns = df.columns.get_level_values(0)
                    if "Close" in df.columns:
                        s = df["Close"].squeeze()
                    elif "close" in df.columns:
                        s = df["close"].squeeze()
                    else:
                        continue
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    data[name] = s
                except Exception as e:
                    log.debug(f"Macro fetch {ticker}: {e}")

            if len(data) < 2:
                return self._macro_df

            merged = pd.DataFrame(data).dropna(how="all")

            # ── Derived metrics ───────────────────────────────────────────
            if "Gold" in merged.columns and "Silver" in merged.columns:
                merged["gold_silver_ratio"] = merged["Gold"] / merged["Silver"].replace(0, np.nan)

            # Real rate proxy: TNX - inflation_proxy (10y yield - VIX/10 as crude proxy)
            # Better: TNX minus T10YIE breakeven if available, else use TNX alone
            if "TNX" in merged.columns:
                merged["real_rate_proxy"] = merged["TNX"]  # will update if FRED available

            # Risk-on/off score (-1 to +1): combines VIX, SP500, TLT
            risk_components = []
            if "VIX" in merged.columns:
                vix_z = (merged["VIX"] - merged["VIX"].rolling(20).mean()) / merged["VIX"].rolling(20).std()
                risk_components.append(-vix_z)  # high VIX = risk-off (negative for risk score)
            if "SP500" in merged.columns:
                sp_ret = merged["SP500"].pct_change(5)
                sp_z = (sp_ret - sp_ret.rolling(20).mean()) / sp_ret.rolling(20).std()
                risk_components.append(sp_z)
            if "TLT" in merged.columns:
                tlt_ret = merged["TLT"].pct_change(5)
                tlt_z = (tlt_ret - tlt_ret.rolling(20).mean()) / tlt_ret.rolling(20).std()
                risk_components.append(-tlt_z)  # TLT up = risk-off
            if risk_components:
                merged["risk_score"] = pd.concat(risk_components, axis=1).mean(axis=1)

            # ── Rolling 20d correlations with Gold ────────────────────────
            if "Gold" in merged.columns:
                for col in ["DXY", "VIX", "TLT", "TNX", "Silver", "SP500"]:
                    if col in merged.columns:
                        merged[f"corr_{col}"] = (
                            merged["Gold"].pct_change()
                            .rolling(20)
                            .corr(merged[col].pct_change())
                        )

            # ── FRED real rates (if key available) ────────────────────────
            if self._fred_key:
                try:
                    real_rate = self._fetch_fred("DFII10", days)
                    breakeven = self._fetch_fred("T10YIE", days)
                    if not real_rate.empty:
                        real_rate.index = pd.to_datetime(real_rate.index).tz_localize(None)
                        merged["real_rate_tips"] = real_rate.reindex(merged.index, method="ffill")
                        merged["real_rate_proxy"] = merged.get("real_rate_tips", merged.get("real_rate_proxy"))
                    if not breakeven.empty:
                        breakeven.index = pd.to_datetime(breakeven.index).tz_localize(None)
                        merged["breakeven_10y"] = breakeven.reindex(merged.index, method="ffill")
                except Exception as e:
                    log.debug(f"FRED fetch error: {e}")

            merged = merged.tail(days).ffill()
            self._macro_df = merged
            self._last_macro = time.time()
            log.info(f"  🌍 Macro data: {len(merged)} days, {len(merged.columns)} fields")
            return merged

        except Exception as e:
            log.error(f"Macro data fetch error: {e}")
            return self._macro_df

    def _fetch_fred(self, series_id: str, days: int) -> pd.Series:
        """Fetch a FRED series (requires fredapi package)."""
        try:
            from fredapi import Fred
            fred = Fred(api_key=self._fred_key)
            start = (datetime.now() - timedelta(days=days + 10)).strftime("%Y-%m-%d")
            data = fred.get_series(series_id, observation_start=start)
            return data
        except Exception:
            return pd.Series(dtype=float)

    def get_latest_macro(self) -> Dict:
        """Returns latest row of macro data as a dict."""
        if self._macro_df.empty:
            return {}
        row = self._macro_df.iloc[-1]
        return row.to_dict()

    def get_correlations(self) -> Dict[str, float]:
        """Returns latest rolling correlations with gold."""
        macro = self.get_latest_macro()
        return {k.replace("corr_", ""): v
                for k, v in macro.items() if k.startswith("corr_")}

    def get_signal_context(self) -> Dict:
        """
        Returns a dict of macro signals relevant to gold:
          dxy_bias: BEARISH/NEUTRAL/BULLISH (for gold — DXY bearish = gold bullish)
          real_rate_bias: BEARISH/NEUTRAL/BULLISH (negative real rates = gold bullish)
          risk_mode: RISK_OFF/NEUTRAL/RISK_ON
          gold_silver_ratio: float (>80 = gold expensive vs silver)
          vix_level: float
        """
        m = self.get_latest_macro()
        if not m:
            return {}

        result = {}

        # DXY bias (inverse for gold)
        dxy = m.get("DXY", 0)
        corr_dxy = m.get("corr_DXY", -0.6)
        if dxy and "DXY" in self._macro_df.columns:
            dxy_ma20 = self._macro_df["DXY"].tail(20).mean()
            if dxy < dxy_ma20 * 0.998:
                result["dxy_bias"] = "BULLISH"   # weak dollar = gold up
            elif dxy > dxy_ma20 * 1.002:
                result["dxy_bias"] = "BEARISH"   # strong dollar = gold pressure
            else:
                result["dxy_bias"] = "NEUTRAL"

        # Real rate bias
        rr = m.get("real_rate_proxy", m.get("TNX", 2.0))
        if rr is not None and not (isinstance(rr, float) and np.isnan(rr)):
            if rr < 0:
                result["real_rate_bias"] = "BULLISH"    # negative real rates = gold up
            elif rr < 1.5:
                result["real_rate_bias"] = "NEUTRAL"
            else:
                result["real_rate_bias"] = "BEARISH"    # high real rates = gold pressure

        # Risk mode
        risk = m.get("risk_score", 0)
        if not (isinstance(risk, float) and np.isnan(risk)):
            if risk < -0.5:
                result["risk_mode"] = "RISK_OFF"   # gold safe haven = bullish
            elif risk > 0.5:
                result["risk_mode"] = "RISK_ON"    # gold less demanded
            else:
                result["risk_mode"] = "NEUTRAL"

        # Gold/Silver ratio
        gsr = m.get("gold_silver_ratio")
        if gsr and not (isinstance(gsr, float) and np.isnan(gsr)):
            result["gold_silver_ratio"] = round(float(gsr), 1)

        # VIX
        vix = m.get("VIX")
        if vix and not (isinstance(vix, float) and np.isnan(vix)):
            result["vix_level"] = round(float(vix), 1)

        # Breakeven / inflation
        be = m.get("breakeven_10y")
        if be and not (isinstance(be, float) and np.isnan(be)):
            result["breakeven_10y"] = round(float(be), 2)

        # Rolling 20-day correlations vs gold
        for col in ["DXY", "VIX", "Silver", "TNX", "SP500"]:
            cv = m.get(f"corr_{col}")
            if cv is not None and not (isinstance(cv, float) and np.isnan(cv)):
                result[f"corr_{col}"] = round(float(cv), 3)

        return result


# ─────────────────────────────────────────────────────────────────────────────
# DAILY / WEEKLY OPEN LEVELS
# ─────────────────────────────────────────────────────────────────────────────

class DailyWeeklyLevels:
    """
    Fetches and maintains Daily Open + Weekly Open price levels for XAUUSD.
    These are critical institutional reference levels.

    On Monday the weekly open = daily open.
    Uses yfinance GC=F daily data.
    """

    def __init__(self, ticker: str = "GC=F"):
        self.ticker = ticker
        self.daily_open: float = 0.0
        self.weekly_open: float = 0.0
        self.prev_day_high: float = 0.0
        self.prev_day_low: float = 0.0
        self.prev_day_close: float = 0.0
        self._last_update: float = 0.0
        self._cache_secs: int = 3600  # refresh every hour

    def update(self) -> bool:
        """Fetch/refresh daily + weekly open from yfinance."""
        now = time.time()
        if now - self._last_update < self._cache_secs:
            return True

        try:
            import yfinance as yf
            df = yf.download(self.ticker, period="10d", interval="1d",
                             progress=False, auto_adjust=True)
            if df.empty:
                return False

            # Flatten MultiIndex if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.columns = [c.lower() for c in df.columns]
            df = df.dropna(subset=["close"])

            if len(df) < 2:
                return False

            # Most recent complete day = yesterday
            today_row  = df.iloc[-1]
            prev_row   = df.iloc[-2]

            self.daily_open     = float(today_row.get("open", 0))
            self.prev_day_high  = float(prev_row.get("high", 0))
            self.prev_day_low   = float(prev_row.get("low",  0))
            self.prev_day_close = float(prev_row.get("close", 0))

            # Weekly open = open of Monday (first trading day of current week)
            df.index = pd.to_datetime(df.index)
            df["weekday"] = df.index.weekday  # 0=Mon
            # Find this week's Monday or earliest bar of this week
            today = pd.Timestamp.now(tz="UTC").normalize()
            week_start = today - pd.Timedelta(days=today.weekday())
            week_bars = df[df.index >= week_start.tz_localize(None)]
            if not week_bars.empty:
                self.weekly_open = float(week_bars.iloc[0].get("open", 0))
            else:
                self.weekly_open = self.daily_open

            self._last_update = now
            log.debug(f"Daily/Weekly levels — D.Open:{self.daily_open:.2f}  "
                      f"W.Open:{self.weekly_open:.2f}  "
                      f"Prev H:{self.prev_day_high:.2f}/L:{self.prev_day_low:.2f}")
            return True

        except Exception as e:
            log.debug(f"DailyWeeklyLevels error: {e}")
            return False

    def get(self) -> Dict:
        """Return current levels dict."""
        return {
            "daily_open":     self.daily_open,
            "weekly_open":    self.weekly_open,
            "prev_day_high":  self.prev_day_high,
            "prev_day_low":   self.prev_day_low,
            "prev_day_close": self.prev_day_close,
        }

    def inject_into_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add daily/weekly open columns to analyzed DataFrame.
        Also computes above/below daily and weekly open booleans.
        """
        if df.empty:
            return df

        df = df.copy()
        df["daily_open"]       = self.daily_open  if self.daily_open  else np.nan
        df["weekly_open"]      = self.weekly_open if self.weekly_open else np.nan
        df["prev_day_high"]    = self.prev_day_high  if self.prev_day_high  else np.nan
        df["prev_day_low"]     = self.prev_day_low   if self.prev_day_low   else np.nan

        if self.daily_open:
            df["above_daily_open"]  = df["close"] > self.daily_open
            df["below_daily_open"]  = df["close"] < self.daily_open
        if self.weekly_open:
            df["above_weekly_open"] = df["close"] > self.weekly_open
            df["below_weekly_open"] = df["close"] < self.weekly_open

        return df


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL INSTANCE (singleton pattern)
# ─────────────────────────────────────────────────────────────────────────────

_macro_fetcher: Optional[MacroDataFetcher] = None
_daily_levels:  Optional[DailyWeeklyLevels] = None


def get_macro_fetcher() -> MacroDataFetcher:
    global _macro_fetcher
    if _macro_fetcher is None:
        _macro_fetcher = MacroDataFetcher(cache_minutes=60)
    return _macro_fetcher


def get_daily_levels(ticker: str = "GC=F") -> DailyWeeklyLevels:
    global _daily_levels
    if _daily_levels is None:
        _daily_levels = DailyWeeklyLevels(ticker=ticker)
    return _daily_levels
