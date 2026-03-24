"""
Manipulation Detection Engine for XAUUSD Scalping.

Detects institutional manipulation patterns:
  1. STOP HUNT     — spike through swing level → reversal → long/short setup
  2. LIQUIDITY GRAB— sweep above resistance → reversal → short setup
  3. SPOOFING      — large DOM order appears → disappears before fill → fake wall
  4. ABSORPTION    — high volume at level, price stays flat → trapped buyers/sellers
  5. TRAP BREAK    — false breakout: price closes beyond level but fails next bar

Each alert includes confidence level and actionable direction.
"""
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("gold_terminal")

# ─────────────────────────────────────────────────────────────────────────────
# ALERT DATACLASS
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ManipAlert:
    kind:       str          # STOP_HUNT | LIQ_GRAB | SPOOFING | ABSORPTION | TRAP
    direction:  str          # BULL | BEAR (trading opportunity direction)
    price:      float
    timestamp:  datetime
    confidence: float        # 0.0 – 1.0
    detail:     str
    acted:      bool = False # True once signal fires from this alert

    @property
    def label(self) -> str:
        icons = {
            "STOP_HUNT":  "🎯",
            "LIQ_GRAB":   "💧",
            "SPOOFING":   "👻",
            "ABSORPTION": "🧲",
            "TRAP":       "⚠️",
        }
        icon = icons.get(self.kind, "⚡")
        return f"{icon} {self.kind.replace('_', ' ')} [{self.direction}]"

    @property
    def conf_bar(self) -> str:
        filled = int(self.confidence * 5)
        return "█" * filled + "░" * (5 - filled)


# ─────────────────────────────────────────────────────────────────────────────
# STOP HUNT DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class StopHuntDetector:
    """
    Detects stop hunts / liquidity sweeps.

    Pattern (bullish stop hunt):
      1. Recent swing low exists (known sell-stop cluster below it)
      2. Price dips BELOW swing low by > 0.5 × ATR (stop trigger)
      3. Same or next bar closes BACK ABOVE swing low
      4. Volume on sweep bar > 1.5× average (stops + institutional absorption)
      → Signal: LONG entry — stops cleared, price should rally

    Pattern (bearish):
      Mirror image at swing highs.
    """

    def __init__(self, min_sweep_atr: float = 0.3, vol_mult: float = 1.3):
        self.min_sweep = min_sweep_atr
        self.vol_mult  = vol_mult

    def scan(self, df: pd.DataFrame) -> List[ManipAlert]:
        alerts = []
        if len(df) < 20:
            return alerts

        needed = {"high", "low", "close", "open", "atr",
                  "last_swing_low", "last_swing_high"}
        if not needed.issubset(df.columns):
            return alerts

        avg_vol = df["volume"].rolling(20).mean()

        for i in range(10, len(df)):
            bar   = df.iloc[i]
            prev  = df.iloc[i - 1]
            atr_v = bar["atr"]
            if atr_v <= 0:
                continue

            vol_i = bar["volume"]
            avg_v = avg_vol.iloc[i] or 1

            # ── Bullish stop hunt (sweep of lows) ──────────────────────────
            sl = bar["last_swing_low"]
            if not np.isnan(sl) and sl > 0:
                swept   = prev["low"] < sl              # previous bar dipped below
                recover = bar["close"] > sl             # current bar back above
                big_vol = vol_i > avg_v * self.vol_mult
                depth   = max(sl - prev["low"], 0)

                if swept and recover and depth >= atr_v * self.min_sweep:
                    conf = min(1.0, 0.5 + (depth / atr_v) * 0.2 + (0.2 if big_vol else 0))
                    alerts.append(ManipAlert(
                        kind="STOP_HUNT",
                        direction="BULL",
                        price=bar["close"],
                        timestamp=df.index[i].to_pydatetime(),
                        confidence=conf,
                        detail=f"Swept {depth:.2f} below swing low {sl:.2f}"
                               + (" +VOL" if big_vol else ""),
                    ))

            # ── Bearish stop hunt (sweep of highs) ─────────────────────────
            sh = bar["last_swing_high"]
            if not np.isnan(sh) and sh > 0:
                swept   = prev["high"] > sh
                recover = bar["close"] < sh
                big_vol = vol_i > avg_v * self.vol_mult
                depth   = max(prev["high"] - sh, 0)

                if swept and recover and depth >= atr_v * self.min_sweep:
                    conf = min(1.0, 0.5 + (depth / atr_v) * 0.2 + (0.2 if big_vol else 0))
                    alerts.append(ManipAlert(
                        kind="STOP_HUNT",
                        direction="BEAR",
                        price=bar["close"],
                        timestamp=df.index[i].to_pydatetime(),
                        confidence=conf,
                        detail=f"Swept {depth:.2f} above swing high {sh:.2f}"
                               + (" +VOL" if big_vol else ""),
                    ))

        return alerts


# ─────────────────────────────────────────────────────────────────────────────
# ABSORPTION DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class AbsorptionDetector:
    """
    Detects absorption: large volume at a price level with little movement.

    Bullish absorption: big volume bars near support, but price doesn't break down
      → buyers absorbing sell pressure → price will eventually launch up

    Bearish absorption: big volume bars near resistance, price doesn't break up
      → sellers absorbing buy pressure → price will drop
    """

    def __init__(self, vol_mult: float = 2.0, range_pct: float = 0.6):
        self.vol_mult  = vol_mult   # volume must be N× average
        self.range_pct = range_pct  # bar range must be < N× ATR (tight = absorbed, 0.6 more realistic)

    def scan(self, df: pd.DataFrame) -> List[ManipAlert]:
        alerts = []
        if len(df) < 20:
            return alerts

        if "atr" not in df.columns or "volume" not in df.columns:
            return alerts

        avg_vol   = df["volume"].rolling(20).mean()
        high_arr  = df["high"].values
        low_arr   = df["low"].values
        close_arr = df["close"].values
        atr_arr   = df["atr"].values

        for i in range(10, len(df)):
            atr_v   = atr_arr[i]
            if atr_v <= 0:
                continue

            vol_i   = df["volume"].iloc[i]
            avg_v   = avg_vol.iloc[i] or 1
            bar_rng = high_arr[i] - low_arr[i]

            # High volume + tight range = absorption
            if vol_i < avg_v * self.vol_mult:
                continue
            if bar_rng > atr_v * self.range_pct:
                continue

            # Determine context (at support or resistance?)
            c = close_arr[i]
            sh = df["last_swing_high"].iloc[i] if "last_swing_high" in df.columns else np.nan
            sl = df["last_swing_low"].iloc[i]  if "last_swing_low"  in df.columns else np.nan

            at_support   = not np.isnan(sl) and abs(c - sl) < atr_v * 0.5
            at_resistance= not np.isnan(sh) and abs(c - sh) < atr_v * 0.5

            if at_support:
                conf = min(1.0, 0.5 + (vol_i / avg_v - self.vol_mult) * 0.1)
                alerts.append(ManipAlert(
                    kind="ABSORPTION",
                    direction="BULL",
                    price=c,
                    timestamp=df.index[i].to_pydatetime(),
                    confidence=conf,
                    detail=f"Vol {vol_i:.0f}×{vol_i/avg_v:.1f} avg at support {sl:.2f}",
                ))

            elif at_resistance:
                conf = min(1.0, 0.5 + (vol_i / avg_v - self.vol_mult) * 0.1)
                alerts.append(ManipAlert(
                    kind="ABSORPTION",
                    direction="BEAR",
                    price=c,
                    timestamp=df.index[i].to_pydatetime(),
                    confidence=conf,
                    detail=f"Vol {vol_i:.0f}×{vol_i/avg_v:.1f} avg at resistance {sh:.2f}",
                ))

        return alerts


# ─────────────────────────────────────────────────────────────────────────────
# DOM SPOOF DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class SpoofDetector:
    """
    Detects spoofing in the DOM: large orders that appear and disappear.

    Method:
      - Track DOM snapshots every 2 seconds
      - If a large order at a level (> 3× median) disappears within 10 seconds
        without being traded (price didn't reach that level),
        that's a spoof → real intention is opposite direction

    Wall detection (shown in real-time regardless of spoofing):
      - Any DOM level with size > 3× median of all visible levels
    """

    def __init__(self, window: int = 15, wall_mult: float = 3.0):
        self.window    = window     # snapshots to keep (1 snap ≈ 2s → 30s window)
        self.wall_mult = wall_mult
        self._history: deque = deque(maxlen=window)
        self._alerts: deque  = deque(maxlen=20)

    def push_dom(self, dom_raw: dict, current_price: float):
        """Push latest DOM snapshot and check for spoofing."""
        bids = dom_raw.get("bids", [])
        asks = dom_raw.get("asks", [])
        snap = {"bids": dict(bids), "asks": dict(asks), "price": current_price}
        self._history.append(snap)

        if len(self._history) < 5:
            return

        self._detect_spoof(current_price)

    def get_walls(self, dom_raw: dict) -> dict:
        """Return {price: side} for all detected walls in current DOM."""
        walls = {}
        bids = dom_raw.get("bids", [])
        asks = dom_raw.get("asks", [])
        all_sizes = [s for _, s in bids + asks]
        if not all_sizes:
            return walls
        median = float(np.median(all_sizes)) or 1
        thresh  = median * self.wall_mult

        for price, size in bids:
            if size >= thresh:
                walls[price] = ("BID", size)
        for price, size in asks:
            if size >= thresh:
                walls[price] = ("ASK", size)

        return walls

    def get_recent_alerts(self) -> List[ManipAlert]:
        return list(self._alerts)

    def _detect_spoof(self, current_price: float):
        """Compare current DOM with 5 snapshots ago to find vanished walls."""
        if len(self._history) < 6:
            return

        old  = self._history[-6]
        curr = self._history[-1]

        for price, old_size in old["asks"].items():
            curr_size = curr["asks"].get(price, 0)
            # Large order on ask side that vanished without price reaching it
            if old_size > 500 and curr_size < old_size * 0.2:
                if current_price < price - 0.5:  # price never reached it
                    self._alerts.append(ManipAlert(
                        kind="SPOOFING",
                        direction="BULL",  # fake sell wall → actually want price up
                        price=current_price,
                        timestamp=datetime.now(timezone.utc),
                        confidence=0.6,
                        detail=f"Ask wall {price:.2f} ×{old_size:.0f} vanished → fake wall",
                    ))

        for price, old_size in old["bids"].items():
            curr_size = curr["bids"].get(price, 0)
            if old_size > 500 and curr_size < old_size * 0.2:
                if current_price > price + 0.5:
                    self._alerts.append(ManipAlert(
                        kind="SPOOFING",
                        direction="BEAR",  # fake bid wall → actually want price down
                        price=current_price,
                        timestamp=datetime.now(timezone.utc),
                        confidence=0.6,
                        detail=f"Bid wall {price:.2f} ×{old_size:.0f} vanished → fake wall",
                    ))


# ─────────────────────────────────────────────────────────────────────────────
# FAKE BREAKOUT DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class FakeBreakoutDetector:
    """
    Detects false breakouts (Bull/Bear Trap):

    Bearish fake breakout (bull trap):
      1. Price closes above recent swing high (breakout candle)
      2. Within 1-3 bars, price reverses and closes BACK BELOW the breakout level
      3. Often accompanied by a wick above with close back inside range
      → Signal: BEAR — trapped longs will stop-out → follow the smart money down

    Bullish fake breakout (bear trap):
      Mirror image — price briefly breaks below swing low, then reclaims it.
    """

    def __init__(self, lookback: int = 3, min_breakout_atr: float = 0.2):
        self.lookback  = lookback          # bars to check for reversal
        self.min_break = min_breakout_atr  # min breakout distance in ATR units

    def scan(self, df: pd.DataFrame) -> List[ManipAlert]:
        alerts = []
        if len(df) < 20:
            return alerts

        needed = {"high", "low", "close", "atr", "last_swing_high", "last_swing_low"}
        if not needed.issubset(df.columns):
            return alerts

        for i in range(self.lookback + 5, len(df)):
            bar   = df.iloc[i]
            atr_v = bar["atr"]
            if atr_v <= 0:
                continue

            # ── Bear trap: fake breakdown (bull opportunity) ────────────────
            sl = bar["last_swing_low"]
            if not np.isnan(sl) and sl > 0:
                # Check if any recent bar broke below swing low
                for j in range(i - self.lookback, i):
                    prev_bar = df.iloc[j]
                    broke_below = prev_bar["low"] < sl - atr_v * self.min_break
                    recovered   = bar["close"] > sl  # current bar back above

                    if broke_below and recovered:
                        depth = sl - prev_bar["low"]
                        conf  = min(1.0, 0.55 + (depth / atr_v) * 0.15)
                        alerts.append(ManipAlert(
                            kind="FAKE_BO",
                            direction="BULL",
                            price=bar["close"],
                            timestamp=df.index[i].to_pydatetime(),
                            confidence=conf,
                            detail=f"Bear trap: broke {sl:.2f} by {depth:.2f} then recovered",
                        ))
                        break  # one alert per bar

            # ── Bull trap: fake breakout (bear opportunity) ─────────────────
            sh = bar["last_swing_high"]
            if not np.isnan(sh) and sh > 0:
                for j in range(i - self.lookback, i):
                    prev_bar = df.iloc[j]
                    broke_above = prev_bar["high"] > sh + atr_v * self.min_break
                    reversed_dn = bar["close"] < sh   # current bar back below

                    if broke_above and reversed_dn:
                        depth = prev_bar["high"] - sh
                        conf  = min(1.0, 0.55 + (depth / atr_v) * 0.15)
                        alerts.append(ManipAlert(
                            kind="FAKE_BO",
                            direction="BEAR",
                            price=bar["close"],
                            timestamp=df.index[i].to_pydatetime(),
                            confidence=conf,
                            detail=f"Bull trap: broke {sh:.2f} by {depth:.2f} then failed",
                        ))
                        break

        return alerts


# ─────────────────────────────────────────────────────────────────────────────
# DELTA DIVERGENCE DETECTOR
# ─────────────────────────────────────────────────────────────────────────────

class DeltaDivergenceDetector:
    """
    Detects order flow divergence between price direction and buy/sell delta.

    This is the closest proxy to real footprint chart analysis using bar data:
      - Price makes new high but VPIN/delta is declining → hidden selling → BEAR
      - Price makes new low but VPIN/delta is rising → hidden buying → BULL

    Based on VPIN (order flow toxicity proxy) which approximates buy vs sell volume.
    """

    def __init__(self, lookback: int = 5, min_price_move_atr: float = 0.8):
        self.lookback  = lookback
        self.min_move  = min_price_move_atr

    def scan(self, df: pd.DataFrame) -> List[ManipAlert]:
        alerts = []
        if len(df) < self.lookback + 10:
            return alerts

        if "vpin" not in df.columns or "close" not in df.columns:
            return alerts

        for i in range(self.lookback + 5, len(df)):
            atr_v = df["atr"].iloc[i] if "atr" in df.columns else 1.0
            if atr_v <= 0:
                continue

            curr_close = df["close"].iloc[i]
            curr_vpin  = df["vpin"].iloc[i]
            prev_close = df["close"].iloc[i - self.lookback]
            prev_vpin  = df["vpin"].iloc[i - self.lookback]

            if curr_vpin != curr_vpin or prev_vpin != prev_vpin:
                continue

            price_chg = curr_close - prev_close
            vpin_chg  = curr_vpin  - prev_vpin

            # Need meaningful price movement
            if abs(price_chg) < atr_v * self.min_move:
                continue

            # Bearish delta divergence: price up, VPIN (buying pressure) down
            if price_chg > 0 and vpin_chg < -0.08:
                conf = min(1.0, 0.50 + abs(vpin_chg) * 1.5)
                alerts.append(ManipAlert(
                    kind="DELTA_DIV",
                    direction="BEAR",
                    price=curr_close,
                    timestamp=df.index[i].to_pydatetime(),
                    confidence=conf,
                    detail=(f"Price +{price_chg:.1f} but VPIN {prev_vpin:.2f}→{curr_vpin:.2f}"
                            " — hidden selling"),
                ))

            # Bullish delta divergence: price down, VPIN (buying pressure) up
            elif price_chg < 0 and vpin_chg > 0.08:
                conf = min(1.0, 0.50 + abs(vpin_chg) * 1.5)
                alerts.append(ManipAlert(
                    kind="DELTA_DIV",
                    direction="BULL",
                    price=curr_close,
                    timestamp=df.index[i].to_pydatetime(),
                    confidence=conf,
                    detail=(f"Price {price_chg:.1f} but VPIN {prev_vpin:.2f}→{curr_vpin:.2f}"
                            " — hidden buying"),
                ))

        return alerts


# ─────────────────────────────────────────────────────────────────────────────
# MASTER MANIPULATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────

class ManipulationEngine:
    """
    Aggregates all manipulation detectors.
    Maintains a rolling alert log.
    """

    def __init__(self):
        self.stop_hunt    = StopHuntDetector(min_sweep_atr=0.3, vol_mult=1.3)
        self.absorption   = AbsorptionDetector(vol_mult=2.0, range_pct=0.6)
        self.spoof        = SpoofDetector(window=15, wall_mult=3.0)
        self.fake_bo      = FakeBreakoutDetector(lookback=3, min_breakout_atr=0.2)
        self.delta_div    = DeltaDivergenceDetector(lookback=5, min_price_move_atr=0.8)

        self._alerts: deque = deque(maxlen=50)
        self._last_scan_idx = 0
        self._seen_keys: set = set()   # dedup: prevent same alert firing every bar

    def scan_bars(self, df: pd.DataFrame):
        """Scan new bars for all manipulation patterns."""
        if df.empty or len(df) < 15:
            return

        # Only scan new bars since last run (keep some overlap for context)
        start = max(self._last_scan_idx - 5, len(df) - 40)

        new_alerts = (
            self.stop_hunt.scan(df.iloc[max(0, start):])
            + self.absorption.scan(df.iloc[max(0, start):])
            + self.fake_bo.scan(df.iloc[max(0, start):])
            + self.delta_div.scan(df.iloc[max(0, start):])
        )
        for a in new_alerts:
            # Dedup: same kind+direction+price within ~ATR not re-added
            key = (a.kind, a.direction, round(a.price, 0),
                   a.timestamp.hour, a.timestamp.minute // 5)
            if key not in self._seen_keys:
                self._seen_keys.add(key)
                self._alerts.append(a)
                # Trim seen keys to prevent unbounded growth
                if len(self._seen_keys) > 500:
                    self._seen_keys = set(list(self._seen_keys)[-200:])

        self._last_scan_idx = len(df)

    def scan_dom(self, dom_raw: dict, price: float):
        """Scan DOM snapshot for spoofing."""
        if dom_raw:
            self.spoof.push_dom(dom_raw, price)
            for a in self.spoof.get_recent_alerts():
                if a not in self._alerts:
                    self._alerts.append(a)

    def get_walls(self, dom_raw: dict) -> dict:
        return self.spoof.get_walls(dom_raw)

    def recent_alerts(self, n: int = 8) -> List[ManipAlert]:
        return list(self._alerts)[-n:]

    def latest(self) -> Optional[ManipAlert]:
        return self._alerts[-1] if self._alerts else None
