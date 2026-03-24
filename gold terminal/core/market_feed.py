"""
MarketFeed — Real-time data feed from IB Gateway. Zero delay.

Architecture:
  reqRealTimeBars(5s)   → 5-sec OHLCV → aggregated to 1m / 5m bars
  reqMktData            → live bid/ask/last for price display
  reqTickByTickData     → tick-by-tick for volume delta (buy vs sell)
  reqMktDepth           → Level 2 DOM for bookmap visualization

For XAUUSD CFD:
  - whatToShow = "MIDPOINT" (only valid type for CFDs)
  - Volume from RT bars is approximate (MIDPOINT has no official volume)
  - Delta estimated from price direction of each 5s bar
"""
import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("gold_terminal")


# ─────────────────────────────────────────────────────────────────────────────
# BAR AGGREGATOR  (5s → Nm bars)
# ─────────────────────────────────────────────────────────────────────────────

class BarAggregator:
    """
    Accumulates 5-second IB RT bars into any target timeframe.
    Calls on_complete(bar_dict) when a full bar closes.
    Bars are aligned to clock boundaries (e.g., :00, :01, :02 for 1m).
    """

    def __init__(self, target_seconds: int, on_complete: Callable):
        self.target_sec = target_seconds
        self.on_complete = on_complete
        self._lock = threading.Lock()
        self._reset()

    def _reset(self):
        self._open   = None
        self._high   = -np.inf
        self._low    = np.inf
        self._close  = None
        self._vol    = 0.0
        self._buyvol = 0.0
        self._selvol = 0.0
        self._bar_start: Optional[datetime] = None
        self._count  = 0

    def push(self, bar: dict):
        """Push a 5-second bar. Fires on_complete when target period closes."""
        with self._lock:
            ts: datetime = bar["time"]

            # Align bar start to clock boundary
            if self._bar_start is None:
                epoch = ts.timestamp()
                aligned = epoch - (epoch % self.target_sec)
                self._bar_start = datetime.fromtimestamp(aligned, tz=timezone.utc)
                self._open = bar["open"]

            # Extend current bar
            self._high   = max(self._high,  bar["high"])
            self._low    = min(self._low,   bar["low"])
            self._close  = bar["close"]
            self._vol   += bar.get("volume",   0)
            self._buyvol += bar.get("buy_vol",  0)
            self._selvol += bar.get("sell_vol", 0)
            self._count += 1

            # Expose live (forming) bar
            self.forming = {
                "time":     self._bar_start,
                "open":     self._open,
                "high":     self._high,
                "low":      self._low,
                "close":    self._close,
                "volume":   self._vol,
                "buy_vol":  self._buyvol,
                "sell_vol": self._selvol,
            }

            # Check if bar should close
            elapsed = (ts - self._bar_start).total_seconds()
            if elapsed >= self.target_sec - 1:
                completed = dict(self.forming)
                self._reset()
                try:
                    self.on_complete(completed)
                except Exception as e:
                    log.error(f"BarAggregator callback error: {e}")

    @property
    def live(self) -> dict:
        return getattr(self, "forming", {})


# ─────────────────────────────────────────────────────────────────────────────
# DELTA TRACKER  (cumulative buy - sell volume)
# ─────────────────────────────────────────────────────────────────────────────

class DeltaTracker:
    """
    Tracks cumulative volume delta across bars.
    Delta per bar = buy_vol - sell_vol (estimated from 5s bar price direction).
    """

    def __init__(self, maxbars: int = 600):
        self._bars: deque = deque(maxlen=maxbars)
        self.cumulative = 0.0
        self.session = 0.0
        self._last_day: Optional[int] = None

    def push(self, bar: dict):
        delta = bar.get("buy_vol", 0) - bar.get("sell_vol", 0)
        self.cumulative += delta

        day = datetime.now(timezone.utc).day
        if self._last_day != day:
            self.session = 0.0
            self._last_day = day
        self.session += delta

        self._bars.append({**bar, "delta": delta, "cum_delta": self.cumulative})

    def recent(self, n: int = 10) -> float:
        return sum(b.get("delta", 0) for b in list(self._bars)[-n:])

    def to_df(self) -> pd.DataFrame:
        if not self._bars:
            return pd.DataFrame()
        df = pd.DataFrame(list(self._bars))
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"], utc=True)
            df = df.set_index("time")
        return df


# ─────────────────────────────────────────────────────────────────────────────
# DOM HEAT ACCUMULATOR  (Bookmap-style)
# ─────────────────────────────────────────────────────────────────────────────

class DOMHeatmap:
    """
    Accumulates DOM Level 2 snapshots to build a heat map.
    Heat = sum of (size × presence_time) at each price level.
    Used for bookmap-style visualization: shows where large orders cluster.
    """

    def __init__(self, maxsnaps: int = 30, tick_size: float = 0.10):
        self.maxsnaps = maxsnaps
        self.tick_size = tick_size
        self._snaps: deque = deque(maxlen=maxsnaps)
        self.heat: dict = {}          # price → accumulated heat
        self.walls: dict = {}         # price → True if wall
        self.wall_threshold = 3.0     # x times median = wall

    def push_snapshot(self, bids: list, asks: list):
        """Push a DOM snapshot [(price, size), ...]."""
        snap = {"bids": list(bids), "asks": list(asks)}
        self._snaps.append(snap)
        self._rebuild_heat()

    def _rebuild_heat(self):
        heat = {}
        for snap in self._snaps:
            for price, size in snap.get("bids", []):
                p = round(price / self.tick_size) * self.tick_size
                heat[p] = heat.get(p, 0) + size
            for price, size in snap.get("asks", []):
                p = round(price / self.tick_size) * self.tick_size
                heat[p] = heat.get(p, 0) + size

        self.heat = heat

        # Detect walls
        if heat:
            sizes = list(heat.values())
            median = float(np.median(sizes))
            self.walls = {p: True for p, s in heat.items()
                          if s > median * self.wall_threshold}

    def get_levels(self, center: float, n: int = 12) -> list:
        """
        Return n levels above and n below center price.
        Returns: [(price, bid_heat, ask_heat, is_wall), ...]
        """
        if not self._snaps:
            return []

        # Collect all bid/ask sizes from latest snapshot
        latest = self._snaps[-1]
        bid_map = {p: s for p, s in latest.get("bids", [])}
        ask_map = {p: s for p, s in latest.get("asks", [])}
        all_prices = sorted(set(bid_map) | set(ask_map), reverse=True)

        if not all_prices:
            return []

        # Find index closest to center
        closest = min(all_prices, key=lambda p: abs(p - center))
        idx = all_prices.index(closest)

        # Take n above and n below
        start = max(0, idx - n)
        end   = min(len(all_prices), idx + n + 1)
        levels = all_prices[start:end]

        result = []
        for price in levels:
            bid_s = bid_map.get(price, 0)
            ask_s = ask_map.get(price, 0)
            heat  = self.heat.get(round(price / self.tick_size) * self.tick_size, 0)
            wall  = price in self.walls
            result.append((price, bid_s, ask_s, heat, wall))

        return result


# ─────────────────────────────────────────────────────────────────────────────
# MARKET FEED  (main orchestrator)
# ─────────────────────────────────────────────────────────────────────────────

class MarketFeed:
    """
    Orchestrates all real-time IB data subscriptions.

    Usage:
        feed = MarketFeed(ib_client)
        feed.on_bar_1m(my_callback)
        feed.start()

    Live attributes (always up to date):
        feed.bid, feed.ask, feed.mid     — current prices
        feed.forming_1m                  — forming 1-minute bar
        feed.forming_5m                  — forming 5-minute bar
        feed.delta_1m                    — DeltaTracker for 1m bars
        feed.delta_5m                    — DeltaTracker for 5m bars
        feed.dom                         — DOMHeatmap instance
        feed.dom_raw                     — latest {bids, asks, source}
    """

    def __init__(self, ib_client):
        self.ibc = ib_client

        # Aggregators — 5s IB bars → 1m / 5m / 1h / 4h
        self._agg1m  = BarAggregator(60,    self._emit_1m)
        self._agg5m  = BarAggregator(300,   self._emit_5m)
        self._agg1h  = BarAggregator(3600,  self._emit_1h)
        self._agg4h  = BarAggregator(14400, self._emit_4h)

        # Delta trackers
        self.delta_1m = DeltaTracker(600)
        self.delta_5m = DeltaTracker(200)

        # DOM heatmap
        self.dom     = DOMHeatmap(maxsnaps=30, tick_size=0.10)
        self.dom_raw: dict = {}

        # Live prices
        self.bid  = 0.0
        self.ask  = 0.0
        self.mid  = 0.0
        self.last = 0.0
        self.spread = 0.0

        # User callbacks
        self._cb_1m: List[Callable] = []
        self._cb_5m: List[Callable] = []
        self._cb_1h: List[Callable] = []
        self._cb_4h: List[Callable] = []

        # IB subscription handles
        self._rt_bars  = None
        self._ticker   = None
        self._dom_ticker = None

        # Historical DataFrame store (warm-up bars appended here)
        self.df_1m  = pd.DataFrame()
        self.df_5m  = pd.DataFrame()
        self.df_1h  = pd.DataFrame()
        self.df_4h  = pd.DataFrame()

        self._started = False

    # ── Public API ──────────────────────────────────────────────────────────

    def on_bar_1m(self, fn: Callable): self._cb_1m.append(fn)
    def on_bar_5m(self, fn: Callable): self._cb_5m.append(fn)
    def on_bar_1h(self, fn: Callable): self._cb_1h.append(fn)
    def on_bar_4h(self, fn: Callable): self._cb_4h.append(fn)

    @property
    def forming_1m(self) -> dict: return self._agg1m.live
    @property
    def forming_5m(self) -> dict: return self._agg5m.live
    @property
    def forming_1h(self) -> dict: return self._agg1h.live
    @property
    def forming_4h(self) -> dict: return self._agg4h.live

    def start(self) -> bool:
        """Subscribe to all IB RT data. Returns True if at least bars work."""
        if not self.ibc.is_connected():
            log.error("MarketFeed.start: not connected to IB")
            return False

        ok = False

        # 1) Real-time 5-second bars (primary data source)
        try:
            self._rt_bars = self.ibc.ib.reqRealTimeBars(
                self.ibc.contract,
                barSize=5,
                whatToShow="MIDPOINT",
                useRTH=False,
            )
            self._rt_bars.updateEvent += self._on_rt_bar
            log.info("[green]✓ RT bars (5s) subscribed[/green]")
            ok = True
        except Exception as e:
            log.error(f"[red]RT bars failed: {e}[/red]")

        # 2) Live tick data (bid/ask/last)
        try:
            self._ticker = self.ibc.ib.reqMktData(
                self.ibc.contract,
                genericTickList="233",   # rtVolume + last sale
                snapshot=False,
                regulatorySnapshot=False,
            )
            self._ticker.updateEvent += self._on_tick
            log.info("[green]✓ Market data (ticks) subscribed[/green]")
        except Exception as e:
            log.warning(f"[yellow]Market data failed: {e}[/yellow]")

        # 3) DOM Level 2 (optional — requires subscription)
        try:
            self._dom_ticker = self.ibc.ib.reqMktDepth(
                self.ibc.contract,
                numRows=10,
            )
            self._dom_ticker.updateEvent += self._on_dom
            log.info("[green]✓ DOM Level 2 subscribed[/green]")
        except Exception as e:
            log.warning(f"[yellow]DOM L2 unavailable: {e}[/yellow]")
            log.info("  → Bid/ask spread will be used as fallback")

        self._started = ok
        return ok

    def stop(self):
        try:
            if self._rt_bars:
                self.ibc.ib.cancelRealTimeBars(self._rt_bars)
            if self._ticker:
                self.ibc.ib.cancelMktData(self.ibc.contract)
            if self._dom_ticker:
                self.ibc.ib.cancelMktDepth(self.ibc.contract)
        except Exception:
            pass

    def seed_history(self, df_1m: pd.DataFrame, df_5m: pd.DataFrame,
                     df_1h: pd.DataFrame = None, df_4h: pd.DataFrame = None):
        """Seed with historical bars (e.g. from yfinance warmup)."""
        self.df_1m = df_1m.copy() if df_1m is not None and not df_1m.empty else pd.DataFrame()
        self.df_5m = df_5m.copy() if df_5m is not None and not df_5m.empty else pd.DataFrame()
        self.df_1h = df_1h.copy() if df_1h is not None and not df_1h.empty else pd.DataFrame()
        self.df_4h = df_4h.copy() if df_4h is not None and not df_4h.empty else pd.DataFrame()
        log.info(f"  Feed seeded: {len(self.df_1m)} × 1m  |  {len(self.df_5m)} × 5m  |  "
                 f"{len(self.df_1h)} × 1h  |  {len(self.df_4h)} × 4h bars")

    def get_df_1m(self, tail: int = 500) -> pd.DataFrame:
        """Get 1m DataFrame including any live completed bars."""
        return self.df_1m.tail(tail) if not self.df_1m.empty else pd.DataFrame()

    def get_df_5m(self, tail: int = 300) -> pd.DataFrame:
        return self.df_5m.tail(tail) if not self.df_5m.empty else pd.DataFrame()

    def get_dom_snapshot(self) -> dict:
        """Return latest DOM data including heatmap info."""
        return dict(self.dom_raw)

    def get_flow_state(self) -> dict:
        """Return order flow summary for display."""
        recent  = self.delta_1m.recent(10)
        cum     = self.delta_1m.cumulative
        session = self.delta_1m.session

        if   recent >  200: pressure = "STRONG BUY"
        elif recent >   50: pressure = "BUYING"
        elif recent < -200: pressure = "STRONG SELL"
        elif recent <  -50: pressure = "SELLING"
        else:               pressure = "NEUTRAL"

        return {
            "recent_delta": recent,
            "cum_delta":    cum,
            "session_delta": session,
            "pressure":     pressure,
        }

    # ── IB Callbacks ────────────────────────────────────────────────────────

    def _on_rt_bar(self, bars, has_new_bar: bool):
        """Called every 5 seconds with a new RT bar."""
        if not has_new_bar or not bars:
            return

        bar = bars[-1]

        # Build bar dict
        vol = max(bar.volume or 0, 0)

        # Estimate buy/sell split from bar direction
        body = bar.close - bar.open_
        if body > 0:       # bullish bar
            buy_ratio  = 0.60 + min(0.20, abs(body) / (bar.high - bar.low + 1e-9) * 0.20)
        elif body < 0:     # bearish bar
            buy_ratio  = 0.40 - min(0.20, abs(body) / (bar.high - bar.low + 1e-9) * 0.20)
        else:
            buy_ratio  = 0.50

        bar5 = {
            "time":     bar.time if hasattr(bar.time, "tzinfo") else
                        datetime.fromtimestamp(float(bar.time), tz=timezone.utc),
            "open":     bar.open_,
            "high":     bar.high,
            "low":      bar.low,
            "close":    bar.close,
            "volume":   vol,
            "buy_vol":  vol * buy_ratio,
            "sell_vol": vol * (1 - buy_ratio),
        }

        self._agg1m.push(bar5)
        self._agg5m.push(bar5)
        self._agg1h.push(bar5)
        self._agg4h.push(bar5)

        # Update mid price from bar if no tick data
        if self.mid == 0:
            self.mid = bar.close

    def _on_tick(self, ticker):
        """Called on every tick (bid/ask/last update)."""
        try:
            if ticker.bid  and ticker.bid  > 0: self.bid  = ticker.bid
            if ticker.ask  and ticker.ask  > 0: self.ask  = ticker.ask
            if ticker.last and ticker.last > 0: self.last = ticker.last
            if self.bid > 0 and self.ask > 0:
                self.mid    = (self.bid + self.ask) / 2
                self.spread = self.ask - self.bid
        except Exception:
            pass

    def _on_dom(self, ticker):
        """Called on DOM Level 2 update."""
        try:
            bids = [(d.price, d.size) for d in (ticker.domBids or [])]
            asks = [(d.price, d.size) for d in (ticker.domAsks or [])]

            total_bid = sum(s for _, s in bids) or 1
            total_ask = sum(s for _, s in asks) or 1
            imbalance = total_bid / total_ask

            self.dom_raw = {
                "bids":     bids,
                "asks":     asks,
                "total_bid": total_bid,
                "total_ask": total_ask,
                "imbalance": imbalance,
                "spread":   self.spread,
                "source":   "L2",
            }

            self.dom.push_snapshot(bids, asks)

        except Exception as e:
            log.debug(f"DOM callback error: {e}")

    def _fallback_dom_from_ticks(self):
        """Build simple DOM from bid/ask when L2 unavailable."""
        if self.bid <= 0 or self.ask <= 0:
            return

        bids = [(self.bid, 100)]
        asks = [(self.ask, 100)]
        self.dom_raw = {
            "bids":     bids,
            "asks":     asks,
            "total_bid": 100,
            "total_ask": 100,
            "imbalance": 1.0,
            "spread":    self.spread,
            "source":    "tick",
        }
        self.dom.push_snapshot(bids, asks)

    # ── Emit completed bars ─────────────────────────────────────────────────

    def _emit_1m(self, bar: dict):
        self.delta_1m.push(bar)
        self._append_bar(bar, "1m")
        for cb in self._cb_1m:
            try: cb(bar)
            except Exception as e: log.error(f"1m callback: {e}")

    def _emit_5m(self, bar: dict):
        self.delta_5m.push(bar)
        self._append_bar(bar, "5m")
        for cb in self._cb_5m:
            try: cb(bar)
            except Exception as e: log.error(f"5m callback: {e}")

    def _emit_1h(self, bar: dict):
        """Called when a 1-hour bar completes from IB RT data."""
        self._append_bar(bar, "1h")
        log.info(f"  [1H BAR] {bar.get('time','?')} C={bar.get('close',0):.2f}")
        for cb in self._cb_1h:
            try: cb(bar)
            except Exception as e: log.error(f"1h callback: {e}")

    def _emit_4h(self, bar: dict):
        """Called when a 4-hour bar completes from IB RT data."""
        self._append_bar(bar, "4h")
        log.info(f"  [4H BAR] {bar.get('time','?')} C={bar.get('close',0):.2f}")
        for cb in self._cb_4h:
            try: cb(bar)
            except Exception as e: log.error(f"4h callback: {e}")

    def _append_bar(self, bar: dict, tf: str):
        """Append completed bar to historical DataFrame."""
        ts = pd.Timestamp(bar["time"], tz="UTC") if not isinstance(bar["time"], pd.Timestamp) else bar["time"]
        row = pd.DataFrame([{
            "open":   bar["open"],  "high": bar["high"],
            "low":    bar["low"],   "close": bar["close"],
            "volume": bar.get("volume", 0),
        }], index=[ts])

        if tf == "1m":
            if self.df_1m.empty:
                self.df_1m = row
            elif ts not in self.df_1m.index:
                self.df_1m = pd.concat([self.df_1m, row]).iloc[-1000:]
        elif tf == "5m":
            if self.df_5m.empty:
                self.df_5m = row
            elif ts not in self.df_5m.index:
                self.df_5m = pd.concat([self.df_5m, row]).iloc[-500:]
        elif tf == "1h":
            if self.df_1h.empty:
                self.df_1h = row
            elif ts not in self.df_1h.index:
                self.df_1h = pd.concat([self.df_1h, row]).iloc[-200:]
        elif tf == "4h":
            if self.df_4h.empty:
                self.df_4h = row
            elif ts not in self.df_4h.index:
                self.df_4h = pd.concat([self.df_4h, row]).iloc[-100:]
