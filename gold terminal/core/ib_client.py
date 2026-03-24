"""
Interactive Brokers client — connection, contracts, market data, DOM.
Uses ib_insync for TWS/Gateway API.

DATA ARCHITECTURE NOTE (per IB API docs):
  - IB does NOT provide historical OHLCV bars for CFD instruments.
    reqHistoricalData() returns empty/error for XAUUSD CFD.
  - Solution: yfinance supplies historical bars (XAUUSD=X, free, ~15s delay).
  - IB supplies: real-time tick data (bid/ask/last) + order execution.
  - Real-time 5-second bars via reqRealTimeBars() for live bar building.
"""
import logging
from datetime import datetime, timedelta
from typing import Optional, Callable
from collections import deque

import numpy as np
import pandas as pd

try:
    import yfinance as yf
    _YF_OK = True
except ImportError:
    _YF_OK = False

from ib_insync import (
    IB, CFD, Future, Contract, MarketOrder, LimitOrder,
    util, Ticker, BarDataList, RealTimeBarList
)

from config import Config

log = logging.getLogger("gold_terminal")


class IBClient:
    """Manages IB Gateway/TWS connection and all data requests."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ib = IB()
        self.contract: Optional[Contract] = None
        self.ticker: Optional[Ticker] = None
        self.dom_available = False
        self.account_info = {}
        self._bar_callbacks: list[Callable] = []
        self._tick_callbacks: list[Callable] = []
        self._dom_callbacks: list[Callable] = []

        # Real-time bar builder (from IB 5-second bars → 5-min bars)
        self._rt_bars: Optional[RealTimeBarList] = None
        self._rt_buffer: deque = deque(maxlen=120)   # 120 × 5s = 10 min buffer
        self._live_bar: dict = {}                     # Current forming bar

    # ──────────────────────────────────────────────────────────
    # CONNECTION
    # ──────────────────────────────────────────────────────────
    def connect(self) -> bool:
        """Connect to IB Gateway/TWS."""
        try:
            self.ib.connect(
                host=self.cfg.ib.host,
                port=self.cfg.ib.port,
                clientId=self.cfg.ib.client_id,
                timeout=self.cfg.ib.timeout,
                readonly=self.cfg.ib.readonly
            )
            log.info(f"[green]✓ Connected to IB[/green] "
                     f"({self.cfg.ib.host}:{self.cfg.ib.port})")

            # Detect account
            accounts = self.ib.managedAccounts()
            if accounts:
                self.cfg.ib.account = self.cfg.ib.account or accounts[0]
                log.info(f"  Account: {self.cfg.ib.account}")

            # Build contract
            self.contract = self._build_contract()
            self.ib.qualifyContracts(self.contract)
            log.info(f"  Contract: {self.contract.localSymbol or self.contract.symbol} "
                     f"({self.contract.secType})")

            return True

        except Exception as e:
            log.error(f"[red]✗ IB Connection failed:[/red] {e}")
            log.info("  Ensure IB Gateway/TWS is running and API is enabled")
            log.info(f"  Port {self.cfg.ib.port} | "
                     f"Client ID {self.cfg.ib.client_id}")
            return False

    def disconnect(self):
        if self.ib.isConnected():
            self.ib.disconnect()
            log.info("Disconnected from IB")

    def is_connected(self) -> bool:
        return self.ib.isConnected()

    # ──────────────────────────────────────────────────────────
    # CONTRACT
    # ──────────────────────────────────────────────────────────
    def _build_contract(self) -> Contract:
        """Build XAUUSD CFD contract."""
        c = CFD(
            symbol=self.cfg.instrument.symbol,
            exchange=self.cfg.instrument.exchange,
            currency=self.cfg.instrument.currency,
        )
        return c

    # ──────────────────────────────────────────────────────────
    # ACCOUNT DATA
    # ──────────────────────────────────────────────────────────
    def fetch_account_summary(self) -> dict:
        """Fetch account balance, margin, buying power."""
        try:
            summary = self.ib.accountSummary(self.cfg.ib.account)
            info = {}
            for item in summary:
                info[item.tag] = item.value
            self.account_info = info

            bal = float(info.get("NetLiquidation", 0))
            avail = float(info.get("AvailableFunds", 0))
            margin_used = float(info.get("InitMarginReq", 0))

            log.info(f"  Balance: ${bal:,.2f} | "
                     f"Available: ${avail:,.2f} | "
                     f"Margin used: ${margin_used:,.2f}")
            return info
        except Exception as e:
            log.warning(f"Account summary error: {e}")
            return {}

    # ──────────────────────────────────────────────────────────
    # HISTORICAL DATA
    # ──────────────────────────────────────────────────────────
    def fetch_historical_bars(
        self,
        bar_size: str = "5 mins",
        duration: str = "5 D",
        what: str = "MIDPOINT"
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV bars.
        
        For CFDs, use MIDPOINT or BID/ASK (TRADES not available).
        Returns DataFrame with: date, open, high, low, close, volume, barCount, average
        """
        try:
            bars = self.ib.reqHistoricalData(
                contract=self.contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow=what,
                useRTH=False,          # Include extended hours
                formatDate=1,
                keepUpToDate=True      # Live updating
            )

            if not bars:
                log.warning(f"No historical bars returned for {bar_size}")
                return pd.DataFrame()

            df = util.df(bars)
            df.set_index("date", inplace=True)
            df.index = pd.to_datetime(df.index, utc=True)

            log.info(f"  Loaded {len(df)} bars ({bar_size}) "
                     f"from {df.index[0]} to {df.index[-1]}")

            # Register for live updates
            bars.updateEvent += self._on_bar_update

            return df

        except Exception as e:
            log.error(f"Historical data error: {e}")
            return pd.DataFrame()

    def fetch_htf_bars(self) -> pd.DataFrame:
        """Fetch higher-timeframe bars."""
        return self.fetch_historical_bars(
            bar_size=self.cfg.instrument.htf_bar,
            duration="10 D"
        )

    def fetch_macro_bars(self) -> pd.DataFrame:
        """Fetch macro (4H) timeframe bars."""
        return self.fetch_historical_bars(
            bar_size=self.cfg.instrument.macro_bar,
            duration="30 D"
        )

    # ──────────────────────────────────────────────────────────
    # YFINANCE — PRIMARY HISTORICAL DATA SOURCE
    # (IB does not provide historical bars for CFD instruments)
    # ──────────────────────────────────────────────────────────

    def fetch_historical_yfinance(
        self,
        ticker: str = "GC=F",
        bar_size: str = "5 mins",
        days: int = 7,
    ) -> pd.DataFrame:
        """
        Download XAUUSD historical OHLCV from Yahoo Finance.

        Ticker:   XAUUSD=X  (spot gold in USD, matches CFD closely)
        Intervals supported:
          "1 min"   → "1m"  (max 7d)
          "5 mins"  → "5m"  (max 7d)
          "15 mins" → "15m" (max 7d)
          "1 hour"  → "1h"  (max 60d)
          "4 hours" → not native → download 1h then resample

        Returns clean DataFrame with: open/high/low/close/volume
        """
        if not _YF_OK:
            log.error("[red]yfinance not installed — run: pip install yfinance[/red]")
            return pd.DataFrame()

        # Map IB bar size strings → yfinance interval strings
        size_map = {
            "1 min":   "1m",
            "2 mins":  "2m",
            "5 mins":  "5m",
            "15 mins": "15m",
            "30 mins": "30m",
            "1 hour":  "1h",
            "4 hours": "1h",   # download 1h, resample to 4h later
        }
        resample_4h = bar_size == "4 hours"
        interval = size_map.get(bar_size, "5m")

        # yfinance max period per interval
        max_days = {
            "1m": 7, "2m": 7, "5m": 7, "15m": 7, "30m": 7,
            "1h": 60, "4h": 60,
        }
        days = min(days, max_days.get(interval, 7))

        try:
            log.info(f"  [cyan]yfinance:[/cyan] {ticker} {interval} ×{days}d")
            df = yf.download(
                ticker,
                period=f"{days}d",
                interval=interval,
                progress=False,
                auto_adjust=True,
            )

            if df.empty:
                log.warning(f"[yellow]yfinance returned empty data for {ticker}[/yellow]")
                return pd.DataFrame()

            # Flatten MultiIndex columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.columns = [c.lower() for c in df.columns]

            # Keep only OHLCV
            needed = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df = df[needed]

            if "volume" not in df.columns:
                df["volume"] = 0

            # Ensure UTC datetime index
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            else:
                df.index = df.index.tz_convert("UTC")

            df = df.sort_index().dropna(subset=["open", "high", "low", "close"])

            if resample_4h:
                df = df.resample("4h").agg({
                    "open": "first", "high": "max",
                    "low": "min", "close": "last",
                    "volume": "sum",
                }).dropna()

            log.info(
                f"  [green]✓ yfinance:[/green] {len(df)} bars "
                f"({df.index[0].strftime('%m/%d %H:%M')} → "
                f"{df.index[-1].strftime('%m/%d %H:%M')})"
            )
            return df

        except Exception as e:
            log.error(f"[red]yfinance error: {e}[/red]")
            return pd.DataFrame()

    def fetch_all_yfinance(self, ticker: str = "GC=F") -> tuple:
        """
        Convenience method: fetch primary (5m), HTF (1h) and macro (4h) bars.
        Returns (primary_df, htf_df, macro_df).
        """
        primary = self.fetch_historical_yfinance(ticker=ticker, bar_size="5 mins", days=7)
        htf     = self.fetch_historical_yfinance(ticker=ticker, bar_size="1 hour",  days=30)
        macro   = self.fetch_historical_yfinance(ticker=ticker, bar_size="4 hours", days=60)
        return primary, htf, macro

    # ──────────────────────────────────────────────────────────
    # IB GC FUTURES — HISTORICAL DATA FOR BACKTESTING
    # IB supports historical TRADES bars for NYMEX GC futures.
    # GC (Gold futures) tracks XAUUSD very closely ($0.10–$0.50
    # spread vs spot/CFD typical) and provides clean OHLCV data.
    # ──────────────────────────────────────────────────────────

    def _build_gc_contract(self) -> Future:
        """
        Build the front-month GC (Gold) futures contract on NYMEX.
        lastTradeDateOrContractMonth="" → IB selects the active front month.
        """
        return Future(symbol="GC", exchange="NYMEX", currency="USD")

    def fetch_gc_for_backtest(
        self,
        days: int = 60,
        bar_size: str = "5 mins",
        what_to_show: str = "TRADES",
        use_rth: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch GC futures OHLCV bars from IB for backtesting.

        Why GC futures instead of XAUUSD CFD:
          - IB reqHistoricalData() works for futures (TRADES available).
          - GC is cash-settled gold; price ≈ spot + roll cost (~$0-3/oz).
          - Volume on GC is real (CME reported) — useful for VWAP/VP.
          - Correlation with XAUUSD CFD > 0.999 on 5-min bars.

        Args:
            days:          How many calendar days back to fetch.
            bar_size:      IB bar size string ("5 mins", "1 hour", etc.)
            what_to_show:  "TRADES" for actual fills (recommended for futures).
            use_rth:       False = include globex session (23h/day for gold).

        Returns:
            DataFrame indexed by UTC datetime with columns:
            open, high, low, close, volume
            Empty DataFrame on failure.
        """
        if not self.is_connected():
            log.error("[red]IB not connected — cannot fetch GC futures history[/red]")
            return pd.DataFrame()

        try:
            gc = self._build_gc_contract()
            self.ib.qualifyContracts(gc)
            log.info(f"  [cyan]IB GC futures:[/cyan] {gc.localSymbol} "
                     f"({bar_size} × {days}d, {what_to_show})")

            # IB durationStr: max per bar_size
            #   "5 mins" → max ~60D with "60 D"
            #   "1 hour" → max ~180D with "6 M"
            duration_map = {
                "1 min":   f"{min(days, 30)} D",
                "2 mins":  f"{min(days, 30)} D",
                "5 mins":  f"{min(days, 60)} D",
                "15 mins": f"{min(days, 60)} D",
                "30 mins": f"{min(days, 120)} D",
                "1 hour":  f"{min(days // 30, 6) or 1} M",
                "4 hours": f"{min(days // 30, 6) or 1} M",
            }
            duration = duration_map.get(bar_size, f"{min(days, 60)} D")

            bars = self.ib.reqHistoricalData(
                contract=gc,
                endDateTime="",           # now
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow=what_to_show,
                useRTH=use_rth,
                formatDate=1,
                keepUpToDate=False,       # one-shot for backtesting
            )

            if not bars:
                log.warning(
                    f"[yellow]IB GC futures: no bars returned "
                    f"(bar_size={bar_size}, duration={duration})[/yellow]"
                )
                return pd.DataFrame()

            df = util.df(bars)
            df.set_index("date", inplace=True)
            df.index = pd.to_datetime(df.index, utc=True)

            # Standardise columns
            df.columns = [c.lower() for c in df.columns]
            needed = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df = df[needed].sort_index()

            if "volume" not in df.columns:
                df["volume"] = 0

            df = df.dropna(subset=["open", "high", "low", "close"])

            log.info(
                f"  [green]✓ IB GC futures:[/green] {len(df)} bars "
                f"({df.index[0].strftime('%Y-%m-%d')} → "
                f"{df.index[-1].strftime('%Y-%m-%d')})"
            )
            return df

        except Exception as e:
            log.error(f"[red]IB GC futures error: {e}[/red]")
            log.info("  Tip: ensure NYMEX data subscription is active on your IB account")
            return pd.DataFrame()

    def fetch_gc_all_timeframes(self, days: int = 60) -> tuple:
        """
        Fetch GC futures for primary (5m), HTF (1h) and macro (4h) timeframes.
        Returns (primary_df, htf_df, macro_df) — empty DataFrames on failure.
        """
        primary = self.fetch_gc_for_backtest(days=min(days, 60),  bar_size="5 mins")
        htf     = self.fetch_gc_for_backtest(days=min(days, 120), bar_size="1 hour")
        macro   = self.fetch_gc_for_backtest(days=min(days, 180), bar_size="4 hours")
        return primary, htf, macro

    # ──────────────────────────────────────────────────────────
    # REAL-TIME 5-SECOND BARS (IB reqRealTimeBars)
    # Aggregated into 5-minute bars for live updates
    # ──────────────────────────────────────────────────────────

    def subscribe_realtime_bars(self) -> bool:
        """
        Subscribe to IB 5-second real-time bars.
        Each 5s bar is accumulated into a live OHLCV bar.
        When 60 bars (5 minutes) accumulate, the bar is "closed" and
        appended to primary_df via the registered on_bar callbacks.
        """
        if not self.is_connected() or not self.contract:
            return False

        try:
            self._rt_bars = self.ib.reqRealTimeBars(
                contract=self.contract,
                barSize=5,
                whatToShow="MIDPOINT",
                useRTH=False,
            )
            self._rt_bars.updateEvent += self._on_rt_bar
            self._rt_count = 0
            log.info("[green]✓ Real-time 5s bars subscribed[/green]")
            return True

        except Exception as e:
            log.warning(f"[yellow]Real-time bars unavailable: {e}[/yellow]")
            return False

    def _on_rt_bar(self, bars: RealTimeBarList, has_new_bar: bool):
        """Accumulate 5s bars into 5-minute OHLCV bars."""
        if not has_new_bar or not bars:
            return

        bar = bars[-1]
        self._rt_buffer.append(bar)

        # Build live (forming) bar
        buf = list(self._rt_buffer)
        self._live_bar = {
            "open":   buf[0].open  if buf else bar.open,
            "high":   max(b.high for b in buf),
            "low":    min(b.low  for b in buf),
            "close":  bar.close,
            "volume": sum(b.volume for b in buf),
            "time":   bar.time,
        }

        # Every 60 × 5s = 5 minutes → emit completed bar
        if not hasattr(self, "_rt_count"):
            self._rt_count = 0
        self._rt_count += 1

        if self._rt_count >= 60:
            self._rt_count = 0
            completed = dict(self._live_bar)
            self._rt_buffer.clear()
            self._live_bar = {}

            for cb in self._bar_callbacks:
                try:
                    cb(completed)
                except Exception as e:
                    log.error(f"RT bar callback error: {e}")

    def get_live_bar(self) -> dict:
        """Return the current forming bar (updates every 5 seconds)."""
        return dict(self._live_bar)

    # ──────────────────────────────────────────────────────────
    # REAL-TIME MARKET DATA
    # ──────────────────────────────────────────────────────────
    def subscribe_market_data(self) -> Optional[Ticker]:
        """Subscribe to real-time tick data (bid, ask, last, volume)."""
        try:
            self.ticker = self.ib.reqMktData(
                contract=self.contract,
                genericTickList="",     # Default tick types
                snapshot=False,
                regulatorySnapshot=False
            )
            self.ticker.updateEvent += self._on_tick_update
            log.info("[green]✓ Subscribed to real-time market data[/green]")
            return self.ticker
        except Exception as e:
            log.error(f"Market data subscription error: {e}")
            return None

    # ──────────────────────────────────────────────────────────
    # DOM (DEPTH OF MARKET)
    # ──────────────────────────────────────────────────────────
    def subscribe_dom(self) -> bool:
        """
        Attempt to subscribe to Market Depth (Level II).
        
        DOM availability for XAUUSD CFD:
        - Requires 'Level II Market Data' subscription on IB
        - For metals CFDs, it may not be available
        - Falls back to bid/ask spread analysis from tick data
        """
        if not self.cfg.dom.enable_dom:
            log.info("DOM disabled in config")
            return False

        try:
            self.ib.reqMktDepth(
                contract=self.contract,
                numRows=self.cfg.dom.dom_rows,
            )
            self.dom_available = True
            log.info(f"[green]✓ DOM subscribed[/green] "
                     f"({self.cfg.dom.dom_rows} levels)")
            return True

        except Exception as e:
            log.warning(f"[yellow]DOM not available for {self.contract.symbol}:[/yellow] {e}")
            self.dom_available = False

            if self.cfg.dom.fallback_to_ticks:
                log.info("  → Falling back to tick-based order flow analysis")
                self._setup_tick_flow_analysis()

            return False

    def get_dom_snapshot(self) -> dict:
        """
        Get current DOM state.
        Returns: {bids: [(price, size)...], asks: [(price, size)...], imbalance: float}
        """
        if not self.dom_available or not self.ticker:
            return self._derive_dom_from_ticks()

        bids = []
        asks = []

        if hasattr(self.ticker, 'domBids') and self.ticker.domBids:
            for level in self.ticker.domBids:
                bids.append((level.price, level.size))

        if hasattr(self.ticker, 'domAsks') and self.ticker.domAsks:
            for level in self.ticker.domAsks:
                asks.append((level.price, level.size))

        total_bid = sum(s for _, s in bids) or 1
        total_ask = sum(s for _, s in asks) or 1
        imbalance = total_bid / total_ask

        return {
            "bids": bids,
            "asks": asks,
            "total_bid_size": total_bid,
            "total_ask_size": total_ask,
            "imbalance": imbalance,
            "source": "DOM"
        }

    def _derive_dom_from_ticks(self) -> dict:
        """Derive order flow info from tick data when DOM unavailable."""
        if not self.ticker:
            return {"bids": [], "asks": [], "imbalance": 1.0, "source": "none"}

        bid = self.ticker.bid or 0
        ask = self.ticker.ask or 0
        bid_size = self.ticker.bidSize or 0
        ask_size = self.ticker.askSize or 0
        spread = ask - bid if ask > 0 and bid > 0 else 0

        imbalance = (bid_size / ask_size) if ask_size > 0 else 1.0

        return {
            "bids": [(bid, bid_size)] if bid > 0 else [],
            "asks": [(ask, ask_size)] if ask > 0 else [],
            "total_bid_size": bid_size,
            "total_ask_size": ask_size,
            "imbalance": imbalance,
            "spread": spread,
            "source": "tick_derived"
        }

    def _setup_tick_flow_analysis(self):
        """Setup tick-by-tick data for order flow when DOM unavailable."""
        try:
            self.ib.reqTickByTickData(
                contract=self.contract,
                tickType="BidAsk",
                numberOfTicks=0,
                ignoreSize=False
            )
            log.info("  ✓ Tick-by-tick BidAsk stream active")
        except Exception as e:
            log.warning(f"  Tick-by-tick not available: {e}")

    # ──────────────────────────────────────────────────────────
    # CALLBACKS
    # ──────────────────────────────────────────────────────────
    def on_bar(self, callback: Callable):
        self._bar_callbacks.append(callback)

    def on_tick(self, callback: Callable):
        self._tick_callbacks.append(callback)

    def on_dom(self, callback: Callable):
        self._dom_callbacks.append(callback)

    def _on_bar_update(self, bars: BarDataList, has_new_bar: bool):
        """Called when bars update (live)."""
        for cb in self._bar_callbacks:
            try:
                cb(bars, has_new_bar)
            except Exception as e:
                log.error(f"Bar callback error: {e}")

    def _on_tick_update(self, ticker: Ticker):
        """Called on tick updates."""
        for cb in self._tick_callbacks:
            try:
                cb(ticker)
            except Exception as e:
                log.error(f"Tick callback error: {e}")

    # ──────────────────────────────────────────────────────────
    # ORDER EXECUTION (for future use)
    # ──────────────────────────────────────────────────────────
    def place_market_order(self, action: str, quantity: float):
        """Place a market order. action = 'BUY' or 'SELL'."""
        if self.cfg.ib.readonly:
            log.warning("[yellow]Read-only mode — order not placed[/yellow]")
            return None
        order = MarketOrder(action, quantity)
        trade = self.ib.placeOrder(self.contract, order)
        log.info(f"📤 Order placed: {action} {quantity} {self.contract.symbol}")
        return trade

    def place_limit_order(self, action: str, quantity: float, price: float):
        """Place a limit order."""
        if self.cfg.ib.readonly:
            log.warning("[yellow]Read-only mode — order not placed[/yellow]")
            return None
        order = LimitOrder(action, quantity, price)
        trade = self.ib.placeOrder(self.contract, order)
        log.info(f"📤 Limit order: {action} {quantity}@{price} {self.contract.symbol}")
        return trade

    def get_open_positions(self) -> list:
        """Get current open positions."""
        positions = self.ib.positions(self.cfg.ib.account)
        return [p for p in positions
                if p.contract.symbol == self.cfg.instrument.symbol]

    # ──────────────────────────────────────────────────────────
    # EVENT LOOP
    # ──────────────────────────────────────────────────────────
    def sleep(self, seconds: float = 0.1):
        """Process IB events for given duration."""
        self.ib.sleep(seconds)

    def run(self):
        """Run the IB event loop (blocking)."""
        self.ib.run()
