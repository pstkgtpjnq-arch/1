"""
Gold Elite Terminal V6.1 — Main Entry Point

Orchestrates:
1. IB Gateway/TWS connection
2. Historical data loading (primary + HTF + macro)
3. DOM subscription (with fallback)
4. Real-time analysis loop
5. Signal generation & alerts
6. Rich terminal dashboard

Usage:
    python main.py                    # Paper trading, port 4002
    python main.py --port 7497        # TWS paper
    python main.py --live             # Live trading (port 4001)
    python main.py --no-dom           # Skip DOM attempts
    python main.py --readonly         # No order placement (default)
    python main.py --demo             # Run with simulated data (no IB needed)
"""
import argparse
import sys
import time
import signal as os_signal
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# Suppress pandas warnings from gold_engine (pre-existing issue)
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", "A value is trying to be set on a copy")  # SettingWithCopyWarning
from rich.live import Live
from rich.console import Console

from config import Config
from core.ib_client import IBClient
from core.gold_engine import GoldEngine
from core.risk_manager import RiskManager
from core.trade_manager import TradeManager
from core.market_feed import MarketFeed
from core.manipulation import ManipulationEngine
from core.data_sources import get_macro_fetcher, get_daily_levels
from core.quant import QuantEngine, get_seasonality_bias
from core.signal_store import SignalStore
from core.watchdog import FeedWatchdog
from modules.alerts import AlertManager
from modules.news_filter import NewsFilter, is_news_blocked
from modules.session_intel import get_current_session_state
from ui.terminal import GoldTerminalUI as BloombergTerminal, disable_mouse, enable_mouse
from utils.helpers import setup_logging

console = Console()
log = setup_logging("INFO")

# Silence ib_insync raw protocol output (-> / <- messages)
import logging as _logging
for _lib in ("ib_insync", "ib_insync.ib", "ib_insync.wrapper",
             "ib_insync.client", "ib_insync.connection"):
    _logging.getLogger(_lib).setLevel(_logging.WARNING)


# ═══════════════════════════════════════════════════════════════
# CLI ARGUMENTS
# ═══════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Gold Elite Terminal V6.1 — Multi-Logic Institutional Trading System"
    )
    parser.add_argument("--host", default="127.0.0.1", help="IB Gateway/TWS host")
    parser.add_argument("--port", type=int, default=4002,
                        help="Port: 4002=GW paper, 4001=GW live, 7497=TWS paper, 7496=TWS live")
    parser.add_argument("--live", action="store_true",
                        help="Live trading mode (port 4001)")
    parser.add_argument("--client-id", type=int, default=1, help="IB client ID")
    parser.add_argument("--no-dom", action="store_true", help="Skip DOM subscription")
    parser.add_argument("--readonly", action="store_true", default=True,
                        help="Read-only mode — no orders (default: True)")
    parser.add_argument("--no-readonly", dest="readonly", action="store_false",
                        help="Enable order placement")
    parser.add_argument("--demo", action="store_true",
                        help="Demo mode with simulated data (no IB connection needed)")
    parser.add_argument("--refresh", type=float, default=2.0,
                        help="Dashboard refresh interval in seconds")
    parser.add_argument("--bar-size", default="5 mins",
                        help="Primary bar size (default: '5 mins')")
    parser.add_argument("--history", default="5 D",
                        help="History duration (default: '5 D')")
    parser.add_argument("--balance", type=float, default=1600.0,
                        help="Account balance override (default: 1600)")
    parser.add_argument("--webhook", default=None,
                        help="Discord/Telegram webhook URL for alerts")
    parser.add_argument("--min-score", type=int, default=12,
                        help="Minimum confirmation score (default: 12)")
    parser.add_argument("--min-net", type=int, default=5,
                        help="Minimum net score (default: 5)")
    parser.add_argument("--auto", action="store_true",
                        help="Auto-execute A+ SNIPER and A STRONG signals via IB orders")
    parser.add_argument("--yf-ticker", default="GC=F",
                        help="yfinance ticker for historical data (default: GC=F = Gold Futures)")
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════
# BUILD CONFIG FROM ARGS
# ═══════════════════════════════════════════════════════════════

def build_config(args) -> Config:
    cfg = Config()

    # ── Load YAML overrides first (lowest priority) ───────────────────────
    try:
        from utils.yaml_config import load_yaml_config, apply_yaml_to_config
        yaml_data = load_yaml_config()
        if yaml_data:
            apply_yaml_to_config(cfg, yaml_data)
            # Apply Finnhub key from YAML if present
            if "news_filter_key" in yaml_data:
                from modules.news_filter import set_finnhub_key
                set_finnhub_key(str(yaml_data["news_filter_key"]))
    except Exception as e:
        log.debug(f"YAML config load failed: {e}")

    # ── CLI args override YAML ────────────────────────────────────────────
    cfg.ib.host = args.host
    cfg.ib.port = 4001 if args.live else args.port
    cfg.ib.client_id = args.client_id
    cfg.ib.readonly = args.readonly

    cfg.instrument.primary_bar = args.bar_size
    cfg.account.balance = args.balance
    cfg.dom.enable_dom = not args.no_dom

    if args.webhook:
        cfg.alerts.webhook_url = args.webhook
        cfg.alerts.webhook_enabled = True

    cfg.scoring.min_confirm_score = args.min_score
    cfg.scoring.min_net_score = args.min_net

    if args.auto:
        cfg.ib.readonly = False

    return cfg


# ═══════════════════════════════════════════════════════════════
# DEMO DATA GENERATOR (for testing without IB)
# ═══════════════════════════════════════════════════════════════

def generate_demo_data(bars: int = 500, base_price: float = 3250.0) -> pd.DataFrame:
    """Generate realistic XAUUSD-like OHLCV data for demo mode."""
    np.random.seed(42)

    dates = pd.date_range(
        end=datetime.now(timezone.utc),
        periods=bars,
        freq="5min",
        tz="UTC"
    )

    # Random walk with mean-reversion and volatility clustering
    returns = np.zeros(bars)
    vol = 0.0003  # Base volatility
    for i in range(1, bars):
        # GARCH-like vol clustering
        vol = 0.00025 + 0.6 * vol + 0.1 * abs(returns[i-1])
        # Mean reversion component
        mean_rev = -0.0001 * (returns[i-1] if i > 1 else 0)
        # Slight upward drift (gold bull market 2026)
        drift = 0.00002
        returns[i] = drift + mean_rev + np.random.normal(0, vol)

    prices = base_price * np.exp(np.cumsum(returns))

    # Generate OHLCV
    opens = prices.copy()
    highs = prices * (1 + np.abs(np.random.normal(0, 0.001, bars)))
    lows = prices * (1 - np.abs(np.random.normal(0, 0.001, bars)))
    closes = prices + np.random.normal(0, 0.5, bars)

    # Ensure OHLC consistency
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    # Volume with session patterns
    base_vol = np.random.exponential(100, bars)
    hours = np.array([d.hour + d.minute / 60.0 for d in dates])

    # Higher volume during London/NY sessions
    session_mult = np.where(
        (hours >= 13) & (hours < 15.5), 3.0,  # NY overlap
        np.where((hours >= 7) & (hours < 9.5), 2.5,  # London
                 np.where((hours >= 15.5) & (hours < 18), 2.0,  # NY
                          np.where((hours < 8), 0.5, 1.0))))  # Asian
    volumes = base_vol * session_mult

    # Add some spike candles (simulating news events)
    spikes = np.random.choice(bars, size=10, replace=False)
    for s in spikes:
        direction = np.random.choice([-1, 1])
        spike_size = np.random.uniform(3, 12)
        closes[s] += direction * spike_size
        if direction > 0:
            highs[s] = closes[s] + np.random.uniform(1, 3)
        else:
            lows[s] = closes[s] - np.random.uniform(1, 3)
        volumes[s] *= np.random.uniform(3, 6)

    # Re-enforce OHLC consistency after spikes
    highs = np.maximum(highs, np.maximum(opens, closes))
    lows = np.minimum(lows, np.minimum(opens, closes))

    df = pd.DataFrame({
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes.astype(int),
        "barCount": np.random.randint(5, 50, bars),
        "average": (highs + lows) / 2,
    }, index=dates)

    return df


def generate_demo_htf(primary_df: pd.DataFrame, freq: str = "1h") -> pd.DataFrame:
    """Resample primary bars into higher timeframe."""
    if primary_df.empty:
        return pd.DataFrame()

    htf = primary_df.resample(freq).agg({
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna()

    return htf


# ═══════════════════════════════════════════════════════════════
# MAIN APPLICATION
# ═══════════════════════════════════════════════════════════════

class GoldTerminal:
    """Main application class."""

    def __init__(self, cfg: Config, demo: bool = False, auto: bool = False,
                 yf_ticker: str = "GC=F"):
        self.cfg       = cfg
        self.demo      = demo
        self.auto      = auto
        self.yf_ticker = yf_ticker
        self.running   = False

        # IB client
        self.ib_client = IBClient(cfg) if not demo else None

        # Analysis engine
        self.engine    = GoldEngine(cfg)
        self.risk_mgr  = RiskManager(cfg)
        self.alert_mgr = AlertManager(cfg.alerts)

        # Real-time market feed (IB 5s bars → 1m/5m + DOM + delta)
        self.feed      = MarketFeed(self.ib_client) if self.ib_client else None

        # Manipulation detection
        self.manip     = ManipulationEngine()

        # Bloomberg terminal (new professional UI)
        self.terminal  = BloombergTerminal(cfg)
        self.terminal.auto_mode = auto

        # Auto trade manager
        self.trade_mgr = TradeManager(self.ib_client, cfg)
        self.trade_mgr.enabled = auto and not demo

        # Signal persistence (SQLite)
        self.signal_store = SignalStore()

        # News / economic calendar filter
        self.news_filter  = NewsFilter()

        # Feed health watchdog (started after IB connects)
        self.watchdog: FeedWatchdog | None = None

        # Multi-source macro data (DXY, VIX, TLT, Silver, etc.)
        self.macro_fetcher  = get_macro_fetcher()
        self.daily_levels   = get_daily_levels(yf_ticker)
        self._macro_context: dict = {}
        self._daily_lvl_dict: dict = {}

        # Data stores
        self.primary_df  = pd.DataFrame()   # 5m bars (warm-up + live)
        self.htf_df      = pd.DataFrame()   # 1h bars
        self.macro_df    = pd.DataFrame()   # 4h bars
        self.analyzed_df = pd.DataFrame()

        # Tracking
        self.last_signal_bar  = -1
        self._last_yf_refresh = 0.0
        self._last_macro_refresh = 0.0

    def start(self):
        """Start the terminal."""
        self.terminal.print_startup()
        self.running = True
        os_signal.signal(os_signal.SIGINT, self._shutdown_handler)

        if self.auto and not self.demo:
            console.print(
                "\n[bold yellow]▶ AUTO-TRADE MODE[/bold yellow] — "
                "A+ SNIPER + A STRONG signals will be executed automatically.\n"
                "  SL, TP2, and auto-breakeven (at TP1) will be managed by the terminal.\n"
                "  [dim]Ensure IB Gateway is running and --no-readonly is not needed "
                "(--auto disables readonly automatically).[/dim]\n"
            )
            confirm = input("Type 'START' to confirm auto-trading: ").strip()
            if confirm != "START":
                console.print("[yellow]Aborted.[/yellow]")
                return

        if self.demo:
            self._run_demo()
        else:
            self._run_live()

    def _run_live(self):
        """
        Live mode:
          1. yfinance warm-up (1m + 5m + 1h historical bars)
          2. IB connection (RT bars + DOM + ticks)
          3. MarketFeed → live 1m/5m bars with zero delay
          4. Manipulation detection on each bar
          5. Bloomberg terminal loop
        """
        # ── Step 1: Warm-up from yfinance ────────────────────────────────
        log.info(f"[INIT] Warm-up: fetching {self.yf_ticker} from yfinance...")
        wm_5m = self.ib_client.fetch_historical_yfinance(
            ticker=self.yf_ticker, bar_size="5 mins", days=7)
        wm_1h = self.ib_client.fetch_historical_yfinance(
            ticker=self.yf_ticker, bar_size="1 hour", days=30)

        if wm_5m.empty:
            log.error("[red]No warm-up data. Check internet / ticker.[/red]")
            log.info("  Try: python main.py --demo")
            return

        # Derive 1m from 5m (resample down isn't possible; use 5m as primary)
        self.primary_df = wm_5m
        self.htf_df     = wm_1h
        self.macro_df   = wm_1h.resample("4h").agg(
            {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
        ).dropna() if not wm_1h.empty else pd.DataFrame()

        log.info(f"  Warm-up: {len(self.primary_df)} × 5m  |  {len(self.htf_df)} × 1h")

        # ── Step 2: Initial analysis ──────────────────────────────────────
        self._run_analysis()
        self._last_yf_refresh = time.time()

        # ── Step 3: Connect to IB ─────────────────────────────────────────
        log.info("[IB] Connecting to IB Gateway...")
        ib_ok = self.ib_client.connect()

        if ib_ok:
            self.terminal.connected = True

            account_data = self.ib_client.fetch_account_summary()
            if account_data:
                bal = float(account_data.get("NetLiquidation", self.cfg.account.balance))
                self.risk_mgr.update_balance(bal)
                self.terminal.update(account=account_data)

            # ── Step 4: Start MarketFeed (RT bars + DOM) ──────────────────
            log.info("[IB] Starting real-time MarketFeed...")
            feed_ok = self.feed.start()

            if feed_ok:
                # Seed with warm-up bars (5m + HTF)
                self.feed.seed_history(
                    df_1m=pd.DataFrame(),
                    df_5m=self.primary_df,
                    df_1h=self.htf_df,
                    df_4h=self.macro_df,
                )

                # 5m → re-analyse + update web chart
                self.feed.on_bar_5m(self._on_live_bar)

                # 1h → refresh HTF context and re-analyse
                self.feed.on_bar_1h(self._on_live_bar_1h)

                # 4h → refresh macro context and re-analyse
                self.feed.on_bar_4h(self._on_live_bar_4h)

                self.terminal.dom_available = (
                    self.feed._dom_ticker is not None
                )

                # Start health watchdog
                self.watchdog = FeedWatchdog(
                    feed         = self.feed,
                    ib_client    = self.ib_client,
                    on_stale_cb  = lambda age: log.warning(f"[red]FEED STALE {age:.0f}s — check IB Gateway[/red]"),
                    stale_threshold_s = 30,
                )
                self.watchdog.start()

                log.info("[green]✓ MarketFeed live — zero delay[/green]")
            else:
                log.warning("[yellow]RT bars failed — analysis uses warm-up only[/yellow]")

            if self.auto:
                log.info("[bold green]▶ AUTO-TRADE ACTIVE — A+ SNIPER + A STRONG[/bold green]")
        else:
            log.warning("[yellow]IB offline — warm-up data only[/yellow]")
            self.terminal.connected = False

        # ── Step 5: Dashboard loop ────────────────────────────────────────
        log.info("[green]✓ Terminal ready[/green]\n")
        self._dashboard_loop(refresh=2.0)

        if ib_ok:
            if self.feed:
                self.feed.stop()
            self.ib_client.disconnect()

    def _run_demo(self):
        """Demo mode with simulated data."""
        log.info("[yellow][DEMO] DEMO MODE — simulated XAUUSD data[/yellow]")
        self.terminal.connected = True
        self.terminal.dom_available = False

        # Generate demo data
        log.info("[GEN] Generating simulated XAUUSD data...")
        self.primary_df = generate_demo_data(bars=500, base_price=3250.0)
        self.htf_df = generate_demo_htf(self.primary_df, "1h")
        self.macro_df = generate_demo_htf(self.primary_df, "4h")

        log.info(f"  Primary: {len(self.primary_df)} bars (5min)")
        log.info(f"  HTF:     {len(self.htf_df)} bars (1H)")
        log.info(f"  Macro:   {len(self.macro_df)} bars (4H)")

        # Fetch macro context (non-blocking background fetch)
        log.info("  [MACRO] Fetching macro data (DXY, VIX, Silver, rates)...")
        self._refresh_macro()

        # Run full analysis
        self._run_analysis()

        # Count signals found
        if not self.analyzed_df.empty:
            longs = self.analyzed_df["long_signal"].sum()
            shorts = self.analyzed_df["short_signal"].sum()
            log.info(f"[SIG] Signals found: {longs} LONG, {shorts} SHORT")

            # Show last few signals
            sig_rows = self.analyzed_df[
                self.analyzed_df["long_signal"] | self.analyzed_df["short_signal"]
            ].tail(10)

            for idx, row in sig_rows.iterrows():
                direction = "LONG" if row["long_signal"] else "SHORT"
                quality = row["quality_long"] if row["long_signal"] else row["quality_short"]
                total = int(row["total_bull"] if row["long_signal"] else row["total_bear"])
                modules = row.get("active_module_bull", "") if row["long_signal"] else row.get("active_module_bear", "")

                sig = self.engine.get_latest_signal(
                    self.analyzed_df.loc[:idx]
                )
                if sig:
                    # Calculate position size
                    sl = float(row.get("sl_long", 0) if row["long_signal"] else row.get("sl_short", 0))
                    if sl > 0:
                        pos = self.risk_mgr.calculate_position(
                            entry_price=row["close"],
                            sl_price=sl,
                            direction=direction
                        )
                        sig.lot_size = pos.lots

                    self.alert_mgr.fire_signal(sig)
                    self.terminal.add_signal(sig)

        # Dashboard loop
        log.info("\n[green]✓ Demo ready — displaying dashboard[/green]")
        log.info("[dim]Press Ctrl+C to exit[/dim]\n")
        self._dashboard_loop(refresh=2.0)

    def _run_analysis(self):
        """Run the full V6.1 analysis pipeline with macro context."""
        if self.primary_df.empty:
            return

        try:
            # Refresh daily levels (cached, updates once/hour)
            self.daily_levels.update()
            self._daily_lvl_dict = self.daily_levels.get()

            self.analyzed_df = self.engine.analyze(
                self.primary_df.copy(),
                htf_df=self.htf_df if not self.htf_df.empty else None,
                macro_df=self.macro_df if not self.macro_df.empty else None,
                daily_levels=self._daily_lvl_dict if self._daily_lvl_dict else None,
                macro_context=self._macro_context if self._macro_context else None,
            )

            if not self.analyzed_df.empty:
                vp = self.engine.get_volume_profile()
                self.terminal.update(
                    df=self.analyzed_df,
                    macro=self._macro_context,
                    daily_levels=self._daily_lvl_dict,
                    volume_profile=vp,
                )

            # Check for new signals
            self._check_new_signals()

        except Exception as e:
            log.error(f"Analysis error: {e}", exc_info=True)

    def _refresh_macro(self):
        """Fetch macro correlation data (DXY, VIX, etc.) — cached 1h."""
        now = time.time()
        if now - self._last_macro_refresh < 3600:
            return
        try:
            macro_df = self.macro_fetcher.fetch_macro(days=30)
            if not macro_df.empty:
                self._macro_context = self.macro_fetcher.get_signal_context()
                self.terminal.update(macro=self._macro_context)
                log.info(f"  [MACRO] DXY={self._macro_context.get('dxy_bias','?')}  "
                         f"Real rates={self._macro_context.get('real_rate_bias','?')}  "
                         f"Risk={self._macro_context.get('risk_mode','?')}")
            self._last_macro_refresh = now
        except Exception as e:
            log.debug(f"Macro refresh error: {e}")

    def _check_new_signals(self):
        """Check if the latest bar has a new signal."""
        if self.analyzed_df.empty:
            return

        last_idx = len(self.analyzed_df) - 1
        if last_idx <= self.last_signal_bar:
            return

        last = self.analyzed_df.iloc[-1]
        has_long  = last.get("long_signal",  False)
        has_short = last.get("short_signal", False)

        if not has_long and not has_short:
            return

        # ── News filter gate ──────────────────────────────────────────────
        try:
            news_blocked, news_reason = self.news_filter.is_blocked()
            if news_blocked:
                log.info(f"  [yellow]{news_reason}[/yellow] — signal suppressed")
                return
        except Exception:
            pass

        self.last_signal_bar = last_idx

        sig = self.engine.get_latest_signal(self.analyzed_df)
        if not sig:
            return

        # Calculate position size
        if sig.sl > 0:
            pos = self.risk_mgr.calculate_position(
                entry_price=sig.price,
                sl_price=sig.sl,
                direction=sig.direction
            )
            sig.lot_size = pos.lots

        # ── Persist to SQLite ─────────────────────────────────────────────
        try:
            signal_id = self.signal_store.save_signal(sig)
            sig._store_id = signal_id   # stash for outcome recording later
        except Exception as e:
            log.debug(f"SignalStore save error: {e}")

        # Fire alerts
        self.alert_mgr.fire_signal(sig)
        self.terminal.add_signal(sig)

        # Auto-execute if enabled
        if self.trade_mgr.enabled:
            executed = self.trade_mgr.execute_signal(sig)
            if executed:
                log.info(f"[bold green]▶ Auto-executed: {sig.direction} {sig.quality}[/bold green]")

    def _on_live_bar(self, bar: dict):
        """
        Called by MarketFeed when a 5-minute bar completes from IB RT data.
        Zero delay — fires as soon as the 5-minute boundary is crossed.
        """
        if not bar:
            return
        try:
            ts = pd.Timestamp(bar["time"], tz="UTC") if not isinstance(bar["time"], pd.Timestamp) else bar["time"]
            row = pd.DataFrame([{
                "open":   bar["open"],  "high": bar["high"],
                "low":    bar["low"],   "close": bar["close"],
                "volume": bar.get("volume", 0),
            }], index=[ts])

            if ts not in self.primary_df.index:
                self.primary_df = pd.concat([self.primary_df, row]).sort_index().iloc[-600:]

            self._run_analysis()
            log.info(f"  [BAR] Live bar: {ts.strftime('%H:%M')} C={bar['close']:.2f} "
                     f"Δ={bar.get('buy_vol',0)-bar.get('sell_vol',0):+.0f}")

        except Exception as e:
            log.error(f"Live bar error: {e}")

    def _on_live_bar_1h(self, bar: dict):
        """
        Called when a 1-hour bar completes from IB live aggregation.
        Updates htf_df and triggers a full re-analysis so HTF context is current.
        """
        if not bar or not self.feed:
            return
        try:
            # Use feed's live-built 1h df (includes this new bar)
            new_htf = self.feed.df_1h
            if not new_htf.empty:
                self.htf_df = new_htf
                # Rebuild 4h from the freshest 1h data
                self.macro_df = self.htf_df.resample("4h").agg(
                    {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
                ).dropna()
                self._run_analysis()
                ts = bar.get("time", "?")
                log.info(f"  [HTF] 1H bar closed → htf_df={len(self.htf_df)} bars  "
                         f"C={bar.get('close',0):.2f}")
        except Exception as e:
            log.error(f"1H bar callback error: {e}")

    def _on_live_bar_4h(self, bar: dict):
        """
        Called when a 4-hour bar completes.
        Updates macro_df and re-analyses for fresh macro trend alignment.
        """
        if not bar or not self.feed:
            return
        try:
            new_4h = self.feed.df_4h
            if not new_4h.empty:
                self.macro_df = new_4h
                self._run_analysis()
                log.info(f"  [MACRO] 4H bar closed → macro_df={len(self.macro_df)} bars  "
                         f"C={bar.get('close',0):.2f}")
        except Exception as e:
            log.error(f"4H bar callback error: {e}")

    def _dashboard_loop(self, refresh: float = 2.0):
        """Main Bloomberg terminal loop — updates every `refresh` seconds."""
        YF_REFRESH_INTERVAL = 300

        try:
            with Live(
                self.terminal.render(),
                console=console,
                refresh_per_second=1 / refresh,
                screen=True,
            ) as live:
                while self.running:
                    # Process IB events
                    if self.ib_client and self.ib_client.is_connected():
                        self.ib_client.sleep(refresh)
                    else:
                        time.sleep(refresh)

                    # ── Gather live data ──────────────────────────────────
                    bid, ask = 0.0, 0.0
                    dom_raw  = {}
                    flow     = {}
                    forming  = {}

                    if self.feed:
                        bid  = self.feed.bid
                        ask  = self.feed.ask
                        dom_raw  = self.feed.get_dom_snapshot()
                        flow     = self.feed.get_flow_state()
                        forming  = self.feed.forming_5m

                        # Update DOM heatmap snapshot
                        if dom_raw:
                            self.manip.scan_dom(dom_raw, self.feed.mid or self._current_price())
                    elif self.ib_client and self.ib_client.is_connected():
                        # Fallback: old IB DOM snapshot
                        dom_raw = self.ib_client.get_dom_snapshot()

                    # ── Manipulation scan (on analyzed df) ────────────────
                    if not self.analyzed_df.empty:
                        self.manip.scan_bars(self.analyzed_df)

                    walls  = self.manip.get_walls(dom_raw)
                    alerts = self.manip.recent_alerts(8)

                    # ── Auto-trade tick ───────────────────────────────────
                    pos   = {}
                    stats = {}
                    if self.trade_mgr.enabled or (self.trade_mgr.active and self.trade_mgr.active.status != "CLOSED"):
                        price = bid or self._current_price()
                        if price:
                            # Resolve live ATR for trailing stop
                            atr_live = 0.0
                            if not self.analyzed_df.empty and "atr" in self.analyzed_df.columns:
                                try:
                                    atr_live = float(self.analyzed_df["atr"].iloc[-1])
                                except Exception:
                                    pass
                            self.trade_mgr.tick(price, atr=atr_live)
                        pos   = self.trade_mgr.get_position_info()
                        stats = self.trade_mgr.get_stats()

                    # ── Resolve current session ───────────────────────────
                    cur_price = bid or self._current_price() or 0.0
                    try:
                        sess_state = get_current_session_state(cur_price)
                        session_str = sess_state.session_name
                    except Exception:
                        session_str = "—"

                    # ── Update Bloomberg terminal ─────────────────────────
                    self.terminal.update(
                        df       = self.analyzed_df if not self.analyzed_df.empty else self.primary_df,
                        dom      = dom_raw,
                        flow     = flow,
                        alerts   = alerts,
                        walls    = walls,
                        position = pos,
                        trade_stats = stats,
                        forming  = forming,
                        bid      = bid,
                        ask      = ask,
                    )

                    # ── Push live data to web chart (session + HTF) ───────
                    if not self.analyzed_df.empty:
                        from ui.chart_web import push_chart_data
                        import math as _math
                        atr_val = 0.0
                        if "atr" in self.analyzed_df.columns:
                            a = self.analyzed_df["atr"].iloc[-1]
                            try:
                                v = float(a)
                                if not _math.isnan(v): atr_val = v
                            except Exception:
                                pass
                        pos_info = pos or {}

                        # Equity curve + signal stats from SQLite
                        try:
                            eq_curve = self.signal_store.equity_curve(50)
                            sig_stats = self.signal_store.summary_stats()
                        except Exception:
                            eq_curve, sig_stats = [], {}

                        # News filter status
                        try:
                            news_blocked, news_reason = self.news_filter.is_blocked()
                            next_news = self.news_filter.next_event() or ""
                        except Exception:
                            news_blocked, news_reason, next_news = False, "", ""

                        # Watchdog health
                        wd_health = self.watchdog.health_summary() if self.watchdog else {}

                        push_chart_data(
                            df           = self.analyzed_df,
                            forming_bar  = forming or None,
                            bid          = bid   or None,
                            ask          = ask   or None,
                            daily_levels = self._daily_lvl_dict or None,
                            trade        = {
                                "sl":        pos_info.get("sl"),
                                "tp1":       pos_info.get("tp1"),
                                "tp2":       pos_info.get("tp2"),
                                "entry":     pos_info.get("entry"),
                                "direction": pos_info.get("direction"),
                                "be_done":   pos_info.get("be_done", False),
                                "tp1_hit":   pos_info.get("tp1_hit", False),
                            },
                            atr          = atr_val,
                            regime       = str(self.analyzed_df["market_regime"].iloc[-1])
                                           if "market_regime" in self.analyzed_df.columns else "TRANSITION",
                            session      = session_str,
                            extra = {
                                "equity_curve":  eq_curve,
                                "sig_stats":     sig_stats,
                                "news_blocked":  news_blocked,
                                "news_reason":   news_reason,
                                "next_news":     next_news,
                                "feed_status":   wd_health.get("status", "OK"),
                                "feed_age_s":    wd_health.get("last_bar_age_s", 0),
                                "htf_bars":      len(self.htf_df),
                                "macro_bars":    len(self.macro_df),
                            },
                        )

                    # ── Periodic refreshes ────────────────────────────────
                    now_ts = time.time()
                    if (not self.demo and self.feed is None and
                            now_ts - self._last_yf_refresh >= YF_REFRESH_INTERVAL):
                        self._refresh_yfinance()

                    # Macro refresh (every hour, non-blocking)
                    self._refresh_macro()

                    live.update(self.terminal.render())

        except KeyboardInterrupt:
            self._shutdown()

    def _refresh_yfinance(self):
        """Re-download last 2 days from yfinance to get new bars."""
        try:
            new_primary = self.ib_client.fetch_historical_yfinance(
                bar_size="5 mins", days=2
            )
            if not new_primary.empty:
                # Merge: keep existing bars, append new ones
                combined = pd.concat([self.primary_df, new_primary])
                combined = combined[~combined.index.duplicated(keep="last")]
                combined = combined.sort_index().iloc[-600:]
                self.primary_df = combined
                self._run_analysis()
            self._last_yf_refresh = time.time()
        except Exception as e:
            log.debug(f"yfinance refresh error: {e}")

    def _current_price(self) -> float:
        """Get best available current price."""
        if self.ib_client and self.ib_client.ticker:
            t = self.ib_client.ticker
            mid = (t.bid + t.ask) / 2 if t.bid and t.ask else None
            if mid:
                return mid
        if not self.analyzed_df.empty:
            return float(self.analyzed_df["close"].iloc[-1])
        return 0.0

    def _shutdown_handler(self, signum, frame):
        """Handle Ctrl+C."""
        self._shutdown()

    def _shutdown(self):
        """Graceful shutdown."""
        self.running = False
        log.info("\n[yellow]Shutting down...[/yellow]")
        if self.feed:
            self.feed.stop()
        if self.ib_client:
            self.ib_client.disconnect()
        log.info("[green]✓ Goodbye![/green]")
        sys.exit(0)


# ═══════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    cfg = build_config(args)

    # Safety check for live trading
    if args.live and not args.readonly:
        console.print("[bold red]  LIVE TRADING MODE WITH ORDERS ENABLED[/bold red]")
        console.print("[red]This will place REAL orders on your IB account.[/red]")
        confirm = input("Type 'CONFIRM' to proceed: ")
        if confirm != "CONFIRM":
            console.print("[yellow]Aborted.[/yellow]")
            return

    terminal = GoldTerminal(
        cfg,
        demo=args.demo,
        auto=args.auto,
        yf_ticker=args.yf_ticker,
    )
    terminal.start()


if __name__ == "__main__":
    main()
