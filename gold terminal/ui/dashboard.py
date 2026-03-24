"""
Terminal Dashboard — Rich-based real-time display for Gold Elite V6.1.

Layout:
  ┌ header ─────────────────────────────────────────────────────────┐
  │ Chart (full width, 26 rows)                                      │
  ├ left ──────────────┬ center ──────────────┬ right ──────────────┤
  │ Gates              │ Scores (visual bars) │ Gold / Session       │
  │ Modules            │ Market indicators    │ DOM Ladder           │
  │ Filters            │ Signals log          │ Position / Risk      │
  └ footer ─────────────────────────────────────────────────────────┘
"""
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rich.console import Console
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config import Config
from modules.session_intel import get_current_session_state
from ui.chart import render_chart, sparkline

log = logging.getLogger("gold_terminal")
console = Console()

# Unicode helpers
_BLOCKS = "▏▎▍▌▋▊▉█"


def _bar(value: float, max_val: float, width: int = 12, color: str = "green") -> str:
    """Return a Unicode progress bar string."""
    ratio = min(max(value / max_val, 0.0), 1.0)
    filled = int(ratio * width)
    partial = int((ratio * width - filled) * 8)
    bar_str = "█" * filled
    if partial and filled < width:
        bar_str += _BLOCKS[partial - 1]
    bar_str = bar_str.ljust(width, "░")
    return f"[{color}]{bar_str}[/{color}]"


def _dom_bar(size: float, max_size: float, width: int = 10, color: str = "green") -> str:
    """Proportional size bar for DOM ladder."""
    if max_size <= 0:
        return "░" * width
    ratio = min(size / max_size, 1.0)
    filled = max(1, int(ratio * width))
    return f"[{color}]{'█' * filled}{'░' * (width - filled)}[/{color}]"


# ─────────────────────────────────────────────────────────────────────────────

class Dashboard:
    """Real-time terminal dashboard for Gold Elite V6.1."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.df: pd.DataFrame = pd.DataFrame()
        self.dom_data: dict = {}
        self.account_data: dict = {}
        self.margin_data: dict = {}
        self.signals_log: list = []
        self.position_info: dict = {}
        self.trade_stats: dict = {}
        self.live_bar: dict = {}        # Current forming bar from IB
        self.connected: bool = False
        self.dom_available: bool = False
        self.auto_mode: bool = False

    def update(self, df: pd.DataFrame = None, dom: dict = None,
               account: dict = None, margin: dict = None,
               position: dict = None, trade_stats: dict = None,
               live_bar: dict = None):
        if df is not None and not df.empty:
            self.df = df
        if dom is not None:
            self.dom_data = dom
        if account is not None:
            self.account_data = account
        if margin is not None:
            self.margin_data = margin
        if position is not None:
            self.position_info = position
        if trade_stats is not None:
            self.trade_stats = trade_stats
        if live_bar is not None:
            self.live_bar = live_bar

    def add_signal(self, signal):
        self.signals_log.append(signal)
        if len(self.signals_log) > 30:
            self.signals_log = self.signals_log[-30:]

    # ─────────────────────────────────────────────────────────
    # MAIN RENDER
    # ─────────────────────────────────────────────────────────

    def render(self) -> Layout:
        pos = self.position_info
        sl    = pos.get("sl")
        tp1   = pos.get("tp1")
        tp2   = pos.get("tp2")
        entry = pos.get("entry")
        dirn  = pos.get("direction")

        chart_panel = render_chart(
            self.df,
            n_bars=100,
            sl=sl, tp1=tp1, tp2=tp2, entry=entry,
            direction=dirn,
        )

        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="chart",  size=27),
            Layout(name="body"),
            Layout(name="footer", size=4),
        )

        layout["header"].update(self._header_panel())
        layout["chart"].update(chart_panel)

        layout["body"].split_row(
            Layout(name="left",   ratio=1),
            Layout(name="center", ratio=2),
            Layout(name="right",  ratio=1),
        )

        layout["left"].split_column(
            Layout(self._gates_panel(),   name="gates"),
            Layout(self._modules_panel(), name="modules"),
            Layout(self._filters_panel(), name="filters"),
        )

        layout["center"].split_column(
            Layout(self._scores_panel(),  name="scores"),
            Layout(self._market_panel(),  name="market"),
            Layout(self._signals_panel(), name="signals"),
        )

        layout["right"].split_column(
            Layout(self._gold_panel(),     name="gold"),
            Layout(self._dom_panel(),      name="dom"),
            Layout(self._position_panel(), name="position"),
        )

        layout["footer"].update(self._footer_panel())
        return layout

    # ─────────────────────────────────────────────────────────
    # PANELS
    # ─────────────────────────────────────────────────────────

    def _header_panel(self) -> Panel:
        now   = datetime.now(timezone.utc).strftime("%Y-%m-%d  %H:%M:%S UTC")
        price = self._last("close")
        prev  = self._last_n("close", 2)
        chg   = (price - prev) if price and prev else 0
        chg_c = "green" if chg >= 0 else "red"
        chg_a = "▲" if chg >= 0 else "▼"
        price_str = f"[bold]{price:,.2f}[/bold] [{chg_c}]{chg_a}{abs(chg):.2f}[/{chg_c}]" if price else "---"

        status = "[green]● LIVE[/green]" if self.connected else "[red]● DISCONNECTED[/red]"
        dom_str = "[green]DOM-L2[/green]" if self.dom_available else "[yellow]TICK[/yellow]"
        auto_str = "[bold green]⚡AUTO[/bold green]" if self.auto_mode else "[dim]MANUAL[/dim]"

        # Sparkline last 30 closes
        spark = ""
        if not self.df.empty and len(self.df) >= 10:
            spark = "[dim]" + sparkline(self.df["close"], 30) + "[/dim]"

        header = Text.assemble(
            ("🏆 GOLD ELITE V6.1  ", "bold yellow"),
            ("│ ", "dim"),
            Text.from_markup(f"XAUUSD  {price_str}  {spark}"),
            ("  │  ", "dim"),
            (now, "dim"),
            ("  │  ", "dim"),
            Text.from_markup(f"{status}  {dom_str}  {auto_str}"),
        )
        return Panel(header, style="on grey7")

    def _gates_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("Metric", style="dim", width=14)
        t.add_column("Status")

        g1b  = self._last("gate1_bull",  False)
        g1be = self._last("gate1_bear",  False)
        g2b  = self._last("gate2_bull",  False)
        g2be = self._last("gate2_bear",  False)

        def gate_str(bull, bear):
            s = ""
            if bull: s += "[green]🟢 BULL[/green] "
            if bear: s += "[red]🔴 BEAR[/red] "
            return s or "[dim]⚪ NONE[/dim]"

        t.add_row("Gate 1 Struct",  gate_str(g1b, g1be))
        t.add_row("Gate 2 Confirm", gate_str(g2b, g2be))
        both_bull = g1b and g2b
        both_bear = g1be and g2be
        if both_bull:
            t.add_row("", "[bold green]✦ LONG SIGNAL[/bold green]")
        elif both_bear:
            t.add_row("", "[bold red]✦ SHORT SIGNAL[/bold red]")
        else:
            t.add_row("", "[dim]— waiting —[/dim]")

        return Panel(t, title="🚦 [bold]GATES[/bold]", border_style="cyan")

    def _modules_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("", style="dim", width=5)
        t.add_column("")

        mb  = self._last("active_module_bull", "")
        mbe = self._last("active_module_bear", "")
        mbs = self._last("module_bull_score", 0) or 0
        mes = self._last("module_bear_score", 0) or 0

        t.add_row("↑", f"[green]{mb}[/green] [dim]({mbs})[/dim]" if mb else "[dim]None[/dim]")
        t.add_row("↓", f"[red]{mbe}[/red] [dim]({mes})[/dim]"   if mbe else "[dim]None[/dim]")

        return Panel(t, title="🎯 [bold]MODULES[/bold]", border_style="cyan")

    def _filters_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("Filter", style="dim", width=10)
        t.add_column("Status")

        regime   = self._last("market_regime", "?")
        is_chop  = regime == "CHOPPY"
        is_low   = self._last("is_low_vol", False)
        in_kz    = self._last("in_kill_zone", False)
        cooldown = self._last("vol_dry", False)

        t.add_row("Regime",    f"[green]{regime}[/green]" if regime == "TRENDING"
                               else f"[red]{regime}[/red]" if is_chop
                               else f"[yellow]{regime}[/yellow]")
        t.add_row("Chop",      "[red]⛔ BLOCK[/red]"        if is_chop  else "[green]✅[/green]")
        t.add_row("Low Vol",   "[red]⛔ BLOCK[/red]"        if is_low   else "[green]✅[/green]")
        t.add_row("Kill Zone", "[green]✅ ACTIVE[/green]"   if in_kz    else "[dim]⚪ OUT[/dim]")
        t.add_row("Vol Dry",   "[yellow]⚠ DRY[/yellow]"    if cooldown  else "[green]✅[/green]")

        return Panel(t, title="🛡️ [bold]FILTERS[/bold]", border_style="red")

    def _scores_panel(self) -> Panel:
        t = Table(expand=True, box=None, padding=(0, 1))
        t.add_column("Side",    style="bold", width=6)
        t.add_column("Struct",  justify="right", width=5)
        t.add_column("Confirm", justify="right", width=7)
        t.add_column("Total",   justify="right", width=5)
        t.add_column("Bar",     width=14)

        sb  = self._last("struct_bull_score",  0) or 0
        cb  = self._last("final_bull_score",   0) or 0
        tb  = self._last("total_bull",         0) or 0
        sbe = self._last("struct_bear_score",  0) or 0
        cbe = self._last("final_bear_score",   0) or 0
        tbe = self._last("total_bear",         0) or 0
        net = self._last("net_score",          0) or 0

        MAX_SCORE = 25
        t.add_row(
            "[green]BULL[/green]",
            f"[green]{sb}[/green]",
            f"[green]{cb}[/green]",
            f"[bold green]{tb}[/bold green]",
            _bar(tb, MAX_SCORE, color="green"),
        )
        t.add_row(
            "[red]BEAR[/red]",
            f"[red]{sbe}[/red]",
            f"[red]{cbe}[/red]",
            f"[bold red]{tbe}[/bold red]",
            _bar(tbe, MAX_SCORE, color="red"),
        )

        net_c = "green" if net > 0 else "red" if net < 0 else "dim"
        t.add_row("", "", "[dim]Net[/dim]",
                  f"[bold {net_c}]{net:+d}[/bold {net_c}]", "")

        return Panel(t, title="📊 [bold]SCORES[/bold]", border_style="yellow")

    def _market_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("Metric", style="dim", width=12)
        t.add_column("Value",  width=10)
        t.add_column("",       width=14)  # mini bar

        # EMA stack
        bull_s = self._last("ema_bull_stack", False)
        bear_s = self._last("ema_bear_stack", False)
        ema_str = "[green]🟢 BULL[/green]" if bull_s else "[red]🔴 BEAR[/red]" if bear_s else "[dim]⚪ MIX[/dim]"
        t.add_row("EMA Stack", ema_str, "")

        # ADX
        adx_v  = self._last("adx", 0) or 0
        strong = self._last("strong_trend", False)
        adx_c  = "green" if strong else "dim"
        t.add_row("ADX", f"[{adx_c}]{adx_v:.1f}{'💪' if strong else ''}[/{adx_c}]",
                  _bar(adx_v, 60, color="green" if strong else "yellow"))

        # RSI
        rsi_v = self._last("rsi", 50) or 50
        rsi_c = "green" if rsi_v < 35 else "red" if rsi_v > 65 else "yellow"
        t.add_row("RSI", f"[{rsi_c}]{rsi_v:.1f}[/{rsi_c}]",
                  _bar(rsi_v, 100, color=rsi_c))

        # MACD
        macd_xb  = self._last("macd_cross_bull", False)
        macd_xbe = self._last("macd_cross_bear", False)
        macd_b   = self._last("macd_bull", False)
        macd_str = ("[green]✦ CROSS ↑[/green]" if macd_xb
                    else "[red]✦ CROSS ↓[/red]" if macd_xbe
                    else "[green]▲[/green]" if macd_b else "[red]▼[/red]")
        t.add_row("MACD", macd_str, "")

        # Stoch
        sk = self._last("stoch_k", 50) or 50
        sk_c = "green" if sk < 25 else "red" if sk > 75 else "yellow"
        t.add_row("Stoch %K", f"[{sk_c}]{sk:.1f}[/{sk_c}]",
                  _bar(sk, 100, color=sk_c))

        # RVOL
        rv = self._last("rvol", 1.0) or 1.0
        vs = self._last("vol_spike", False)
        vd = self._last("vol_dry",   False)
        rv_c = "green" if vs else "blue" if vd else "yellow"
        rv_icon = "🔥" if vs else "💤" if vd else ""
        t.add_row("RVOL", f"[{rv_c}]{rv:.1f}x{rv_icon}[/{rv_c}]",
                  _bar(rv, 3.0, color=rv_c))

        # VWAP relation
        if "vwap" in self.df.columns and not self.df.empty:
            price = self._last("close") or 0
            vwap  = self._last("vwap") or 0
            if vwap > 0:
                diff = price - vwap
                diff_c = "green" if diff > 0 else "red"
                t.add_row("vs VWAP", f"[{diff_c}]{diff:+.2f}[/{diff_c}]", "")

        # BOS / CHoCH
        bos_b  = self._last("bos_bull",   False)
        bos_be = self._last("bos_bear",   False)
        ch_b   = self._last("choch_bull", False)
        ch_be  = self._last("choch_bear", False)
        struct_str = ""
        if ch_b:  struct_str += "[green]CHoCH↑[/green] "
        if ch_be: struct_str += "[red]CHoCH↓[/red] "
        if bos_b: struct_str += "[cyan]BOS↑[/cyan] "
        if bos_be:struct_str += "[magenta]BOS↓[/magenta] "
        if struct_str:
            t.add_row("Structure", struct_str, "")

        return Panel(t, title="⚡ [bold]MARKET[/bold]", border_style="magenta")

    def _signals_panel(self) -> Panel:
        t = Table(expand=True, box=None, padding=(0, 1))
        t.add_column("Time",   style="dim", width=6)
        t.add_column("Dir",    width=6)
        t.add_column("Quality",width=12)
        t.add_column("Score",  justify="right", width=5)
        t.add_column("Entry",  justify="right", width=9)
        t.add_column("SL",     justify="right", width=9)

        for sig in reversed(self.signals_log[-6:]):
            ts    = sig.timestamp.strftime("%H:%M") if hasattr(sig.timestamp, "strftime") else str(sig.timestamp)
            color = "green" if sig.direction == "LONG" else "red"
            arrow = "▲" if sig.direction == "LONG" else "▼"
            sl_v  = sig.sl if hasattr(sig, "sl") else 0
            t.add_row(
                ts,
                f"[{color}]{arrow} {sig.direction[:3]}[/{color}]",
                sig.quality,
                f"[bold]{sig.total_score}[/bold]",
                f"${sig.price:,.2f}",
                f"${sl_v:,.2f}" if sl_v else "—",
            )

        if not self.signals_log:
            t.add_row("[dim]Scanning...[/dim]", "", "", "", "", "")

        return Panel(t, title="📡 [bold]SIGNALS[/bold]", border_style="green")

    def _gold_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("", style="dim", width=11)
        t.add_column("")

        price = self._last("close", 0) or 0
        ss    = get_current_session_state(price, self.cfg.gold.round_proximity)

        kz_color = "green" if ss.in_kill_zone else "dim"
        t.add_row("Session",   f"[{kz_color}]{ss.session_name}[/{kz_color}]")
        t.add_row("Weight",    f"{ss.session_weight:.1f}x")

        bias = self._last("daily_bias", 0)
        bias_str = "[green]🟢 BULL[/green]" if bias == 1 else "[red]🔴 BEAR[/red]" if bias == -1 else "[dim]⚪[/dim]"
        t.add_row("Bias",      bias_str)

        if ss.near_round_number:
            t.add_row("Round #", f"[yellow]${ss.nearest_round:,.0f} ({ss.dist_to_round:.1f})[/yellow]")
        else:
            t.add_row("Round #", "[dim]—[/dim]")

        vol_s = self._last("vol_state", "?")
        vol_c = "red" if vol_s == "HIGH" else "blue" if vol_s == "LOW" else "yellow"
        t.add_row("Vol State", f"[{vol_c}]{vol_s}[/{vol_c}]")

        # Live forming bar
        lb = self.live_bar
        if lb:
            chg = (lb.get("close", 0) - lb.get("open", 0))
            chg_c = "green" if chg >= 0 else "red"
            t.add_row("Live Bar",
                      f"[{chg_c}]H:{lb.get('high', 0):.2f} "
                      f"L:{lb.get('low', 0):.2f} "
                      f"C:{lb.get('close', 0):.2f}[/{chg_c}]")

        return Panel(t, title="🥇 [bold]GOLD[/bold]", border_style="yellow")

    def _dom_panel(self) -> Panel:
        """Bid/Ask ladder with visual size bars."""
        dom = self.dom_data
        if not dom or not (dom.get("bids") or dom.get("asks")):
            return Panel("[dim]No DOM data[/dim]\n[dim]Requires Level II subscription[/dim]",
                         title="📊 [bold]DOM[/bold]", border_style="blue")

        bids   = dom.get("bids", [])[:5]    # top 5 levels
        asks   = dom.get("asks", [])[:5]
        src    = dom.get("source", "?")
        imb    = dom.get("imbalance", 1.0)
        spread = dom.get("spread", 0)

        # max size across both sides for scaling
        all_sizes = [s for _, s in bids + asks]
        max_sz = max(all_sizes) if all_sizes else 1

        t = Table(show_header=False, expand=True, box=None, padding=(0, 0))
        t.add_column("Bar",   width=8,  justify="right")
        t.add_column("Price", width=9,  justify="right")
        t.add_column("Size",  width=6,  justify="right")

        # ASK side (reverse order so best ask is closest to mid)
        for price_v, size_v in reversed(asks):
            t.add_row(
                _dom_bar(size_v, max_sz, 8, "red"),
                f"[red]{price_v:.2f}[/red]",
                f"[dim]{int(size_v)}[/dim]",
            )

        # Spread line
        imb_c = "green" if imb > 1.3 else "red" if imb < 0.7 else "dim"
        t.add_row(
            f"[{imb_c}]imb:{imb:.2f}[/{imb_c}]",
            f"[bold dim]╌╌╌╌╌╌╌╌[/bold dim]",
            f"[dim]±{spread:.2f}[/dim]",
        )

        # BID side
        for price_v, size_v in bids:
            t.add_row(
                _dom_bar(size_v, max_sz, 8, "green"),
                f"[green]{price_v:.2f}[/green]",
                f"[dim]{int(size_v)}[/dim]",
            )

        title = f"📊 [bold]DOM[/bold] [{src}]"
        return Panel(t, title=title, border_style="blue")

    def _position_panel(self) -> Panel:
        """Live position status with P&L, SL/TP, breakeven indicator."""
        pos = self.position_info

        if not pos or pos.get("status") == "CLOSED":
            # Show trade stats if available
            ts = self.trade_stats
            if ts and ts.get("total", 0) > 0:
                t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
                t.add_column("", style="dim")
                t.add_column("")
                t.add_row("Total",    str(ts.get("total", 0)))
                t.add_row("TP hits",  f"[green]{ts.get('tp', 0)}[/green]")
                t.add_row("SL hits",  f"[red]{ts.get('sl', 0)}[/red]")
                t.add_row("BE hits",  f"[cyan]{ts.get('be', 0)}[/cyan]")
                t.add_row("Win Rate", f"[bold]{ts.get('win_rate', 'N/A')}[/bold]")
                return Panel(t, title="📈 [bold]HISTORY[/bold]", border_style="dim")

            auto = "[bold green]⚡ AUTO ON[/bold green]" if self.auto_mode else "[dim]Manual mode[/dim]"
            return Panel(
                f"[dim]No open position[/dim]\n{auto}",
                title="💼 [bold]POSITION[/bold]", border_style="dim"
            )

        dirn   = pos.get("direction", "")
        entry  = pos.get("entry", 0)
        sl     = pos.get("sl", 0)
        tp1    = pos.get("tp1", 0)
        tp2    = pos.get("tp2", 0)
        lots   = pos.get("lots", 0)
        be     = pos.get("be_done", False)
        status = pos.get("status", "")
        qual   = pos.get("quality", "")

        current = self._last("close", entry) or entry
        pnl_pips = (current - entry) if dirn == "LONG" else (entry - current)
        pnl_c = "green" if pnl_pips >= 0 else "red"
        dir_c = "green" if dirn == "LONG" else "red"

        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("", style="dim", width=9)
        t.add_column("")

        t.add_row("Direction", f"[bold {dir_c}]{'▲' if dirn == 'LONG' else '▼'} {dirn}[/bold {dir_c}]")
        t.add_row("Quality",   qual)
        t.add_row("Lots",      f"{lots:.2f}")
        t.add_row("Entry",     f"${entry:,.2f}")
        t.add_row("Current",   f"[{pnl_c}]${current:,.2f}  ({pnl_pips:+.2f})[/{pnl_c}]")
        t.add_row("SL",        f"[red]${sl:,.2f}[/red]" + (" [cyan]BE✓[/cyan]" if be else ""))
        t.add_row("TP1",       f"[green]${tp1:,.2f}[/green]")
        t.add_row("TP2",       f"[bold green]${tp2:,.2f}[/bold green]")
        t.add_row("Status",    f"[bold]{status}[/bold]")

        border_c = "green" if dirn == "LONG" else "red"
        return Panel(t, title="💼 [bold]POSITION[/bold]", border_style=border_c)

    def _risk_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1))
        t.add_column("", style="dim")
        t.add_column("")

        bal   = self.margin_data.get("balance",       self.cfg.account.balance)
        mpl   = self.margin_data.get("margin_per_lot", 0)
        maxl  = self.margin_data.get("max_lots_80pct", 0)
        rpt   = self.margin_data.get("risk_per_trade", 0)

        t.add_row("Balance",    f"[bold]${bal:,.2f}[/bold]")
        t.add_row("Margin/Lot", f"${mpl:,.2f}")
        t.add_row("Max Lots",   f"{maxl:.2f}")
        t.add_row("Risk/Trade", f"${rpt:,.2f}")

        return Panel(t, title="💰 [bold]RISK[/bold]", border_style="green")

    def _footer_panel(self) -> Panel:
        bars    = len(self.df) if not self.df.empty else 0
        last_ts = self.df.index[-1].strftime("%H:%M:%S") if not self.df.empty else "---"
        sigs    = len(self.signals_log)
        auto    = "⚡AUTO" if self.auto_mode else "MANUAL"

        longs  = sum(1 for s in self.signals_log if s.direction == "LONG")
        shorts = sum(1 for s in self.signals_log if s.direction == "SHORT")

        footer = (
            f"📊 [bold]{bars}[/bold] bars │ "
            f"Last: [dim]{last_ts}[/dim] │ "
            f"Signals: [bold]{sigs}[/bold] "
            f"([green]▲{longs}[/green] [red]▼{shorts}[/red]) │ "
            f"Mode: [bold]{auto}[/bold] │ "
            f"[dim]Ctrl+C to exit[/dim]"
        )
        return Panel(footer, style="dim on grey7")

    # ─────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────

    def _last(self, col: str, default=None):
        if self.df.empty or col not in self.df.columns:
            return default
        val = self.df[col].iloc[-1]
        if isinstance(val, (float, np.floating)) and np.isnan(val):
            return default
        return val

    def _last_n(self, col: str, n: int = 2, default=None):
        if self.df.empty or col not in self.df.columns or len(self.df) < n:
            return default
        val = self.df[col].iloc[-n]
        if isinstance(val, (float, np.floating)) and np.isnan(val):
            return default
        return val

    def print_startup(self):
        console.print()
        console.print("═" * 72, style="bold yellow")
        console.print("  🏆  GOLD ELITE TERMINAL  V6.1  —  MULTI-LOGIC INSTITUTIONAL",
                       style="bold yellow")
        console.print("  ─" * 36, style="dim yellow")
        console.print("  📊  Data:      yfinance XAUUSD=X (historical) + IB (real-time)", style="dim")
        console.print("  💼  Execution: IB bracket orders (market + SL stop + TP2 limit)", style="dim")
        console.print("  🔒  Breakeven: auto-move SL → entry when TP1 reached",           style="dim")
        console.print("  🎯  Signals:   A+ SNIPER + A STRONG auto-executed (--auto flag)", style="dim")
        console.print("═" * 72, style="bold yellow")
        console.print()
