"""
GoldTerminalUI — professional Bloomberg-style TUI orchestrator.
════════════════════════════════════════════════════════════════════════════════

Layout (≥160×45 recommended, gracefully degrades to 80×24):

  ┌─ HEADER: price · change · bid/ask · session · connection ─────────────────┐
  ├─ CHART (full-width candlestick + EMAs + VWAP + signals) ──────────────────┤
  ├─ SIGNALS ──────────────┬─ VOL PROFILE / BOOKMAP ──┬─ MACRO · CONTEXT ────┤
  ├─ KEY ZONES · FIB ──────┼─ ORDER FLOW · MANIP ─────┼─ QUANT · SCORE ──────┤
  ├─ POSITION / STATS ─────────────────────────────────────────────────────────┤
  └─ STATUS BAR ────────────────────────────────────────────────────────────────┘

Refresh model:
  • Header:  every tick   (sub-second, never cached)
  • Chart:   every tick   (fast path ≈99% of ticks, base rebuild every ~5 min)
  • Signals: on new signal
  • Bookmap: on DOM/VP change
  • Macro:   ~60s cadence
  • Zones:   on price ± 2 pts or daily levels change
  • Flow:    on delta/imbalance change
  • Quant:   on score change
  • Position:on position/price change
  • Status:  every tick (compact — cheap)
"""
from __future__ import annotations

import logging
import shutil
import sys

from rich.layout import Layout
from rich.panel import Panel

from config import Config
from ui.chart_web import render_chart   # web chart — drop-in, no lag
from ui.state import TerminalState
from ui.panels import (
    HeaderPanel, SignalsPanel, BookmapPanel, MacroPanel,
    ZonesFibPanel, FlowManipPanel, QuantGatesPanel,
    PositionPanel, StatusPanel,
)

log = logging.getLogger("gold_terminal")

# ── ANSI mouse disable (prevents scroll garbage in Live context) ──────────────
_MOUSE_OFF = "\033[?1000l\033[?1002l\033[?1003l\033[?1006l\033[?1015l"
_MOUSE_ON  = "\033[?1000h"


def disable_mouse():
    try:
        sys.stdout.write(_MOUSE_OFF)
        sys.stdout.flush()
    except Exception:
        pass


def enable_mouse():
    try:
        sys.stdout.write(_MOUSE_ON)
        sys.stdout.flush()
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────────────────────
class GoldTerminalUI:
    """
    Main terminal UI class.

    Usage:
        ui = GoldTerminalUI(cfg)
        # update state fields directly:
        ui.state.bid = 3250.10
        ui.state.ask = 3250.30
        # or via the helper:
        ui.update(df=my_df, forming=live_bar, bid=3250.10)
        # render in Rich Live loop:
        layout = ui.render()
    """

    def __init__(self, cfg: Config):
        self.cfg   = cfg
        self.state = TerminalState(cfg=cfg)

        # One instance per panel — each carries its own cache
        self._header    = HeaderPanel()
        self._signals   = SignalsPanel()
        self._bookmap   = BookmapPanel()
        self._macro     = MacroPanel()
        self._zones_fib = ZonesFibPanel()
        self._flow      = FlowManipPanel()
        self._quant     = QuantGatesPanel()
        self._position  = PositionPanel()
        self._status    = StatusPanel()

    # ── Public update API (mirrors old BloombergTerminal.update()) ────────────

    def update(
        self, *,
        df=None, dom=None, flow=None, alerts=None,
        walls=None, position=None, trade_stats=None,
        forming=None, account=None,
        bid=None, ask=None,
        macro=None, daily_levels=None,
        volume_profile=None,
    ):
        s = self.state
        if df            is not None and not df.empty: s.df            = df
        if dom           is not None: s.dom_raw        = dom
        if flow          is not None: s.flow_state     = flow
        if alerts        is not None: s.manip_alerts   = alerts
        if walls         is not None: s.dom_walls      = walls
        if position      is not None: s.position       = position
        if trade_stats   is not None: s.trade_stats    = trade_stats
        if forming       is not None: s.forming_bar    = forming
        if account       is not None: s.account        = account
        if bid           is not None: s.bid            = bid
        if ask           is not None: s.ask            = ask
        if bid and ask:               s.spread         = ask - bid
        if macro         is not None: s.macro          = macro
        if daily_levels  is not None: s.daily_levels   = daily_levels
        if volume_profile is not None: s.volume_profile = volume_profile

    def add_signal(self, sig):
        self.state.signals_log.append(sig)
        if len(self.state.signals_log) > 50:
            self.state.signals_log = self.state.signals_log[-50:]

    @property
    def connected(self) -> bool:
        return self.state.connected

    @connected.setter
    def connected(self, v: bool):
        self.state.connected = v

    @property
    def dom_available(self) -> bool:
        return self.state.dom_available

    @dom_available.setter
    def dom_available(self, v: bool):
        self.state.dom_available = v

    @property
    def auto_mode(self) -> bool:
        return self.state.auto_mode

    @auto_mode.setter
    def auto_mode(self, v: bool):
        self.state.auto_mode = v

    # ── Main render ───────────────────────────────────────────────────────────

    def render(self) -> Layout:
        s     = self.state
        pos   = s.position
        tw, th = shutil.get_terminal_size(fallback=(180, 46))
        chart_h = max(20, int(th * 0.46))

        chart = render_chart(
            s.df,
            n_bars      = min(tw - 12, max(70, tw // 2)),
            sl          = pos.get("sl"),
            tp1         = pos.get("tp1"),
            tp2         = pos.get("tp2"),
            entry       = pos.get("entry"),
            direction   = pos.get("direction"),
            width       = tw - 4,
            height      = chart_h - 2,
            forming_bar = s.forming_bar or None,
            bid         = s.bid   or None,
            ask         = s.ask   or None,
            daily_levels = s.daily_levels or None,
            volume_profile = s.volume_profile or None,
        )

        root = Layout()
        root.split_column(
            Layout(name="header",   size=3),
            Layout(name="chart",    size=chart_h),
            Layout(name="body"),
            Layout(name="position", size=3),
            Layout(name="status",   size=2),
        )

        root["header"].update(self._header.render(s))
        root["chart"].update(chart)

        root["body"].split_column(
            Layout(name="body_top",    ratio=6),
            Layout(name="body_bottom", ratio=4),
        )
        root["body"]["body_top"].split_row(
            Layout(name="signals",  ratio=37),
            Layout(name="bookmap",  ratio=37),
            Layout(name="macro",    ratio=26),
        )
        root["body"]["body_bottom"].split_row(
            Layout(name="zones_fib",   ratio=37),
            Layout(name="flow_manip",  ratio=37),
            Layout(name="quant_gates", ratio=26),
        )

        root["body"]["body_top"]["signals"].update(self._signals.render(s))
        root["body"]["body_top"]["bookmap"].update(self._bookmap.render(s))
        root["body"]["body_top"]["macro"].update(self._macro.render(s))

        root["body"]["body_bottom"]["zones_fib"].update(self._zones_fib.render(s))
        root["body"]["body_bottom"]["flow_manip"].update(self._flow.render(s))
        root["body"]["body_bottom"]["quant_gates"].update(self._quant.render(s))

        root["position"].update(self._position.render(s))
        root["status"].update(self._status.render(s))

        return root

    # ── Startup banner ────────────────────────────────────────────────────────

    def print_startup(self):
        from rich.console import Console
        from rich.panel import Panel
        from rich.text import Text
        from ui.palette import GOLD, GREEN, DIM, BG

        c = Console()
        t = Text()
        t.append("◈ GOLD ELITE TERMINAL\n", style=f"bold {GOLD}")
        t.append(f"  IB Gateway  {self.cfg.ib.host}:{self.cfg.ib.port}\n", style=DIM)
        t.append(f"  Mode        {'LIVE' if not self.cfg.ib.readonly else 'READ-ONLY'}\n",
                 style=GREEN if not self.cfg.ib.readonly else DIM)
        t.append(f"  Auto        {'ENABLED' if self.state.auto_mode else 'MANUAL'}\n",
                 style=GREEN if self.state.auto_mode else DIM)
        c.print(Panel(t, border_style=GOLD, style=BG))


# ── Backward-compatibility alias ──────────────────────────────────────────────
BloombergTerminal = GoldTerminalUI
