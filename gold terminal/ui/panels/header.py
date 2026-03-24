"""Header panel — price, change, bid/ask, session, connection status."""
from __future__ import annotations

from datetime import datetime, timezone

from rich.panel import Panel
from rich.text import Text

from ui.palette import (GOLD, GREEN, RED, DIM, BG, WHITE)
from ui.panels.base import CachedPanel
from modules.session_intel import get_current_session_state
from ui.chart import sparkline


class HeaderPanel(CachedPanel):
    """Updates on every price tick — no cache (size=1 row)."""

    def _extract(self, state) -> tuple:
        return (
            round(state.price_now(), 2),
            round(state.bid, 2),
            round(state.ask, 2),
            state.connected,
            state.dom_available,
            state.auto_mode,
            # Sparkline depends on last 30 closes
            tuple(state.df["close"].tail(30).values) if not state.df.empty else (),
            state.last("ema_fast", 0),
            state.last("ema_mid", 0),
            state.last("ema_slow", 0),
        )

    def _build(self, state) -> Panel:
        price = state.price_now()
        prev  = state.last_n("close", 2)
        chg   = price - prev if prev else 0.0
        chg_p = (chg / prev * 100) if prev else 0.0
        chg_c = GREEN if chg >= 0 else RED
        chg_a = "▲" if chg >= 0 else "▼"

        ema_f = state.last("ema_fast", 0)
        ema_m = state.last("ema_mid",  0)
        ema_s = state.last("ema_slow", 0)
        if ema_f and ema_m and ema_s:
            if   ema_f > ema_m > ema_s: trend = f"[{GREEN}]▲▲▲ BULL[/{GREEN}]"
            elif ema_f < ema_m < ema_s: trend = f"[{RED}]▼▼▼ BEAR[/{RED}]"
            else:                        trend = f"[{DIM}]─── MIXED[/{DIM}]"
        else:
            trend = f"[{DIM}]─── ──[/{DIM}]"

        bid_s = (
            f"[{DIM}]Bid [/{DIM}][{GREEN}]{state.bid:,.2f}[/{GREEN}]"
            f"[{DIM}] Ask [/{DIM}][{RED}]{state.ask:,.2f}[/{RED}]"
            f"[{DIM}] ±{state.spread:.2f}[/{DIM}]  "
        ) if state.bid else ""

        spark = (
            f"[{DIM}]" + sparkline(state.df["close"], 30) + f"[/{DIM}]  "
            if not state.df.empty and len(state.df) >= 10 else ""
        )

        ss    = get_current_session_state(price, state.cfg.gold.round_proximity)
        sess_c = GOLD if ss.in_kill_zone else DIM
        sess_s = f"[{sess_c}]{ss.session_name}[/{sess_c}]"

        status = (f"[bold {GREEN}]● LIVE[/bold {GREEN}]" if state.connected
                  else f"[{RED}]● DISC[/{RED}]")
        dom_s  = (f"[{GREEN}]L2[/{GREEN}]" if state.dom_available
                  else f"[{DIM}]BAR[/{DIM}]")
        auto_s = (f"[bold {GREEN}]▶ AUTO[/bold {GREEN}]" if state.auto_mode
                  else f"[{DIM}]MANUAL[/{DIM}]")

        now = datetime.now(timezone.utc).strftime("%H:%M:%S")

        t = Text()
        t.append(" GOLD ELITE │ ", style=f"bold {GOLD}")
        t.append("XAUUSD  ", style=f"bold {WHITE}")
        t.append(f"{price:,.2f}  ", style=f"bold {GOLD}")
        t.append(f"{chg_a}{abs(chg):.2f}  ", style=chg_c)
        t.append(f"({chg_p:+.2f}%)  ", style=chg_c)
        if bid_s:
            t.append_text(Text.from_markup(bid_s))
        t.append_text(Text.from_markup(spark))
        t.append_text(Text.from_markup(f"{trend}  "))
        t.append_text(Text.from_markup(f"{sess_s}  "))
        t.append(f"UTC {now}  │  ", style=DIM)
        t.append_text(Text.from_markup(f"{status}  {dom_s}  {auto_s}"))

        return Panel(t, style=BG, padding=(0, 1))
