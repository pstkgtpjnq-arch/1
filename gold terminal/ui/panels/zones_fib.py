"""Key Zones + Fibonacci panel — closest price levels to current price."""
from __future__ import annotations

from rich.panel import Panel
from rich.table import Table

from ui.palette import GOLD, GREEN, RED, DIM, ALERT, BLUE, CYAN, TEAL, ORANGE, BG
from ui.panels.base import CachedPanel, nan_safe, price_fmt


class ZonesFibPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        return (
            round(state.price_now(), 1),
            state.last("last_swing_high", 0),
            state.last("last_swing_low",  0),
            state.last("ema_slow",  0),
            state.last("ema_mid",   0),
            state.last("vwap",      0),
            state.last("bb_upper",  0),
            state.last("bb_lower",  0),
            tuple(state.daily_levels.items()),
        )

    def _build(self, state) -> Panel:
        price = state.price_now()

        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("Label", width=8,  style=DIM)
        t.add_column("Price", width=10, justify="right")
        t.add_column("Dist",  width=7,  justify="right")
        t.add_column("",      width=4)

        def _row(label: str, lv: float, lc: str, note: str = ""):
            if not lv or lv <= 0:
                return
            dist     = lv - price
            dist_c   = GREEN if dist > 0 else RED
            dist_str = f"[{dist_c}]{dist:+.1f}[/{dist_c}]"
            t.add_row(f"[{lc}]{label}[/{lc}]", price_fmt(lv, lc), dist_str,
                      f"[{DIM}]{note}[/{DIM}]" if note else "")

        if price:
            t.add_row(f"[{DIM}]────────[/{DIM}]",
                      f"[bold {GOLD}]{price:,.2f}[/bold {GOLD}]",
                      f"[{DIM}]PRICE[/{DIM}]", "")

        sh     = nan_safe(state.last("last_swing_high"))
        sl_v   = nan_safe(state.last("last_swing_low"))
        pdh    = nan_safe(state.daily_levels.get("prev_day_high", 0))
        pdl    = nan_safe(state.daily_levels.get("prev_day_low",  0))
        w_o    = nan_safe(state.daily_levels.get("weekly_open",   0))
        d_o    = nan_safe(state.daily_levels.get("daily_open",    0))
        bbu    = nan_safe(state.last("bb_upper"))
        bbl    = nan_safe(state.last("bb_lower"))
        e50    = nan_safe(state.last("ema_slow"))
        e21    = nan_safe(state.last("ema_mid"))
        vwap_v = nan_safe(state.last("vwap"))

        levels = []
        if sh:     levels.append(("SwgH",  sh,    RED,    "R"))
        if pdh:    levels.append(("PDH",   pdh,   RED,    "R"))
        if bbu:    levels.append(("BB↑",   bbu,   DIM,    ""))
        if w_o:    levels.append(("Wk.O",  w_o,   ALERT,  ""))
        if d_o:    levels.append(("Day.O", d_o,   ALERT,  ""))
        if e50:    levels.append(("EMA50", e50,   ORANGE, ""))
        if e21:    levels.append(("EMA21", e21,   GOLD,   ""))
        if vwap_v: levels.append(("VWAP",  vwap_v,CYAN,   ""))

        # Auto fibonacci from latest swing high/low
        if sh and sl_v and sh > sl_v:
            rng = sh - sl_v
            for lbl, ratio in (("Fib78.6", 0.786), ("Fib61.8", 0.618),
                                ("Fib 50 ", 0.500), ("Fib38.2", 0.382)):
                levels.append((lbl, sh - rng * ratio, TEAL, "F"))

        if sl_v:   levels.append(("SwgL", sl_v, GREEN, "S"))
        if pdl:    levels.append(("PDL",  pdl,  GREEN, "S"))
        if bbl:    levels.append(("BB↓",  bbl,  DIM,   ""))

        if levels:
            levels.sort(key=lambda x: abs(x[1] - price))
            for lbl, lv, lc, note in levels[:9]:
                _row(lbl, lv, lc, note)

        if t.row_count == 0:
            t.add_row(f"[{DIM}]Warming up...[/{DIM}]", "", "", "")

        return Panel(t,
                     title=f"[bold {BLUE}]KEY ZONES  ·  FIBONACCI[/bold {BLUE}]",
                     style=BG, border_style=BLUE)
