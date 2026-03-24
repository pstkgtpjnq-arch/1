"""Signals panel — last N trade signals with grade, score, levels."""
from __future__ import annotations
import math

from rich.panel import Panel
from rich.table import Table

from ui.palette import GREEN, RED, CYAN, GOLD, DIM, WHITE, BLUE, ORANGE, BG
from ui.panels.base import CachedPanel


def _safe_f(v, default=0.0) -> float:
    try:
        f = float(v)
        return default if math.isnan(f) else f
    except Exception:
        return default


class SignalsPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        return (
            len(state.signals_log),
            id(state.signals_log[-1]) if state.signals_log else 0,
            state.auto_mode,
        )

    def _build(self, state) -> Panel:
        t = Table(expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("Time",  style=DIM,  width=5)
        t.add_column("D",     width=2)
        t.add_column("Grade", width=10)
        t.add_column("Sc",    justify="right", width=4)
        t.add_column("Entry", justify="right", width=8)
        t.add_column("SL",    justify="right", width=7)
        t.add_column("TP1",   justify="right", width=7)
        t.add_column("RR",    justify="right", width=5)
        t.add_column("Lots",  justify="right", width=5)

        for sig in reversed(state.signals_log[-8:]):
            ts    = sig.timestamp.strftime("%H:%M") if hasattr(sig.timestamp, "strftime") else "--:--"
            is_l  = sig.direction == "LONG"
            dc    = GREEN if is_l else RED
            arr   = "▲" if is_l else "▼"
            sl_v  = _safe_f(getattr(sig, "sl",  None))
            tp1_v = _safe_f(getattr(sig, "tp1", None))
            rr1   = _safe_f(getattr(sig, "rr1", None))
            lots  = _safe_f(getattr(sig, "lot_size", None))
            score = getattr(sig, "total_score", 0) or 0
            qual  = getattr(sig, "quality", "")

            # Grade badge
            if "A+" in qual:   qc, ql = GREEN,  "[A+]SNIPER"
            elif "A" in qual:  qc, ql = CYAN,   "[A ]STRONG"
            elif "B" in qual:  qc, ql = GOLD,   "[B ]VALID "
            else:              qc, ql = DIM,    "[C ]WEAK  "

            # RR color
            rr_s = (f"[bold {GREEN}]{rr1:.1f}R[/bold {GREEN}]" if rr1 >= 2.0
                    else f"[{GOLD}]{rr1:.1f}R[/{GOLD}]"         if rr1 >= 1.5
                    else f"[{RED}]{rr1:.1f}R[/{RED}]"           if rr1 > 0
                    else f"[{DIM}]—[/{DIM}]")

            lots_s = (f"[{WHITE}]{lots:.2f}[/{WHITE}]" if lots > 0
                      else f"[{DIM}]—[/{DIM}]")

            t.add_row(
                ts,
                f"[bold {dc}]{arr}[/bold {dc}]",
                f"[{qc}]{ql}[/{qc}]",
                f"[bold {WHITE}]{score}[/bold {WHITE}]",
                f"[{GOLD}]{sig.price:,.1f}[/{GOLD}]",
                f"[{RED}]{sl_v:,.1f}[/{RED}]"      if sl_v  else f"[{DIM}]—[/{DIM}]",
                f"[{GREEN}]{tp1_v:,.1f}[/{GREEN}]"  if tp1_v else f"[{DIM}]—[/{DIM}]",
                rr_s,
                lots_s,
            )

        if not state.signals_log:
            t.add_row(f"[{DIM}]Scanning for setup...[/{DIM}]", "", "", "", "", "", "", "", "")

        n_long  = sum(1 for s in state.signals_log if s.direction == "LONG")
        n_short = sum(1 for s in state.signals_log if s.direction == "SHORT")
        auto_badge = (f"  [bold {ORANGE}]▶AUTO[/bold {ORANGE}]"
                      if getattr(state, "auto_mode", False) else "")
        title = (
            f"[bold {BLUE}]SIGNALS[/bold {BLUE}]"
            f"  [{GREEN}]▲{n_long}[/{GREEN}]"
            f"  [{RED}]▼{n_short}[/{RED}]"
            f"  [{DIM}]{len(state.signals_log)} total[/{DIM}]"
            + auto_badge
        )
        return Panel(t, title=title, style=BG, border_style=BLUE)
