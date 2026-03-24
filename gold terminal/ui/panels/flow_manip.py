"""Order Flow + Manipulation panel — delta, VPIN, DOM imbalance, alerts."""
from __future__ import annotations

from rich.panel import Panel
from rich.table import Table

from ui.palette import GREEN, RED, DIM, ALERT, PURPLE, WHITE, BG
from ui.panels.base import CachedPanel, pbar, nan_safe


_MANIP_ICONS = {
    "STOP_HUNT":   "[SH]",
    "LIQ_GRAB":    "[LG]",
    "SPOOFING":    "[SP]",
    "ABSORPTION":  "[AB]",
    "TRAP":        "[TR]",
    "DELTA_DIV":   "[DD]",
    "FAKE_BO":     "[FB]",
}


class FlowManipPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        fl = state.flow_state
        return (
            fl.get("recent_delta", 0),
            fl.get("session_delta", 0),
            fl.get("pressure", ""),
            round(nan_safe(state.last("vpin"), 0.5), 3),
            round(state.dom_raw.get("imbalance", 1.0), 2),
            len(state.manip_alerts),
            id(state.manip_alerts[-1]) if state.manip_alerts else 0,
        )

    def _build(self, state) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("", width=11, style=DIM)
        t.add_column("", width=12)
        t.add_column("", width=10)

        flow     = state.flow_state
        recent   = flow.get("recent_delta",  0)
        session  = flow.get("session_delta", 0)
        pressure = flow.get("pressure", "NEUTRAL")

        press_c = GREEN if "BUY"  in pressure else RED if "SELL" in pressure else DIM
        t.add_row("Pressure",
                  f"[bold {press_c}]{pressure}[/bold {press_c}]", "")
        t.add_row("Δ Recent",
                  f"[{press_c}]{recent:+,.0f}[/{press_c}]",
                  pbar(abs(recent), 1000, 8, press_c))
        t.add_row("Δ Session",
                  f"[{WHITE}]{session:+,.0f}[/{WHITE}]", "")

        vpin_v = nan_safe(state.last("vpin"), 0.5)
        vpin_c = RED if vpin_v > 0.65 else GREEN if vpin_v < 0.35 else DIM
        vpin_l = "TOXIC" if vpin_v > 0.65 else "CLEAN" if vpin_v < 0.35 else "NEUTRAL"
        t.add_row("VPIN",
                  f"[{vpin_c}]{vpin_v:.2f}  {vpin_l}[/{vpin_c}]",
                  pbar(vpin_v, 1.0, 8, vpin_c))

        imb   = state.dom_raw.get("imbalance", 1.0) if state.dom_raw else 1.0
        imb_c = GREEN if imb > 1.3 else RED if imb < 0.7 else DIM
        t.add_row("DOM Imb.",
                  f"[{imb_c}]{imb:.2f}×[/{imb_c}]", "")

        if state.manip_alerts:
            t.add_row(f"[{DIM}]──────────[/{DIM}]",
                      f"[{DIM}]MANIPULATION[/{DIM}]", "")
            for a in reversed(state.manip_alerts[-4:]):
                ac   = GREEN if a.direction == "BULL" else RED
                conf = f"[{DIM}]{a.conf_bar}[/{DIM}]"
                kind = a.kind.replace("_", " ")[:10]
                icon = _MANIP_ICONS.get(a.kind, "[AL]")
                t.add_row(
                    f"[{ALERT}]{icon} {kind}[/{ALERT}]",
                    f"[{ac}]{a.direction}  {a.price:,.1f}[/{ac}]",
                    conf,
                )

        n_a   = len(state.manip_alerts)
        al_c  = ALERT if n_a > 0 else DIM
        title = (
            f"[bold {PURPLE}]ORDER FLOW  ·  MANIP[/bold {PURPLE}]"
            f"  [{al_c}]{n_a} ALT[/{al_c}]"
        )
        return Panel(t, title=title, style=BG, border_style=PURPLE)
