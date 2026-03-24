"""Macro context panel — DXY, VIX, rates, correlations, daily levels."""
from __future__ import annotations

from rich.panel import Panel
from rich.table import Table

from ui.palette import GOLD, GREEN, RED, DIM, ALERT, BLUE, CYAN, ORANGE, BG
from ui.panels.base import CachedPanel, nan_safe, bias_color, price_fmt


class MacroPanel(CachedPanel):
    """Updates only when macro data or daily levels change (~60s cadence)."""

    def _extract(self, state) -> tuple:
        m = state.macro
        return (
            m.get("dxy_bias"), m.get("real_rate_bias"),
            m.get("risk_mode"), m.get("vix_level"),
            m.get("gold_silver_ratio"), m.get("breakeven_10y"),
            tuple(state.daily_levels.items()),
            round(state.price_now(), 0),
            # Correlations
            m.get("corr_DXY"), m.get("corr_VIX"), m.get("corr_Silver"),
            m.get("corr_TNX"), m.get("corr_SP500"),
        )

    def _build(self, state) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("", width=10, style=DIM)
        t.add_column("", width=9)
        t.add_column("", width=7)

        m = state.macro

        # DXY
        dxy_b = m.get("dxy_bias", "?")
        bc    = bias_color(dxy_b)
        t.add_row("DXY", f"[{bc}]{dxy_b}[/{bc}]",
                  f"[{DIM}]Au↑[/{DIM}]" if dxy_b == "BEARISH" else "")

        # Real rates
        rr_b  = m.get("real_rate_bias", "?")
        rr    = m.get("real_rate_proxy")
        rr_str = f"{rr:.2f}%" if isinstance(rr, (int, float)) and rr == rr else "?"
        bc2   = bias_color(rr_b)
        t.add_row("Rates", f"[{bc2}]{rr_b}[/{bc2}]", f"[{DIM}]{rr_str}[/{DIM}]")

        # Risk mode
        risk   = m.get("risk_mode", "?")
        risk_c = GREEN if risk == "RISK_OFF" else RED if risk == "RISK_ON" else DIM
        t.add_row("Risk", f"[{risk_c}]{risk}[/{risk_c}]", "")

        # VIX
        vix = m.get("vix_level")
        if vix:
            vix_c = RED if vix > 25 else GREEN if vix < 15 else DIM
            t.add_row("VIX", f"[{vix_c}]{vix:.1f}[/{vix_c}]",
                      f"[{RED}]FEAR[/{RED}]" if vix > 30 else "")

        # Gold/Silver ratio
        gsr = m.get("gold_silver_ratio")
        if gsr:
            gsr_c = RED if gsr > 90 else GREEN if gsr < 70 else DIM
            note  = "OVER" if gsr > 90 else "UNDER" if gsr < 70 else "NEUTRAL"
            t.add_row("Au/Ag", f"[{gsr_c}]{gsr:.0f}[/{gsr_c}]",
                      f"[{DIM}]{note}[/{DIM}]")

        # Breakeven
        be = m.get("breakeven_10y")
        if be:
            t.add_row("Break.", f"[{GOLD}]{be:.2f}%[/{GOLD}]", "")

        # Daily / weekly levels
        dl    = state.daily_levels
        price = state.price_now()
        if dl:
            d_o = dl.get("daily_open", 0)
            w_o = dl.get("weekly_open", 0)
            if d_o:
                dc = GREEN if price > d_o else RED
                t.add_row("Day O", price_fmt(d_o, dc),
                          f"[{dc}]{'▲' if price > d_o else '▼'}[/{dc}]")
            if w_o and abs(w_o - d_o) > 0.5:
                wc = GREEN if price > w_o else RED
                t.add_row("Wk O", price_fmt(w_o, wc),
                          f"[{wc}]{'▲' if price > w_o else '▼'}[/{wc}]")
            pdh = dl.get("prev_day_high", 0)
            pdl = dl.get("prev_day_low",  0)
            if pdh: t.add_row("PDH", price_fmt(pdh, RED),   "")
            if pdl: t.add_row("PDL", price_fmt(pdl, GREEN), "")

        # Correlations
        corr_map = [
            ("DXY",    m.get("corr_DXY"),    True),
            ("VIX",    m.get("corr_VIX"),    False),
            ("Silver", m.get("corr_Silver"), False),
            ("TNX",    m.get("corr_TNX"),    True),
            ("SP500",  m.get("corr_SP500"),  True),
        ]
        has_corr = any(v is not None for _, v, _ in corr_map)
        if has_corr:
            t.add_row(f"[{DIM}]─ CORR 20D[/{DIM}]", f"[{DIM}]vs XAU[/{DIM}]", "")
            for name, cv, inverse in corr_map:
                if cv is None:
                    continue
                cv      = nan_safe(cv, 0.0)
                bullish = (cv < 0) if inverse else (cv > 0)
                bc_     = GREEN if bullish else RED
                bar_w   = int(abs(cv) * 8)
                bar_s   = ("▲" if cv >= 0 else "▼") + "█" * bar_w + "░" * (8 - bar_w)
                note    = "Au+" if bullish else "Au-"
                t.add_row(
                    f"[{DIM}]{name:<6}[/{DIM}]",
                    f"[{bc_}]{bar_s}[/{bc_}] [{DIM}]{cv:+.2f}[/{DIM}]",
                    f"[{bc_}]{note}[/{bc_}]",
                )

        if not m and not dl:
            t.add_row(f"[{DIM}]Loading...[/{DIM}]", "", "")

        return Panel(t,
                     title=f"[bold {GOLD}]MACRO  ·  GOLD CONTEXT[/bold {GOLD}]",
                     style=BG, border_style=GOLD)
