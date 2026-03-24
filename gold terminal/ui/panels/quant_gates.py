"""Quant Analysis + Gates panel — Hurst, Z-score, vol percentile, scoring."""
from __future__ import annotations

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ui.palette import GREEN, RED, DIM, ALERT, CYAN, GOLD, ORANGE, BG
from ui.panels.base import CachedPanel, pbar, nan_safe


class QuantGatesPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        return (
            round(nan_safe(state.last("hurst"), 0.5), 3),
            round(nan_safe(state.last("z_score"), 0.0), 3),
            round(nan_safe(state.last("vol_percentile"), 50.0), 1),
            round(nan_safe(state.last("seasonality_bias"), 0.0), 2),
            state.last("any_bull_div", False),
            state.last("any_bear_div", False),
            round(nan_safe(state.last("struct_bull_score", 0)), 0),
            round(nan_safe(state.last("struct_bear_score", 0)), 0),
            round(nan_safe(state.last("final_bull_score",  0)), 0),
            round(nan_safe(state.last("final_bear_score",  0)), 0),
            state.last("gate1_bull", False),
            state.last("gate1_bear", False),
            state.last("gate2_bull", False),
            state.last("gate2_bear", False),
            round(nan_safe(state.last("net_score", 0)), 0),
            state.last("long_signal",    False),
            state.last("short_signal",   False),
            state.last("quality_long",   ""),
            state.last("quality_short",  ""),
        )

    def _build(self, state) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("", width=9,  style=DIM)
        t.add_column("", width=10)
        t.add_column("", width=7)

        # Hurst exponent
        h = nan_safe(state.last("hurst"), 0.5)
        if h > 0.6:   hc, hl = GREEN,  "TREND"
        elif h < 0.4: hc, hl = ORANGE, "MEANREV"
        else:          hc, hl = DIM,   "RANDOM"
        t.add_row("Hurst",
                  f"[{hc}]{h:.2f}  {hl}[/{hc}]",
                  pbar(h, 1.0, 7, hc))

        # Z-Score
        z  = nan_safe(state.last("z_score"), 0.0)
        zc = RED if z > 2 else GREEN if z < -2 else DIM
        zl = "OVERBOT" if z > 2 else "OVERSOLD" if z < -2 else "NEUTRAL"
        t.add_row("Z-Score",
                  f"[{zc}]{z:+.2f}  {zl}[/{zc}]",
                  pbar(abs(z), 3.0, 7, zc))

        # Volume percentile
        vp  = nan_safe(state.last("vol_percentile"), 50.0)
        vpc = RED if vp > 80 else GREEN if vp < 20 else DIM
        vpl = "HIGH" if vp > 80 else "LOW" if vp < 20 else "NORM"
        t.add_row("Vol%",
                  f"[{vpc}]{vp:.0f}%  {vpl}[/{vpc}]",
                  pbar(vp, 100.0, 7, vpc))

        # Seasonality
        seas = nan_safe(state.last("seasonality_bias"), 0.0)
        if seas:
            sc = GREEN if seas > 0 else RED
            t.add_row("Season",
                      f"[{sc}]{seas:+.1f}[/{sc}]",
                      f"[{DIM}]{'BULL' if seas > 0.3 else 'BEAR' if seas < -0.3 else 'NEUT'}[/{DIM}]")

        # Divergences
        if state.last("any_bull_div", False):
            t.add_row(f"[{GREEN}]▲ DIV[/{GREEN}]", f"[{GREEN}]BULL DIVERG.[/{GREEN}]", "")
        if state.last("any_bear_div", False):
            t.add_row(f"[{RED}]▼ DIV[/{RED}]",   f"[{RED}]BEAR DIVERG.[/{RED}]",   "")

        # ── Gate scores ───────────────────────────────────────────────────
        t.add_row(f"[{DIM}]─────────[/{DIM}]", f"[{DIM}]SCORING GATES[/{DIM}]", "")

        sb   = nan_safe(state.last("struct_bull_score", 0))
        sbe  = nan_safe(state.last("struct_bear_score", 0))
        g1b  = state.last("gate1_bull", False)
        g1e  = state.last("gate1_bear", False)
        g1s  = sb if g1b else sbe if g1e else max(sb, sbe)
        g1c  = GREEN if g1b else RED if g1e else DIM
        g1_sym = "✓" if (g1b or g1e) else "✗"
        t.add_row(f"[{DIM}]Gate 1[/{DIM}]",
                  Text.from_markup(pbar(g1s, 15, 9, g1c) + f"  [{g1c}]{g1_sym}[/{g1c}]"),
                  f"[{g1c}]{g1s:.0f}[/{g1c}]")

        fb   = nan_safe(state.last("final_bull_score", 0))
        fbe  = nan_safe(state.last("final_bear_score", 0))
        g2b  = state.last("gate2_bull", False)
        g2e  = state.last("gate2_bear", False)
        g2s  = fb if g2b else fbe if g2e else max(fb, fbe)
        g2c  = GREEN if g2b else RED if g2e else DIM
        g2_sym = "✓" if (g2b or g2e) else "✗"
        min_cs = state.cfg.scoring.min_confirm_score if state.cfg else 12
        t.add_row(f"[{DIM}]Gate 2[/{DIM}]",
                  Text.from_markup(pbar(g2s, min_cs * 2, 9, g2c) + f"  [{g2c}]{g2_sym}[/{g2c}]"),
                  f"[{g2c}]{g2s:.0f}/{min_cs}[/{g2c}]")

        net   = nan_safe(state.last("net_score", 0))
        tb    = nan_safe(state.last("total_bull", 0))
        tbe   = nan_safe(state.last("total_bear", 0))
        net_c = GREEN if net > 0 else RED if net < 0 else DIM
        t.add_row(f"[{DIM}]Net[/{DIM}]",
                  f"[bold {net_c}]{net:+.0f}[/bold {net_c}]",
                  f"[{DIM}]B{tb:.0f}/S{tbe:.0f}[/{DIM}]")

        # Quality label
        ql   = state.last("quality_long",  "") or ""
        qs   = state.last("quality_short", "") or ""
        lsig = state.last("long_signal",   False)
        ssig = state.last("short_signal",  False)
        if lsig and ql:
            qc = GREEN if "A+" in ql else CYAN if "A" in ql else GOLD
            t.add_row("", f"[bold {qc}]▲ {ql}[/bold {qc}]", "")
        elif ssig and qs:
            qc = GREEN if "A+" in qs else CYAN if "A" in qs else GOLD
            t.add_row("", f"[bold {qc}]▼ {qs}[/bold {qc}]", "")

        return Panel(t,
                     title=f"[bold {CYAN}]QUANT  ·  SCORE[/bold {CYAN}]",
                     style=BG, border_style=CYAN)
