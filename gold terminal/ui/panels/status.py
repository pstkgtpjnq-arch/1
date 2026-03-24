"""Status bar — compact indicator strip, forming bar, signal counters."""
from __future__ import annotations

from rich.panel import Panel
from rich.text import Text

from ui.palette import GOLD, GREEN, RED, DIM, CYAN, ALERT, BG
from ui.panels.base import CachedPanel, nan_safe
from modules.session_intel import get_current_session_state


class StatusPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        fb = state.forming_bar
        return (
            round(nan_safe(state.last("rsi"),       50.0), 1),
            round(nan_safe(state.last("atr"),        0.0), 2),
            round(nan_safe(state.last("adx"),        0.0), 1),
            round(nan_safe(state.last("macd_hist"),  0.0), 3),
            state.last("macd_cross_bull", False),
            state.last("macd_cross_bear", False),
            state.last("market_regime", "?"),
            round(nan_safe(state.last("stoch_k"),   50.0), 1),
            round(fb.get("close", 0) or 0, 2),
            round(fb.get("open",  0) or 0, 2),
            int(fb.get("volume",  0) or 0),
            len(state.signals_log),
            len(state.manip_alerts),
        )

    def _build(self, state) -> Panel:
        rsi_v  = nan_safe(state.last("rsi"),      50.0)
        atr_v  = nan_safe(state.last("atr"),       0.0)
        adx_v  = nan_safe(state.last("adx"),       0.0)
        macd_h = nan_safe(state.last("macd_hist"), 0.0)
        macd_xb = state.last("macd_cross_bull", False)
        macd_xs = state.last("macd_cross_bear", False)
        regime  = state.last("market_regime", "?")
        stoch_k = nan_safe(state.last("stoch_k"), 50.0)

        rsi_c  = GREEN if rsi_v < 35 else RED if rsi_v > 65 else DIM
        adx_c  = GREEN if adx_v > 25 else DIM
        macd_c = GREEN if macd_h > 0 else RED
        macd_s = "▲" if macd_xb else ("▼" if macd_xs else ("+" if macd_h > 0 else "-"))
        reg_c  = GREEN if regime == "TRENDING" else RED if regime == "CHOPPY" else GOLD

        ss    = get_current_session_state(state.price_now(), state.cfg.gold.round_proximity)
        kz_c  = GREEN if ss.in_kill_zone else DIM
        kz_s  = f"[{kz_c}]{ss.session_name}[/{kz_c}]"

        # Forming bar strip
        fb = state.forming_bar
        if fb:
            fc   = fb.get("close", 0) or 0
            fo   = fb.get("open",  0) or 0
            pct  = fb.get("pct_change", (fc - fo) / fo * 100 if fo else 0)
            fvol = fb.get("volume", 0) or 0
            fp_c = GREEN if fc >= fo else RED
            fb_str = (
                f"  [{DIM}]│[/{DIM}]"
                f"  [{DIM}]Forming: O {fo:,.1f}  C [/{DIM}][{fp_c}]{fc:,.1f}[/{fp_c}]"
                f"  [{fp_c}]{pct:+.2f}%[/{fp_c}]"
                f"  [{DIM}]vol {fvol:,.0f}[/{DIM}]"
            )
        else:
            fb_str = ""

        n_long  = sum(1 for s in state.signals_log[-20:] if s.direction == "LONG")
        n_short = sum(1 for s in state.signals_log[-20:] if s.direction == "SHORT")
        n_manip = len(state.manip_alerts)
        manip_c = ALERT if n_manip > 0 else DIM

        line1 = Text.from_markup(
            f"[{DIM}]RSI [/{DIM}][{rsi_c}]{rsi_v:.1f}[/{rsi_c}]"
            f"[{DIM}]  ATR [/{DIM}][{GOLD}]{atr_v:.2f}[/{GOLD}]"
            f"[{DIM}]  ADX [/{DIM}][{adx_c}]{adx_v:.1f}[/{adx_c}]"
            f"[{DIM}]  MACD [/{DIM}][{macd_c}]{macd_s}{abs(macd_h):.3f}[/{macd_c}]"
            f"[{DIM}]  Stoch [/{DIM}][{DIM}]{stoch_k:.0f}[/{DIM}]"
            f"[{DIM}]  Regime [/{DIM}][{reg_c}]{regime}[/{reg_c}]"
            f"  {kz_s}"
            + fb_str
        )

        line2 = Text.from_markup(
            f"[{DIM}]Signals(20) [/{DIM}]"
            f"[{GREEN}]▲{n_long}[/{GREEN}]  [{RED}]▼{n_short}[/{RED}]"
            f"  [{DIM}]Manip [/{DIM}][{manip_c}]{n_manip}[/{manip_c}]"
            f"  [{DIM}]IB: [/{DIM}]"
            + (f"[{GREEN}]LIVE[/{GREEN}]" if state.connected else f"[{RED}]DISC[/{RED}]")
            + (f"  [{GREEN}]DOM[/{GREEN}]" if state.dom_available else "")
            + (f"  [bold {GREEN}]AUTO[/bold {GREEN}]" if state.auto_mode else "")
        )

        return Panel(Text.assemble(line1, "\n", line2),
                     style=BG, padding=(0, 1))
