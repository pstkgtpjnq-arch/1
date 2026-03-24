"""Position / Trade Stats panel — active trade with live P&L or session stats."""
from __future__ import annotations

from rich.panel import Panel
from rich.text import Text

from ui.palette import GOLD, GREEN, RED, DIM, WHITE, ORANGE, BG
from ui.panels.base import CachedPanel, pbar, nan_safe


class PositionPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        pos = state.position
        return (
            pos.get("direction"),
            pos.get("entry"),
            pos.get("sl"),
            pos.get("tp1"),
            pos.get("tp2"),
            pos.get("lots"),
            pos.get("quality"),
            pos.get("be_active"),
            round(state.price_now(), 2),
            state.trade_stats.get("total", 0),
            state.trade_stats.get("win_rate", 0.0),
            state.last("market_regime", "?"),
            round(nan_safe(state.last("atr"), 0), 2),
        )

    def _build(self, state) -> Panel:
        pos   = state.position
        stats = state.trade_stats
        price = state.price_now()

        if pos and pos.get("direction"):
            dirn  = pos["direction"]
            entry = float(pos.get("entry", 0))
            sl    = float(pos.get("sl",    0))
            tp1   = float(pos.get("tp1",   0))
            tp2   = float(pos.get("tp2",   0))
            lots  = float(pos.get("lots",  0))
            qual  = pos.get("quality", "")
            be    = pos.get("be_active", False)

            dc      = GREEN if dirn == "LONG" else RED
            arr     = "▲ LONG" if dirn == "LONG" else "▼ SHORT"
            sl_dist = abs(entry - sl)    if entry and sl  else 0.0
            tp1_dist= abs(tp1  - entry)  if tp1 and entry else 0.0

            # Live P&L in points and R-multiples
            pnl_str = ""
            r_str   = ""
            if entry and price and sl_dist > 0.01:
                raw_pnl = (price - entry) if dirn == "LONG" else (entry - price)
                pnl_r   = raw_pnl / sl_dist   # R-multiples
                est_pnl = raw_pnl * lots * 100
                pnl_c   = GREEN if raw_pnl >= 0 else RED
                pnl_str = f"  [{pnl_c}]{raw_pnl:+.2f} pts  ${est_pnl:+.0f}[/{pnl_c}]"
                r_c     = GREEN if pnl_r >= 1.0 else GOLD if pnl_r >= 0 else RED
                r_str   = f"  [bold {r_c}]{pnl_r:+.2f}R[/bold {r_c}]"

            # Progress bar to TP1
            if entry and tp1 and sl_dist > 0.01:
                denom   = (tp1 - entry) if dirn == "LONG" else (entry - tp1)
                progress = max(0.0, min(1.0,
                    ((price - entry) if dirn == "LONG" else (entry - price))
                    / max(denom, 0.01)
                ))
                prog_bar = pbar(progress, 1.0, 10, dc)
            else:
                prog_bar, progress = "", 0.0

            be_str   = f"  [bold {GREEN}]● BE[/bold {GREEN}]" if be else ""
            bars_str = ""
            bars_in  = pos.get("bars_in_trade", 0)
            if bars_in:
                bars_str = f"  [{DIM}]{bars_in}b[/{DIM}]"

            slippage  = pos.get("slippage", 0.0)
            slip_str  = (f"  [{DIM}]slip {slippage:+.2f}[/{DIM}]"
                         if slippage and abs(slippage) > 0.01 else "")

            body = Text.from_markup(
                f"[bold {dc}]{arr}[/bold {dc}]"
                f"  [{DIM}]{lots:.2f}L[/{DIM}]"
                f"  [{GOLD}]{qual}[/{GOLD}]"
                f"  [{DIM}]Entry [/{DIM}][{WHITE}]{entry:,.2f}[/{WHITE}]"
                + slip_str +
                f"  [{DIM}]SL [/{DIM}][{RED}]{sl:,.2f}[/{RED}]"
                f"[{DIM}]({sl_dist:.1f})[/{DIM}]"
                f"  [{DIM}]TP1 [/{DIM}][{GREEN}]{tp1:,.2f}[/{GREEN}]"
                f"  [{DIM}]TP2 [/{DIM}][{GREEN}]{tp2:,.2f}[/{GREEN}]"
                f"  {prog_bar}[{DIM}]{progress:.0%}[/{DIM}]"
                + pnl_str + r_str + be_str + bars_str
            )
            return Panel(body,
                         title=f"[bold {dc}]◉ ACTIVE POSITION[/bold {dc}]",
                         style=BG, border_style=dc)

        # No position — session stats
        total = stats.get("total", 0)
        wins  = stats.get("tp_hit", 0)
        sls   = stats.get("sl_hit", 0)
        bes   = stats.get("be_hit", 0)
        wr    = stats.get("win_rate", 0.0)

        if total > 0:
            wr_c = GREEN if wr >= 0.55 else RED if wr < 0.40 else GOLD
            body = Text.from_markup(
                f"[{DIM}]No active position  │  [/{DIM}]"
                f"[{WHITE}]Trades: {total}[/{WHITE}]"
                f"  [{GREEN}]TP: {wins}[/{GREEN}]"
                f"  [{RED}]SL: {sls}[/{RED}]"
                f"  [{DIM}]BE: {bes}[/{DIM}]"
                f"  Win: [{wr_c}]{wr:.0%}[/{wr_c}]"
                f"  [{DIM}]Regime: {state.last('market_regime', '?')}[/{DIM}]"
            )
        else:
            atr_v  = nan_safe(state.last("atr"), 0)
            regime = state.last("market_regime", "?")
            body = Text.from_markup(
                f"[{DIM}]No active position  │  "
                f"Regime: [/{DIM}][{GOLD}]{regime}[/{GOLD}]"
                f"[{DIM}]  ATR: {atr_v:.2f}  │  "
                f"Waiting for high-quality setup...[/{DIM}]"
            )

        return Panel(body,
                     title=f"[{DIM}]POSITION  ·  TRADE STATS[/{DIM}]",
                     style=BG, border_style=DIM)
