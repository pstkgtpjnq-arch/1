"""
Gold Elite V6.1 — Backtest Engine
═══════════════════════════════════════════════════════════════════════════════
Vectorized backtest that replays the signal engine on historical OHLCV data.

Usage:
    from core.backtest import run_backtest, print_report, save_report
    results = run_backtest(df_with_signals)
    print_report(results)
    save_report(results, "backtest_results.json")

The df must already contain signal columns from GoldEngine.analyze():
    long_signal, short_signal, sl_long, sl_short,
    tp1_long, tp1_short, tp2_long, tp2_short,
    quality_long, quality_short, active_module_bull, active_module_bear,
    net_score, market_regime, vol_state, session_str (or session_name)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional
import numpy as np
import pandas as pd


# ── Trade result ──────────────────────────────────────────────────────────────
@dataclass
class Trade:
    idx:       int
    ts:        str
    direction: str           # LONG / SHORT
    entry:     float
    sl:        float
    tp1:       float
    tp2:       float
    quality:   str
    module:    str
    regime:    str
    session:   str
    vol_state: str
    net_score: int

    # Filled at close
    exit_price:  float = 0.0
    exit_ts:     str   = ""
    exit_reason: str   = ""   # TP1 / TP2 / SL / EOD
    pnl_pts:     float = 0.0
    pnl_rr:      float = 0.0  # in R multiples
    bars_held:   int   = 0


@dataclass
class BacktestResults:
    trades:           List[Trade]      = field(default_factory=list)
    total_trades:     int              = 0
    wins:             int              = 0
    losses:           int              = 0
    win_rate:         float            = 0.0
    avg_win_rr:       float            = 0.0
    avg_loss_rr:      float            = 0.0
    profit_factor:    float            = 0.0
    expectancy_rr:    float            = 0.0
    max_drawdown_rr:  float            = 0.0
    total_pnl_rr:     float            = 0.0
    sharpe:           float            = 0.0
    avg_bars_held:    float            = 0.0
    tp1_rate:         float            = 0.0
    tp2_rate:         float            = 0.0
    sl_rate:          float            = 0.0

    # Breakdown by category
    by_quality:       Dict             = field(default_factory=dict)
    by_module:        Dict             = field(default_factory=dict)
    by_session:       Dict             = field(default_factory=dict)
    by_regime:        Dict             = field(default_factory=dict)

    # Equity curve
    equity_curve:     List[float]      = field(default_factory=list)

    # Config used
    tp1_mult:         float            = 2.0
    tp2_mult:         float            = 3.5
    sl_mult:          float            = 1.5
    partial_tp1_pct:  float            = 0.5   # close 50% at TP1
    start_date:       str              = ""
    end_date:         str              = ""


# ═══════════════════════════════════════════════════════════════════════════════
#  CORE BACKTEST
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest(
    df:              pd.DataFrame,
    partial_tp1_pct: float = 0.5,
    max_hold_bars:   int   = 96,      # 8 hours on 5M — gold trends can run 6-12h
    commission_pts:  float = 0.30,    # legacy — kept for compat
    spread_pts:      float = 0.20,    # XAUUSD CFD typical half-spread ($0.20/side)
    slippage_pts:    float = 0.05,    # market impact on entry (5 cents/oz)
    instrument:      str   = "CFD",   # "CFD" or "FUTURES" (affects commission calc)
) -> BacktestResults:
    """
    Simulate all signals in df through bar-by-bar OHLC resolution.

    Realistic cost model:
        LONG  entry: close + spread_pts + slippage_pts   (buy at ask + slip)
        SHORT entry: close - spread_pts - slippage_pts   (sell at bid - slip)
        All exits:   price ∓ spread_pts                  (exit at unfavorable side)

    TP1: closes partial_tp1_pct of position → remainder runs to TP2
    SL:  full close on low/high breach
    EOD: close at max_hold_bars if neither hit
    """
    res = BacktestResults(
        partial_tp1_pct = partial_tp1_pct,
    )

    if df.empty:
        return res

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    n = len(df)

    ts_arr = [str(t) for t in df.index]
    res.start_date = ts_arr[0] if ts_arr else ""
    res.end_date   = ts_arr[-1] if ts_arr else ""

    def _col(name, default=None):
        if name in df.columns:
            return df[name].values
        return np.full(n, default) if default is not None else np.full(n, np.nan)

    long_sig   = _col("long_signal",  False).astype(bool)
    short_sig  = _col("short_signal", False).astype(bool)
    sl_long    = _col("sl_long",  np.nan)
    sl_short   = _col("sl_short", np.nan)
    tp1_long   = _col("tp1_long", np.nan)
    tp1_short  = _col("tp1_short",np.nan)
    tp2_long   = _col("tp2_long", np.nan)
    tp2_short  = _col("tp2_short",np.nan)
    quality_l  = _col("quality_long",  "?")
    quality_s  = _col("quality_short", "?")
    mod_bull   = _col("active_module_bull", "")
    mod_bear   = _col("active_module_bear", "")
    regime_arr = _col("market_regime", "?")
    session_arr= _col("session_str",  "")
    vol_arr    = _col("vol_state",    "")
    net_arr    = _col("net_score",    0)

    equity     = 0.0
    equity_log = []

    for i in range(n - 1):
        is_long  = long_sig[i]
        is_short = short_sig[i]
        if not (is_long or is_short):
            continue

        direction = "LONG" if is_long else "SHORT"
        # Realistic entry: pay ask (bid) + slippage
        entry_cost = spread_pts + slippage_pts
        entry_p = c[i] + entry_cost if is_long else c[i] - entry_cost
        sl_p  = sl_long[i]  if is_long else sl_short[i]
        tp1_p = tp1_long[i] if is_long else tp1_short[i]
        tp2_p = tp2_long[i] if is_long else tp2_short[i]

        if math.isnan(sl_p) or math.isnan(tp1_p):
            continue

        risk_pts = abs(entry_p - sl_p)
        if risk_pts < 0.01:
            continue

        # Simulate bars forward
        exit_p    = 0.0
        exit_r    = "EOD"
        bars_held = 0
        tp1_hit   = False

        for j in range(i + 1, min(i + 1 + max_hold_bars, n)):
            bars_held = j - i
            bar_h, bar_l = h[j], l[j]

            if is_long:
                # SL hit intrabar?
                if bar_l <= sl_p:
                    exit_p = sl_p - spread_pts   # exit at bid
                    exit_r = "SL_TRAIL" if tp1_hit else "SL"
                    break
                # TP1 hit?
                if not tp1_hit and not math.isnan(tp1_p) and bar_h >= tp1_p:
                    tp1_hit = True
                    if math.isnan(tp2_p):
                        exit_p = tp1_p - spread_pts; exit_r = "TP1"; break
                # TP2 hit?
                if tp1_hit and not math.isnan(tp2_p) and bar_h >= tp2_p:
                    exit_p = tp2_p - spread_pts; exit_r = "TP2"; break
            else:
                if bar_h >= sl_p:
                    exit_p = sl_p + spread_pts   # exit at ask
                    exit_r = "SL_TRAIL" if tp1_hit else "SL"
                    break
                if not tp1_hit and not math.isnan(tp1_p) and bar_l <= tp1_p:
                    tp1_hit = True
                    if math.isnan(tp2_p):
                        exit_p = tp1_p + spread_pts; exit_r = "TP1"; break
                if tp1_hit and not math.isnan(tp2_p) and bar_l <= tp2_p:
                    exit_p = tp2_p + spread_pts; exit_r = "TP2"; break

        if exit_p == 0.0:
            eod_price = c[min(i + max_hold_bars, n - 1)]
            # EOD exit: pay spread to close
            exit_p = eod_price - spread_pts if is_long else eod_price + spread_pts
            exit_r = "EOD"
            bars_held = min(max_hold_bars, n - 1 - i)

        # P&L in R multiples
        raw_pts = (exit_p - entry_p) if is_long else (entry_p - exit_p)

        if exit_r == "TP2":
            # 50% at TP1 (spread-adj) + 50% at TP2 (already in exit_p)
            tp1_fill = (tp1_p - spread_pts) if is_long else (tp1_p + spread_pts)
            tp1_pts = (tp1_fill - entry_p) if is_long else (entry_p - tp1_fill)
            tp2_pts = raw_pts
            pnl_rr  = (partial_tp1_pct * tp1_pts + (1 - partial_tp1_pct) * tp2_pts) / risk_pts
        elif exit_r in ("TP1",):
            pnl_rr = raw_pts / risk_pts
        elif exit_r in ("SL", "SL_TRAIL"):
            if exit_r == "SL_TRAIL" and tp1_hit:
                tp1_fill = (tp1_p - spread_pts) if is_long else (tp1_p + spread_pts)
                tp1_pts = (tp1_fill - entry_p) if is_long else (entry_p - tp1_fill)
                sl_pts  = raw_pts  # already spread-adjusted exit
                pnl_rr  = (partial_tp1_pct * tp1_pts + (1 - partial_tp1_pct) * sl_pts) / risk_pts
            else:
                pnl_rr = -1.0
        else:
            pnl_rr = raw_pts / risk_pts

        equity += pnl_rr
        equity_log.append(round(equity, 3))

        tr = Trade(
            idx        = i,
            ts         = ts_arr[i],
            direction  = direction,
            entry      = round(entry_p, 2),
            sl         = round(sl_p, 2),
            tp1        = round(float(tp1_p) if not math.isnan(tp1_p) else 0, 2),
            tp2        = round(float(tp2_p) if not math.isnan(tp2_p) else 0, 2),
            quality    = str(quality_l[i] if is_long else quality_s[i]),
            module     = str(mod_bull[i]  if is_long else mod_bear[i]),
            regime     = str(regime_arr[i]),
            session    = str(session_arr[i]),
            vol_state  = str(vol_arr[i]),
            net_score  = int(net_arr[i]),
            exit_price = round(exit_p, 2),
            exit_ts    = ts_arr[min(i + bars_held, n - 1)],
            exit_reason= exit_r,
            pnl_pts    = round(raw_pts, 2),
            pnl_rr     = round(pnl_rr, 3),
            bars_held  = bars_held,
        )
        res.trades.append(tr)

    # ── Aggregate metrics ─────────────────────────────────────────────────────
    _aggregate(res, equity_log)
    return res


def _aggregate(res: BacktestResults, equity_log: list):
    trades = res.trades
    if not trades:
        return

    res.total_trades   = len(trades)
    res.equity_curve   = equity_log

    wins   = [t for t in trades if t.pnl_rr > 0]
    losses = [t for t in trades if t.pnl_rr <= 0]
    res.wins   = len(wins)
    res.losses = len(losses)
    res.win_rate = round(res.wins / res.total_trades * 100, 1)

    res.avg_win_rr  = round(np.mean([t.pnl_rr for t in wins]),  3) if wins   else 0.0
    res.avg_loss_rr = round(np.mean([t.pnl_rr for t in losses]),3) if losses else 0.0

    gross_profit = sum(t.pnl_rr for t in wins)
    gross_loss   = abs(sum(t.pnl_rr for t in losses))
    res.profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else float("inf")
    res.expectancy_rr = round(np.mean([t.pnl_rr for t in trades]), 3)
    res.total_pnl_rr  = round(sum(t.pnl_rr for t in trades), 2)

    # Max drawdown
    eq = np.array(equity_log)
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    res.max_drawdown_rr = round(float(dd.max()), 3) if len(dd) else 0.0

    # Sharpe (daily R returns)
    if len(eq) > 1:
        daily_r = np.diff(eq)
        res.sharpe = round(float(np.mean(daily_r) / (np.std(daily_r) + 1e-9) * np.sqrt(252)), 2)

    res.avg_bars_held = round(np.mean([t.bars_held for t in trades]), 1)
    res.tp1_rate = round(len([t for t in trades if "TP1" in t.exit_reason or "TP2" in t.exit_reason]) / res.total_trades * 100, 1)
    res.tp2_rate = round(len([t for t in trades if t.exit_reason == "TP2"]) / res.total_trades * 100, 1)
    res.sl_rate  = round(len([t for t in trades if "SL"  in t.exit_reason]) / res.total_trades * 100, 1)

    # Breakdowns
    for attr, key in [("by_quality","quality"),("by_module","module"),
                      ("by_session","session"),("by_regime","regime")]:
        groups = {}
        for t in trades:
            k = str(getattr(t, key)).strip() or "?"
            # simplify module string
            if key == "module":
                for m in ["①LIQ","②FIB","③IGN","④TREND","⑤VOLX"]:
                    if m in k:
                        k = m; break
                else:
                    k = k[:10] if k else "?"
            if k not in groups:
                groups[k] = {"n":0,"wins":0,"total_rr":0.0}
            groups[k]["n"] += 1
            groups[k]["total_rr"] += t.pnl_rr
            if t.pnl_rr > 0:
                groups[k]["wins"] += 1
        for k in groups:
            g = groups[k]
            g["win_rate"]    = round(g["wins"] / g["n"] * 100, 1)
            g["avg_rr"]      = round(g["total_rr"] / g["n"], 3)
            g["total_rr"]    = round(g["total_rr"], 2)
        setattr(res, attr, groups)


# ═══════════════════════════════════════════════════════════════════════════════
#  REPORTING
# ═══════════════════════════════════════════════════════════════════════════════

def print_report(res: BacktestResults):
    """Print formatted backtest report to stdout."""
    SEP = "─" * 52

    def row(label, val, color=""):
        return f"  {label:<28} {str(val):>18}"

    lines = [
        "",
        "╔" + "═" * 50 + "╗",
        "║    GOLD ELITE V6.1 — BACKTEST RESULTS         ║",
        "╚" + "═" * 50 + "╝",
        f"  Period: {res.start_date[:10]} → {res.end_date[:10]}",
        SEP,
        row("Total Trades",     res.total_trades),
        row("Win Rate",         f"{res.win_rate}%"),
        row("Profit Factor",    res.profit_factor),
        row("Expectancy",       f"{res.expectancy_rr:+.3f}R"),
        row("Total P&L",        f"{res.total_pnl_rr:+.2f}R"),
        row("Max Drawdown",     f"{res.max_drawdown_rr:.2f}R"),
        row("Sharpe (annual)",  res.sharpe),
        SEP,
        row("TP1+ Rate",        f"{res.tp1_rate}%"),
        row("TP2  Rate",        f"{res.tp2_rate}%"),
        row("SL   Rate",        f"{res.sl_rate}%"),
        row("Avg Bars Held",    res.avg_bars_held),
        row("Avg Win",          f"{res.avg_win_rr:+.3f}R"),
        row("Avg Loss",         f"{res.avg_loss_rr:+.3f}R"),
        SEP,
    ]

    if res.by_quality:
        lines.append("  BY QUALITY:")
        for q, d in sorted(res.by_quality.items()):
            lines.append(f"    {q:<20} n={d['n']:3d}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R")

    if res.by_module:
        lines.append(SEP)
        lines.append("  BY MODULE:")
        for m, d in sorted(res.by_module.items(), key=lambda x: -x[1]['total_rr']):
            lines.append(f"    {m:<20} n={d['n']:3d}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R")

    if res.by_regime:
        lines.append(SEP)
        lines.append("  BY REGIME:")
        for r, d in sorted(res.by_regime.items()):
            lines.append(f"    {r:<20} n={d['n']:3d}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R")

    if res.by_session:
        lines.append(SEP)
        lines.append("  BY SESSION:")
        for s, d in sorted(res.by_session.items(), key=lambda x: -x[1]['n']):
            lines.append(f"    {str(s)[:20]:<20} n={d['n']:3d}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R")

    lines.append(SEP)
    print("\n".join(lines))


def save_report(res: BacktestResults, path: str = "backtest_results.json"):
    """Save full results to JSON (including trade log + equity curve)."""
    data = asdict(res)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    print(f"[backtest] saved → {path}")


def quick_backtest(df: pd.DataFrame, verbose: bool = True) -> BacktestResults:
    """One-liner: run + print."""
    res = run_backtest(df)
    if verbose:
        print_report(res)
    return res
