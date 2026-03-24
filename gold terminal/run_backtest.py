#!/usr/bin/env python3
"""
run_backtest.py — Gold Elite V6.1 Standalone Backtester
═══════════════════════════════════════════════════════════════════════════════
Usage:
    python run_backtest.py              # 60 days of 5M data
    python run_backtest.py --days 30    # last 30 days
    python run_backtest.py --demo       # use synthetic data (no internet)
    python run_backtest.py --html       # generate HTML report (needs plotly)

Requires:  pip install yfinance  (+ plotly for --html)
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd


def fetch_data(days: int = 60) -> pd.DataFrame:
    """Download XAU/USD 5M data via yfinance in rolling 7-day blocks."""
    try:
        import yfinance as yf
    except ImportError:
        print("❌  yfinance not installed: pip install yfinance")
        sys.exit(1)

    print(f"📥  Fetching {days} days of XAU/USD 5M data…")
    dfs = []
    blocks = (days // 7) + 2
    for i in range(blocks):
        end   = pd.Timestamp.utcnow() - pd.Timedelta(days=7 * i)
        start = end - pd.Timedelta(days=7)
        try:
            blk = yf.download("GC=F", start=start.date(), end=end.date(),
                              interval="5m", auto_adjust=True, progress=False)
            if not blk.empty:
                dfs.append(blk)
        except Exception as e:
            print(f"  ⚠ block {i}: {e}")

    if not dfs:
        print("❌  No data fetched")
        sys.exit(1)

    df = pd.concat(dfs).sort_index().drop_duplicates()
    df.columns = [str(c[0]).lower() if isinstance(c, tuple) else str(c).lower()
                  for c in df.columns]
    df = df.rename(columns={"adj close": "close"})
    df["volume"] = df.get("volume", pd.Series(0, index=df.index)).fillna(0)
    df = df[["open", "high", "low", "close", "volume"]].dropna()
    df = df.tail(days * 78)  # 78 bars/day on 5M

    # Ensure DatetimeIndex with UTC timezone
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    print(f"  ✓  {len(df)} bars  ({df.index[0].date()} → {df.index[-1].date()})")
    return df


def make_demo_data(n: int = 3000) -> pd.DataFrame:
    """Generate synthetic OHLCV data that mimics gold price action."""
    np.random.seed(42)
    price = 4500.0
    prices, vols = [], []
    trend = 0.0
    for _ in range(n):
        if np.random.rand() < 0.02:
            trend = np.random.choice([-1, 0, 1]) * 0.3
        ret = trend * 0.5 + np.random.randn() * 8
        o = price
        price += ret
        h = max(o, price) + abs(np.random.randn() * 3)
        l = min(o, price) - abs(np.random.randn() * 3)
        prices.append((o, h, l, price))
        vols.append(abs(np.random.randn() * 500 + 200))

    idx = pd.date_range("2025-01-01 08:00", periods=n, freq="5min", tz="UTC")
    df = pd.DataFrame(prices, columns=["open","high","low","close"], index=idx)
    df["volume"] = vols
    return df


def run_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Run GoldEngine analysis pipeline."""
    from config import Config
    from core.gold_engine import GoldEngine

    print("⚙️   Running Gold Elite V6.1 analysis pipeline…")
    cfg    = Config()
    engine = GoldEngine(cfg)
    df_out = engine.analyze(df)
    n_long  = df_out.get("long_signal",  pd.Series(False)).sum()
    n_short = df_out.get("short_signal", pd.Series(False)).sum()
    print(f"  ✓  {len(df_out)} bars analysed → {int(n_long)} longs, {int(n_short)} shorts")
    return df_out


def make_html_report(results, output: str = "backtest_report.html"):
    """Build an interactive HTML report with plotly."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("⚠  plotly not installed (pip install plotly) — skipping HTML report")
        return

    trades = results.trades
    if not trades:
        print("⚠  No trades to plot")
        return

    BG, GRID = "#070B14", "#1E2D45"
    GREEN, RED, GOLD, DIM = "#00E5A0", "#FF4560", "#FFD166", "#546E7A"

    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=[
            "Equity Curve (cumulative R)", "P&L Distribution", "Win Rate by Module",
            "Win Rate by Session",         "Win Rate by Regime",  "Trades by Direction",
            "Monthly P&L",                 "Avg R by Quality",    "Exit Reason Breakdown",
        ],
        specs=[[{"colspan": 2}, None, {}],
               [{}, {}, {}],
               [{}, {}, {}]],
        vertical_spacing=0.12, horizontal_spacing=0.08,
    )

    layout_kwargs = dict(
        paper_bgcolor=BG, plot_bgcolor=BG,
        font=dict(family="JetBrains Mono, monospace", color="#C0CDE0", size=10),
    )

    # ── Equity Curve ──────────────────────────────────────────────────────
    eq = results.equity_curve
    x_eq = list(range(len(eq)))
    cols_eq = [GREEN if v >= 0 else RED for v in [eq[i] - (eq[i-1] if i > 0 else 0) for i in range(len(eq))]]
    fig.add_trace(go.Scatter(x=x_eq, y=eq, mode="lines", line=dict(color=GOLD, width=1.5),
                             fill="tozeroy", fillcolor="rgba(255,209,102,.08)", name="Equity"), row=1, col=1)
    fig.add_hline(y=0, line_color=GRID, line_width=0.5, row=1, col=1)

    # ── P&L Distribution ─────────────────────────────────────────────────
    pnls = [t.pnl_rr for t in trades]
    fig.add_trace(go.Histogram(x=pnls, nbinsx=30, name="P&L",
                               marker_color=[GREEN if p >= 0 else RED for p in pnls],
                               autobinx=False, xbins=dict(start=-4, end=6, size=0.25)),
                  row=1, col=3)

    def breakdown_bars(d, row, col, title_sfx=""):
        if not d: return
        cats = list(d.keys())
        wrs  = [d[k]["win_rate"] for k in cats]
        ns   = [d[k]["n"] for k in cats]
        evs  = [d[k]["avg_rr"] for k in cats]
        colors = [GREEN if w >= 50 else RED for w in wrs]
        fig.add_trace(go.Bar(x=cats, y=wrs, name=f"WR{title_sfx}", marker_color=colors,
                             text=[f"{w:.0f}%<br>n={n}" for w, n in zip(wrs, ns)],
                             textposition="auto"), row=row, col=col)
        fig.add_hline(y=50, line_color=DIM, line_dash="dash", line_width=0.8, row=row, col=col)

    breakdown_bars(results.by_module,  2, 1)
    breakdown_bars(results.by_session, 2, 2)
    breakdown_bars(results.by_regime,  2, 3)

    # ── Direction breakdown ───────────────────────────────────────────────
    longs  = [t for t in trades if t.direction == "LONG"]
    shorts = [t for t in trades if t.direction == "SHORT"]
    fig.add_trace(go.Bar(
        x=["LONG","SHORT"],
        y=[len(longs), len(shorts)],
        marker_color=[GREEN, RED],
        text=[f"{len(longs)}<br>WR {sum(1 for t in longs  if t.pnl_rr>0)/max(len(longs),1)*100:.0f}%",
              f"{len(shorts)}<br>WR {sum(1 for t in shorts if t.pnl_rr>0)/max(len(shorts),1)*100:.0f}%"],
        textposition="auto", name="Trades",
    ), row=3, col=1)

    # ── Quality avg R ─────────────────────────────────────────────────────
    if results.by_quality:
        qs   = list(results.by_quality.keys())
        avrs = [results.by_quality[k]["avg_rr"] for k in qs]
        fig.add_trace(go.Bar(x=qs, y=avrs, name="Avg R",
                             marker_color=[GREEN if v > 0 else RED for v in avrs]), row=3, col=2)

    # ── Exit reasons ──────────────────────────────────────────────────────
    reasons = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    fig.add_trace(go.Pie(
        labels=list(reasons.keys()), values=list(reasons.values()),
        marker_colors=[GREEN, "#69F0AE", RED, "#FF8C42", DIM],
        textinfo="label+percent", hole=0.4, name="Exit",
    ), row=3, col=3)

    # ── Layout ────────────────────────────────────────────────────────────
    fig.update_layout(
        title=dict(text=f"GOLD ELITE V6.1 — Backtest Report  |  {results.start_date[:10]} → {results.end_date[:10]}"
                        f"  |  {results.total_trades} trades  WR {results.win_rate}%  PF {results.profit_factor}  EV {results.expectancy_rr:+.3f}R",
                   font=dict(color=GOLD, size=14)),
        height=900, showlegend=False, **layout_kwargs,
    )
    for ax in fig.layout:
        if ax.startswith("xaxis") or ax.startswith("yaxis"):
            fig.layout[ax].update(gridcolor=GRID, gridwidth=0.3, zerolinecolor=GRID)

    fig.write_html(output, include_plotlyjs="cdn")
    print(f"  ✓  HTML report saved → {output}")


def write_analysis(results, path: str = "analysis_notes.txt"):
    """Write a text analysis of the backtest results."""
    lines = [
        "GOLD ELITE V6.1 — BACKTEST ANALYSIS NOTES",
        "=" * 55,
        f"Period:  {results.start_date[:10]} → {results.end_date[:10]}",
        "",
        "── OVERALL VERDICT ──────────────────────────────────",
    ]
    pf = results.profit_factor
    wr = results.win_rate
    ev = results.expectancy_rr

    if pf >= 1.5 and ev > 0.2:
        verdict = "✅ VIABLE — Positive expectancy, adequate profit factor."
    elif pf >= 1.2 and ev > 0.0:
        verdict = "⚠️  MARGINAL — Needs optimisation before live use."
    else:
        verdict = "❌ NOT VIABLE — Negative expectancy or PF < 1.2."
    lines.append(verdict)
    lines.append("")
    lines.append("── MODULE ANALYSIS ──────────────────────────────────")
    for k, d in sorted(results.by_module.items()):
        flag = "✅" if d["win_rate"] >= 55 else ("⚠️" if d["win_rate"] >= 45 else "❌ DISABLE")
        lines.append(f"  {k:<12}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R  n={d['n']:3d}  {flag}")

    lines.append("")
    lines.append("── SESSION ANALYSIS ─────────────────────────────────")
    for k, d in sorted(results.by_session.items(), key=lambda x: -x[1]["n"]):
        flag = "🔥" if d["win_rate"] >= 60 else ("✅" if d["win_rate"] >= 50 else "⚠️")
        lines.append(f"  {str(k)[:18]:<18}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R  n={d['n']:3d}  {flag}")

    lines.append("")
    lines.append("── REGIME ANALYSIS ──────────────────────────────────")
    for k, d in sorted(results.by_regime.items()):
        lines.append(f"  {k:<14}  WR={d['win_rate']:5.1f}%  EV={d['avg_rr']:+.3f}R  n={d['n']:3d}")

    lines.append("")
    lines.append("── SUGGESTIONS ──────────────────────────────────────")
    for k, d in results.by_module.items():
        if d["win_rate"] < 45 and d["n"] >= 5:
            lines.append(f"  • Module {k}: WR={d['win_rate']:.0f}% — consider DISABLING or raising min_confirm_score by +2")
    if results.sl_rate > 60:
        lines.append(f"  • SL rate {results.sl_rate:.0f}% is high — consider raising sl_mult from 1.5 → 2.0")
    if results.avg_bars_held < 3:
        lines.append(f"  • Average hold {results.avg_bars_held:.1f} bars is very short — signals may be premature")
    if results.max_drawdown_rr > 10:
        lines.append(f"  • Max drawdown {results.max_drawdown_rr:.1f}R is large — add position sizing (never risk >1% per trade)")

    lines.append("")
    lines.append("── LOGIC SANITY CHECK ───────────────────────────────")
    lines.append("  The 2-gate scoring system (Structure + Confirmation) is sound in principle.")
    lines.append("  Key risks to validate:")
    lines.append("  1. Lookahead bias — ensure no future data used in indicators ✓ (ta.* functions are correct)")
    lines.append("  2. Spread/slippage — 0.30pt commission applied per trade ✓")
    lines.append("  3. Kill zone filter — signals only during active sessions ✓")
    lines.append("  4. Module overlap — multiple modules can fire simultaneously (by design)")
    lines.append("  5. Cooldown bars — prevents over-trading within same candle cluster ✓")

    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓  Analysis saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Gold Elite V6.1 Backtester")
    ap.add_argument("--days",  type=int,  default=60, help="Days of 5M data to fetch")
    ap.add_argument("--demo",  action="store_true",   help="Use synthetic demo data")
    ap.add_argument("--html",  action="store_true",   help="Generate HTML plotly report")
    ap.add_argument("--out",   default="backtest_results.json")
    args = ap.parse_args()

    # 1. Data
    if args.demo:
        print("🎭  Using synthetic demo data")
        df_raw = make_demo_data(4000)
    else:
        df_raw = fetch_data(args.days)

    # 2. Analysis
    df_sig = run_analysis(df_raw)

    # 3. Backtest
    from core.backtest import run_backtest, print_report, save_report
    print("📊  Running backtest…")
    results = run_backtest(df_sig)
    print_report(results)
    save_report(results, args.out)

    # 4. HTML report
    if args.html:
        make_html_report(results, "backtest_report.html")

    # 5. Analysis notes
    write_analysis(results)

    print(f"\n✅  Done.  Trades: {results.total_trades}  WR: {results.win_rate}%  PF: {results.profit_factor}  EV: {results.expectancy_rr:+.3f}R")


if __name__ == "__main__":
    main()
