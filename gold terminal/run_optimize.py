"""
Gold Elite V6.1 — Walk-Forward Backtest + Parameter Optimizer
═══════════════════════════════════════════════════════════════

FIXES vs previous version:
  1. walk_forward() now re-analyzes per fold with correct params
  2. GoldEngine.reset() / _reset_state() called in every analyze()
  3. utcnow() replaced with Timestamp.now('UTC')
  4. max_hold_bars 48→96 (8h window on 5M bars)
  5. Composite scoring: EV x WR x PF x log(trades) x dd_penalty
  6. Auto-sized WF windows based on available data
  7. t-test significance on OOS returns
"""
from __future__ import annotations
import argparse, itertools, json, logging, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore", message=".*fragmented.*")
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd

log = logging.getLogger("gold_terminal")
logging.basicConfig(level=logging.WARNING)

# ── DATA ──────────────────────────────────────────────────────────────────────

def fetch_data(ticker="GC=F", days=60):
    try: import yfinance as yf
    except ImportError: sys.exit("pip install yfinance")
    print(f"Downloading {days}d of {ticker} 5M data...")
    dfs = []
    for i in range((days // 7) + 2):
        end   = pd.Timestamp.now("UTC") - pd.Timedelta(days=7 * i)
        start = end - pd.Timedelta(days=7)
        try:
            blk = yf.download(ticker, start=start.date(), end=end.date(),
                               interval="5m", auto_adjust=True, progress=False)
            if not blk.empty: dfs.append(blk)
        except Exception: pass
    if not dfs: sys.exit("No data downloaded. Try --demo")
    df = pd.concat(dfs).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in df.columns]
    df = df.rename(columns={"adj close":"close","adj_close":"close"})
    df = df[["open","high","low","close","volume"]].dropna()
    df["volume"] = df["volume"].fillna(0)
    if df.index.tzinfo is None: df.index = df.index.tz_localize("UTC")
    print(f"  Got {len(df)} bars  {df.index[0].date()} -> {df.index[-1].date()}")
    return df

def make_demo(n=5000, base=3300.0):
    rng = np.random.default_rng(42)
    p = base + np.cumsum(rng.normal(0, 1.2, n))
    idx = pd.date_range("2026-01-01 08:00", periods=n, freq="5min", tz="UTC")
    noise = rng.uniform(0.3, 1.5, n)
    return pd.DataFrame({"open":p,"high":p+noise*rng.uniform(.5,2,n),
        "low":p-noise*rng.uniform(.5,2,n),"close":p+rng.normal(0,.5,n),
        "volume":rng.integers(50,300,n).astype(float)}, index=idx)

# ── CONFIG ────────────────────────────────────────────────────────────────────

def make_cfg(params=None):
    from config import Config
    cfg = Config()
    if not params: return cfg
    MAP = {"min_confirm_score":("scoring","min_confirm_score"),
           "min_net_score":    ("scoring","min_net_score"),
           "sl_mult":          ("risk","sl_mult"),
           "tp1_mult":         ("risk","tp1_mult"),
           "tp2_mult":         ("risk","tp2_mult"),
           "base_cooldown":    ("protection","base_cooldown")}
    for k,v in params.items():
        if k not in MAP: continue
        sec,attr = MAP[k]
        sub = getattr(cfg, sec)
        try: setattr(sub, attr, type(getattr(sub,attr))(v))
        except: pass
    return cfg

def analyze_fresh(df_raw, params=None):
    """Always creates a fresh engine + resets state. The ONLY correct way for WF/optimizer."""
    from core.gold_engine import GoldEngine
    eng = GoldEngine(make_cfg(params))
    eng.reset()   # belt-and-suspenders (also called inside analyze)
    return eng.analyze(df_raw.copy())

# ── WALK-FORWARD ──────────────────────────────────────────────────────────────

def walk_forward(df_raw, train_bars=2000, test_bars=500, step_bars=500,
                 params=None, verbose=True):
    """
    KEY FIX: takes RAW ohlcv and re-analyzes each fold independently.
    Previous version took pre-analyzed df and ignored params entirely.
    """
    from core.backtest import run_backtest
    n = len(df_raw)
    folds, oos_pnls, is_pfs, oos_pfs = [], [], [], []
    fold, start = 0, 0
    while start + train_bars + test_bars <= n:
        te = start + train_bars
        te2 = min(te + test_bars, n)
        df_tr = analyze_fresh(df_raw.iloc[start:te].copy(),  params)
        df_ts = analyze_fresh(df_raw.iloc[te:te2].copy(), params)
        ir = run_backtest(df_tr, max_hold_bars=96)
        or_ = run_backtest(df_ts, max_hold_bars=96)
        fr = {"fold":fold,
              "train_start":str(df_raw.index[start])[:19],
              "test_start": str(df_raw.index[te])[:19],
              "is_trades":ir.total_trades, "is_wr":ir.win_rate,
              "is_pf":ir.profit_factor, "is_ev":ir.expectancy_rr,
              "oos_trades":or_.total_trades, "oos_wr":or_.win_rate,
              "oos_pf":or_.profit_factor, "oos_ev":or_.expectancy_rr}
        folds.append(fr)
        oos_pnls.extend([t.pnl_rr for t in or_.trades])
        if ir.total_trades  >= 3: is_pfs.append(min(ir.profit_factor,  10))
        if or_.total_trades >= 2: oos_pfs.append(min(or_.profit_factor, 10))
        if verbose:
            pf = f"{or_.profit_factor:.2f}" if or_.profit_factor != float("inf") else "inf"
            print(f"  Fold {fold+1}: IS_PF={ir.profit_factor:.2f} ({ir.total_trades}t) | "
                  f"OOS_PF={pf} ({or_.total_trades}t) WR={or_.win_rate:.1f}% EV={or_.expectancy_rr:+.3f}R")
        start += step_bars; fold += 1

    avg_is  = float(np.mean([p for p in is_pfs  if p > 0])) if is_pfs  else 0.0
    avg_oos = float(np.mean([p for p in oos_pfs if p > 0])) if oos_pfs else 0.0
    wf_eff  = round(avg_oos / avg_is, 3) if avg_is > 0 else 0.0
    oos_wins = sum(1 for p in oos_pnls if p > 0)

    # t-test significance
    sig = "N/A (need >=5 trades)"
    if len(oos_pnls) >= 5:
        arr = np.array(oos_pnls)
        t = np.mean(arr) / (np.std(arr) / np.sqrt(len(arr)) + 1e-9)
        sig = f"t={t:.2f} ({'SIGNIFICANT' if abs(t) > 2 else 'not significant'})"

    return {"folds":folds, "total_folds":len(folds),
            "wf_efficiency":wf_eff, "avg_is_pf":round(avg_is,2),
            "avg_oos_pf":round(avg_oos,2), "total_oos_trades":len(oos_pnls),
            "oos_win_rate":round(oos_wins/len(oos_pnls)*100,1) if oos_pnls else 0.0,
            "oos_expectancy":round(float(np.mean(oos_pnls)),3) if oos_pnls else 0.0,
            "oos_total_rr":round(float(sum(oos_pnls)),2) if oos_pnls else 0.0,
            "significance":sig, "params":params or {}}

# ── SCORING ───────────────────────────────────────────────────────────────────

def composite_score(bt):
    """EV x WR x min(PF,3) x log10(n) x dd_penalty — penalises small-sample luck."""
    if bt.total_trades < 1: return -999.0
    ev = bt.expectancy_rr
    if ev <= 0: return ev
    pf    = min(bt.profit_factor if bt.profit_factor != float("inf") else 3.0, 3.0)
    wr    = bt.win_rate / 100.0
    dd_p  = max(0.1, 1 - bt.max_drawdown_rr / 10.0)
    # Bayesian shrinkage: n/(n+20) penalises small samples more than log10
    shrink = bt.total_trades / (bt.total_trades + 20)
    return round(ev * wr * pf * shrink * dd_p, 4)

# ── OPTIMIZER ─────────────────────────────────────────────────────────────────

PARAM_GRID = {"min_confirm_score":[10,12,14,16,18],
              "min_net_score":    [4,5,6,8],
              "sl_mult":          [1.0,1.2,1.5,1.8],
              "tp1_mult":         [1.5,2.0,2.5,3.0],
              "base_cooldown":    [3,4,6,8]}

FAST_GRID  = {"min_confirm_score":[10,13,16],
              "min_net_score":    [4,6],
              "sl_mult":          [1.2,1.5],
              "tp1_mult":         [1.8,2.2],
              "base_cooldown":    [3,5]}

# ── Parallel worker globals ────────────────────────────────────────────────────
# Cada worker spawneado recibe df_raw UNA sola vez via initializer (no por tarea).

_WORKER_DF   = None   # DataFrame compartido en cada proceso worker
_WORKER_KEYS = None

def _worker_init(df_bytes: bytes):
    """
    Corre una vez por worker al arrancar:
      1. Fuerza BLAS single-thread (evita contención entre procesos)
      2. Pre-importa todos los módulos pesados (pandas, numpy, engine, backtest)
      3. Deserializa df_raw en memoria local — nunca se vuelve a pickle por tarea
    """
    global _WORKER_DF
    import pickle, os, warnings
    warnings.filterwarnings("ignore")

    # BLAS single-thread: cada proceso ya es paralelo, threads internos solo compiten
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"

    # Pre-importar módulos pesados para que el primer task no tenga cold-start
    import numpy, pandas                                # noqa: F401
    import core.gold_engine, core.indicators           # noqa: F401
    import core.backtest, core.quant                   # noqa: F401
    import modules.session_intel                       # noqa: F401

    _WORKER_DF = pickle.loads(df_bytes)


def _eval_worker(args):
    """Worker por tarea — recibe solo (keys, combo, min_trades), usa _WORKER_DF global."""
    global _WORKER_DF
    keys, combo, min_trades = args
    from core.backtest import run_backtest
    params = dict(zip(keys, combo))
    try:
        df_a  = analyze_fresh(_WORKER_DF, params)
        bt    = run_backtest(df_a, max_hold_bars=96)
        if bt.total_trades < min_trades:
            return None
        score = composite_score(bt)
        pf    = bt.profit_factor if bt.profit_factor != float("inf") else 999.0
        return {**params, "trades":bt.total_trades, "win_rate":bt.win_rate,
                "profit_factor":round(pf,2), "expectancy_rr":bt.expectancy_rr,
                "total_rr":bt.total_pnl_rr, "max_dd":bt.max_drawdown_rr,
                "sharpe":bt.sharpe, "composite":score}
    except Exception as e:
        log.debug(f"combo {params}: {e}")
        return None


def _eval_combo_worker(args):
    """Fallback secuencial — recibe df_raw explícito."""
    df_raw, keys, combo, min_trades = args
    from core.backtest import run_backtest
    params = dict(zip(keys, combo))
    try:
        df_a  = analyze_fresh(df_raw, params)
        bt    = run_backtest(df_a, max_hold_bars=96)
        if bt.total_trades < min_trades:
            return None
        score = composite_score(bt)
        pf    = bt.profit_factor if bt.profit_factor != float("inf") else 999.0
        return {**params, "trades":bt.total_trades, "win_rate":bt.win_rate,
                "profit_factor":round(pf,2), "expectancy_rr":bt.expectancy_rr,
                "total_rr":bt.total_pnl_rr, "max_dd":bt.max_drawdown_rr,
                "sharpe":bt.sharpe, "composite":score}
    except Exception as e:
        log.debug(f"combo {params}: {e}")
        return None


def optimize_params(df_raw, grid=None, min_trades=8, verbose=True):
    import multiprocessing as _mp
    import pickle as _pickle
    import time as _time

    if grid is None: grid = FAST_GRID
    keys   = list(grid.keys())
    combos = list(itertools.product(*[grid[k] for k in keys]))
    total  = len(combos)
    n_cores = max(1, _mp.cpu_count() - 1)

    if verbose:
        print(f"\n[Optimizer] {total} combinations, fresh analysis each")
        print(f"[Optimizer] Min trades: {min_trades}, Scoring: composite")
        if n_cores > 1:
            print(f"[Optimizer] Parallel: {n_cores} workers "
                  f"(spawn + initializer, df serializado 1 vez/worker)\n")
        else:
            print(f"[Optimizer] Single-threaded\n")

    results    = []
    best_score = -float("inf")
    best_r     = None
    t0         = _time.time()
    prog_step  = max(1, total // 12)

    def _show_progress(done):
        elapsed = _time.time() - t0
        eta     = elapsed / done * (total - done) if done else 0
        bp      = {k: best_r[k] for k in keys} if best_r else {}
        print(f"  [{done:4d}/{total}]  valid={len(results):<4d}  "
              f"best={best_score:.4f}  ETA {eta:.0f}s  {bp}")

    if n_cores > 1:
        # Serializar df_raw UNA vez → se envía a cada worker en el init
        df_bytes   = _pickle.dumps(df_raw, protocol=4)
        task_args  = [(keys, c, min_trades) for c in combos]

        # spawn: proceso limpio, sin riesgo de deadlock BLAS/numpy
        ctx = _mp.get_context("spawn")
        with ctx.Pool(n_cores,
                      initializer=_worker_init,
                      initargs=(df_bytes,)) as pool:
            for done, result in enumerate(
                    pool.imap_unordered(_eval_worker, task_args, chunksize=4), 1):
                if result is not None:
                    results.append(result)
                    if result["composite"] > best_score:
                        best_score = result["composite"]
                        best_r     = result
                if verbose and done % prog_step == 0:
                    _show_progress(done)
    else:
        for done, combo in enumerate(combos, 1):
            result = _eval_combo_worker((df_raw, keys, combo, min_trades))
            if result is not None:
                results.append(result)
                if result["composite"] > best_score:
                    best_score = result["composite"]
                    best_r     = result
            if verbose and done % prog_step == 0:
                _show_progress(done)

    if not results: return {"error":"No valid combos","results":[]}

    df_res = pd.DataFrame(results).sort_values("composite", ascending=False)
    best   = df_res.iloc[0]
    best_params = {k: best[k] for k in keys}
    best_score  = float(best["composite"])

    if verbose:
        print(f"\n[Optimizer] {len(results)}/{total} valid combos")
        print(f"\n  TOP 5:")
        header = f"  {'n':>4}  {'WR%':>5}  {'PF':>5}  {'EV':>7}  {'COMP':>7}  PARAMS"
        print(header); print("  " + "─"*70)
        for _, r in df_res.head(5).iterrows():
            pstr = "  ".join(f"{k}={r[k]}" for k in keys)
            print(f"  {r.trades:4.0f}  {r.win_rate:5.1f}  {r.profit_factor:5.2f}  "
                  f"{r.expectancy_rr:+7.3f}  {r.composite:7.4f}  {pstr}")
        print(f"\n  RECOMMENDED: {best_params}")

    return {"best_params":best_params, "best_score":best_score,
            "results":df_res.head(20).to_dict(orient="records"),
            "total_tested":len(results)}

# ── MONTE CARLO ───────────────────────────────────────────────────────────────

def monte_carlo(trades, iterations=2000):
    if not trades: return {}
    pnls = [getattr(t,"pnl_rr",t) for t in trades]
    rng  = np.random.default_rng(42)
    all_eq, all_dd = [], []
    for _ in range(iterations):
        seq  = rng.permutation(pnls)
        eq   = np.cumsum(seq)
        peak = np.maximum.accumulate(eq)
        all_dd.append(float((peak-eq).max()))
        all_eq.append(float(eq[-1]))
    return {"iterations":iterations, "n_trades":len(pnls),
            "equity_mean":round(float(np.mean(all_eq)),2),
            "equity_p5":  round(float(np.percentile(all_eq,5)),2),
            "equity_p95": round(float(np.percentile(all_eq,95)),2),
            "dd_p95":     round(float(np.percentile(all_dd,95)),2),
            "dd_worst":   round(float(np.max(all_dd)),2),
            "prob_positive":  round(sum(1 for e in all_eq if e>0)/iterations*100,1),
            "prob_dd_gt_5R":  round(sum(1 for d in all_dd if d>5) /iterations*100,1),
            "prob_dd_gt_10R": round(sum(1 for d in all_dd if d>10)/iterations*100,1)}

# ── HTML REPORT ───────────────────────────────────────────────────────────────

def save_html(bt, mc=None, wf=None, out="backtest_report.html"):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("[Report] pip install plotly"); return
    fig = make_subplots(rows=3,cols=2,
        subplot_titles=["Equity Curve (R)","P&L Distribution",
                        "WR by Quality","WR by Session",
                        "Exit Reasons","WF Fold Comparison"],
        specs=[[{"type":"scatter"},{"type":"histogram"}],
               [{"type":"bar"},{"type":"bar"}],
               [{"type":"pie"},{"type":"bar"}]])
    eq = bt.equity_curve
    if eq:
        fig.add_trace(go.Scatter(y=eq,mode="lines",name="Equity",
            line=dict(color="#00E5A0",width=1.5)),row=1,col=1)
        if mc:
            x=list(range(len(eq)))
            fig.add_trace(go.Scatter(x=x,y=[mc["equity_p95"]]*len(eq),
                mode="lines",name="MC 95%",line=dict(color="rgba(255,209,102,.3)",dash="dash")),row=1,col=1)
            fig.add_trace(go.Scatter(x=x,y=[mc["equity_p5"]]*len(eq),
                mode="lines",name="MC 5%",line=dict(color="rgba(255,69,96,.3)",dash="dash"),
                fill="tonexty",fillcolor="rgba(200,200,200,.04)"),row=1,col=1)
    pnls=[t.pnl_rr for t in bt.trades]
    if pnls:
        fig.add_trace(go.Histogram(x=pnls,nbinsx=25,name="P&L",
            marker_color=["#00E5A0" if p>0 else "#FF4560" for p in pnls]),row=1,col=2)
    for attr,r,c in [("by_quality",2,1),("by_session",2,2)]:
        d=getattr(bt,attr,{})
        if d:
            cats=list(d.keys()); wrs=[d[k]["win_rate"] for k in cats]; ns=[d[k]["n"] for k in cats]
            fig.add_trace(go.Bar(x=cats,y=wrs,text=[f"n={n}" for n in ns],
                textposition="outside",name=attr,
                marker_color=["#00E5A0" if w>=50 else "#FF4560" for w in wrs]),row=r,col=c)
    rc={};
    for t in bt.trades: rc[t.exit_reason]=rc.get(t.exit_reason,0)+1
    if rc:
        clr={"TP2":"#00E5A0","TP1":"#69F0AE","SL":"#FF4560","SL_TRAIL":"#FF8C42","EOD":"#7A92B0"}
        fig.add_trace(go.Pie(labels=list(rc.keys()),values=list(rc.values()),
            marker_colors=[clr.get(k,"#888") for k in rc]),row=3,col=1)
    if wf and wf.get("folds"):
        fs=wf["folds"]; xs=[f"F{f['fold']+1}" for f in fs]
        fig.add_trace(go.Bar(x=xs,y=[min(f["is_pf"],5) for f in fs],name="IS PF",marker_color="#00B4D8"),row=3,col=2)
        fig.add_trace(go.Bar(x=xs,y=[min(f["oos_pf"],5) for f in fs],name="OOS PF",marker_color="#FFD166"),row=3,col=2)
    fig.update_layout(template="plotly_dark",height=950,
        title=f"Gold Elite V6.1 | {bt.total_trades}t WR={bt.win_rate:.1f}% EV={bt.expectancy_rr:+.3f}R PF={bt.profit_factor:.2f}",
        paper_bgcolor="#070B14",plot_bgcolor="#0C1220",
        font=dict(family="JetBrains Mono,monospace",size=11,color="#C0CDE0"))
    fig.write_html(out); print(f"[Report] saved -> {out}")

# ── CLI ───────────────────────────────────────────────────────────────────────

def fetch_data_ib(days: int = 60, bar_size: str = "5 mins") -> pd.DataFrame:
    """
    Fetch GC futures OHLCV from IB Gateway (must be running).
    Falls back to yfinance if IB connection fails.
    """
    try:
        from config import Config
        from core.ib_client import IBClient
        cfg = Config()
        client = IBClient(cfg)
        print(f"Connecting to IB Gateway ({cfg.ib.host}:{cfg.ib.port})...")
        if not client.connect():
            raise RuntimeError("IB connection failed")
        df = client.fetch_gc_for_backtest(days=days, bar_size=bar_size)
        client.disconnect()
        if df.empty:
            raise RuntimeError("IB returned empty data")
        print(f"  [IB] Got {len(df)} GC bars  {df.index[0].date()} -> {df.index[-1].date()}")
        return df
    except Exception as e:
        print(f"  [IB] Failed: {e}  — falling back to yfinance")
        return fetch_data("GC=F", days)


def diagnose_signals(df_raw, params=None):
    """
    Show WHY signals are NOT firing — which filter blocks the most bars.
    Instruments the engine to count: cooldown blocks, kill-zone blocks,
    Gate-1 misses, Gate-2 misses, and actual signals.
    """
    from core.gold_engine import GoldEngine
    eng = GoldEngine(make_cfg(params))
    eng.reset()
    df_a = eng.analyze(df_raw.copy())

    n = len(df_a)
    cols_long  = ["long_signal",  "gate1_bull", "gate2_bull",
                  "in_kill_zone", "cooldown_active"]
    cols_short = ["short_signal", "gate1_bear", "gate2_bear",
                  "in_kill_zone", "cooldown_active"]

    def _pct(mask): return mask.sum(), round(mask.sum() / n * 100, 1)

    print("\n" + "─"*60)
    print("  SIGNAL DIAGNOSTIC")
    print("─"*60)
    print(f"  Total bars:           {n:>6}")

    # Check which columns exist (some may not be exposed by engine)
    has = {c: c in df_a.columns for c in
           ["long_signal","short_signal","gate1_bull","gate1_bear",
            "gate2_bull","gate2_bear","in_kill_zone","cooldown_active",
            "session_str","vol_state","market_regime","net_score"]}

    if has["long_signal"]:
        nl, nlp = _pct(df_a["long_signal"].fillna(False).astype(bool))
        ns, nsp = _pct(df_a["short_signal"].fillna(False).astype(bool))
        print(f"  Long  signals:        {nl:>6}  ({nlp}%)")
        print(f"  Short signals:        {ns:>6}  ({nsp}%)")

    if has["gate1_bull"]:
        g1l, g1lp = _pct(df_a["gate1_bull"].fillna(False).astype(bool))
        g1s, g1sp = _pct(df_a["gate1_bear"].fillna(False).astype(bool))
        print(f"  Gate-1 bull pass:     {g1l:>6}  ({g1lp}%)")
        print(f"  Gate-1 bear pass:     {g1s:>6}  ({g1sp}%)")

    if has["gate2_bull"]:
        g2l, g2lp = _pct(df_a["gate2_bull"].fillna(False).astype(bool))
        g2s, g2sp = _pct(df_a["gate2_bear"].fillna(False).astype(bool))
        print(f"  Gate-2 bull pass:     {g2l:>6}  ({g2lp}%)")
        print(f"  Gate-2 bear pass:     {g2s:>6}  ({g2sp}%)")

    if has["in_kill_zone"]:
        nkz, nkzp = _pct(df_a["in_kill_zone"].fillna(False).astype(bool))
        print(f"  Kill-zone blocked:    {nkz:>6}  ({nkzp}%)")

    if has["cooldown_active"]:
        ncd, ncdp = _pct(df_a["cooldown_active"].fillna(False).astype(bool))
        print(f"  Cooldown blocked:     {ncd:>6}  ({ncdp}%)")

    if has["net_score"]:
        ns_arr = df_a["net_score"].fillna(0)
        print(f"  net_score median:     {ns_arr.median():>6.1f}")
        print(f"  net_score mean:       {ns_arr.mean():>6.1f}")
        cfg_tmp = make_cfg(params)
        min_net = getattr(cfg_tmp.scoring, "min_net_score", 5)
        min_cnf = getattr(cfg_tmp.scoring, "min_confirm_score", 14)
        print(f"  min_net_score:        {min_net:>6}  (bars above: {(ns_arr >= min_net).sum()})")
        print(f"  min_confirm_score:    {min_cnf:>6}")

    if has["session_str"]:
        print("\n  Signals by session:")
        sig_mask = (df_a.get("long_signal", pd.Series(False, index=df_a.index)).fillna(False) |
                    df_a.get("short_signal", pd.Series(False, index=df_a.index)).fillna(False))
        for sess, grp in df_a.groupby("session_str"):
            s_in_sess = sig_mask.loc[grp.index].sum()
            print(f"    {str(sess)[:16]:<16} bars={len(grp):>5}  signals={s_in_sess:>4}")

    if has["vol_state"]:
        print("\n  Signals by vol_state:")
        sig_mask = (df_a.get("long_signal", pd.Series(False, index=df_a.index)).fillna(False) |
                    df_a.get("short_signal", pd.Series(False, index=df_a.index)).fillna(False))
        for vs, grp in df_a.groupby("vol_state"):
            s_in_vs = sig_mask.loc[grp.index].sum()
            print(f"    {str(vs)[:8]:<8} bars={len(grp):>5}  signals={s_in_vs:>4}")

    print("─"*60)
    return df_a


def main():
    ap = argparse.ArgumentParser(description="Gold Elite V6.1 WF+Optimizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  python run_optimize.py --days 30\n"
                "  python run_optimize.py --days 60 --optimize\n"
                "  python run_optimize.py --days 90 --optimize --monte --html\n"
                "  python run_optimize.py --days 60 --ib          # IB GC futures data\n"
                "  python run_optimize.py --days 30 --diagnose    # why signals are blocked"))
    ap.add_argument("--days",     type=int, default=30)
    ap.add_argument("--train",    type=int, default=0)
    ap.add_argument("--test",     type=int, default=0)
    ap.add_argument("--step",     type=int, default=0)
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--fast",     action="store_true")
    ap.add_argument("--monte",    action="store_true")
    ap.add_argument("--html",     action="store_true")
    ap.add_argument("--demo",     action="store_true")
    ap.add_argument("--ib",       action="store_true",
                    help="Use IB Gateway GC futures data instead of yfinance")
    ap.add_argument("--diagnose", action="store_true",
                    help="Show why signals are blocked (gate/cooldown/session breakdown)")
    ap.add_argument("--ticker",   default="GC=F")
    ap.add_argument("--out",      default="wf_results.json")
    args = ap.parse_args()

    if args.demo:
        df_raw = make_demo(5000)
    elif args.ib:
        df_raw = fetch_data_ib(args.days)
    else:
        df_raw = fetch_data(args.ticker, args.days)
    n = len(df_raw)

    # Auto-size windows: 60/20/20 split with minimums
    train = args.train or max(500,  int(n * 0.60))
    test  = args.test  or max(200,  int(n * 0.20))
    step  = args.step  or max(200,  int(n * 0.20))
    if n < train + test:
        train = max(200, n // 2); test = max(100, n // 4); step = test
    min_t_wf  = max(3, n // 5000)
    min_t_opt = max(5, n // 2000)

    # Baseline analysis
    if args.diagnose:
        print(f"\nRunning signal diagnostic (--diagnose)...")
        df_a = diagnose_signals(df_raw)
    else:
        print(f"\nAnalyzing with default params...")
        df_a = analyze_fresh(df_raw)
    nl = int(df_a["long_signal"].sum()); ns = int(df_a["short_signal"].sum())
    print(f"  Signals: {nl} long  {ns} short  ({(nl+ns)/n*100:.2f}% rate)")
    if nl + ns < 3:
        print("  WARNING: Very few signals. Try --days 60+ or --demo")

    results = {}

    # Walk-forward
    print(f"\nWalk-Forward: train={train}, test={test}, step={step}")
    wf = walk_forward(df_raw, train, test, step, verbose=True)
    results["walk_forward"] = wf
    print(f"\n  WF SUMMARY")
    print(f"  Folds:           {wf['total_folds']}")
    print(f"  WF Efficiency:   {wf['wf_efficiency']:.2f}  "
          f"({'ROBUST' if wf['wf_efficiency']>=0.7 else 'WEAK'})")
    print(f"  IS avg PF:       {wf['avg_is_pf']:.2f}")
    print(f"  OOS avg PF:      {wf['avg_oos_pf']:.2f}")
    print(f"  OOS trades:      {wf['total_oos_trades']}")
    print(f"  OOS win rate:    {wf['oos_win_rate']:.1f}%")
    print(f"  OOS expectancy:  {wf['oos_expectancy']:+.3f}R")
    print(f"  OOS total P&L:   {wf['oos_total_rr']:+.2f}R")
    print(f"  Significance:    {wf['significance']}")
    if wf['total_oos_trades'] < 10:
        print(f"  NOTE: {wf['total_oos_trades']} OOS trades is too few. Use --days 60+ for reliable stats.")

    # Optimization
    if args.optimize:
        grid = FAST_GRID if args.fast else PARAM_GRID
        nc = len(list(itertools.product(*grid.values())))
        print(f"\nOptimizer: {nc} combos, min_trades={min_t_opt}")
        opt = optimize_params(df_raw, grid, min_trades=min_t_opt, verbose=True)
        results["optimization"] = opt
        if opt.get("best_params"):
            print(f"\nRe-running WF with optimized params...")
            wf_opt = walk_forward(df_raw, train, test, step,
                                  params=opt["best_params"], verbose=False)
            results["wf_optimized"] = wf_opt
            print(f"  Optimized WF: OOS PF={wf_opt['avg_oos_pf']:.2f}  "
                  f"WR={wf_opt['oos_win_rate']:.1f}%  "
                  f"EV={wf_opt['oos_expectancy']:+.3f}R  "
                  f"WF-eff={wf_opt['wf_efficiency']:.2f}")
            # Save to YAML
            yp = os.path.join(os.path.dirname(__file__), "gold_config.yaml")
            if os.path.exists(yp):
                try:
                    import yaml
                    with open(yp) as f: cy = yaml.safe_load(f) or {}
                    for k,v in opt["best_params"].items():
                        if k in ("min_confirm_score","min_net_score"):
                            cy.setdefault("scoring",{})[k] = v
                        elif k in ("sl_mult","tp1_mult","tp2_mult"):
                            cy.setdefault("risk",{})[k] = v
                        elif k == "base_cooldown":
                            cy.setdefault("protection",{})[k] = v
                    with open(yp,"w") as f: yaml.dump(cy,f,default_flow_style=False)
                    print(f"  Params saved -> gold_config.yaml")
                except ImportError:
                    print("  (pip install pyyaml to auto-save params)")

    # Monte Carlo
    if args.monte:
        from core.backtest import run_backtest
        bt2 = run_backtest(df_a, max_hold_bars=96)
        print(f"\nMonte Carlo: {len(bt2.trades)} trades x 2000 iterations...")
        mc = monte_carlo(bt2.trades, 2000)
        results["monte_carlo"] = mc
        print(f"  Equity 5/95%:     {mc['equity_p5']:+.1f} / {mc['equity_p95']:+.1f}R")
        print(f"  Max DD 95th pct:  {mc['dd_p95']:.2f}R  (worst: {mc['dd_worst']:.2f}R)")
        print(f"  Prob profitable:  {mc['prob_positive']:.1f}%")
        print(f"  P(DD > 5R):       {mc['prob_dd_gt_5R']:.1f}%")
        print(f"  P(DD > 10R):      {mc['prob_dd_gt_10R']:.1f}%")

    # HTML report
    if args.html:
        from core.backtest import run_backtest
        bt2 = run_backtest(df_a, max_hold_bars=96)
        save_html(bt2, results.get("monte_carlo"), wf)

    with open(args.out,"w") as f: json.dump(results,f,indent=2,default=str)
    print(f"\nResults saved -> {args.out}")

if __name__ == "__main__":
    main()
