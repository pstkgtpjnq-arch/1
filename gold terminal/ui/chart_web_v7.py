"""
Gold Elite V7 — Web Chart Server (Bloomberg Terminal Edition)
═══════════════════════════════════════════════════════════════════
Replaces chart_web.py with the new V7 Bloomberg-style terminal.

Usage: Same as chart_web.py — drop-in replacement.
  In ui/terminal.py: from ui.chart_web_v7 import render_chart, push_chart_data
"""
from __future__ import annotations
import asyncio, json, logging, math, os, shutil, threading, time, webbrowser
from typing import Any
import pandas as pd
from rich.panel import Panel
from rich.text import Text

log = logging.getLogger("gold_terminal")

HTTP_PORT    = 8765
WS_PORT      = 8766
MAX_PUSH_HZ  = 10
MAX_BARS_WS  = 400
VOL_BARS     = "▁▂▃▄▅▆▇█"

_clients:        set    = set()
_bg_loop:        Any    = None
_latest_payload: Any    = None
_last_push_ts:   float  = 0.0
_server_started: bool   = False
_browser_opened: bool   = False

def _load_html() -> str:
    """Load the V7 HTML template from file."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "gold_terminal_v7.html")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    # Fallback: try parent dirs
    for p in [os.path.join(here, "..", "gold_terminal_v7.html"),
              os.path.join(here, "..", "..", "gold_terminal_v7.html")]:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                return f.read()
    raise FileNotFoundError("gold_terminal_v7.html not found. Place it next to chart_web_v7.py")

def _find_free_port(start: int) -> int:
    import socket
    for port in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start

async def _ws_handler(ws, path=None):
    _clients.add(ws)
    try:
        if _latest_payload:
            await ws.send(json.dumps(_latest_payload))
        async for _ in ws:
            pass
    except Exception:
        pass
    finally:
        _clients.discard(ws)

async def _broadcast(payload: dict):
    if not _clients:
        return
    msg = json.dumps(payload)
    dead: set = set()
    for ws in list(_clients):
        try:
            await ws.send(msg)
        except Exception:
            dead.add(ws)
    _clients.difference_update(dead)

def _run_bg_loop():
    global _bg_loop, HTTP_PORT, WS_PORT
    try:
        import websockets
    except ImportError:
        log.error("chart_web_v7: websockets not installed — pip install websockets")
        return

    import http.server, socketserver

    _bg_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_bg_loop)
    HTTP_PORT = _find_free_port(8765)
    WS_PORT   = _find_free_port(HTTP_PORT + 1)

    try:
        html_src = _load_html()
    except FileNotFoundError as e:
        log.error(str(e))
        return

    html_bytes = html_src.replace("__WS_PORT__", str(WS_PORT)).encode("utf-8")

    class _H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self.send_error(404)

    class _S(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    httpd = _S(("127.0.0.1", HTTP_PORT), _H)

    async def _main():
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, httpd.serve_forever)
        async with websockets.serve(_ws_handler, "127.0.0.1", WS_PORT):
            log.info("Gold Elite V7 Terminal → http://127.0.0.1:%d", HTTP_PORT)
            await asyncio.Future()

    _bg_loop.run_until_complete(_main())

def _ensure_server():
    global _server_started, _browser_opened
    if _server_started:
        return
    _server_started = True
    threading.Thread(target=_run_bg_loop, name="chart-web-v7", daemon=True).start()
    time.sleep(0.65)
    if not _browser_opened:
        _browser_opened = True
        try:
            webbrowser.open(f"http://127.0.0.1:{HTTP_PORT}")
        except Exception:
            pass

def _fv(x) -> float:
    try:
        v = float(x)
        return 0.0 if math.isnan(v) else v
    except Exception:
        return 0.0

def _bv(x) -> bool:
    try: return bool(x)
    except Exception: return False

def push_chart_data(
    df:            pd.DataFrame,
    forming_bar:   dict|None  = None,
    bid:           float|None = None,
    ask:           float|None = None,
    daily_levels:  dict|None  = None,
    trade:         dict|None  = None,
    atr:           float      = 0.0,
    regime:        str        = "TRANSITION",
    session:       str        = "—",
) -> None:
    global _latest_payload, _last_push_ts
    _ensure_server()
    if df is None or df.empty or len(df) < 2:
        return
    now = time.monotonic()
    if now - _last_push_ts < 1.0 / MAX_PUSH_HZ:
        return
    _last_push_ts = now

    tail = df.tail(MAX_BARS_WS)
    candles = []
    for ts, row in tail.iterrows():
        t_epoch = int(ts.timestamp()) if hasattr(ts, "timestamp") else 0
        is_long  = _bv(row.get("long_signal",  False))
        is_short = _bv(row.get("short_signal", False))
        candles.append({
            "t":    t_epoch,
            "o":    _fv(row.get("open")),
            "h":    _fv(row.get("high")),
            "l":    _fv(row.get("low")),
            "c":    _fv(row.get("close")),
            "v":    _fv(row.get("volume", 0)),
            "ema9": _fv(row.get("ema_fast", float("nan"))),
            "ema21":_fv(row.get("ema_mid",  float("nan"))),
            "ema50":_fv(row.get("ema_slow", float("nan"))),
            "vwap": _fv(row.get("vwap",     float("nan"))),
            "bbu":  _fv(row.get("bb_upper", float("nan"))),
            "bbl":  _fv(row.get("bb_lower", float("nan"))),
            "ob_bull": _bv(row.get("in_bull_ob", False)),
            "ob_bear": _bv(row.get("in_bear_ob", False)),
            "sh":   _bv(row.get("is_swing_high", False)),
            "sl2":  _bv(row.get("is_swing_low",  False)),
            "kz_ny":  _bv(row.get("kz_ny_overlap",   False)),
            "kz_ldn": _bv(row.get("kz_london_open",  False)),
            "kz_asia":_bv(row.get("kz_asian_sweep",  False)),
            "long_sig":  is_long,
            "short_sig": is_short,
            "sig_qual":  str(row.get("quality_long", "")  if is_long  else row.get("quality_short", "")),
            "sig_mod":   str(row.get("active_module_bull","") if is_long else row.get("active_module_bear","")),
            "sig_sl":    _fv(row.get("sl_long",  0) if is_long  else row.get("sl_short",  0)),
            "sig_tp1":   _fv(row.get("tp1_long", 0) if is_long  else row.get("tp1_short", 0)),
            "sig_tp2":   _fv(row.get("tp2_long", 0) if is_long  else row.get("tp2_short", 0)),
            "net":  int(row.get("net_score", 0)) if "net_score" in row.index else 0,
            # Extra for V7 panel
            "rsi":   _fv(row.get("rsi",  float("nan"))),
            "adx":   _fv(row.get("adx_val", float("nan"))),
            "stoch": _fv(row.get("stoch_k", float("nan"))),
            "chop":  _fv(row.get("chop_ci", float("nan"))),
            "rvol":  _fv(row.get("rvol",   float("nan"))),
            "struct_bull": int(row.get("struct_bull_score", 0)) if "struct_bull_score" in row.index else 0,
            "struct_bear": int(row.get("struct_bear_score", 0)) if "struct_bear_score" in row.index else 0,
            "conf_bull": int(row.get("final_bull_score", 0)) if "final_bull_score" in row.index else 0,
            "conf_bear": int(row.get("final_bear_score", 0)) if "final_bear_score" in row.index else 0,
            "total_bull": int(row.get("total_bull", 0)) if "total_bull" in row.index else 0,
            "total_bear": int(row.get("total_bear", 0)) if "total_bear" in row.index else 0,
        })

    fb = None
    if forming_bar and forming_bar.get("close"):
        lc = float(df["close"].iloc[-1])
        fb = {"t":0,"o":_fv(forming_bar.get("open",lc)),"h":_fv(forming_bar.get("high",lc)),
              "l":_fv(forming_bar.get("low",lc)),"c":_fv(forming_bar.get("close",lc)),
              "v":_fv(forming_bar.get("volume",0))}

    dl = daily_levels or {}
    payload = {
        "candles": candles, "forming": fb,
        "levels": {
            "daily_open":    _fv(dl.get("daily_open",    0)) or None,
            "prev_day_high": _fv(dl.get("prev_day_high", 0)) or None,
            "prev_day_low":  _fv(dl.get("prev_day_low",  0)) or None,
            "weekly_open":   _fv(dl.get("weekly_open",   0)) or None,
        },
        "trade": trade or {}, "bid": bid, "ask": ask,
        "atr": atr, "regime": regime, "session": session,
    }
    _latest_payload = payload
    if _bg_loop is not None and _bg_loop.is_running():
        asyncio.run_coroutine_threadsafe(_broadcast(payload), _bg_loop)

def render_chart(
    df: pd.DataFrame,
    n_bars: int = 70,
    sl: float|None = None, tp1: float|None = None, tp2: float|None = None,
    entry: float|None = None, direction: str|None = None,
    width: int|None = None, height: int|None = None,
    forming_bar: dict|None = None, bid: float|None = None, ask: float|None = None,
    daily_levels: dict|None = None, volume_profile: Any = None,
) -> Panel:
    atr_val = 0.0
    if df is not None and not df.empty and "atr" in df.columns:
        try:
            v = float(df["atr"].iloc[-1])
            if not math.isnan(v): atr_val = v
        except Exception: pass

    if df is not None and not df.empty:
        push_chart_data(df=df, forming_bar=forming_bar, bid=bid, ask=ask,
            daily_levels=daily_levels,
            trade={"sl":sl,"tp1":tp1,"tp2":tp2,"entry":entry,"direction":direction},
            atr=atr_val)

    body = Text(no_wrap=True)
    if df is None or df.empty or len(df) < 3:
        body.append("  Waiting for data…", style="dim")
        return Panel(body, title="◈ GOLD V7 · XAU/USD", border_style="yellow", padding=(0,0))

    tw, _ = shutil.get_terminal_size(fallback=(180, 46))
    sw = max(30, tw - 24)
    lc = df.iloc[-1]; pc = df.iloc[-2]
    price = (_fv(forming_bar["close"]) if forming_bar and forming_bar.get("close") else _fv(lc["close"]))
    chg = price - _fv(pc["close"])
    pct = chg / max(_fv(pc["close"]), 0.01) * 100
    cc = "bright_green" if chg >= 0 else "bright_red"
    ca = "▲" if chg >= 0 else "▼"

    body.append(f"  {ca} {price:,.2f}  ", style=f"bold {cc}")
    body.append(f"({chg:+.2f} / {pct:+.2f}%)", style=cc)
    if bid and ask:
        body.append(f"   Bid:{bid:.2f}  Ask:{ask:.2f}", style="dim")
    body.append("\n\n  ")
    vals = df["close"].tail(sw).values.astype(float)
    mn, mx = vals.min(), vals.max(); rng = mx - mn or 1.0
    for v in vals:
        body.append(VOL_BARS[min(7, int((v - mn) / rng * 8))], style=cc)
    body.append(f"\n\n  [dim]→ V7 Terminal:[/dim]  "
                f"[bold yellow]http://127.0.0.1:{HTTP_PORT}[/bold yellow]  "
                f"[dim](Bloomberg-style — opens automatically)[/dim]")

    atr_s = f"  [dim]ATR:{atr_val:.1f}[/dim]" if atr_val else ""
    pos_s = ""
    if direction:
        dc = "bright_green" if direction == "LONG" else "bright_red"
        pos_s = f"  │  [{dc}]{direction}[/{dc}]"
        if sl:  pos_s += f"  [red]SL:{sl:.0f}[/red]"
        if tp1: pos_s += f"  [green]TP:{tp1:.0f}[/green]"

    title = (f"◈ [bold yellow]GOLD V7[/bold yellow] · XAU/USD  "
             f"[bold]{price:,.2f}[/bold]  [{cc}]{ca}{abs(chg):.2f}[/{cc}]{atr_s}{pos_s}")
    return Panel(body, title=title, border_style="yellow", padding=(0,0))

def sparkline(series: pd.Series, width: int = 20) -> str:
    if series.empty: return "─" * width
    vals = series.tail(width).values.astype(float)
    mn, mx = vals.min(), vals.max(); rng = mx - mn or 1.0
    return "".join(VOL_BARS[min(7, int((v - mn) / rng * 8))] for v in vals)
