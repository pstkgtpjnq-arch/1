"""
Bloomberg-Style Professional Terminal — Gold Elite V6.1 — DEFINITIVE VERSION.

Layout (optimized for ≥160×45 terminals, fits any ≥80×24):

  ┌─ HEADER: Price · Change · Bid/Ask · Session · Time · Connection ─────────────┐
  ├─ CHART (full width candlestick + EMAs + VWAP + signals) ────────────────────-┤
  ├─ SIGNALS ──────────────┬─ VOL PROFILE / BOOKMAP ──┬─ MACRO · CONTEXT ────────┤
  ├─ KEY ZONES · FIB ──────┼─ ORDER FLOW · MANIP ─────┼─ QUANT · SCORE ──────────┤
  ├─ POSITION / STATS ─────────────────────────────────────────────────────────── ┤
  └─ STATUS BAR ────────────────────────────────────────────────────────────────-─┘

Color scheme (professional dark navy):
  Gold:    #FFD54F   Price, headers, key values
  Green:   #00E676   Buy, bullish, positive
  Red:     #FF1744   Sell, bearish, negative
  Blue:    #90CAF9   Panel titles, info
  Dim:     #546E7A   Secondary text
  Alert:   #FFAB40   Warnings, manipulation
  Purple:  #CE93D8   DOM, bookmap
  Cyan:    #80DEEA   POC, quant highlights
  Teal:    #4DB6AC   Fibonacci levels
  White:   #ECEFF1   Important numbers
"""
import logging
import shutil
import sys
from datetime import datetime, timezone
from typing import Optional, List

import numpy as np
import pandas as pd
from rich.console import Console, Group
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config import Config
from modules.session_intel import get_current_session_state
from ui.chart import render_chart, sparkline

log = logging.getLogger("gold_terminal")
console = Console()

# ── ANSI mouse disable/enable ─────────────────────────────────────────────────
# Prevents mouse scroll from generating garbage escape codes in the terminal
_MOUSE_OFF = "\033[?1000l\033[?1002l\033[?1003l\033[?1006l\033[?1015l"
_MOUSE_ON  = "\033[?1000h"

def disable_mouse():
    """Disable terminal mouse event reporting (prevents scroll garbage)."""
    try:
        sys.stdout.write(_MOUSE_OFF)
        sys.stdout.flush()
    except Exception:
        pass

def enable_mouse():
    try:
        sys.stdout.write(_MOUSE_ON)
        sys.stdout.flush()
    except Exception:
        pass


# ── Color constants ───────────────────────────────────────────────────────────
C_GOLD   = "#FFD54F"
C_GREEN  = "#00E676"
C_RED    = "#FF1744"
C_BLUE   = "#90CAF9"
C_DIM    = "#546E7A"
C_ALERT  = "#FFAB40"
C_PURPLE = "#CE93D8"
C_CYAN   = "#80DEEA"
C_TEAL   = "#4DB6AC"
C_WHITE  = "#ECEFF1"
C_ORANGE = "#FF8A65"
BG       = "on #080C14"


# ── Visual helpers ────────────────────────────────────────────────────────────

def _pbar(val: float, max_v: float, w: int = 10, color: str = C_GREEN) -> str:
    """Filled Unicode progress bar."""
    r = min(max(val / max_v, 0.0), 1.0) if max_v else 0.0
    f = int(r * w)
    return f"[{color}]{'█' * f}{'░' * (w - f)}[/{color}]"

def _hbar(val: float, max_v: float, w: int = 12, color: str = C_GREEN) -> str:
    """Heat bar using block characters."""
    r = min(max(val / max_v, 0.0), 1.0) if max_v else 0.0
    f = int(r * w)
    ch = "▓" if r > 0.6 else "▒"
    return f"[{color}]{ch * f}{'░' * (w - f)}[/{color}]"

def _price(v: float, c: str = C_GOLD) -> str:
    return f"[{c}]{v:,.2f}[/{c}]"

def _chg(v: float, suffix: str = "") -> str:
    c = C_GREEN if v >= 0 else C_RED
    a = "▲" if v >= 0 else "▼"
    return f"[{c}]{a}{abs(v):.2f}{suffix}[/{c}]"

def _bias_color(bias: str) -> str:
    if bias == "BULLISH":  return C_GREEN
    if bias == "BEARISH":  return C_RED
    return C_DIM

def _nan_safe(val, default=0.0):
    if val is None: return default
    try:
        f = float(val)
        return default if (f != f) else f
    except Exception:
        return default


# ─────────────────────────────────────────────────────────────────────────────
# BLOOMBERG TERMINAL — DEFINITIVE VERSION
# ─────────────────────────────────────────────────────────────────────────────

class BloombergTerminal:
    """Professional Bloomberg-style terminal — Gold Elite V6.1."""

    def __init__(self, cfg: Config):
        self.cfg = cfg

        # ── Data state ────────────────────────────────────────────────────
        self.df: pd.DataFrame     = pd.DataFrame()
        self.dom_raw: dict        = {}
        self.flow_state: dict     = {}
        self.manip_alerts: list   = []
        self.dom_walls: dict      = {}
        self.position: dict       = {}
        self.trade_stats: dict    = {}
        self.signals_log: list    = []
        self.forming_bar: dict    = {}
        self.account: dict        = {}
        self.macro: dict          = {}
        self.daily_levels: dict   = {}
        self.volume_profile       = None     # VolumeProfile from QuantEngine

        # ── Connection / mode flags ───────────────────────────────────────
        self.connected:     bool  = False
        self.dom_available: bool  = False
        self.auto_mode:     bool  = False

        # ── Bid/ask ───────────────────────────────────────────────────────
        self._prev_price:   float = 0.0
        self.bid:           float = 0.0
        self.ask:           float = 0.0
        self.spread:        float = 0.0

    # ── Public update API ─────────────────────────────────────────────────

    def update(self, df=None, dom=None, flow=None, alerts=None,
               walls=None, position=None, trade_stats=None,
               forming=None, account=None,
               bid=None, ask=None,
               macro=None, daily_levels=None,
               volume_profile=None):
        if df           is not None and not df.empty: self.df           = df
        if dom          is not None: self.dom_raw       = dom
        if flow         is not None: self.flow_state    = flow
        if alerts       is not None: self.manip_alerts  = alerts
        if walls        is not None: self.dom_walls     = walls
        if position     is not None: self.position      = position
        if trade_stats  is not None: self.trade_stats   = trade_stats
        if forming      is not None: self.forming_bar   = forming
        if account      is not None: self.account       = account
        if bid          is not None: self.bid           = bid
        if ask          is not None: self.ask           = ask
        if bid and ask:              self.spread        = ask - bid
        if macro        is not None: self.macro         = macro
        if daily_levels is not None: self.daily_levels  = daily_levels
        if volume_profile is not None: self.volume_profile = volume_profile

    def add_signal(self, sig):
        self.signals_log.append(sig)
        if len(self.signals_log) > 50:
            self.signals_log = self.signals_log[-50:]

    # ── Internal helpers ──────────────────────────────────────────────────

    def _last(self, col: str, default=None):
        if self.df.empty or col not in self.df.columns:
            return default
        v = self.df[col].iloc[-1]
        if v is None: return default
        try:
            f = float(v)
            return default if (f != f) else f
        except Exception:
            return v

    def _last_n(self, col: str, n: int = 2, default: float = 0.0) -> float:
        if self.df.empty or col not in self.df.columns or len(self.df) < n:
            return default
        v = self.df[col].iloc[-n]
        try:
            f = float(v)
            return default if (f != f) else f
        except Exception:
            return default

    def _price_now(self) -> float:
        return self._last("close") or self.bid or 0.0

    # ─────────────────────────────────────────────────────────────────────
    # MAIN RENDER
    # ─────────────────────────────────────────────────────────────────────

    def render(self) -> Layout:
        pos   = self.position
        sl    = pos.get("sl")
        tp1   = pos.get("tp1")
        tp2   = pos.get("tp2")
        entry = pos.get("entry")
        dirn  = pos.get("direction")

        term_w, term_h = shutil.get_terminal_size(fallback=(180, 46))
        chart_h = max(20, int(term_h * 0.46))

        forming = self.forming_bar if self.forming_bar else None
        chart = render_chart(
            self.df, n_bars=min(term_w - 12, max(70, term_w // 2)),
            sl=sl, tp1=tp1, tp2=tp2, entry=entry, direction=dirn,
            width=term_w - 4, height=chart_h - 2,
            forming_bar=forming,
            bid=self.bid or None,
            ask=self.ask or None,
            daily_levels=self.daily_levels or None,
            volume_profile=self.volume_profile or None,
        )

        root = Layout()
        root.split_column(
            Layout(name="header",   size=3),
            Layout(name="chart",    size=chart_h),
            Layout(name="body"),
            Layout(name="position", size=3),
            Layout(name="status",   size=2),
        )

        root["header"].update(self._header())
        root["chart"].update(chart)

        # ── 3-column body ────────────────────────────────────────────────
        root["body"].split_column(
            Layout(name="body_top",    ratio=6),
            Layout(name="body_bottom", ratio=4),
        )

        root["body"]["body_top"].split_row(
            Layout(name="signals",  ratio=37),
            Layout(name="bookmap",  ratio=37),
            Layout(name="macro",    ratio=26),
        )
        root["body"]["body_bottom"].split_row(
            Layout(name="zones_fib",  ratio=37),
            Layout(name="flow_manip", ratio=37),
            Layout(name="quant_gates",ratio=26),
        )

        root["body"]["body_top"]["signals"].update(self._signals_panel())
        root["body"]["body_top"]["bookmap"].update(self._bookmap_panel())
        root["body"]["body_top"]["macro"].update(self._macro_panel())

        root["body"]["body_bottom"]["zones_fib"].update(self._zones_fib_panel())
        root["body"]["body_bottom"]["flow_manip"].update(self._flow_manip_panel())
        root["body"]["body_bottom"]["quant_gates"].update(self._quant_gates_panel())

        root["position"].update(self._position_panel())
        root["status"].update(self._status_bar())

        return root

    # ─────────────────────────────────────────────────────────────────────
    # HEADER
    # ─────────────────────────────────────────────────────────────────────

    def _header(self) -> Panel:
        price = self._price_now()
        prev  = self._last_n("close", 2)
        chg   = price - prev if prev else 0.0
        chg_p = (chg / prev * 100) if prev else 0.0
        chg_c = C_GREEN if chg >= 0 else C_RED
        chg_a = "▲" if chg >= 0 else "▼"

        # Trend indicator from EMA stack
        ema_f = self._last("ema_fast", 0)
        ema_m = self._last("ema_mid",  0)
        ema_s = self._last("ema_slow", 0)
        if ema_f and ema_m and ema_s:
            if ema_f > ema_m > ema_s:
                trend_ind = f"[{C_GREEN}]▲▲▲ BULL[/{C_GREEN}]"
            elif ema_f < ema_m < ema_s:
                trend_ind = f"[{C_RED}]▼▼▼ BEAR[/{C_RED}]"
            else:
                trend_ind = f"[{C_DIM}]─── MIXED[/{C_DIM}]"
        else:
            trend_ind = f"[{C_DIM}]─── ──[/{C_DIM}]"

        bid_s = (f"[{C_DIM}]Bid [/{C_DIM}][{C_GREEN}]{self.bid:,.2f}[/{C_GREEN}]"
                 f"[{C_DIM}] Ask [/{C_DIM}][{C_RED}]{self.ask:,.2f}[/{C_RED}]"
                 f"[{C_DIM}] ±{self.spread:.2f}[/{C_DIM}]  ") if self.bid else ""

        spark = (f"[{C_DIM}]" + sparkline(self.df["close"], 30) + f"[/{C_DIM}]  "
                 if not self.df.empty and len(self.df) >= 10 else "")

        ss = get_current_session_state(price, self.cfg.gold.round_proximity)
        sess_c = C_GOLD if ss.in_kill_zone else C_DIM
        sess_s = f"[{sess_c}]{ss.session_name}[/{sess_c}]"

        status = (f"[bold {C_GREEN}]● LIVE[/bold {C_GREEN}]" if self.connected
                  else f"[{C_RED}]● DISC[/{C_RED}]")
        dom_s  = (f"[{C_GREEN}]L2[/{C_GREEN}]" if self.dom_available
                  else f"[{C_DIM}]BAR[/{C_DIM}]")
        auto_s = (f"[bold {C_GREEN}]▶ AUTO[/bold {C_GREEN}]" if self.auto_mode
                  else f"[{C_DIM}]MANUAL[/{C_DIM}]")

        now = datetime.now(timezone.utc).strftime("%H:%M:%S")

        # Daily range and ATR context
        atr_v   = _nan_safe(self._last("atr"), 0.0)
        vol_st  = self._last("vol_state", "NORM") or "NORM"
        atr_c   = C_RED if vol_st == "HIGH" else C_GREEN if vol_st == "LOW" else C_DIM
        atr_s   = f"[{C_DIM}]ATR[/{C_DIM}][{atr_c}]{atr_v:.1f}[/{atr_c}]"

        # Day high/low from daily_levels or df rolling
        pdh_v = _nan_safe(self.daily_levels.get("prev_day_high", 0))
        pdl_v = _nan_safe(self.daily_levels.get("prev_day_low", 0))
        if pdh_v and pdl_v:
            day_rng = pdh_v - pdl_v
            day_rng_s = (f"  [{C_DIM}]D:[/{C_DIM}][{C_WHITE}]{day_rng:.1f}[/{C_WHITE}]"
                         f"[{C_DIM}]pts[/{C_DIM}]")
        elif not self.df.empty and len(self.df) >= 2:
            today_slice = self.df.iloc[-min(78, len(self.df)):]  # ~6.5h of 5m bars
            day_rng = float(today_slice["high"].max() - today_slice["low"].min())
            day_rng_s = f"  [{C_DIM}]Rng:[/{C_DIM}][{C_WHITE}]{day_rng:.1f}[/{C_WHITE}]"
        else:
            day_rng_s = ""

        # Squeeze state indicator
        sq_on = self._last("squeeze_on", False)
        sq_fb = self._last("squeeze_fire_bull", False)
        sq_fs = self._last("squeeze_fire_bear", False)
        if sq_fb:    sq_s = f"  [bold {C_GREEN}]◆SQ▲[/bold {C_GREEN}]"
        elif sq_fs:  sq_s = f"  [bold {C_RED}]◆SQ▼[/bold {C_RED}]"
        elif sq_on:  sq_s = f"  [{C_GOLD}]◆SQZ[/{C_GOLD}]"
        else:        sq_s = ""

        t = Text()
        t.append(" GOLD ELITE V6.1 │ ", style=f"bold {C_GOLD}")
        t.append(f"XAUUSD  ", style=f"bold {C_WHITE}")
        t.append(f"{price:,.2f}  ", style=f"bold {C_GOLD}")
        t.append(f"{chg_a}{abs(chg):.2f}  ", style=chg_c)
        t.append(f"({chg_p:+.2f}%)  ", style=chg_c)
        if bid_s:
            t.append_text(Text.from_markup(bid_s))
        t.append_text(Text.from_markup(f"{atr_s}{day_rng_s}{sq_s}  "))
        t.append_text(Text.from_markup(f"{spark}"))
        t.append_text(Text.from_markup(f"{trend_ind}  "))
        t.append_text(Text.from_markup(f"{sess_s}  "))
        t.append(f"UTC {now}  │  ", style=C_DIM)
        t.append_text(Text.from_markup(f"{status}  {dom_s}  {auto_s}"))

        return Panel(t, style=BG, padding=(0, 1))

    # ─────────────────────────────────────────────────────────────────────
    # SIGNALS PANEL  (top-left)
    # ─────────────────────────────────────────────────────────────────────

    def _signals_panel(self) -> Panel:
        t = Table(expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("Time",   style=C_DIM,    width=5)
        t.add_column("D",      width=2)
        t.add_column("Grade",  width=10)
        t.add_column("Sc",     justify="right", width=4)
        t.add_column("Entry",  justify="right", width=8)
        t.add_column("SL",     justify="right", width=8)
        t.add_column("RR",     justify="right", width=6)
        t.add_column("Info",   width=11)

        now_ts = pd.Timestamp.now("UTC") if not self.df.empty else None

        for sig in reversed(self.signals_log[-8:]):
            ts    = sig.timestamp.strftime("%H:%M") if hasattr(sig.timestamp, "strftime") else "--:--"
            is_l  = sig.direction == "LONG"
            dc    = C_GREEN if is_l else C_RED
            arr   = "▲" if is_l else "▼"
            sl_v  = float(sig.sl)   if getattr(sig, "sl",  0) else 0.0
            tp1_v = float(sig.tp1)  if getattr(sig, "tp1", 0) else 0.0
            tp2_v = float(sig.tp2)  if getattr(sig, "tp2", 0) else 0.0
            rr2_v = float(getattr(sig, "rr2", 0))
            score = getattr(sig, "total_score", 0) or 0
            qual  = getattr(sig, "quality", "")
            confl = getattr(sig, "confluence_count", 0)
            sq_f  = getattr(sig, "squeeze_firing", False)

            # Signal freshness (minutes ago)
            age_s = ""
            if now_ts and hasattr(sig.timestamp, "tzinfo"):
                try:
                    diff_m = int((now_ts - sig.timestamp).total_seconds() / 60)
                    age_c  = C_DIM if diff_m > 15 else C_GOLD if diff_m > 5 else C_WHITE
                    age_s  = f"[{age_c}]{diff_m}m[/{age_c}]"
                except Exception:
                    pass

            if "A+" in qual:
                qc = C_GREEN;  ql = "[A+]SNIPER"
            elif "A " in qual or qual == "A STRONG":
                qc = C_CYAN;   ql = "[A ]STRONG"
            elif "B" in qual:
                qc = C_GOLD;   ql = "[B ]VALID "
            else:
                qc = C_DIM;    ql = "[C ]WEAK  "

            # Confluence stars + squeeze indicator
            stars = "★" * min(confl, 5) + "☆" * max(0, 5 - confl)
            sq_mark = f"[{C_GREEN}]◆[/{C_GREEN}]" if sq_f else " "
            info_str = f"{sq_mark}[{C_DIM}]{stars}[/{C_DIM}]{age_s}"

            rr_str = (f"[{C_TEAL}]{rr2_v:.1f}R[/{C_TEAL}]" if rr2_v > 0
                      else f"[{C_DIM}]—[/{C_DIM}]")

            t.add_row(
                ts,
                f"[bold {dc}]{arr}[/bold {dc}]",
                f"[{qc}]{ql}[/{qc}]",
                f"[bold {C_WHITE}]{score}[/bold {C_WHITE}]",
                f"[{C_GOLD}]{sig.price:,.1f}[/{C_GOLD}]",
                f"[{C_RED}]{sl_v:,.1f}[/{C_RED}]" if sl_v else f"[{C_DIM}]—[/{C_DIM}]",
                rr_str,
                Text.from_markup(info_str),
            )

        if not self.signals_log:
            t.add_row(f"[{C_DIM}]Scanning for setups...[/{C_DIM}]",
                      "", "", "", "", "", "", "")

        n_long  = sum(1 for s in self.signals_log if s.direction == "LONG")
        n_short = sum(1 for s in self.signals_log if s.direction == "SHORT")
        # Squeeze alert in title
        sq_title = ""
        if not self.df.empty:
            sq_on  = self._last("squeeze_on", False)
            sq_fb2 = self._last("squeeze_fire_bull", False)
            sq_fs2 = self._last("squeeze_fire_bear", False)
            if sq_fb2:   sq_title = f"  [bold {C_GREEN}]◆FIRE▲[/bold {C_GREEN}]"
            elif sq_fs2: sq_title = f"  [bold {C_RED}]◆FIRE▼[/bold {C_RED}]"
            elif sq_on:  sq_title = f"  [{C_GOLD}]◆SQZ[/{C_GOLD}]"

        title = (f"[bold {C_BLUE}]SIGNALS[/bold {C_BLUE}]"
                 f"  [{C_GREEN}]▲{n_long}[/{C_GREEN}]"
                 f"  [{C_RED}]▼{n_short}[/{C_RED}]"
                 f"  [{C_DIM}]{len(self.signals_log)} total[/{C_DIM}]"
                 + sq_title)
        return Panel(t, title=title, style=BG, border_style=C_BLUE)

    # ─────────────────────────────────────────────────────────────────────
    # BOOKMAP / VOLUME PROFILE PANEL  (top-center)
    # ─────────────────────────────────────────────────────────────────────

    def _bookmap_panel(self) -> Panel:
        """
        Bookmap-style visualization.
        Priority: real L2 DOM overlay → Volume Profile from bar data.
        Shows price ladder with volume heat bars, POC, VAH/VAL, current price.
        """
        price = self._price_now()
        atr   = _nan_safe(self._last("atr"), 5.0)
        title = f"[bold {C_PURPLE}]VOL PROFILE  ·  BOOKMAP[/bold {C_PURPLE}]"

        dom    = self.dom_raw
        has_l2 = bool(dom and (dom.get("bids") or dom.get("asks")))
        vp     = self.volume_profile

        # ── Build price-ladder with volume ────────────────────────────────
        if vp and vp.poc:
            price_step = max(0.25, round(atr * 0.2, 2))
            bm_rows    = vp.bookmap_rows(center=price, n_rows=12, price_step=price_step)
            poc        = vp.poc
            vah        = vp.vah
            val        = vp.val

            t = Table(show_header=False, expand=True, box=None, padding=(0, 0), style=BG)
            t.add_column("Price", width=9,  justify="right")
            t.add_column("Bar",   width=16)
            t.add_column("Vol",   width=6,  justify="right")
            t.add_column("Mrk",   width=5)

            # If real L2 available, build size map
            l2_ask_map = {}
            l2_bid_map = {}
            if has_l2:
                for p_l2, sz_l2 in dom.get("asks", []):
                    l2_ask_map[round(p_l2, 1)] = sz_l2
                for p_l2, sz_l2 in dom.get("bids", []):
                    l2_bid_map[round(p_l2, 1)] = sz_l2

            for row in bm_rows:
                p      = row["price"]
                vol    = row["volume"]
                bar    = row["bar"]
                is_cur = abs(p - price) <= price_step * 0.55
                is_poc = row["is_poc"]
                is_vah = row["is_vah"]
                is_val = row["is_val"]
                is_hvn = row["is_hvn"]

                # Color scheme
                if is_cur: pc = C_GOLD
                elif is_poc: pc = C_CYAN
                elif is_vah or is_val: pc = C_BLUE
                elif is_hvn: pc = C_PURPLE
                else: pc = C_DIM

                bc = C_CYAN if is_poc else (C_RED if p > price else C_GREEN)

                # L2 overlay: if real DOM, show bid/ask size
                l2_key = round(p, 1)
                l2_ask_sz = l2_ask_map.get(l2_key, 0)
                l2_bid_sz = l2_bid_map.get(l2_key, 0)

                if is_cur:
                    mrk = f"[bold {C_GOLD}]◄──[/bold {C_GOLD}]"
                elif is_poc:
                    mrk = f"[bold {C_CYAN}]POC[/bold {C_CYAN}]"
                elif is_vah:
                    mrk = f"[{C_BLUE}]VAH[/{C_BLUE}]"
                elif is_val:
                    mrk = f"[{C_BLUE}]VAL[/{C_BLUE}]"
                elif is_hvn:
                    mrk = f"[{C_PURPLE}]HVN[/{C_PURPLE}]"
                elif l2_ask_sz > 0:
                    mrk = f"[{C_RED}]{int(l2_ask_sz):,}[/{C_RED}]"
                elif l2_bid_sz > 0:
                    mrk = f"[{C_GREEN}]{int(l2_bid_sz):,}[/{C_GREEN}]"
                else:
                    mrk = ""

                p_str   = (f"[bold {pc}]{p:,.1f}[/bold {pc}]" if is_cur
                           else f"[{pc}]{p:,.1f}[/{pc}]")
                bar_str = (f"[{bc}]{bar}[/{bc}]" if vol > 0
                           else f"[{C_DIM}]{bar}[/{C_DIM}]")
                vol_str = (f"[{C_DIM}]{int(vol):,}[/{C_DIM}]" if vol > 0 else "")

                t.add_row(p_str, bar_str, vol_str, mrk)

            footer = Text.from_markup(
                f" [{C_CYAN}]POC {poc:,.1f}[/{C_CYAN}]"
                f"  [{C_BLUE}]VA {val:,.1f}–{vah:,.1f}[/{C_BLUE}]"
                f"  [{C_DIM}]step {price_step:.2f}[/{C_DIM}]"
                + (f"  [{C_GREEN}]L2[/{C_GREEN}]" if has_l2 else "")
            )
            return Panel(Group(t, footer), title=title, style=BG, border_style=C_PURPLE)

        # ── Fallback: no volume profile yet ───────────────────────────────
        if has_l2:
            # Show raw L2 DOM
            return self._raw_dom_panel()

        lines = [Text.from_markup(f"[{C_DIM}]Initializing volume profile...[/{C_DIM}]")]
        for a in self.manip_alerts[-3:]:
            ac = C_GREEN if a.direction == "BULL" else C_RED
            lines.append(Text.from_markup(
                f"  [{C_ALERT}]{a.label[:12]}[/{C_ALERT}] "
                f"[{ac}]{a.price:,.1f}[/{ac}]"
            ))
        return Panel(Group(*lines), title=title, style=BG, border_style=C_PURPLE)

    def _raw_dom_panel(self) -> Panel:
        """Raw L2 DOM display when volume profile not ready."""
        dom    = self.dom_raw
        walls  = self.dom_walls
        bids_r = dom.get("bids", [])[:8]
        asks_r = dom.get("asks", [])[:8]
        price  = self._price_now()
        imb    = dom.get("imbalance", 1.0)
        all_s  = [s for _, s in bids_r + asks_r] or [1]
        max_sz = max(all_s)

        t = Table(show_header=False, expand=True, box=None, padding=(0, 0), style=BG)
        t.add_column("Size",  width=7,  justify="right")
        t.add_column("Heat",  width=12)
        t.add_column("Price", width=10, justify="right")
        t.add_column("",      width=4)

        for pv, sv in sorted(asks_r, reverse=True)[:7]:
            is_w = pv in [p for p, (sd, _) in walls.items() if sd == "ASK"]
            col  = C_PURPLE if is_w else C_RED
            t.add_row(f"[{col}]{int(sv):,}[/{col}]",
                      _hbar(sv, max_sz, 12, col),
                      f"[{col}]{pv:,.2f}[/{col}]",
                      f"[{C_PURPLE}]W[/{C_PURPLE}]" if is_w else "")

        imb_c = C_GREEN if imb > 1.3 else C_RED if imb < 0.7 else C_DIM
        t.add_row(f"[{imb_c}]{imb:.2f}x[/{imb_c}]",
                  f"[{C_DIM}]{'─'*12}[/{C_DIM}]",
                  f"[bold {C_GOLD}]{price:,.2f}[/bold {C_GOLD}]", "")

        for pv, sv in sorted(bids_r, reverse=True)[:7]:
            is_w = pv in [p for p, (sd, _) in walls.items() if sd == "BID"]
            col  = C_PURPLE if is_w else C_GREEN
            t.add_row(f"[{col}]{int(sv):,}[/{col}]",
                      _hbar(sv, max_sz, 12, col),
                      f"[{col}]{pv:,.2f}[/{col}]",
                      f"[{C_PURPLE}]W[/{C_PURPLE}]" if is_w else "")

        src = dom.get("source", "L2")
        return Panel(t,
                     title=f"[bold {C_PURPLE}]DOM  ·  BOOKMAP  [{src}][/bold {C_PURPLE}]",
                     style=BG, border_style=C_PURPLE)

    # ─────────────────────────────────────────────────────────────────────
    # MACRO CONTEXT PANEL  (top-right)
    # ─────────────────────────────────────────────────────────────────────

    def _macro_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("",  width=10, style=C_DIM)
        t.add_column("",  width=9)
        t.add_column("",  width=7)

        m = self.macro

        # DXY
        dxy_b = m.get("dxy_bias", "?")
        bc    = _bias_color(dxy_b)
        t.add_row("DXY", f"[{bc}]{dxy_b}[/{bc}]",
                  f"[{C_DIM}]Au↑[/{C_DIM}]" if dxy_b == "BEARISH" else "")

        # Real rates
        rr_b  = m.get("real_rate_bias", "?")
        rr    = m.get("real_rate_proxy")
        rr_str= f"{rr:.2f}%" if isinstance(rr, (int, float)) and rr == rr else "?"
        bc2   = _bias_color(rr_b)
        t.add_row("Rates", f"[{bc2}]{rr_b}[/{bc2}]", f"[{C_DIM}]{rr_str}[/{C_DIM}]")

        # Risk mode
        risk  = m.get("risk_mode", "?")
        risk_c = C_GREEN if risk == "RISK_OFF" else C_RED if risk == "RISK_ON" else C_DIM
        t.add_row("Risk", f"[{risk_c}]{risk}[/{risk_c}]", "")

        # VIX
        vix = m.get("vix_level")
        if vix:
            vix_c = C_RED if vix > 25 else C_GREEN if vix < 15 else C_DIM
            t.add_row("VIX", f"[{vix_c}]{vix:.1f}[/{vix_c}]",
                      f"[{C_RED}]FEAR[/{C_RED}]" if vix > 30 else "")

        # Gold/Silver ratio
        gsr = m.get("gold_silver_ratio")
        if gsr:
            gsr_c = C_RED if gsr > 90 else C_GREEN if gsr < 70 else C_DIM
            note  = "OVER" if gsr > 90 else "UNDER" if gsr < 70 else "NEUTRAL"
            t.add_row("Au/Ag", f"[{gsr_c}]{gsr:.0f}[/{gsr_c}]",
                      f"[{C_DIM}]{note}[/{C_DIM}]")

        # Breakeven
        be = m.get("breakeven_10y")
        if be:
            t.add_row("Break.", f"[{C_GOLD}]{be:.2f}%[/{C_GOLD}]", "")

        # Daily/Weekly opens
        dl = self.daily_levels
        if dl:
            price = self._price_now()
            d_o   = dl.get("daily_open", 0)
            w_o   = dl.get("weekly_open", 0)
            if d_o:
                dc = C_GREEN if price > d_o else C_RED
                t.add_row("Day O", _price(d_o, dc),
                          f"[{dc}]{'▲' if price > d_o else '▼'}[/{dc}]")
            if w_o and abs(w_o - d_o) > 0.5:
                wc = C_GREEN if price > w_o else C_RED
                t.add_row("Wk O",  _price(w_o, wc),
                          f"[{wc}]{'▲' if price > w_o else '▼'}[/{wc}]")
            pdh = dl.get("prev_day_high", 0)
            pdl = dl.get("prev_day_low",  0)
            if pdh: t.add_row("PDH",  _price(pdh, C_RED),   "")
            if pdl: t.add_row("PDL",  _price(pdl, C_GREEN), "")

        # ── Rolling 20-day correlations vs gold ───────────────────────────
        corr_map = [
            ("DXY",   m.get("corr_DXY"),    True),   # inverse: neg = bullish Au
            ("VIX",   m.get("corr_VIX"),    False),  # direct:  pos = bullish Au
            ("Silver",m.get("corr_Silver"), False),
            ("TNX",   m.get("corr_TNX"),    True),   # inverse: neg = bullish Au
            ("SP500", m.get("corr_SP500"),  True),   # inverse: neg = bullish Au
        ]
        has_corr = any(v is not None for _, v, _ in corr_map)
        if has_corr:
            t.add_row(f"[{C_DIM}]─ CORR 20D[/{C_DIM}]", f"[{C_DIM}]vs XAU[/{C_DIM}]", "")
            for name, cv, inverse in corr_map:
                if cv is None:
                    continue
                cv = _nan_safe(cv, 0.0)
                # Gold-bullish when: DXY/TNX/SP500 corr < 0, VIX/Silver corr > 0
                bullish = (cv < 0) if inverse else (cv > 0)
                bar_color = C_GREEN if bullish else C_RED
                bar_w = int(abs(cv) * 8)
                bar_s = ("▲" if cv >= 0 else "▼") + ("█" * bar_w + "░" * (8 - bar_w))
                note  = "Au+" if bullish else "Au-"
                t.add_row(
                    f"[{C_DIM}]{name:<6}[/{C_DIM}]",
                    f"[{bar_color}]{bar_s}[/{bar_color}] [{C_DIM}]{cv:+.2f}[/{C_DIM}]",
                    f"[{bar_color}]{note}[/{bar_color}]",
                )

        if not m and not dl:
            t.add_row(f"[{C_DIM}]Loading...[/{C_DIM}]", "", "")

        return Panel(t, title=f"[bold {C_GOLD}]MACRO  ·  GOLD CONTEXT[/bold {C_GOLD}]",
                     style=BG, border_style=C_GOLD)

    # ─────────────────────────────────────────────────────────────────────
    # KEY ZONES + FIBONACCI PANEL  (bottom-left)
    # ─────────────────────────────────────────────────────────────────────

    def _zones_fib_panel(self) -> Panel:
        """Key price levels + auto-computed fibonacci retracements."""
        price = self._price_now()

        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("Label",  width=8,  style=C_DIM)
        t.add_column("Price",  width=10, justify="right")
        t.add_column("Dist",   width=7,  justify="right")
        t.add_column("",       width=4)

        def _row(label: str, lv: float, lc: str, note: str = ""):
            if not lv or lv <= 0: return
            dist = lv - price
            dc   = C_GREEN if dist > 0 else C_RED
            dist_str = f"[{dc}]{dist:+.1f}[/{dc}]"
            t.add_row(f"[{lc}]{label}[/{lc}]", _price(lv, lc), dist_str,
                      f"[{C_DIM}]{note}[/{C_DIM}]" if note else "")

        # Separator line at current price
        if price:
            t.add_row(f"[{C_DIM}]────────[/{C_DIM}]",
                      f"[bold {C_GOLD}]{price:,.2f}[/bold {C_GOLD}]",
                      f"[{C_DIM}]PRICE[/{C_DIM}]", "")

        # Resistance levels (above price)
        sh  = _nan_safe(self._last("last_swing_high"))
        pdh = _nan_safe(self.daily_levels.get("prev_day_high", 0))
        w_o = _nan_safe(self.daily_levels.get("weekly_open",   0))
        d_o = _nan_safe(self.daily_levels.get("daily_open",    0))
        bbu = _nan_safe(self._last("bb_upper"))
        e50 = _nan_safe(self._last("ema_slow"))
        e21 = _nan_safe(self._last("ema_mid"))
        vwap_v = _nan_safe(self._last("vwap"))

        levels = []
        if sh:    levels.append(("SwgH",  sh,    C_RED,    "R"))
        if pdh:   levels.append(("PDH",   pdh,   C_RED,    "R"))
        if bbu:   levels.append(("BB↑",   bbu,   C_DIM,    ""))
        if w_o:   levels.append(("Wk.O",  w_o,   C_ALERT,  ""))
        if d_o:   levels.append(("Day.O", d_o,   C_ALERT,  ""))
        if e50:   levels.append(("EMA50", e50,   C_ORANGE, ""))
        if e21:   levels.append(("EMA21", e21,   C_GOLD,   ""))
        if vwap_v:levels.append(("VWAP",  vwap_v,C_CYAN,   ""))

        # Fib levels — auto-compute from latest swing high/low
        sl_v = _nan_safe(self._last("last_swing_low"))
        if sh and sl_v and sh > sl_v:
            rng = sh - sl_v
            fibs = {
                "Fib78.6": sh - rng * 0.786,
                "Fib61.8": sh - rng * 0.618,
                "Fib 50 ": sh - rng * 0.500,
                "Fib38.2": sh - rng * 0.382,
            }
            for lbl, fv in fibs.items():
                levels.append((lbl, fv, C_TEAL, "F"))

        # Support levels (below or above)
        sl_use = _nan_safe(self.daily_levels.get("prev_day_low", 0))
        bbl    = _nan_safe(self._last("bb_lower"))
        if sl_v:   levels.append(("SwgL",  sl_v,  C_GREEN,  "S"))
        if sl_use: levels.append(("PDL",   sl_use,C_GREEN,  "S"))
        if bbl:    levels.append(("BB↓",   bbl,   C_DIM,    ""))

        # Sort all levels by distance to price, show the 8 closest
        if levels:
            levels.sort(key=lambda x: abs(x[1] - price))
            for lbl, lv, lc, note in levels[:9]:
                _row(lbl, lv, lc, note)

        if t.row_count == 0:
            t.add_row(f"[{C_DIM}]Warming up...[/{C_DIM}]", "", "", "")

        return Panel(t,
                     title=f"[bold {C_BLUE}]KEY ZONES  ·  FIBONACCI[/bold {C_BLUE}]",
                     style=BG, border_style=C_BLUE)

    # ─────────────────────────────────────────────────────────────────────
    # ORDER FLOW + MANIPULATION PANEL  (bottom-center)
    # ─────────────────────────────────────────────────────────────────────

    def _flow_manip_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("",  width=11, style=C_DIM)
        t.add_column("",  width=12)
        t.add_column("",  width=10)

        flow = self.flow_state

        # ── Order flow metrics ────────────────────────────────────────────
        recent   = flow.get("recent_delta",  0)
        session  = flow.get("session_delta", 0)
        cum      = flow.get("cum_delta",     0)
        pressure = flow.get("pressure",      "NEUTRAL")

        press_c = (C_GREEN if "BUY"  in pressure else
                   C_RED   if "SELL" in pressure else C_DIM)

        t.add_row("Pressure",
                  f"[bold {press_c}]{pressure}[/bold {press_c}]", "")
        t.add_row("Δ Recent",
                  f"[{press_c}]{recent:+,.0f}[/{press_c}]",
                  _pbar(abs(recent), 1000, 8, press_c))
        t.add_row("Δ Session",
                  f"[{C_WHITE}]{session:+,.0f}[/{C_WHITE}]", "")

        # VPIN from df
        vpin_v = _nan_safe(self._last("vpin"), 0.5)
        vpin_c = C_RED if vpin_v > 0.65 else C_GREEN if vpin_v < 0.35 else C_DIM
        vpin_l = "TOXIC" if vpin_v > 0.65 else "CLEAN" if vpin_v < 0.35 else "NEUTRAL"
        t.add_row("VPIN",
                  f"[{vpin_c}]{vpin_v:.2f}  {vpin_l}[/{vpin_c}]",
                  _pbar(vpin_v, 1.0, 8, vpin_c))

        # DOM imbalance
        imb   = self.dom_raw.get("imbalance", 1.0) if self.dom_raw else 1.0
        imb_c = C_GREEN if imb > 1.3 else C_RED if imb < 0.7 else C_DIM
        t.add_row("DOM Imb.",
                  f"[{imb_c}]{imb:.2f}×[/{imb_c}]", "")

        # ── Manipulation alerts ───────────────────────────────────────────
        if self.manip_alerts:
            t.add_row(f"[{C_DIM}]──────────[/{C_DIM}]",
                      f"[{C_DIM}]MANIPULATION[/{C_DIM}]", "")
            for a in reversed(self.manip_alerts[-4:]):
                ac    = C_GREEN if a.direction == "BULL" else C_RED
                conf  = f"[{C_DIM}]{a.conf_bar}[/{C_DIM}]"
                kind  = a.kind.replace("_", " ")[:10]
                icons = {"STOP_HUNT": "[SH]", "LIQ_GRAB": "[LG]", "SPOOFING": "[SP]",
                         "ABSORPTION": "[AB]", "TRAP": "[TR]", "DELTA_DIV": "[DD]",
                         "FAKE_BO": "[FB]"}
                icon  = icons.get(a.kind, "[AL]")
                t.add_row(
                    f"[{C_ALERT}]{icon} {kind}[/{C_ALERT}]",
                    f"[{ac}]{a.direction}  {a.price:,.1f}[/{ac}]",
                    conf,
                )

        n_a = len(self.manip_alerts)
        title = (f"[bold {C_PURPLE}]ORDER FLOW  ·  MANIP[/bold {C_PURPLE}]"
                 f"  [{C_ALERT if n_a > 0 else C_DIM}]{n_a} ALT[/{C_ALERT if n_a > 0 else C_DIM}]")
        return Panel(t, title=title, style=BG, border_style=C_PURPLE)

    # ─────────────────────────────────────────────────────────────────────
    # QUANT ANALYSIS + GATES PANEL  (bottom-right)
    # ─────────────────────────────────────────────────────────────────────

    def _quant_gates_panel(self) -> Panel:
        t = Table(show_header=False, expand=True, box=None, padding=(0, 1), style=BG)
        t.add_column("",  width=9,  style=C_DIM)
        t.add_column("",  width=10)
        t.add_column("",  width=7)

        # ── Quant metrics ─────────────────────────────────────────────────
        h = _nan_safe(self._last("hurst"), 0.5)
        if h > 0.6:   hc, hl = C_GREEN,  "TREND"
        elif h < 0.4: hc, hl = C_ORANGE, "MEANREV"
        else:          hc, hl = C_DIM,   "RANDOM"
        t.add_row("Hurst",
                  f"[{hc}]{h:.2f}  {hl}[/{hc}]",
                  _pbar(h, 1.0, 7, hc))

        z = _nan_safe(self._last("z_score"), 0.0)
        zc = C_RED if z > 2 else C_GREEN if z < -2 else C_DIM
        zl = "OVERBOT" if z > 2 else "OVERSOLD" if z < -2 else "NEUTRAL"
        t.add_row("Z-Score",
                  f"[{zc}]{z:+.2f}  {zl}[/{zc}]",
                  _pbar(abs(z), 3.0, 7, zc))

        vp = _nan_safe(self._last("vol_percentile"), 50.0)
        vpc = C_RED if vp > 80 else C_GREEN if vp < 20 else C_DIM
        vpl = "HIGH" if vp > 80 else "LOW" if vp < 20 else "NORM"
        t.add_row("Vol%",
                  f"[{vpc}]{vp:.0f}%  {vpl}[/{vpc}]",
                  _pbar(vp, 100.0, 7, vpc))

        # Williams %R
        wr_v = _nan_safe(self._last("willr"), -50.0)
        if wr_v < -80:    wrc, wrl = C_GREEN,  "OVERSOLD"
        elif wr_v > -20:  wrc, wrl = C_RED,    "OVERBOUGHT"
        elif wr_v < -50:  wrc, wrl = C_DIM,    "NEUTRAL-"
        else:             wrc, wrl = C_DIM,    "NEUTRAL+"
        # willr maps -100→0 so normalize for bar: (-100=-100 means oversold)
        willr_bar_val = (wr_v + 100) / 100   # 0=oversold 1=overbought
        t.add_row("WillR%",
                  f"[{wrc}]{wr_v:.1f}  {wrl}[/{wrc}]",
                  _pbar(willr_bar_val, 1.0, 7, wrc))

        # Squeeze Momentum
        sq_on  = self._last("squeeze_on",       False)
        sq_fb  = self._last("squeeze_fire_bull", False)
        sq_fs  = self._last("squeeze_fire_bear", False)
        sq_mom = _nan_safe(self._last("squeeze_mom"), 0.0)
        if sq_fb:
            sqc, sql = C_GREEN,  "FIRE ▲"
        elif sq_fs:
            sqc, sql = C_RED,    "FIRE ▼"
        elif sq_on:
            sqc, sql = C_GOLD,   "COILING"
        else:
            sqc, sql = C_DIM,    "RELAXED"
        t.add_row("Squeeze",
                  f"[{sqc}]◆ {sql}[/{sqc}]",
                  f"[{sqc}]{sq_mom:+.2f}[/{sqc}]")

        # Trend Strength composite
        ts_v = _nan_safe(self._last("trend_strength"), 0.0)
        tsc  = C_GREEN if ts_v > 0.65 else C_RED if ts_v < 0.35 else C_DIM
        tsl  = "STRONG" if ts_v > 0.65 else "WEAK" if ts_v < 0.35 else "MOD"
        t.add_row("TrendStr",
                  f"[{tsc}]{ts_v:.2f}  {tsl}[/{tsc}]",
                  _pbar(ts_v, 1.0, 7, tsc))

        # Seasonality
        seas = _nan_safe(self._last("seasonality_bias"), 0.0)
        if seas:
            sc = C_GREEN if seas > 0 else C_RED
            t.add_row("Season",
                      f"[{sc}]{seas:+.1f}[/{sc}]",
                      f"[{C_DIM}]{'BULL' if seas > 0.3 else 'BEAR' if seas < -0.3 else 'NEUT'}[/{C_DIM}]")

        # Divergences
        bull_div = self._last("any_bull_div", False)
        bear_div = self._last("any_bear_div", False)
        if bull_div:
            t.add_row(f"[{C_GREEN}]▲ DIV[/{C_GREEN}]",
                      f"[{C_GREEN}]BULL DIVERG.[/{C_GREEN}]", "")
        if bear_div:
            t.add_row(f"[{C_RED}]▼ DIV[/{C_RED}]",
                      f"[{C_RED}]BEAR DIVERG.[/{C_RED}]", "")

        # ── Gate scores ───────────────────────────────────────────────────
        t.add_row(f"[{C_DIM}]─────────[/{C_DIM}]",
                  f"[{C_DIM}]SCORING GATES[/{C_DIM}]", "")

        sb  = _nan_safe(self._last("struct_bull_score",  0))
        sbe = _nan_safe(self._last("struct_bear_score",  0))
        g1b = self._last("gate1_bull", False)
        g1e = self._last("gate1_bear", False)
        g1_score = sb if g1b else sbe if g1e else max(sb, sbe)
        g1c = C_GREEN if g1b else C_RED if g1e else C_DIM
        g1_sym = "✓" if (g1b or g1e) else "✗"
        t.add_row(f"[{C_DIM}]Gate 1[/{C_DIM}]",
                  Text.from_markup(_pbar(g1_score, 15, 9, g1c) + f"  [{g1c}]{g1_sym}[/{g1c}]"),
                  f"[{g1c}]{g1_score:.0f}[/{g1c}]")

        fb  = _nan_safe(self._last("final_bull_score", 0))
        fbe = _nan_safe(self._last("final_bear_score", 0))
        g2b = self._last("gate2_bull", False)
        g2e = self._last("gate2_bear", False)
        g2_score = fb if g2b else fbe if g2e else max(fb, fbe)
        g2c = C_GREEN if g2b else C_RED if g2e else C_DIM
        g2_sym = "✓" if (g2b or g2e) else "✗"
        min_cs = self.cfg.scoring.min_confirm_score
        t.add_row(f"[{C_DIM}]Gate 2[/{C_DIM}]",
                  Text.from_markup(_pbar(g2_score, min_cs * 2, 9, g2c) + f"  [{g2c}]{g2_sym}[/{g2c}]"),
                  f"[{g2c}]{g2_score:.0f}/{min_cs}[/{g2c}]")

        net  = _nan_safe(self._last("net_score", 0))
        tb   = _nan_safe(self._last("total_bull", 0))
        tbe  = _nan_safe(self._last("total_bear", 0))
        net_c = C_GREEN if net > 0 else C_RED if net < 0 else C_DIM
        t.add_row(f"[{C_DIM}]Net[/{C_DIM}]",
                  f"[bold {net_c}]{net:+.0f}[/bold {net_c}]",
                  f"[{C_DIM}]B{tb:.0f}/S{tbe:.0f}[/{C_DIM}]")

        # Quality label
        ql  = self._last("quality_long", "") or ""
        qs  = self._last("quality_short", "") or ""
        lsig = self._last("long_signal", False)
        ssig = self._last("short_signal", False)
        if lsig and ql:
            qc = C_GREEN if "A+" in ql else C_CYAN if "A " in ql else C_GOLD
            t.add_row("", f"[bold {qc}]▲ {ql}[/bold {qc}]", "")
        elif ssig and qs:
            qc = C_GREEN if "A+" in qs else C_CYAN if "A " in qs else C_GOLD
            t.add_row("", f"[bold {qc}]▼ {qs}[/bold {qc}]", "")

        return Panel(t,
                     title=f"[bold {C_CYAN}]QUANT  ·  SCORE[/bold {C_CYAN}]",
                     style=BG, border_style=C_CYAN)

    # ─────────────────────────────────────────────────────────────────────
    # POSITION / STATS PANEL  (full width)
    # ─────────────────────────────────────────────────────────────────────

    def _position_panel(self) -> Panel:
        pos   = self.position
        stats = self.trade_stats
        price = self._price_now()

        if pos and pos.get("direction"):
            dirn  = pos["direction"]
            entry = float(pos.get("entry", 0))
            sl    = float(pos.get("sl",    0))
            tp1   = float(pos.get("tp1",   0))
            tp2   = float(pos.get("tp2",   0))
            lots  = float(pos.get("lots",  0))
            qual  = pos.get("quality", "")
            be    = pos.get("be_active", False)

            dc      = C_GREEN if dirn == "LONG" else C_RED
            arr     = "▲ LONG" if dirn == "LONG" else "▼ SHORT"
            sl_dist = abs(entry - sl)      if entry and sl  else 0.0
            tp1_dist= abs(tp1   - entry)   if tp1 and entry else 0.0

            # Unrealized P&L with R-multiple
            signal_price = float(pos.get("signal_price", entry))  # original signal price
            slippage = entry - signal_price if dirn == "LONG" else signal_price - entry
            sl_dist_safe = max(abs(entry - sl), 0.01)

            if entry and price:
                raw_pnl  = (price - entry) if dirn == "LONG" else (entry - price)
                r_mult   = raw_pnl / sl_dist_safe
                est_pnl  = raw_pnl * lots * 100   # gold: ~100 oz per lot (rough)
                pnl_c    = C_GREEN if raw_pnl >= 0 else C_RED
                pnl_str  = (f"  [{pnl_c}]{raw_pnl:+.2f}pts  "
                             f"[bold {pnl_c}]{r_mult:+.2f}R[/bold {pnl_c}]"
                             f"  ${est_pnl:+.0f}[/{pnl_c}]")
            else:
                pnl_str = ""

            # Slippage indicator
            slip_str = ""
            if abs(slippage) > 0.01:
                slip_c   = C_RED if abs(slippage) > 1.0 else C_ALERT
                slip_str = f"  [{slip_c}]slip:{slippage:+.1f}[/{slip_c}]"

            # Progress to TP1 with dual-bar (TP1 + TP2)
            if entry and tp1 and sl:
                if dirn == "LONG":
                    progress  = max(0.0, (price - entry) / max(tp1 - entry, 0.01))
                    progress2 = max(0.0, (price - entry) / max(tp2 - entry, 0.01)) if tp2 else 0
                else:
                    progress  = max(0.0, (entry - price) / max(entry - tp1, 0.01))
                    progress2 = max(0.0, (entry - price) / max(entry - tp2, 0.01)) if tp2 else 0
                progress  = min(progress,  1.0)
                progress2 = min(progress2, 1.0)
                prog_bar  = _pbar(progress,  1.0, 8, dc)
                prog_bar2 = _pbar(progress2, 1.0, 6, C_TEAL)
            else:
                prog_bar, prog_bar2, progress = "", "", 0.0

            be_str  = f"  [bold {C_GREEN}]●BE[/bold {C_GREEN}]" if be else ""

            body = Text.from_markup(
                f"[bold {dc}]{arr}[/bold {dc}]"
                f"  [{C_DIM}]{lots:.2f}lot[/{C_DIM}]"
                f"  [{C_GOLD}]{qual}[/{C_GOLD}]"
                f"  [{C_DIM}]Ent [/{C_DIM}][{C_WHITE}]{entry:,.2f}[/{C_WHITE}]"
                f"  [{C_DIM}]SL [/{C_DIM}][{C_RED}]{sl:,.2f}[/{C_RED}]"
                f"  [{C_DIM}]({sl_dist:.1f})[/{C_DIM}]"
                f"  [{C_DIM}]TP1 [/{C_DIM}][{C_GREEN}]{tp1:,.2f}[/{C_GREEN}]"
                f"  [{C_DIM}]TP2 [/{C_DIM}][{C_TEAL}]{tp2:,.2f}[/{C_TEAL}]"
                f"  {prog_bar}[{C_DIM}]TP1[/{C_DIM}]  {prog_bar2}[{C_DIM}]TP2[/{C_DIM}]"
                + pnl_str + slip_str + be_str
            )
            return Panel(body,
                         title=f"[bold {dc}]◉ ACTIVE POSITION[/bold {dc}]",
                         style=BG, border_style=dc)

        # ── No position: show stats ────────────────────────────────────────
        total = stats.get("total", 0)
        wins  = stats.get("tp_hit", 0)
        sls   = stats.get("sl_hit", 0)
        bes   = stats.get("be_hit", 0)
        wr    = stats.get("win_rate", 0.0)

        if total > 0:
            wr_c = C_GREEN if wr >= 0.55 else C_RED if wr < 0.40 else C_GOLD
            body = Text.from_markup(
                f"[{C_DIM}]No active position  │  [/{C_DIM}]"
                f"[{C_WHITE}]Trades: {total}[/{C_WHITE}]"
                f"  [{C_GREEN}]TP: {wins}[/{C_GREEN}]"
                f"  [{C_RED}]SL: {sls}[/{C_RED}]"
                f"  [{C_DIM}]BE: {bes}[/{C_DIM}]"
                f"  Win: [{wr_c}]{wr:.0%}[/{wr_c}]"
                f"  [{C_DIM}]Regime: {self._last('market_regime', '?')}[/{C_DIM}]"
            )
        else:
            atr_v  = _nan_safe(self._last("atr"), 0)
            regime = self._last("market_regime", "?")
            body = Text.from_markup(
                f"[{C_DIM}]No active position  │  "
                f"Regime: [/{C_DIM}][{C_GOLD}]{regime}[/{C_GOLD}]"
                f"[{C_DIM}]  ATR: {atr_v:.2f}  │  "
                f"Waiting for high-quality setup...[/{C_DIM}]"
            )

        return Panel(body, title=f"[{C_DIM}]POSITION  ·  TRADE STATS[/{C_DIM}]",
                     style=BG, border_style=C_DIM)

    # ─────────────────────────────────────────────────────────────────────
    # STATUS BAR  (2 rows compact)
    # ─────────────────────────────────────────────────────────────────────

    def _status_bar(self) -> Panel:
        rsi_v  = _nan_safe(self._last("rsi"),  50.0)
        atr_v  = _nan_safe(self._last("atr"),   0.0)
        adx_v  = _nan_safe(self._last("adx"),   0.0)
        macd_h = _nan_safe(self._last("macd_hist"), 0.0)
        macd_x_b = self._last("macd_cross_bull", False)
        macd_x_s = self._last("macd_cross_bear", False)
        regime   = self._last("market_regime", "?")
        stoch_k  = _nan_safe(self._last("stoch_k"), 50.0)

        rsi_c  = C_GREEN if rsi_v < 35 else C_RED if rsi_v > 65 else C_DIM
        adx_c  = C_GREEN if adx_v > 25 else C_DIM
        macd_c = C_GREEN if macd_h > 0 else C_RED
        macd_s = "▲" if macd_x_b else ("▼" if macd_x_s else ("+" if macd_h > 0 else "-"))
        reg_c  = C_GREEN if regime == "TRENDING" else C_RED if regime == "CHOPPY" else C_GOLD

        ss = get_current_session_state(self._price_now(), self.cfg.gold.round_proximity)
        kz_c = C_GREEN if ss.in_kill_zone else C_DIM
        kz_s = f"[{kz_c}]{ss.session_name}[/{kz_c}]"

        # Forming bar
        fb = self.forming_bar
        if fb:
            fc    = fb.get("close", 0) or 0
            fo    = fb.get("open",  0) or 0
            pct   = fb.get("pct_change", (fc - fo) / fo * 100 if fo else 0)
            fvol  = fb.get("volume", 0) or 0
            fp_c  = C_GREEN if fc >= fo else C_RED
            fb_str = (f"  [{C_DIM}]│[/{C_DIM}]"
                      f"  [{C_DIM}]Forming: O {fo:,.1f}  C [/{C_DIM}][{fp_c}]{fc:,.1f}[/{fp_c}]"
                      f"  [{fp_c}]{pct:+.2f}%[/{fp_c}]"
                      f"  [{C_DIM}]vol {fvol:,.0f}[/{C_DIM}]")
        else:
            fb_str = ""

        n_long  = sum(1 for s in self.signals_log[-20:] if s.direction == "LONG")
        n_short = sum(1 for s in self.signals_log[-20:] if s.direction == "SHORT")
        n_manip = len(self.manip_alerts)

        in_kz  = self._last("in_kill_zone", False)
        kz_sym = f"[bold {C_GREEN}]▶ KZ[/bold {C_GREEN}]" if in_kz else ""

        willr_v = _nan_safe(self._last("willr"), -50.0)
        willr_c = C_GREEN if willr_v < -80 else C_RED if willr_v > -20 else C_DIM
        ts_v    = _nan_safe(self._last("trend_strength"), 0.0)
        ts_c    = C_GREEN if ts_v > 0.65 else C_RED if ts_v < 0.35 else C_DIM
        sq_on   = self._last("squeeze_on", False)
        sq_s2   = f"  [{C_GOLD}]◆SQZ[/{C_GOLD}]" if sq_on else ""

        t = Text()
        t.append_text(Text.from_markup(
            f" [{C_DIM}]RSI [/{C_DIM}][{rsi_c}]{rsi_v:.1f}[/{rsi_c}]"
            f"  [{C_DIM}]WR [/{C_DIM}][{willr_c}]{willr_v:.0f}[/{willr_c}]"
            f"  [{C_DIM}]ATR [/{C_DIM}][{C_WHITE}]{atr_v:.2f}[/{C_WHITE}]"
            f"  [{C_DIM}]ADX [/{C_DIM}][{adx_c}]{adx_v:.0f}[/{adx_c}]"
            f"  [{C_DIM}]MACD [/{C_DIM}][{macd_c}]{macd_s}[/{macd_c}]"
            f"  [{C_DIM}]Stoch [/{C_DIM}][{C_WHITE}]{stoch_k:.0f}[/{C_WHITE}]"
            f"  [{C_DIM}]TS [/{C_DIM}][{ts_c}]{ts_v:.2f}[/{ts_c}]"
            + sq_s2
            + f"  [{C_DIM}]│[/{C_DIM}]"
            f"  {kz_s}  "
            + (f"{kz_sym}  " if kz_sym else "")
            + f"[{reg_c}]{regime}[/{reg_c}]"
            + fb_str
            + f"  [{C_DIM}]│  ▲{n_long}L ▼{n_short}S[/{C_DIM}]"
            + (f"  [{C_ALERT}]◆{n_manip}M[/{C_ALERT}]" if n_manip > 0 else "")
            + ("  " + (f"[bold {C_GREEN}]AUTO[/bold {C_GREEN}]" if self.auto_mode else ""))
        ))

        return Panel(t, style=BG, padding=(0, 1))

    # ─────────────────────────────────────────────────────────────────────
    # STARTUP BANNER
    # ─────────────────────────────────────────────────────────────────────

    def print_startup(self):
        console.print()
        console.print("═" * 76)
        console.print("  [bold #FFD54F]◈  GOLD ELITE TERMINAL  V6.1  ─  PROFESSIONAL SCALPING SYSTEM[/bold #FFD54F]")
        console.print("  " + "─" * 72)
        console.print("  [RT]  [dim]Real-time:[/dim]  IB Gateway RT bars (5s → 1m/5m) + DOM L2")
        console.print("  [EX]  [dim]Execution:[/dim]  IB bracket orders (MKT entry + STP SL + LMT TP2)")
        console.print("  [BE]  [dim]Breakeven:[/dim]  Auto at TP1 — moves SL to entry")
        console.print("  [MA]  [dim]Manip:    [/dim]  Stop hunt / Liquidity grab / Fake BO / Delta div")
        console.print("  [AT]  [dim]Auto-trade:[/dim] A+ SNIPER + A STRONG only (--auto flag)")
        console.print("═" * 76)
        console.print()
