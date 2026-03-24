"""
Candlestick chart renderer — Gold Elite Terminal
═══════════════════════════════════════════════════════════════════════════════
Drawing layers (back → front):
  1.  Grid dots            (· very faint)     at Y-tick rows
  2.  Round number levels  (┄ dim)            adaptive step
  3.  S/R swing levels     (╌)               max 3H + 3L, clustered
  4.  Daily key levels     (━ ─ forced)       PDH PDL DO WO
  5.  EMAs / VWAP          (╱ ╲ ─ ·)         smooth connect ≤3 rows
  6.  Trade levels SL/TP   (─ forced)
  7.  Candles              (┃ │ forced)       3-tier brightness by ATR
  8.  BOS / CHoCH markers  (B C small)
  9.  Forming bar          (╎ dim)
  10. Signal markers       (▲ ▼ ◆)
  11. Current price        (┄ overwrites bg)  ◀label right
  12. H/L range markers    (H L right edge)

Optimisation:
  - ChartRenderer caches the base grid (layers 1-8 + 10) keyed by
    (n_bars, df length, last close, sl, tp1, tp2, width, height).
  - On most ticks only the forming bar (layer 9) and current price
    (layer 11) change → fast path copies cached grid, applies 2 layers,
    renders. Full rebuild ~every 5 minutes (new closed bar).
"""
from __future__ import annotations

import logging
import math
import shutil
from copy import deepcopy

import numpy as np
import pandas as pd
from rich.panel import Panel
from rich.text import Text

from ui.palette import CHART as C

log = logging.getLogger("gold_terminal")

# ── Drawing characters ────────────────────────────────────────────────────────
WICK_CH  = "│"
FORM_CH  = "╎"
BODY_CH  = "┃"
EMA_FLAT = "─"
EMA_UP   = "╱"
EMA_DOWN = "╲"
EMA_DOT  = "·"
SR_CH    = "╌"
ROUND_CH = "┄"
CUR_CH   = "┄"
GRID_DOT = "·"
VOL_BARS = "▁▂▃▄▅▆▇█"
Y_W      = 9   # Y-axis width (chars)

_BACKGROUND_CHARS = frozenset({
    " ", ROUND_CH, SR_CH, EMA_FLAT, EMA_UP, EMA_DOWN, EMA_DOT,
    "·", "╌", "┄", "─", "━",
})

EMPTY = (" ", "")


# ─────────────────────────────────────────────────────────────────────────────
class ChartRenderer:
    """
    Stateful renderer — caches the expensive base grid.

    Call render() every tick; it auto-selects fast-path vs full rebuild.
    """

    def __init__(self):
        self._base_grid: list | None = None    # G[row][col] = (ch, st)
        self._vol_grid:  list | None = None    # V[row][col] = (ch, st)
        self._base_key:  tuple       = ()      # invalidation key
        self._meta: dict             = {}      # CHT_H, VOL_H, n, pr, ticks, etc.

    # ── Public API ────────────────────────────────────────────────────────────

    def render(
        self,
        df: pd.DataFrame,
        n_bars: int = 70,
        sl: float | None = None,
        tp1: float | None = None,
        tp2: float | None = None,
        entry: float | None = None,
        direction: str | None = None,
        width: int | None = None,
        height: int | None = None,
        forming_bar: dict | None = None,
        bid: float | None = None,
        ask: float | None = None,
        daily_levels: dict | None = None,
        volume_profile=None,
    ) -> Panel:
        if df.empty or len(df) < 3:
            return Panel("[dim]Waiting for data...[/dim]",
                         title=_title(df, direction, sl, tp1),
                         border_style="blue")
        try:
            tw, th = shutil.get_terminal_size(fallback=(180, 46))
            if width  is None: width  = max(80, tw - 4)
            if height is None: height = max(18, int(th * 0.42) - 2)

            body = self._render(
                df, n_bars, width, height, sl, tp1, tp2, entry,
                forming_bar, bid, ask, daily_levels, volume_profile
            )
        except Exception as exc:
            log.debug("chart render: %s", exc, exc_info=True)
            body = Text(f"  render error: {exc}")

        return Panel(body, title=_title(df, direction, sl, tp1),
                     border_style="blue", padding=(0, 0))

    # ── Internal ──────────────────────────────────────────────────────────────

    def _render(self, df, n_bars, width, height, sl, tp1, tp2, entry,
                forming_bar, bid, ask, daily_levels, volume_profile) -> Text:

        VOL_H = max(3, height // 7)
        CHT_H = max(5, height - VOL_H - 1)

        has_forming = bool(forming_bar and forming_bar.get("close"))
        hist_n = min(len(df), n_bars - (1 if has_forming else 0), width - Y_W - 2)
        hist_n = max(1, hist_n)

        v     = df.tail(hist_n).copy()
        op_h  = v["open"].to_numpy(float)
        hi_h  = v["high"].to_numpy(float)
        lo_h  = v["low"].to_numpy(float)
        cl_h  = v["close"].to_numpy(float)

        if has_forming:
            fb   = forming_bar
            op_f = np.array([float(fb.get("open",  cl_h[-1]))])
            hi_f = np.array([float(fb.get("high",  cl_h[-1]))])
            lo_f = np.array([float(fb.get("low",   cl_h[-1]))])
            cl_f = np.array([float(fb.get("close", cl_h[-1]))])
            vl_f = np.array([float(fb.get("volume", 0))])
        else:
            op_f = hi_f = lo_f = cl_f = vl_f = np.array([])

        op = np.concatenate([op_h, op_f])
        hi = np.concatenate([hi_h, hi_f])
        lo = np.concatenate([lo_h, lo_f])
        cl = np.concatenate([cl_h, cl_f])
        n  = len(op)

        vol_h  = (v["volume"].to_numpy(float)
                  if "volume" in v.columns and v["volume"].sum() > 0
                  else np.zeros(hist_n))
        vol_vals = np.concatenate([vol_h, vl_f])
        avg_vol  = vol_h.mean() if len(vol_h) else 1.0

        has_delta = "buy_vol" in v.columns and "sell_vol" in v.columns
        buy_h  = v["buy_vol"].to_numpy(float)  if has_delta else None
        sell_h = v["sell_vol"].to_numpy(float) if has_delta else None

        atr_arr = v["atr"].to_numpy(float) if "atr" in v.columns else None
        atr_val = 0.0
        if atr_arr is not None:
            a = float(atr_arr[-1])
            if not math.isnan(a): atr_val = a
        if atr_val < 0.5:
            atr_val = (hi_h.max() - lo_h.min()) * 0.015

        # Price range — anchored to candle extremes first
        plo = lo.min(); phi = hi.max()

        # Trade levels always expand range (they're operationally critical)
        for lv in (sl, tp1, tp2, entry, bid, ask):
            if lv: plo = min(plo, lv); phi = max(phi, lv)

        # Daily levels: only include if within 3× the raw candle range.
        # Distant levels (e.g. WO 500 pts away) compress price action — skip them.
        dl = daily_levels or {}
        candle_rng = (phi - plo) or atr_val * 5 or 10.0
        _max_level_dist = candle_rng * 3.0
        for k in ("daily_open", "weekly_open", "prev_day_high", "prev_day_low"):
            lv = dl.get(k)
            if lv and abs(lv - (phi + plo) / 2) <= _max_level_dist:
                plo = min(plo, lv); phi = max(phi, lv)

        pad  = max(atr_val * 1.5, (phi - plo) * 0.04)
        plo -= pad; phi += pad
        rng  = phi - plo or 1.0

        def pr(price: float) -> int:
            row = int((phi - float(price)) / rng * (CHT_H - 1))
            return max(0, min(CHT_H - 1, row))

        # ── Cache key for base grid ───────────────────────────────────────
        base_key = (
            hist_n, len(df), float(cl_h[-1]),
            sl, tp1, tp2, entry,
            width, height, CHT_H, VOL_H,
            tuple((k, dl.get(k)) for k in ("daily_open", "weekly_open",
                                            "prev_day_high", "prev_day_low")),
        )

        if base_key != self._base_key or self._base_grid is None:
            self._build_base(
                v, n, hist_n, CHT_H, VOL_H,
                op_h, hi_h, lo_h, cl_h, op, hi, lo, cl,
                vol_h, vol_vals, avg_vol,
                has_delta, buy_h, sell_h,
                atr_val, plo, phi, rng, pr,
                sl, tp1, tp2, entry,
                dl,
            )
            self._base_key = base_key
            self._meta = dict(
                CHT_H=CHT_H, VOL_H=VOL_H, n=n, hist_n=hist_n,
                plo=plo, phi=phi, rng=rng, pr=pr,
                hi_h=hi_h, lo_h=lo_h, cl_h=cl_h, cl=cl, op=op,
                vol_h=vol_h, vol_vals=vol_vals, avg_vol=avg_vol,
                has_delta=has_delta, buy_h=buy_h, v=v,
            )

        # ── Fast path: copy base, apply live layers ────────────────────────
        G = [row[:] for row in self._base_grid]
        V = [row[:] for row in self._vol_grid]
        m = self._meta

        # Layer 9 — Forming bar
        if has_forming:
            fi   = m["hist_n"]
            o, c_v, h, l = op_f[0], cl_f[0], hi_f[0], lo_f[0]
            bull = c_v >= o
            bst  = C["bull_form"] if bull else C["bear_form"]
            wst  = C["wick_form"]
            rh = pr(h); rl = pr(l)
            rt = pr(max(o, c_v)); rb = pr(min(o, c_v))
            for row in range(rh, rl + 1):
                if 0 <= row < CHT_H and fi < m["n"]:
                    G[row][fi] = (BODY_CH if rt <= row <= rb else FORM_CH,
                                  bst     if rt <= row <= rb else wst)
            # Forming bar volume
            ratio = (vl_f[0] / (m["vol_vals"].max() or 1.0))
            if ratio > 0.01 and fi < m["n"]:
                ff   = ratio * VOL_H
                full = int(ff)
                for vrow in range(VOL_H):
                    rfb = VOL_H - 1 - vrow
                    if rfb < full and fi < len(V[vrow]):
                        V[vrow][fi] = ("█", "dim " + C["vol_bull" if c_v >= o else "vol_bear"])

        # Layer 11 — Current price line
        cur = float(cl[-1]) if len(cl) else 0.0
        _right_labels: dict[int, tuple[str, str]] = dict(self._base_right_labels)
        if m["plo"] <= cur <= m["phi"]:
            cur_row = pr(cur)
            for c_i in range(m["n"]):
                if G[cur_row][c_i][0] in _BACKGROUND_CHARS:
                    G[cur_row][c_i] = (CUR_CH, C["cur_price"])
            _right_labels[cur_row] = (f"◀{cur:,.1f}", C["cur_price"])

        # H/L markers
        hi_row_mark = pr(m["hi_h"].max())
        lo_row_mark = pr(m["lo_h"].min())
        if hi_row_mark not in _right_labels:
            _right_labels[hi_row_mark] = (f"↑{m['hi_h'].max():,.1f}", C["hi_mark"])
        if lo_row_mark not in _right_labels and lo_row_mark != hi_row_mark:
            _right_labels[lo_row_mark] = (f"↓{m['lo_h'].min():,.1f}", C["lo_mark"])

        return self._render_text(G, V, _right_labels, m, v, CHT_H, VOL_H, pr,
                                 has_forming, forming_bar, bid, ask)

    # ── Full base-grid rebuild (layers 1-8 + 10) ──────────────────────────────

    def _build_base(
        self, v, n, hist_n, CHT_H, VOL_H,
        op_h, hi_h, lo_h, cl_h, op, hi, lo, cl,
        vol_h, vol_vals, avg_vol,
        has_delta, buy_h, sell_h,
        atr_val, plo, phi, rng, pr,
        sl, tp1, tp2, entry, dl,
    ):
        G = [[EMPTY] * n for _ in range(CHT_H)]
        V = [[EMPTY] * n for _ in range(VOL_H)]

        def put(row, col, ch, st, force=False):
            if 0 <= row < CHT_H and 0 <= col < n:
                if force or G[row][col] == EMPTY:
                    G[row][col] = (ch, st)

        def hline(row, ch, st, force=False):
            for c in range(n):
                put(row, c, ch, st, force=force)

        # Y ticks
        raw  = rng / max(CHT_H // 4, 1)
        mag  = 10 ** max(0, int(math.log10(raw + 1e-9)))
        step = round(raw / mag) * mag or 1.0
        t    = math.ceil(plo / step) * step
        ticks: dict[int, float] = {}
        while t <= phi:
            ticks[pr(t)] = t
            t += step

        # L1 Grid dots
        for tick_row in ticks:
            for c in range(n):
                put(tick_row, c, GRID_DOT, C["grid_dot"])

        # L2 Round numbers
        midprice = (phi + plo) / 2
        if   midprice > 4000: round_step = 200.0
        elif midprice > 2000: round_step = 100.0
        elif midprice > 500:  round_step =  50.0
        else:                 round_step =  25.0
        cnt = 0
        r_price = math.ceil(plo / round_step) * round_step
        while r_price <= phi and cnt < 6:
            hline(pr(r_price), ROUND_CH, C["round_lvl"])
            r_price += round_step; cnt += 1

        # L3 Swing S/R
        cluster = max(rng * 0.025, atr_val * 0.8)
        swing_highs: list[float] = []
        swing_lows:  list[float] = []
        if "is_swing_high" in v.columns:
            for i in range(hist_n - 1, -1, -1):
                p = float(hi_h[i])
                if not v["is_swing_high"].iloc[i] or not (plo <= p <= phi): continue
                if not any(abs(p - ex) < cluster for ex in swing_highs):
                    swing_highs.append(p)
                if len(swing_highs) >= 3: break
        if "is_swing_low" in v.columns:
            for i in range(hist_n - 1, -1, -1):
                p = float(lo_h[i])
                if not v["is_swing_low"].iloc[i] or not (plo <= p <= phi): continue
                if not any(abs(p - ex) < cluster for ex in swing_lows):
                    swing_lows.append(p)
                if len(swing_lows) >= 3: break
        for p in swing_highs: hline(pr(p), SR_CH, C["sr"])
        for p in swing_lows:  hline(pr(p), SR_CH, C["sr"])

        # L4 Daily key levels
        right_labels: dict[int, tuple[str, str]] = {}

        def _daily_level(price, label, col, ch="─"):
            if price and plo <= float(price) <= phi:
                row = pr(float(price))
                hline(row, ch, col, force=True)
                right_labels[row] = (label, col)

        _daily_level(dl.get("weekly_open"),   "WO",  C["weekly_open"], "╌")
        _daily_level(dl.get("prev_day_low"),  "PDL", C["pdl"])
        _daily_level(dl.get("prev_day_high"), "PDH", C["pdh"])
        _daily_level(dl.get("daily_open"),    "DO",  C["daily_open"], "━")

        # L5 EMAs / VWAP
        for col_name, col_sty in (
            ("ema_fast", C["ema9"]),
            ("ema_mid",  C["ema21"]),
            ("ema_slow", C["ema50"]),
            ("vwap",     C["vwap"]),
        ):
            if col_name not in v.columns: continue
            vals_h = v[col_name].to_numpy(float)
            vals   = np.concatenate([vals_h, [float("nan")] * max(0, n - hist_n)])
            prev_row: int | None = None
            for i in range(hist_n):
                val = vals[i]
                if math.isnan(val) or not (plo <= val <= phi):
                    prev_row = None; continue
                row = pr(val)
                if prev_row is None:
                    ch = EMA_DOT
                elif row < prev_row:
                    ch = EMA_UP
                    if 1 < (prev_row - row) <= 3:
                        for mid in range(prev_row - 1, row, -1):
                            put(mid, i, EMA_UP, col_sty)
                elif row > prev_row:
                    ch = EMA_DOWN
                    if 1 < (row - prev_row) <= 3:
                        for mid in range(prev_row + 1, row):
                            put(mid, i, EMA_DOWN, col_sty)
                else:
                    ch = EMA_FLAT
                put(row, i, ch, col_sty)
                prev_row = row

        # L6 Trade levels
        for lvl, col in ((sl, C["sl"]), (tp1, C["tp1"]),
                         (tp2, C["tp2"]), (entry, C["entry"])):
            if lvl and plo <= lvl <= phi:
                hline(pr(lvl), "─", col, force=True)

        # L7 Candles
        for i in range(hist_n):
            o, c_v, h, l = op_h[i], cl_h[i], hi_h[i], lo_h[i]
            bull      = c_v >= o
            full_rng  = h - l or 0.001
            body_size = abs(c_v - o)
            doji      = body_size < full_rng * 0.03

            if doji:
                bst = C["doji"]; wst = C["doji"]; bch = "─"
            elif bull:
                wst = C["bull_wick"]; bch = BODY_CH
                ratio = body_size / atr_val if atr_val else 0.5
                bst = C["bull_strong"] if ratio > 0.5 else (C["bull_mid"] if ratio > 0.2 else C["bull_weak"])
            else:
                wst = C["bear_wick"]; bch = BODY_CH
                ratio = body_size / atr_val if atr_val else 0.5
                bst = C["bear_strong"] if ratio > 0.5 else (C["bear_mid"] if ratio > 0.2 else C["bear_weak"])

            rh = pr(h); rl = pr(l)
            rt = pr(max(o, c_v)); rb = pr(min(o, c_v))
            for row in range(rh, rl + 1):
                G[row][i] = (bch if rt <= row <= rb else WICK_CH,
                             bst if rt <= row <= rb else wst)
            if doji:
                G[pr(c_v)][i] = ("─", C["doji"])

        # L8 BOS / CHoCH
        for col, marker, col_sty, row_fn in (
            ("bos_bull",   "B", C["bos_bull"],  lambda i: max(pr(hi_h[i]) - 1, 0)),
            ("bos_bear",   "B", C["bos_bear"],  lambda i: min(pr(lo_h[i]) + 1, CHT_H-1)),
            ("choch_bull", "C", C["choch"],     lambda i: max(pr(hi_h[i]) - 1, 0)),
            ("choch_bear", "C", C["choch"],     lambda i: min(pr(lo_h[i]) + 1, CHT_H-1)),
        ):
            if col not in v.columns: continue
            for i in range(hist_n):
                if v[col].iloc[i]:
                    put(row_fn(i), i, marker, f"bold {col_sty}", force=True)

        # L10 Signal markers
        for col, target in (("bull_pin", set()), ("bear_pin", set())):
            pass
        bull_pins: set[int] = set()
        bear_pins: set[int] = set()
        for col, target in (("bull_pin", bull_pins), ("bear_pin", bear_pins)):
            if col in v.columns:
                for i in range(hist_n):
                    if v[col].iloc[i]: target.add(i)
        for i in bull_pins:
            put(min(pr(lo_h[i]) + 1, CHT_H-1), i, "◆", f"bold {C['tp1']}", force=True)
        for i in bear_pins:
            put(max(pr(hi_h[i]) - 1, 0), i, "◆", f"bold {C['sl']}", force=True)
        if "long_signal" in v.columns:
            for i in range(hist_n):
                if v["long_signal"].iloc[i]:
                    G[min(pr(lo_h[i]) + 1, CHT_H-1)][i] = ("▲", f"bold {C['tp1']}")
        if "short_signal" in v.columns:
            for i in range(hist_n):
                if v["short_signal"].iloc[i]:
                    G[max(pr(hi_h[i]) - 1, 0)][i] = ("▼", f"bold {C['sl']}")

        # Volume grid (base — no forming bar)
        vol_max = vol_vals.max() or 1.0
        for i in range(hist_n):
            ratio = vol_vals[i] / vol_max
            if ratio < 0.01: continue
            is_spk = vol_vals[i] > avg_vol * 1.8
            ff = ratio * VOL_H; full = int(ff); frac = ff - full

            if has_delta and i < len(buy_h) and vol_h[i] > 0:
                buy_r  = max(0.0, min(1.0, buy_h[i] / vol_h[i]))
                buy_rows  = int(full * buy_r)
                sell_rows = full - buy_rows
            else:
                buy_rows = full // 2; sell_rows = full - buy_rows

            base_st = C["vol_spike"] if is_spk else (C["vol_bull"] if cl[i] >= op[i] else C["vol_bear"])
            for vrow in range(VOL_H):
                rfb = VOL_H - 1 - vrow
                if rfb < sell_rows:
                    st = C["vol_sell"] if has_delta else base_st
                    V[vrow][i] = ("█", st)
                elif rfb < full:
                    st = C["vol_buy"] if has_delta else base_st
                    V[vrow][i] = ("█", st)
                elif rfb == full and frac > 0.1:
                    V[vrow][i] = (VOL_BARS[min(7, int(frac * 8))], base_st)

        self._base_grid        = G
        self._vol_grid         = V
        self._base_right_labels = right_labels
        self._base_ticks        = ticks

    # ── Text assembly ─────────────────────────────────────────────────────────

    def _render_text(self, G, V, right_labels, m, v, CHT_H, VOL_H, pr,
                     has_forming, forming_bar, bid, ask) -> Text:
        ticks  = self._base_ticks
        n      = m["n"]
        hist_n = m["hist_n"]

        out = Text(no_wrap=True)

        for row in range(CHT_H):
            if row in ticks:
                out.append(f"{ticks[row]:>7.1f} ┤", style=C["axis"])
            else:
                out.append(" " * (Y_W - 1) + "│", style=C["axis_dim"])
            for ch, st in G[row]:
                out.append(ch, style=st or "")
            if row in right_labels:
                lbl, lst = right_labels[row]
                out.append(" " + lbl, style=lst)
            out.append("\n")

        out.append(" " * (Y_W - 1) + "├" + "─" * n + "\n", style=C["axis_dim"])
        for vrow in range(VOL_H):
            out.append(" " * Y_W)
            for ch, st in V[vrow]:
                out.append(ch, style=st)
            out.append("\n")

        out.append(" " * (Y_W - 1) + "└" + "─" * n + "\n", style=C["axis"])
        out.append(" " * Y_W)

        if isinstance(v.index, pd.DatetimeIndex):
            step_t = max(1, hist_n // 8)
            tline  = [" "] * n
            _sess  = {(0, 0): "A", (8, 0): "L", (13, 30): "N"}
            for i in range(hist_n):
                ts = v.index[i]
                if (ts.hour, ts.minute) in _sess:
                    tline[i] = "│"
            for i in range(0, hist_n, step_t):
                if tline[i] != " ": continue
                lbl = v.index[i].strftime("%H:%M")
                for k, ch in enumerate(lbl):
                    if i + k < hist_n and tline[i + k] == " ":
                        tline[i + k] = ch
            if has_forming and hist_n < n:
                tline[hist_n] = "▸"
            out.append("".join(tline), style=C["time_lbl"])
        else:
            step_t = max(1, n // 8)
            tline  = [" "] * n
            for i in range(0, n, step_t):
                for k, ch in enumerate(f"{i:02d}"):
                    if i + k < n: tline[i + k] = ch
            out.append("".join(tline), style=C["time_lbl"])

        # EMA legend
        out.append("\n" + " " * Y_W)
        for col_name, lbl, col_sty in (
            ("ema_fast", "EMA9",  C["ema9"]),
            ("ema_mid",  "EMA21", C["ema21"]),
            ("ema_slow", "EMA50", C["ema50"]),
            ("vwap",     "VWAP",  C["vwap"]),
        ):
            if col_name in v.columns:
                try:
                    fv = float(v[col_name].iloc[-1])
                    if not math.isnan(fv):
                        out.append(f" {lbl}:{fv:.0f}", style=col_sty)
                except Exception:
                    pass

        if has_forming and forming_bar:
            fc  = float(forming_bar.get("close", 0))
            fo  = float(forming_bar.get("open",  fc) or fc)
            pct = (fc - fo) / fo * 100 if fo else 0.0
            c   = C["vol_bull"] if pct >= 0 else C["vol_bear"]
            out.append(f"   ▸{fc:,.1f}", style="dim")
            out.append(f"({pct:+.2f}%)", style=c)

        return out


# ── Module-level singleton ─────────────────────────────────────────────────────
_renderer = ChartRenderer()


def render_chart(
    df: pd.DataFrame,
    n_bars: int = 70,
    sl: float | None = None,
    tp1: float | None = None,
    tp2: float | None = None,
    entry: float | None = None,
    direction: str | None = None,
    width: int | None = None,
    height: int | None = None,
    forming_bar: dict | None = None,
    bid: float | None = None,
    ask: float | None = None,
    daily_levels: dict | None = None,
    volume_profile=None,
) -> Panel:
    """Convenience wrapper around the module-level ChartRenderer singleton."""
    return _renderer.render(
        df=df, n_bars=n_bars, sl=sl, tp1=tp1, tp2=tp2, entry=entry,
        direction=direction, width=width, height=height,
        forming_bar=forming_bar, bid=bid, ask=ask,
        daily_levels=daily_levels, volume_profile=volume_profile,
    )


# ── Utilities ─────────────────────────────────────────────────────────────────

def sparkline(series: pd.Series, width: int = 20) -> str:
    B = "▁▂▃▄▅▆▇█"
    if series.empty: return "─" * width
    vals = series.tail(width).values.astype(float)
    mn, mx = vals.min(), vals.max()
    rng = mx - mn or 1.0
    return "".join(B[min(7, int((v - mn) / rng * 8))] for v in vals)


def _title(df, direction, sl, tp1) -> str:
    if df.empty:
        return "◈ [bold]XAUUSD · 5M[/bold]"
    last  = df.iloc[-1]
    price = float(last["close"])
    chg   = price - float(df["close"].iloc[-2]) if len(df) > 1 else 0.0
    cc    = "bright_green" if chg >= 0 else "bright_red"
    ca    = "▲" if chg >= 0 else "▼"
    try:
        ohlc = (f"  [dim]O:{float(last['open']):.0f} "
                f"H:{float(last['high']):.0f} "
                f"L:{float(last['low']):.0f}[/dim]")
    except Exception:
        ohlc = ""
    atr_str = ""
    if "atr" in df.columns:
        a = float(df["atr"].iloc[-1])
        if not math.isnan(a): atr_str = f"  [dim]ATR:{a:.1f}[/dim]"
    pos = ""
    if direction:
        dc = "bright_green" if direction == "LONG" else "bright_red"
        pos = f"  │  [{dc}]{direction}[/{dc}]"
        if sl:  pos += f"  [red]SL:{sl:.0f}[/red]"
        if tp1: pos += f"  [green]TP:{tp1:.0f}[/green]"
    return (
        f"◈ [bold]XAUUSD · 5M[/bold]  "
        f"[bold]{price:,.2f}[/bold]  [{cc}]{ca}{abs(chg):.2f}[/{cc}]"
        f"{ohlc}{atr_str}{pos}"
    )
