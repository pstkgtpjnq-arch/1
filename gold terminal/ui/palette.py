"""
Unified color palette — Gold Elite Terminal.
Single source of truth. Eliminates duplicate C_* dicts across ui/.
"""
from __future__ import annotations

# ── Chart colors ─────────────────────────────────────────────────────────────
BULL_STRONG = "bright_green"
BULL_MID    = "#4CAF50"
BULL_WEAK   = "#2E7D32"
BEAR_STRONG = "bright_red"
BEAR_MID    = "#E53935"
BEAR_WEAK   = "#C62828"
BULL_WICK   = "#388E3C"
BEAR_WICK   = "#C62828"
DOJI        = "#78909C"
BULL_FORM   = "#1B5E20"
BEAR_FORM   = "#7F0000"
WICK_FORM   = "#1C313A"

# ── EMAs ─────────────────────────────────────────────────────────────────────
EMA9    = "#00BCD4"
EMA21   = "#FFC107"
EMA50   = "#FF7043"
VWAP    = "#CE93D8"

# ── Trade levels ─────────────────────────────────────────────────────────────
SL      = "#FF1744"
TP1     = "#00E676"
TP2     = "#69F0AE"
ENTRY   = "#ECEFF1"

# ── Structure ─────────────────────────────────────────────────────────────────
SR        = "#546E7A"
ROUND_LVL = "#263238"
GRID_DOT  = "#1C2C33"
DAILY_O   = "#FF8A65"
PDH       = "#4DD0E1"
PDL       = "#80CBC4"
WEEKLY_O  = "#CE93D8"

# ── Markers ───────────────────────────────────────────────────────────────────
CUR_PRICE = "#FFD54F"
HI_MARK   = "#69F0AE"
LO_MARK   = "#FF5252"
BID       = "#43A047"
ASK       = "#E53935"
BOS_BULL  = "#00E676"
BOS_BEAR  = "#FF1744"
CHOCH     = "#FF8F00"

# ── Volume ────────────────────────────────────────────────────────────────────
VOL_BULL  = "#388E3C"
VOL_BEAR  = "#C62828"
VOL_BUY   = "#1B5E20"
VOL_SELL  = "#7F0000"
VOL_SPIKE = "#FF8F00"

# ── Axis ──────────────────────────────────────────────────────────────────────
AXIS      = "#546E7A"
AXIS_DIM  = "#263238"
TIME_LBL  = "#455A64"

# ── Panel UI ──────────────────────────────────────────────────────────────────
GOLD    = "#FFD54F"
GREEN   = "#00E676"
RED     = "#FF1744"
BLUE    = "#90CAF9"
DIM     = "#546E7A"
ALERT   = "#FFAB40"
PURPLE  = "#CE93D8"
CYAN    = "#80DEEA"
TEAL    = "#4DB6AC"
WHITE   = "#ECEFF1"
ORANGE  = "#FF8A65"
BG      = "on #080C14"

# ── Compact dict for chart renderer (backwards compat) ───────────────────────
CHART = dict(
    bull_strong=BULL_STRONG, bull_mid=BULL_MID, bull_weak=BULL_WEAK,
    bear_strong=BEAR_STRONG, bear_mid=BEAR_MID, bear_weak=BEAR_WEAK,
    bull_wick=BULL_WICK, bear_wick=BEAR_WICK, doji=DOJI,
    bull_form=BULL_FORM, bear_form=BEAR_FORM, wick_form=WICK_FORM,
    ema9=EMA9, ema21=EMA21, ema50=EMA50, vwap=VWAP,
    sl=SL, tp1=TP1, tp2=TP2, entry=ENTRY,
    sr=SR, round_lvl=ROUND_LVL, grid_dot=GRID_DOT,
    daily_open=DAILY_O, pdh=PDH, pdl=PDL, weekly_open=WEEKLY_O,
    cur_price=CUR_PRICE, hi_mark=HI_MARK, lo_mark=LO_MARK,
    bid=BID, ask=ASK,
    bos_bull=BOS_BULL, bos_bear=BOS_BEAR, choch=CHOCH,
    vol_bull=VOL_BULL, vol_bear=VOL_BEAR,
    vol_buy=VOL_BUY, vol_sell=VOL_SELL, vol_spike=VOL_SPIKE,
    axis=AXIS, axis_dim=AXIS_DIM, time_lbl=TIME_LBL,
)
