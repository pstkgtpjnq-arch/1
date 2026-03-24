"""
Trade Manager — Automated order execution for Gold Elite Terminal V6.1.

Handles:
- Auto-execution of A+ SNIPER and A STRONG signals via IB bracket orders
- Breakeven management: moves SL to entry when TP1 is reached
- Position tracking with live P&L
- Max 1 open position at a time (safe for small accounts)
"""
import logging
import math
from dataclasses import dataclass, field
from typing import Optional, List

log = logging.getLogger("gold_terminal")


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ActiveTrade:
    """Tracks an open bracket trade with partial TP1 + trailing stop."""
    direction: str          # "LONG" or "SHORT"
    entry_price: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    lots: float
    quality: str

    # IB Order objects (ib_insync Order)
    parent_order: object = None
    sl_order:     object = None
    tp1_order:    object = None   # partial close at TP1
    tp_order:     object = None   # TP2 full close

    # IB Trade objects
    parent_trade: object = None
    sl_trade:     object = None
    tp1_trade:    object = None
    tp_trade:     object = None

    # State
    filled_price:    float = 0.0
    breakeven_done:  bool  = False
    tp1_hit:         bool  = False      # partial close executed
    tp1_lots:        float = 0.0        # lots closed at TP1
    trailing_active: bool  = False      # trailing stop engaged
    trail_offset:    float = 0.0        # ATR-based trail distance
    status:          str   = "PENDING"  # PENDING → OPEN → CLOSED
    close_reason:    str   = ""         # TP1_HIT, TP2_HIT, SL_HIT, MANUAL, BE_HIT, TRAIL_HIT
    signal_id:       int   = 0          # SignalStore row id
    opened_at:       float = 0.0        # time.time() when entry filled (for max-hold calc)


@dataclass
class TradeResult:
    """Archived completed trade."""
    direction: str
    entry: float
    exit_price: float
    lots: float
    pnl_pips: float
    result: str


# ─────────────────────────────────────────────────────────────────────────────
# TRADE MANAGER
# ─────────────────────────────────────────────────────────────────────────────

class TradeManager:
    """
    Automated trade execution and management.

    Usage:
        tm = TradeManager(ib_client, cfg)
        tm.enabled = True            # Activated by --auto flag

        # On each new signal:
        tm.execute_signal(signal)

        # In main loop (every 2s):
        tm.tick(current_price)

    Notes on IB bracket order construction:
        - Entry:  MarketOrder  (parent, transmit=False)
        - SL:     StopOrder    (child,  transmit=False)
        - TP:     LimitOrder   (child,  transmit=True ← sends all 3)

    Breakeven:
        When price crosses TP1, the SL order auxPrice is modified
        to the original fill price (entry). Uses placeOrder() again
        with the same orderId — IB treats it as a modification.
    """

    # Only auto-execute these qualities
    AUTO_QUALITIES = ("A+", "A ")

    def __init__(self, ib_client, cfg):
        self.ib_client = ib_client   # core.ib_client.IBClient instance
        self.cfg = cfg
        self.enabled: bool = False   # Must be True to place real orders

        self.active: Optional[ActiveTrade] = None
        self.history: List[TradeResult] = []

    # ─────────────────────────────────────────────────────────
    # PUBLIC API
    # ─────────────────────────────────────────────────────────

    def execute_signal(self, signal) -> bool:
        """
        Execute a signal as a bracket order.
        Returns True if order was placed.
        """
        if not self.enabled:
            return False

        # Quality gate — only A+ and A STRONG
        quality_ok = any(q in signal.quality for q in self.AUTO_QUALITIES)
        if not quality_ok:
            log.info(f"[dim]Auto-skip: {signal.quality} not in auto-execute tier[/dim]")
            return False

        # Only 1 position at a time
        if self.active and self.active.status != "CLOSED":
            log.warning("[yellow]⚠ Auto-trade blocked — position already open[/yellow]")
            return False

        # Validate SL/TP
        sl_bad  = (not signal.sl)  or signal.sl  <= 0 or math.isnan(signal.sl)
        tp2_bad = (not signal.tp2) or signal.tp2 <= 0 or math.isnan(signal.tp2)
        if sl_bad or tp2_bad:
            log.warning("[yellow]⚠ Invalid SL/TP — skipping auto-execute[/yellow]")
            return False

        if not self._ib_ok():
            log.error("[red]Cannot execute — not connected to IB[/red]")
            return False

        lots = max(
            signal.lot_size or self.cfg.account.min_lot_size,
            self.cfg.account.min_lot_size
        )
        lots = min(lots, self.cfg.account.max_lot_size)

        return self._place_bracket(signal, lots)

    def tick(self, current_price: float, atr: float = 0.0,
             max_hold_bars: int = 96):
        """
        Call every dashboard refresh cycle.
        Handles:
          1. Status sync from IB
          2. Partial close at TP1 (50% of position)
          3. Breakeven move after TP1
          4. Trailing stop (0.5 ATR) after breakeven
          5. Max hold time protection (default 96 bars = 8h on 5m)
        """
        if not self.active or self.active.status == "CLOSED":
            return

        self._sync_status()
        if self.active and self.active.status == "OPEN":
            self._check_tp1_partial(current_price)
            self._check_breakeven(current_price)
            self._check_trailing(current_price, atr)
            self._check_max_hold(max_hold_bars)

    def close_position(self) -> bool:
        """Manually close the active position at market."""
        if not self.active or self.active.status != "OPEN":
            log.warning("No open position to close")
            return False

        if not self._ib_ok():
            return False

        try:
            from ib_insync import MarketOrder
            direction = self.active.direction
            close_action = "SELL" if direction == "LONG" else "BUY"
            close_order = MarketOrder(close_action, self.active.lots)
            self.ib_client.ib.placeOrder(self.ib_client.contract, close_order)

            # Cancel remaining bracket legs
            self._cancel_bracket_legs()

            self._archive("MANUAL")
            log.info("[cyan]Position closed manually[/cyan]")
            return True

        except Exception as e:
            log.error(f"Manual close error: {e}")
            return False

    def get_position_info(self) -> dict:
        """Return current position state for dashboard display."""
        if not self.active or self.active.status == "CLOSED":
            return {}

        t       = self.active
        entry   = t.filled_price or t.entry_price
        slippage = 0.0
        if t.filled_price and t.entry_price:
            slippage = (t.filled_price - t.entry_price if t.direction == "LONG"
                        else t.entry_price - t.filled_price)

        # Compute R-at-risk for reference
        sl_dist = abs(entry - t.sl_price) if entry and t.sl_price else 1.0

        # Time in trade
        open_since = getattr(t, "opened_at", None)
        bars_in_trade = 0
        if open_since is not None:
            import time
            elapsed_s = time.time() - open_since
            bars_in_trade = int(elapsed_s / 300)   # 5m bars

        info = {
            "direction":    t.direction,
            "entry":        entry,
            "signal_price": t.entry_price,   # original signal price (pre-fill)
            "sl":           t.sl_price,
            "tp1":          t.tp1_price,
            "tp2":          t.tp2_price,
            "lots":         t.lots,
            "quality":      t.quality,
            "be_active":    t.breakeven_done,
            "status":       t.status,
            "slippage":     slippage,
            "sl_dist":      sl_dist,
            "bars_in_trade": bars_in_trade,
        }
        return info

    def get_stats(self) -> dict:
        """Return trade history summary."""
        if not self.history:
            return {"total": 0, "tp": 0, "sl": 0, "be": 0, "win_rate": 0.0,
                    "tp_hit": 0, "sl_hit": 0, "be_hit": 0}
        total   = len(self.history)
        tp_hits = sum(1 for r in self.history if r.result in ("TP1_HIT", "TP2_HIT"))
        sl_hits = sum(1 for r in self.history if r.result == "SL_HIT")
        be_hits = sum(1 for r in self.history if r.result == "BE_HIT")
        wr_float = tp_hits / total if total else 0.0
        return {
            "total":    total,
            "tp":       tp_hits,   # alias
            "tp_hit":   tp_hits,
            "sl":       sl_hits,
            "sl_hit":   sl_hits,
            "be":       be_hits,
            "be_hit":   be_hits,
            "win_rate": round(wr_float, 4),   # float — e.g. 0.62
        }

    # ─────────────────────────────────────────────────────────
    # BRACKET ORDER CONSTRUCTION
    # ─────────────────────────────────────────────────────────

    def _place_bracket(self, signal, lots: float) -> bool:
        """
        Place a split bracket: entry + SL + TP1 (50% lots) + TP2 (50% lots).
        After TP1 fills, SL moves to breakeven and trailing activates.
        """
        from ib_insync import Order

        direction = signal.direction
        action    = "BUY"  if direction == "LONG"  else "SELL"
        reverse   = "SELL" if direction == "LONG"  else "BUY"

        # Split lots: 50% at TP1, 50% at TP2
        lots_tp1 = round(lots * 0.5, 2)
        lots_tp2 = lots - lots_tp1
        if lots_tp1 < 0.01:
            lots_tp1 = lots
            lots_tp2 = 0.0

        try:
            ib       = self.ib_client.ib
            contract = self.ib_client.contract

            # ── Parent: Market entry (full lots) ──────────────────────────
            parent            = Order()
            parent.action     = action
            parent.orderType  = "MKT"
            parent.totalQuantity = lots
            parent.transmit   = False
            parent_trade      = ib.placeOrder(contract, parent)
            parent_id         = parent.orderId

            # ── Stop Loss (full lots initially, reduced after TP1) ────────
            sl_ord            = Order()
            sl_ord.action     = reverse
            sl_ord.orderType  = "STP"
            sl_ord.auxPrice   = round(signal.sl, 2)
            sl_ord.totalQuantity = lots
            sl_ord.parentId   = parent_id
            sl_ord.tif        = "GTC"    # persists across sessions
            sl_ord.transmit   = False
            sl_trade          = ib.placeOrder(contract, sl_ord)

            # ── TP1: Limit order for 50% ──────────────────────────────────
            tp1_ord           = Order()
            tp1_ord.action    = reverse
            tp1_ord.orderType = "LMT"
            tp1_ord.lmtPrice  = round(signal.tp1, 2)
            tp1_ord.totalQuantity = lots_tp1
            tp1_ord.parentId  = parent_id
            tp1_ord.tif       = "GTC"
            tp1_ord.transmit  = False if lots_tp2 > 0 else True
            tp1_trade         = ib.placeOrder(contract, tp1_ord)

            # ── TP2: Limit order for remaining 50% ────────────────────────
            tp2_ord   = None
            tp2_trade = None
            if lots_tp2 > 0:
                tp2_ord           = Order()
                tp2_ord.action    = reverse
                tp2_ord.orderType = "LMT"
                tp2_ord.lmtPrice  = round(signal.tp2, 2)
                tp2_ord.totalQuantity = lots_tp2
                tp2_ord.parentId  = parent_id
                tp2_ord.tif       = "GTC"
                tp2_ord.transmit  = True   # ← sends everything
                tp2_trade         = ib.placeOrder(contract, tp2_ord)

            # Trailing offset = 0.5 ATR (will be set on first tick with ATR)
            self.active = ActiveTrade(
                direction    = direction,
                entry_price  = signal.price,
                sl_price     = signal.sl,
                tp1_price    = signal.tp1,
                tp2_price    = signal.tp2,
                lots         = lots,
                tp1_lots     = lots_tp1,
                quality      = signal.quality,
                parent_order = parent,
                sl_order     = sl_ord,
                tp1_order    = tp1_ord,
                tp_order     = tp2_ord,
                parent_trade = parent_trade,
                sl_trade     = sl_trade,
                tp1_trade    = tp1_trade,
                tp_trade     = tp2_trade,
                status       = "PENDING",
            )

            log.info(
                f"[bold green]AUTO-TRADE PLACED[/bold green] | "
                f"{action} {lots} lots XAUUSD @ MKT | "
                f"SL={signal.sl:.2f}  TP1={signal.tp1:.2f} ({lots_tp1}L)  "
                f"TP2={signal.tp2:.2f} ({lots_tp2}L) | {signal.quality}"
            )
            return True

        except Exception as e:
            log.error(f"[red]Bracket order error: {e}[/red]")
            return False

    # ─────────────────────────────────────────────────────────
    # STATUS SYNC
    # ─────────────────────────────────────────────────────────

    def _sync_status(self):
        """Update active trade status from IB order states."""
        t = self.active
        if not t:
            return

        try:
            pt = t.parent_trade
            if pt is None:
                return

            ps = pt.orderStatus.status

            if ps == "Filled" and t.status == "PENDING":
                t.status = "OPEN"
                import time as _time
                t.opened_at = _time.time()
                fill = pt.orderStatus.avgFillPrice
                if fill:
                    t.filled_price = fill
                slippage = (t.filled_price - t.entry_price if t.direction == "LONG"
                            else t.entry_price - t.filled_price)
                log.info(
                    f"[green]✓ Entry filled @ {t.filled_price:.2f} "
                    f"(signal {t.entry_price:.2f}, slip {slippage:+.2f})[/green]"
                )

            # Check if TP2 filled (full close on remaining lots)
            if t.tp_trade and t.tp_trade.orderStatus.status == "Filled":
                if t.status == "OPEN":
                    self._archive("TP2_HIT")
                    return

            # Check if TP1 filled (partial — handled separately in _check_tp1_partial)
            # But if only TP1 order exists (no TP2), treat as full TP
            if (t.tp1_trade and t.tp1_trade.orderStatus.status == "Filled"
                    and t.tp_trade is None):
                if t.status == "OPEN":
                    self._archive("TP1_HIT")
                    return

            # Check if SL filled
            if t.sl_trade and t.sl_trade.orderStatus.status == "Filled":
                if t.status == "OPEN":
                    result = "BE_HIT" if t.breakeven_done else "SL_HIT"
                    self._archive(result)
                    return

            # Parent cancelled/rejected
            if ps in ("ApiCancelled", "Cancelled", "Inactive"):
                if t.status != "OPEN":   # wasn't filled
                    self._archive("CANCELLED")

        except Exception as e:
            log.debug(f"Status sync error: {e}")

    # ─────────────────────────────────────────────────────────
    # TP1 PARTIAL CLOSE
    # ─────────────────────────────────────────────────────────

    def _check_tp1_partial(self, current_price: float):
        """Detect TP1 fill and reduce SL qty to remaining lots."""
        t = self.active
        if not t or t.tp1_hit or t.status != "OPEN" or not t.tp1_trade:
            return
        if t.tp1_trade.orderStatus.status == "Filled":
            t.tp1_hit = True
            fill_px = t.tp1_trade.orderStatus.avgFillPrice or t.tp1_price
            log.info(f"[cyan]TP1 PARTIAL @ {fill_px:.2f} ({t.tp1_lots} lots / 50%)[/cyan]")
            remaining = t.lots - t.tp1_lots
            if remaining > 0.01 and t.sl_order and self._ib_ok():
                try:
                    t.sl_order.totalQuantity = remaining
                    self.ib_client.ib.placeOrder(self.ib_client.contract, t.sl_order)
                except Exception as e:
                    log.debug(f"SL qty reduce error: {e}")

    # ─────────────────────────────────────────────────────────
    # BREAKEVEN
    # ─────────────────────────────────────────────────────────

    def _check_breakeven(self, current_price: float):
        """Move SL to entry when TP1 is hit."""
        t = self.active
        if not t or t.breakeven_done or t.status != "OPEN":
            return

        entry   = t.filled_price or t.entry_price
        tp1     = t.tp1_price
        is_long = t.direction == "LONG"

        triggered = (
            t.tp1_hit or
            (is_long  and current_price >= tp1) or
            (not is_long and current_price <= tp1)
        )
        if not triggered:
            return
        if not self._ib_ok():
            return

        try:
            sl_ord = t.sl_order
            if sl_ord is None:
                return
            sl_ord.auxPrice = round(entry, 2)
            self.ib_client.ib.placeOrder(self.ib_client.contract, sl_ord)
            t.sl_price       = entry
            t.breakeven_done = True
            t.trailing_active = True
            log.info(f"[bold cyan]BREAKEVEN @ {entry:.2f} — trailing active[/bold cyan]")
        except Exception as e:
            log.error(f"Breakeven error: {e}")

    # ─────────────────────────────────────────────────────────
    # TRAILING STOP
    # ─────────────────────────────────────────────────────────

    def _check_trailing(self, current_price: float, atr: float):
        """Trail stop 0.5×ATR behind price — ratchet, never widen."""
        t = self.active
        if not t or not t.trailing_active or t.status != "OPEN":
            return
        if atr <= 0:
            return
        trail   = max(atr * 0.5, 0.5)
        is_long = t.direction == "LONG"
        new_sl  = round(current_price - trail, 2) if is_long else round(current_price + trail, 2)
        # Ratchet check
        if is_long  and new_sl <= t.sl_price: return
        if not is_long and new_sl >= t.sl_price: return
        if not self._ib_ok():
            return
        try:
            sl_ord = t.sl_order
            if sl_ord is None:
                return
            sl_ord.auxPrice = new_sl
            self.ib_client.ib.placeOrder(self.ib_client.contract, sl_ord)
            t.sl_price = new_sl
            log.debug(f"[Trailing] SL → {new_sl:.2f}")
        except Exception as e:
            log.debug(f"Trailing stop error: {e}")

    # ─────────────────────────────────────────────────────────
    # HELPERS
    # ─────────────────────────────────────────────────────────

    # ─────────────────────────────────────────────────────────
    # MAX HOLD TIME PROTECTION
    # ─────────────────────────────────────────────────────────

    def _check_max_hold(self, max_hold_bars: int = 96):
        """Close position if held longer than max_hold_bars × 5m = 8h default."""
        t = self.active
        if not t or t.status != "OPEN":
            return
        opened_at = getattr(t, "opened_at", None)
        if opened_at is None:
            return
        import time as _time
        elapsed_bars = (_time.time() - opened_at) / 300   # 5m bars
        if elapsed_bars >= max_hold_bars:
            log.warning(
                f"[yellow]⏱ MAX HOLD TIME {max_hold_bars} bars — closing position[/yellow]"
            )
            self.close_position()

    def _cancel_bracket_legs(self):
        """Cancel all open SL/TP child orders."""
        t = self.active
        if not t:
            return
        try:
            ib = self.ib_client.ib
            if t.sl_order and t.sl_trade and t.sl_trade.orderStatus.status not in ("Filled", "Cancelled"):
                ib.cancelOrder(t.sl_order)
            if t.tp1_order and t.tp1_trade and t.tp1_trade.orderStatus.status not in ("Filled", "Cancelled"):
                ib.cancelOrder(t.tp1_order)
            if t.tp_order and t.tp_trade and t.tp_trade.orderStatus.status not in ("Filled", "Cancelled"):
                ib.cancelOrder(t.tp_order)
        except Exception as e:
            log.debug(f"Cancel legs error: {e}")

    def _archive(self, result: str):
        """Move active trade to history."""
        t = self.active
        if not t:
            return

        entry = t.filled_price or t.entry_price
        exit_price = 0.0

        if result == "TP2_HIT" and t.tp_trade:
            # Full TP2 fill (remaining 50% of position)
            exit_price = (t.tp_trade.orderStatus.avgFillPrice or t.tp2_price or 0.0)
        elif result == "TP1_HIT" and t.tp1_trade:
            # TP1 only (no TP2 order placed)
            exit_price = (t.tp1_trade.orderStatus.avgFillPrice or t.tp1_price or 0.0)
        elif result in ("SL_HIT", "BE_HIT", "TRAIL_HIT") and t.sl_trade:
            exit_price = (t.sl_trade.orderStatus.avgFillPrice or t.sl_price or 0.0)
        elif result == "MANUAL":
            # Market order at close — use current SL price as fallback
            exit_price = t.sl_price or 0.0

        pnl_pips = (exit_price - entry) if t.direction == "LONG" else (entry - exit_price)

        self.history.append(TradeResult(
            direction=t.direction,
            entry=entry,
            exit_price=exit_price,
            lots=t.lots,
            pnl_pips=pnl_pips,
            result=result,
        ))
        if len(self.history) > 100:
            self.history = self.history[-100:]

        t.status = "CLOSED"
        t.close_reason = result
        self.active = None

        color = "green" if result in ("TP_HIT", "BE_HIT") else "red"
        log.info(
            f"[{color}]Trade closed: {result} │ "
            f"PnL: {pnl_pips:+.2f} pips │ "
            f"{t.direction} {t.lots} lots[/{color}]"
        )

    def _ib_ok(self) -> bool:
        return (
            self.ib_client is not None and
            self.ib_client.is_connected() and
            not self.cfg.ib.readonly
        )
