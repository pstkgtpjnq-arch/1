"""
Risk Manager — Position sizing for small accounts.
ATR-based lot calculation with margin awareness.
"""
import logging
from dataclasses import dataclass
from typing import Optional

from config import Config

log = logging.getLogger("gold_terminal")


@dataclass
class PositionSize:
    """Calculated position sizing."""
    lots: float = 0.0
    risk_dollars: float = 0.0
    sl_distance: float = 0.0
    margin_required: float = 0.0
    margin_usage_pct: float = 0.0
    valid: bool = False
    reason: str = ""


class RiskManager:
    """
    Position sizing engine for XAUUSD CFD.
    
    XAUUSD CFD on IB:
    - 1 lot = 1 troy oz of gold
    - At $3,200/oz with 5% margin = $160 per lot
    - Tick value: $0.01 per oz per pip
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.balance = cfg.account.balance
        self.open_risk = 0.0  # Total risk from open positions

    def update_balance(self, balance: float):
        """Update account balance from IB."""
        self.balance = balance
        log.info(f"Balance updated: ${balance:,.2f}")

    def calculate_position(
        self,
        entry_price: float,
        sl_price: float,
        direction: str = "LONG"
    ) -> PositionSize:
        """
        Calculate optimal position size.
        
        Args:
            entry_price: Entry price
            sl_price: Stop loss price
            direction: "LONG" or "SHORT"
        
        Returns:
            PositionSize with lot size and risk metrics
        """
        result = PositionSize()

        # SL distance in dollars per oz
        if direction == "LONG":
            result.sl_distance = entry_price - sl_price
        else:
            result.sl_distance = sl_price - entry_price

        if result.sl_distance <= 0:
            result.reason = "Invalid SL distance"
            return result

        # Risk amount
        risk_pct = self.cfg.account.risk_per_trade_pct / 100
        result.risk_dollars = self.balance * risk_pct

        # Available risk (subtract open risk)
        available_risk = result.risk_dollars - self.open_risk
        if available_risk <= 0:
            result.reason = "Max risk already allocated"
            return result

        # Lots = risk / (SL distance per oz)
        # For XAUUSD CFD: 1 lot = 1 oz, P&L = lot_size * price_movement
        raw_lots = available_risk / result.sl_distance

        # Margin check
        margin_per_lot = entry_price * (self.cfg.account.cfd_margin_pct / 100)
        max_lots_margin = self.balance * 0.8 / margin_per_lot  # Use max 80% of balance for margin

        # Apply constraints
        lots = min(raw_lots, max_lots_margin, self.cfg.account.max_lot_size)
        lots = max(lots, 0)

        # Round to valid lot size (IB allows 0.01 increments for CFD)
        lots = round(lots * 100) / 100  # Round to 2 decimals

        if lots < self.cfg.account.min_lot_size:
            result.reason = f"Lot size {lots:.2f} below minimum {self.cfg.account.min_lot_size}"
            return result

        result.lots = lots
        result.margin_required = lots * margin_per_lot
        result.margin_usage_pct = (result.margin_required / self.balance) * 100
        result.risk_dollars = lots * result.sl_distance
        result.valid = True
        result.reason = "OK"

        return result

    def format_risk_summary(self, pos: PositionSize, entry: float,
                            sl: float, tp1: float, tp2: float) -> str:
        """Format a risk summary string."""
        if not pos.valid:
            return f"⚠️ Cannot size: {pos.reason}"

        return (
            f"📊 Position Size: {pos.lots:.2f} lots\n"
            f"💰 Risk: ${pos.risk_dollars:.2f} ({pos.risk_dollars/self.balance*100:.1f}% of ${self.balance:,.0f})\n"
            f"🛡️ SL Distance: ${pos.sl_distance:.2f}/oz\n"
            f"📐 Margin: ${pos.margin_required:.2f} ({pos.margin_usage_pct:.1f}% usage)\n"
            f"━━━━━━━━━━━━━━━━━\n"
            f"Entry: ${entry:,.2f}\n"
            f"SL:    ${sl:,.2f}\n"
            f"TP1:   ${tp1:,.2f}\n"
            f"TP2:   ${tp2:,.2f}"
        )

    def get_margin_status(self, current_price: float) -> dict:
        """Get current margin utilization status."""
        margin_per_lot = current_price * (self.cfg.account.cfd_margin_pct / 100)
        max_lots = self.balance * 0.8 / margin_per_lot

        return {
            "balance": self.balance,
            "margin_per_lot": margin_per_lot,
            "max_lots_80pct": round(max_lots, 2),
            "risk_per_trade": self.balance * self.cfg.account.risk_per_trade_pct / 100,
        }
