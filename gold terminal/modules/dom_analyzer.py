"""
DOM Analyzer — Depth of Market analysis.
Primary: IB Level II data
Fallback: Tick-based order flow derivation
"""
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

log = logging.getLogger("gold_terminal")


@dataclass
class DOMSnapshot:
    """Current DOM state."""
    bid_levels: list = field(default_factory=list)   # [(price, size), ...]
    ask_levels: list = field(default_factory=list)
    total_bid: float = 0.0
    total_ask: float = 0.0
    imbalance: float = 1.0       # > 1 = bid heavy (bullish), < 1 = ask heavy (bearish)
    spread: float = 0.0
    bid_wall: float = 0.0        # Largest bid level
    ask_wall: float = 0.0        # Largest ask level
    absorption_bull: bool = False
    absorption_bear: bool = False
    source: str = "none"         # "DOM", "tick_derived", "none"


@dataclass
class OrderFlowState:
    """Accumulated order flow metrics."""
    delta: float = 0.0           # Cumulative volume delta
    delta_ma: float = 0.0
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    delta_divergence_bull: bool = False  # Price down but delta up
    delta_divergence_bear: bool = False  # Price up but delta down


class DOMAnalyzer:
    """
    Analyzes DOM data for trade confirmation.
    
    For XAUUSD CFD on IB:
    - Full DOM requires Level II subscription ($10/month metals)
    - Without it, we derive flow from tick data
    """

    def __init__(self, imbalance_threshold: float = 2.0):
        self.threshold = imbalance_threshold
        self.tick_history = deque(maxlen=500)  # Recent ticks for flow analysis
        self.delta_history = deque(maxlen=100)

    def analyze_dom(self, dom_data: dict) -> DOMSnapshot:
        """Analyze DOM snapshot from IB client."""
        snap = DOMSnapshot()
        snap.source = dom_data.get("source", "none")
        snap.bid_levels = dom_data.get("bids", [])
        snap.ask_levels = dom_data.get("asks", [])
        snap.total_bid = dom_data.get("total_bid_size", 0)
        snap.total_ask = dom_data.get("total_ask_size", 0)
        snap.spread = dom_data.get("spread", 0)
        snap.imbalance = dom_data.get("imbalance", 1.0)

        # Detect walls
        if snap.bid_levels:
            snap.bid_wall = max(snap.bid_levels, key=lambda x: x[1])[0]
        if snap.ask_levels:
            snap.ask_wall = max(snap.ask_levels, key=lambda x: x[1])[0]

        # Absorption detection
        if snap.imbalance >= self.threshold:
            snap.absorption_bull = True  # Heavy bids absorbing sells
        elif snap.imbalance <= 1 / self.threshold:
            snap.absorption_bear = True

        return snap

    def process_tick(self, price: float, size: float, is_buy: bool):
        """
        Process incoming tick for volume delta calculation.
        Used when full DOM is unavailable.
        """
        self.tick_history.append({
            "price": price,
            "size": size,
            "is_buy": is_buy,
        })

        delta = size if is_buy else -size
        self.delta_history.append(delta)

    def get_order_flow(self) -> OrderFlowState:
        """Calculate current order flow state from accumulated ticks."""
        state = OrderFlowState()

        if not self.tick_history:
            return state

        recent = list(self.tick_history)[-100:]
        state.buy_volume = sum(t["size"] for t in recent if t["is_buy"])
        state.sell_volume = sum(t["size"] for t in recent if not t["is_buy"])
        state.delta = state.buy_volume - state.sell_volume

        if self.delta_history:
            deltas = list(self.delta_history)
            state.delta_ma = np.mean(deltas[-20:]) if len(deltas) >= 20 else np.mean(deltas)

        return state

    def get_dom_confirmation(self, direction: str) -> tuple:
        """
        Get DOM-based confirmation for a signal direction.
        Returns: (confirms: bool, strength: str, detail: str)
        """
        snap = DOMSnapshot(source="none")

        if snap.source == "none":
            return False, "N/A", "No DOM data"

        if direction == "LONG":
            confirms = snap.imbalance > 1.3 or snap.absorption_bull
            strength = "STRONG" if snap.imbalance > self.threshold else "WEAK" if confirms else "AGAINST"
        else:
            confirms = snap.imbalance < 0.7 or snap.absorption_bear
            strength = "STRONG" if snap.imbalance < 1/self.threshold else "WEAK" if confirms else "AGAINST"

        detail = f"B/A={snap.imbalance:.2f} Spread={snap.spread:.2f}"
        return confirms, strength, detail
