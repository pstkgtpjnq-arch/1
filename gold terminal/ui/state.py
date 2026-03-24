"""
TerminalState — single source of truth for all UI panels.

All data flows through one immutable snapshot per render tick.
Panels read from state; they never mutate it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd


@dataclass
class TerminalState:
    # ── Market data ───────────────────────────────────────────────────────────
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    forming_bar: dict = field(default_factory=dict)
    bid: float = 0.0
    ask: float = 0.0
    spread: float = 0.0

    # ── DOM / order flow ──────────────────────────────────────────────────────
    dom_raw: dict = field(default_factory=dict)
    dom_walls: dict = field(default_factory=dict)
    flow_state: dict = field(default_factory=dict)
    volume_profile: Any = None

    # ── Signals & analysis ────────────────────────────────────────────────────
    signals_log: list = field(default_factory=list)
    manip_alerts: list = field(default_factory=list)

    # ── Macro / levels ────────────────────────────────────────────────────────
    macro: dict = field(default_factory=dict)
    daily_levels: dict = field(default_factory=dict)

    # ── Position / account ────────────────────────────────────────────────────
    position: dict = field(default_factory=dict)
    trade_stats: dict = field(default_factory=dict)
    account: dict = field(default_factory=dict)

    # ── Connection flags ──────────────────────────────────────────────────────
    connected: bool = False
    dom_available: bool = False
    auto_mode: bool = False

    # ── Config ref ────────────────────────────────────────────────────────────
    cfg: Any = None  # Config — avoid circular import at module level

    # ── Helpers ───────────────────────────────────────────────────────────────
    def price_now(self) -> float:
        if not self.df.empty and "close" in self.df.columns:
            v = self.df["close"].iloc[-1]
            try:
                f = float(v)
                if f == f:
                    return f
            except Exception:
                pass
        return self.bid or 0.0

    def last(self, col: str, default=None):
        if self.df.empty or col not in self.df.columns:
            return default
        v = self.df[col].iloc[-1]
        if v is None:
            return default
        try:
            f = float(v)
            return default if (f != f) else f
        except Exception:
            return v

    def last_n(self, col: str, n: int = 2, default: float = 0.0) -> float:
        if self.df.empty or col not in self.df.columns or len(self.df) < n:
            return default
        v = self.df[col].iloc[-n]
        try:
            f = float(v)
            return default if (f != f) else f
        except Exception:
            return default
