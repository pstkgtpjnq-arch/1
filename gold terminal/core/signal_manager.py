"""
Signal Manager — Signal tracking, history logging, basic performance metrics.
"""
import logging
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, List

import numpy as np

from core.gold_engine import Signal

log = logging.getLogger("gold_terminal")


@dataclass
class SignalStats:
    """Running signal statistics."""
    total_signals: int = 0
    total_longs: int = 0
    total_shorts: int = 0

    # Quality distribution
    a_plus_count: int = 0
    a_count: int = 0
    b_count: int = 0
    c_count: int = 0

    # Module frequency
    module_counts: dict = field(default_factory=dict)

    # Session distribution
    session_counts: dict = field(default_factory=dict)

    # Average scores
    avg_struct_score: float = 0.0
    avg_confirm_score: float = 0.0
    avg_total_score: float = 0.0


class SignalManager:
    """
    Manages signal lifecycle:
    - Tracks signal history
    - Prevents duplicate signals
    - Computes performance stats
    - Manages signal cooldowns beyond bar-level
    """

    def __init__(self, max_history: int = 500):
        self.history: deque = deque(maxlen=max_history)
        self.active_signal: Optional[Signal] = None
        self.stats = SignalStats()

        # Session-level tracking
        self._session_signals: dict = {}  # session_name -> count
        self._daily_signals: int = 0
        self._last_day: Optional[int] = None

    def register_signal(self, signal: Signal) -> bool:
        """
        Register a new signal. Returns True if accepted (not duplicate).
        """
        # Check for duplicate (same bar)
        if self.history:
            last = self.history[-1]
            if (last.bar_index == signal.bar_index and
                    last.direction == signal.direction):
                return False  # Duplicate

        # Check daily reset
        now = datetime.now(timezone.utc)
        if self._last_day != now.day:
            self._daily_signals = 0
            self._session_signals.clear()
            self._last_day = now.day

        # Store
        self.history.append(signal)
        self._daily_signals += 1

        # Track session
        session = signal.session or "unknown"
        self._session_signals[session] = self._session_signals.get(session, 0) + 1

        # Update stats
        self._update_stats(signal)

        log.info(f"📡 Signal #{self.stats.total_signals}: "
                 f"{signal.direction} {signal.quality} "
                 f"@ ${signal.price:,.2f}")

        return True

    def get_recent_signals(self, count: int = 10) -> List[Signal]:
        """Get most recent signals."""
        return list(self.history)[-count:]

    def get_signals_today(self) -> int:
        return self._daily_signals

    def get_session_signal_count(self, session_name: str) -> int:
        return self._session_signals.get(session_name, 0)

    def get_stats(self) -> SignalStats:
        return self.stats

    # ─────────────────────────────────────────────────────────
    # STATS
    # ─────────────────────────────────────────────────────────

    def _update_stats(self, sig: Signal):
        s = self.stats
        s.total_signals += 1

        if sig.direction == "LONG":
            s.total_longs += 1
        else:
            s.total_shorts += 1

        # Quality
        if "A+" in sig.quality:
            s.a_plus_count += 1
        elif "A " in sig.quality:
            s.a_count += 1
        elif "B " in sig.quality:
            s.b_count += 1
        else:
            s.c_count += 1

        # Modules
        if sig.active_modules:
            for mod in sig.active_modules.split():
                mod = mod.strip()
                if mod:
                    s.module_counts[mod] = s.module_counts.get(mod, 0) + 1

        # Session
        if sig.session:
            s.session_counts[sig.session] = s.session_counts.get(sig.session, 0) + 1

        # Running averages
        n = s.total_signals
        s.avg_struct_score = ((s.avg_struct_score * (n - 1)) + sig.struct_score) / n
        s.avg_confirm_score = ((s.avg_confirm_score * (n - 1)) + sig.confirm_score) / n
        s.avg_total_score = ((s.avg_total_score * (n - 1)) + sig.total_score) / n

    def format_stats_report(self) -> str:
        """Format a readable stats report."""
        s = self.stats
        if s.total_signals == 0:
            return "No signals recorded yet."

        lines = [
            f"📊 Signal Statistics ({s.total_signals} total)",
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"  Longs: {s.total_longs} | Shorts: {s.total_shorts}",
            f"  A+: {s.a_plus_count} | A: {s.a_count} | B: {s.b_count} | C: {s.c_count}",
            f"",
            f"  Avg Scores: S={s.avg_struct_score:.1f} C={s.avg_confirm_score:.1f} T={s.avg_total_score:.1f}",
        ]

        if s.module_counts:
            lines.append(f"")
            lines.append(f"  Module Frequency:")
            for mod, cnt in sorted(s.module_counts.items(), key=lambda x: -x[1]):
                lines.append(f"    {mod}: {cnt}")

        if s.session_counts:
            lines.append(f"")
            lines.append(f"  Session Distribution:")
            for sess, cnt in sorted(s.session_counts.items(), key=lambda x: -x[1]):
                lines.append(f"    {sess}: {cnt}")

        return "\n".join(lines)
