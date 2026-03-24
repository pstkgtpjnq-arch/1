"""
CachedPanel — base class for all terminal panels.

Each subclass declares which state fields it depends on via `_keys`.
render() hashes those fields and skips the expensive _build() call
when nothing relevant has changed (typically 80-90% of ticks).
"""
from __future__ import annotations

import hashlib
import pickle
from abc import ABC, abstractmethod
from typing import Any

from rich.panel import Panel


def _fast_hash(*values) -> str:
    """Stable hash of arbitrary values via pickle+md5 (fast, not crypto)."""
    h = hashlib.md5()
    for v in values:
        try:
            h.update(pickle.dumps(v, protocol=4))
        except Exception:
            h.update(str(v).encode())
    return h.hexdigest()


class CachedPanel(ABC):
    """
    Base for all panels. Subclasses implement:
        _extract(state) -> tuple   — pull the fields this panel cares about
        _build(state)  -> Panel   — render from scratch (called only on change)
    """

    def __init__(self):
        self._cache_key: str = ""
        self._cached: Panel | None = None

    def render(self, state) -> Panel:
        key = _fast_hash(*self._extract(state))
        if key != self._cache_key or self._cached is None:
            self._cached = self._build(state)
            self._cache_key = key
        return self._cached

    @abstractmethod
    def _extract(self, state) -> tuple:
        """Return a tuple of values that, when changed, require a rebuild."""
        ...

    @abstractmethod
    def _build(self, state) -> Panel:
        """Build and return the Rich Panel from scratch."""
        ...


# ── Shared helpers used by multiple panels ────────────────────────────────────

def pbar(val: float, max_v: float, w: int = 10, color: str = "#00E676") -> str:
    r = min(max(val / max_v, 0.0), 1.0) if max_v else 0.0
    f = int(r * w)
    return f"[{color}]{'█' * f}{'░' * (w - f)}[/{color}]"


def hbar(val: float, max_v: float, w: int = 12, color: str = "#00E676") -> str:
    r = min(max(val / max_v, 0.0), 1.0) if max_v else 0.0
    f = int(r * w)
    ch = "▓" if r > 0.6 else "▒"
    return f"[{color}]{ch * f}{'░' * (w - f)}[/{color}]"


def price_fmt(v: float, c: str = "#FFD54F") -> str:
    return f"[{c}]{v:,.2f}[/{c}]"


def chg_fmt(v: float, suffix: str = "") -> str:
    from ui.palette import GREEN, RED
    c = GREEN if v >= 0 else RED
    a = "▲" if v >= 0 else "▼"
    return f"[{c}]{a}{abs(v):.2f}{suffix}[/{c}]"


def bias_color(bias: str) -> str:
    from ui.palette import GREEN, RED, DIM
    if bias == "BULLISH": return GREEN
    if bias == "BEARISH": return RED
    return DIM


def nan_safe(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (f != f) else f
    except Exception:
        return default
