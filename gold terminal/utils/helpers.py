"""
Utility helpers — logging, formatting, timestamps.
"""
import logging
from datetime import datetime, timezone


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure logging — uses Rich if available, falls back to standard."""
    try:
        from rich.logging import RichHandler
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(message)s",
            datefmt="[%X]",
            handlers=[RichHandler(rich_tracebacks=True, markup=True)]
        )
    except ImportError:
        logging.basicConfig(
            level=getattr(logging, level.upper(), logging.INFO),
            format="%(asctime)s [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
    return logging.getLogger("gold_terminal")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_hour_decimal() -> float:
    """Current UTC time as decimal hours (e.g., 14.5 = 14:30)."""
    now = utc_now()
    return now.hour + now.minute / 60.0


def fmt_price(price: float, decimals: int = 2) -> str:
    return f"${price:,.{decimals}f}"


def fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def fmt_score(score: int, label: str = "") -> str:
    prefix = f"{label}: " if label else ""
    return f"{prefix}{score}pts"


def nz(value, default=0.0):
    """PineScript nz() equivalent — return default if None/NaN."""
    if value is None:
        return default
    try:
        import math
        if math.isnan(value):
            return default
    except (TypeError, ValueError):
        pass
    return value
