"""
News Filter — Economic Calendar Guard for Gold Elite V6.1

Fetches upcoming high-impact economic events and blocks signals
during the danger window (15 min before → 15 min after event).

Sources (all free, no API key required for basic use):
  1. Finnhub free tier  — news calendar (optional key)
  2. Hard-coded weekly US calendar (NFP first Friday, FOMC 8× year, etc.)
  3. Fallback: UTC time-based heuristics (avoid :30 on Wednesday for EIA)

Usage:
    from modules.news_filter import NewsFilter
    nf = NewsFilter()
    blocked, reason = nf.is_blocked()
    if blocked:
        log.info(f"News block: {reason}")
"""
from __future__ import annotations

import logging
import time
import threading
from datetime import datetime, timezone, timedelta
from typing import List, Tuple, Optional

log = logging.getLogger("gold_terminal")

# ── High-impact event definitions (UTC times) ──────────────────────────────
# Format: (name, month_day_pattern, utc_hour_range)
# month_day_pattern: None = every occurrence of weekday
# We cover the most gold-moving US events

_RECURRING_BLOCKS = [
    # NFP: first Friday of month, 12:30 UTC
    {"name": "NFP",         "weekday": 4, "nth": 1, "h_start": 12, "h_end": 14},
    # FOMC: 8× per year, roughly every 6 weeks — handled as date list below
    # CPI: second or third Tuesday, 12:30 UTC
    {"name": "CPI",         "weekday": 1, "nth": 2, "h_start": 12, "h_end": 14},
    # Retail Sales: second Wednesday, 12:30 UTC
    {"name": "Retail Sales","weekday": 2, "nth": 2, "h_start": 12, "h_end": 14},
    # PCE: last Friday, 12:30 UTC
    {"name": "PCE",         "weekday": 4, "nth": -1,"h_start": 12, "h_end": 14},
    # EIA oil: every Wednesday, 14:30 UTC (moves gold via risk-off)
    {"name": "EIA Oil",     "weekday": 2, "nth": 0, "h_start": 14, "h_end": 15},
    # JOLTS: first Tuesday, 14:00 UTC
    {"name": "JOLTS",       "weekday": 1, "nth": 1, "h_start": 14, "h_end": 15},
]

# ── Hard-coded FOMC dates 2025-2026 ────────────────────────────────────────
# Minutes released at 18:00 UTC, market moves 2h before and after
_FOMC_DATES = [
    "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30",
    "2025-09-17", "2025-10-29", "2025-12-17",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-16",
]


class NewsFilter:
    """
    Checks whether the current time is within a news danger window.

    Optionally fetches live calendar from Finnhub if an API key is configured
    (set env var FINNHUB_KEY or pass key= in constructor).
    Falls back to hard-coded heuristics if no key / network unavailable.
    """

    DANGER_BEFORE_MIN = 15   # minutes before event
    DANGER_AFTER_MIN  = 20   # minutes after event

    def __init__(self, finnhub_key: str = "", cache_minutes: int = 60):
        self._key          = finnhub_key or ""
        self._cache_sec    = cache_minutes * 60
        self._events: List[dict] = []
        self._last_fetch   = 0.0
        self._lock         = threading.Lock()

    def is_blocked(self, now: Optional[datetime] = None) -> Tuple[bool, str]:
        """
        Returns (blocked: bool, reason: str).
        Call this before emitting any signal.
        """
        if now is None:
            now = datetime.now(timezone.utc)

        self._maybe_refresh(now)

        # Check live/fetched events first
        for ev in self._events:
            ev_time = ev.get("dt")
            if ev_time is None:
                continue
            delta = (now - ev_time).total_seconds() / 60
            if -self.DANGER_BEFORE_MIN <= delta <= self.DANGER_AFTER_MIN:
                return True, f"NEWS BLOCK: {ev.get('name','?')} ({delta:+.0f}min)"

        # Check FOMC dates
        today = now.strftime("%Y-%m-%d")
        if today in _FOMC_DATES:
            h = now.hour + now.minute / 60
            if 16.0 <= h <= 20.0:   # 2h before + 2h after 18:00 UTC
                return True, f"NEWS BLOCK: FOMC decision day"

        # Heuristic: recurring events
        for rule in _RECURRING_BLOCKS:
            if not self._matches_weekday(now, rule):
                continue
            h = now.hour + now.minute / 60
            if rule["h_start"] - self.DANGER_BEFORE_MIN / 60 <= h <= rule["h_end"] + self.DANGER_AFTER_MIN / 60:
                return True, f"NEWS BLOCK: {rule['name']} window"

        return False, ""

    def next_event(self, now: Optional[datetime] = None) -> Optional[str]:
        """Return description of the next upcoming event within 2 hours."""
        if now is None:
            now = datetime.now(timezone.utc)
        closest = None
        closest_delta = float("inf")
        for ev in self._events:
            ev_time = ev.get("dt")
            if ev_time is None:
                continue
            delta = (ev_time - now).total_seconds() / 60
            if 0 < delta < 120 and delta < closest_delta:
                closest_delta = delta
                closest = f"{ev.get('name','?')} in {delta:.0f}min"
        return closest

    # ── Internal ────────────────────────────────────────────────────────────

    def _maybe_refresh(self, now: datetime):
        if time.monotonic() - self._last_fetch < self._cache_sec:
            return
        self._last_fetch = time.monotonic()

        import os
        key = self._key or os.environ.get("FINNHUB_KEY", "")
        if key:
            threading.Thread(target=self._fetch_finnhub,
                             args=(key, now), daemon=True).start()

    def _fetch_finnhub(self, key: str, now: datetime):
        """Fetch next 3 days of high-impact events from Finnhub."""
        try:
            import urllib.request, json as _json
            date_from = now.strftime("%Y-%m-%d")
            date_to   = (now + timedelta(days=3)).strftime("%Y-%m-%d")
            url = (f"https://finnhub.io/api/v1/calendar/economic"
                   f"?from={date_from}&to={date_to}&token={key}")
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = _json.loads(resp.read())
            events = []
            for ev in data.get("economicCalendar", []):
                if ev.get("impact", "").upper() != "HIGH":
                    continue
                try:
                    dt = datetime.strptime(ev["time"], "%Y-%m-%d %H:%M:%S")
                    dt = dt.replace(tzinfo=timezone.utc)
                    events.append({"name": ev.get("event", "?"), "dt": dt})
                except Exception:
                    pass
            with self._lock:
                self._events = events
            log.debug(f"[NewsFilter] Fetched {len(events)} high-impact events")
        except Exception as e:
            log.debug(f"[NewsFilter] Finnhub fetch failed: {e} — using heuristics")

    @staticmethod
    def _matches_weekday(now: datetime, rule: dict) -> bool:
        if now.weekday() != rule["weekday"]:
            return False
        nth = rule.get("nth", 0)
        if nth == 0:
            return True   # every occurrence
        day = now.day
        if nth > 0:
            # nth occurrence: day must be in week (nth-1)*7+1 .. nth*7
            return (nth - 1) * 7 < day <= nth * 7
        else:
            # last occurrence of month
            import calendar
            _, last_day = calendar.monthrange(now.year, now.month)
            remaining_weeks = (last_day - day) // 7
            return remaining_weeks == 0


# ── Module-level singleton ──────────────────────────────────────────────────
_filter = NewsFilter()

def is_news_blocked(now: Optional[datetime] = None) -> Tuple[bool, str]:
    """Convenience function — check if current time is news-blocked."""
    return _filter.is_blocked(now)

def set_finnhub_key(key: str):
    """Configure Finnhub API key for live calendar data."""
    _filter._key = key
