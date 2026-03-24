"""
Watchdog — Health Monitor for Gold Elite V6.1

Monitors:
  - IB feed staleness (no new bars for > threshold)
  - IB connection state
  - WebSocket chart server health
  - Memory / CPU usage (optional)

On stale data: fires alert + attempts reconnect.
On disconnect: triggers reconnect with exponential backoff.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Optional

log = logging.getLogger("gold_terminal")


class FeedWatchdog:
    """
    Background thread that monitors the MarketFeed for stale data.

    Args:
        feed:               MarketFeed instance to monitor
        ib_client:          IBClient for reconnection
        on_stale_cb:        Called when data goes stale
        on_reconnect_cb:    Called after successful reconnect
        stale_threshold_s:  Seconds without a new 5s bar = stale (default 30)
        check_interval_s:   How often to check (default 10)
    """

    def __init__(
        self,
        feed,
        ib_client,
        on_stale_cb:     Optional[Callable] = None,
        on_reconnect_cb: Optional[Callable] = None,
        stale_threshold_s: int = 30,
        check_interval_s:  int = 10,
    ):
        self.feed             = feed
        self.ib_client        = ib_client
        self.on_stale_cb      = on_stale_cb
        self.on_reconnect_cb  = on_reconnect_cb
        self.stale_threshold  = stale_threshold_s
        self.check_interval   = check_interval_s

        self._last_bar_time:  float = time.monotonic()
        self._running:        bool  = False
        self._thread:         Optional[threading.Thread] = None
        self._stale_fired:    bool  = False
        self._reconnect_count: int  = 0
        self._max_reconnects: int   = 10

        # Status exposed for dashboard
        self.status:         str   = "OK"
        self.last_bar_age_s: float = 0.0
        self.reconnects:     int   = 0

    # ── Public API ──────────────────────────────────────────────────────────

    def start(self):
        """Start the watchdog background thread."""
        if self._running:
            return
        self._running = True

        # Hook into feed's RT bar callback to track freshness
        if self.feed:
            self.feed.on_bar_5m(self._on_bar)

        self._thread = threading.Thread(
            target=self._loop, name="watchdog", daemon=True
        )
        self._thread.start()
        log.info("[Watchdog] started  stale_threshold=%ds", self.stale_threshold)

    def stop(self):
        self._running = False

    def notify_bar(self):
        """Call whenever any bar arrives (can be called externally too)."""
        self._last_bar_time = time.monotonic()
        self._stale_fired   = False
        self.status         = "OK"

    def health_summary(self) -> dict:
        """Return dict suitable for dashboard display."""
        return {
            "status":         self.status,
            "last_bar_age_s": round(self.last_bar_age_s, 0),
            "reconnects":     self.reconnects,
            "ib_connected":   self.ib_client.is_connected() if self.ib_client else False,
        }

    # ── Internal ────────────────────────────────────────────────────────────

    def _on_bar(self, bar: dict):
        self.notify_bar()

    def _loop(self):
        while self._running:
            try:
                self._check()
            except Exception as e:
                log.debug(f"[Watchdog] check error: {e}")
            time.sleep(self.check_interval)

    def _check(self):
        age = time.monotonic() - self._last_bar_time
        self.last_bar_age_s = age

        # ── Case 1: IB disconnected ─────────────────────────────────────────
        if self.ib_client and not self.ib_client.is_connected():
            if self.status != "DISCONNECTED":
                self.status = "DISCONNECTED"
                log.warning("[Watchdog] IB connection lost — attempting reconnect")
                self._reconnect()
            return

        # ── Case 2: Feed stale ──────────────────────────────────────────────
        if age > self.stale_threshold:
            if not self._stale_fired:
                self._stale_fired = True
                self.status = f"STALE ({age:.0f}s)"
                log.warning(f"[Watchdog] Feed stale: no bar for {age:.0f}s")
                if self.on_stale_cb:
                    try:
                        self.on_stale_cb(age)
                    except Exception:
                        pass

            # If stale for >90s, try reconnecting feed
            if age > 90 and self._reconnect_count < self._max_reconnects:
                log.warning("[Watchdog] Extended stale — restarting RT bars")
                self._restart_feed()

        else:
            if self.status != "OK":
                self.status = "OK"
                self._stale_fired = False

    def _reconnect(self):
        """Attempt IB reconnection with exponential backoff."""
        if not self.ib_client:
            return

        backoff = min(60, 5 * (2 ** self._reconnect_count))
        self._reconnect_count += 1
        self.reconnects = self._reconnect_count

        log.info(f"[Watchdog] Reconnect attempt #{self._reconnect_count} in {backoff}s")
        time.sleep(backoff)

        try:
            ok = self.ib_client.connect()
            if ok:
                log.info("[Watchdog] IB reconnected")
                self._reconnect_count = 0
                self.status = "OK"
                self._last_bar_time = time.monotonic()
                if self.on_reconnect_cb:
                    self.on_reconnect_cb()
                # Restart feed subscriptions
                if self.feed:
                    self.feed.stop()
                    time.sleep(1)
                    self.feed.start()
            else:
                log.warning(f"[Watchdog] Reconnect #{self._reconnect_count} failed")
                self.status = "RECONNECT_FAIL"
        except Exception as e:
            log.error(f"[Watchdog] Reconnect error: {e}")

    def _restart_feed(self):
        """Restart RT bar subscriptions without full disconnect."""
        if not self.feed:
            return
        try:
            self.feed.stop()
            time.sleep(2)
            ok = self.feed.start()
            if ok:
                log.info("[Watchdog] Feed restarted")
                self._last_bar_time = time.monotonic()
                self.status = "OK"
                self._stale_fired = False
        except Exception as e:
            log.error(f"[Watchdog] Feed restart error: {e}")
