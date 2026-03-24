"""
Signal Store — SQLite persistence for Gold Elite V6.1
Stores every signal + outcome for offline analysis, walk-forward validation,
and live edge monitoring.
"""
from __future__ import annotations
import json
import logging
import math
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

log = logging.getLogger("gold_terminal")
_DB_DEFAULT = os.path.join(os.path.dirname(__file__), "..", "signals.db")


class SignalStore:
    """
    Thread-safe SQLite store for signals and outcomes.

    Schema:
        signals(id, ts, direction, quality, module, session, regime,
                entry, sl, tp1, tp2, net_score, struct_score, confirm_score,
                struct_reasons, confirm_reasons, created_at)

        outcomes(signal_id, exit_price, exit_reason, pnl_pts, pnl_rr,
                 bars_held, closed_at)
    """

    def __init__(self, db_path: str = _DB_DEFAULT):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._lock:
            conn = self._conn()
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS signals (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts              TEXT NOT NULL,
                    direction       TEXT NOT NULL,
                    quality         TEXT,
                    module          TEXT,
                    session         TEXT,
                    regime          TEXT,
                    vol_state       TEXT,
                    entry           REAL,
                    sl              REAL,
                    tp1             REAL,
                    tp2             REAL,
                    net_score       INTEGER DEFAULT 0,
                    struct_score    INTEGER DEFAULT 0,
                    confirm_score   INTEGER DEFAULT 0,
                    struct_reasons  TEXT,
                    confirm_reasons TEXT,
                    extra_json      TEXT,
                    created_at      TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS outcomes (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_id   INTEGER REFERENCES signals(id),
                    exit_price  REAL,
                    exit_reason TEXT,
                    pnl_pts     REAL,
                    pnl_rr      REAL,
                    bars_held   INTEGER,
                    closed_at   TEXT DEFAULT (datetime('now'))
                );

                CREATE INDEX IF NOT EXISTS idx_signals_ts ON signals(ts);
                CREATE INDEX IF NOT EXISTS idx_outcomes_sid ON outcomes(signal_id);
            """)
            conn.commit()
            conn.close()

    # ── Write ──────────────────────────────────────────────────────────────

    def save_signal(self, sig) -> int:
        """
        Save a Signal object (from gold_engine.py).
        Returns the new row id.
        """
        def _fv(v):
            try:
                f = float(v)
                return None if math.isnan(f) else f
            except Exception:
                return None

        ts = str(sig.timestamp) if hasattr(sig, "timestamp") else str(datetime.now(timezone.utc))

        with self._lock:
            conn = self._conn()
            try:
                cur = conn.execute("""
                    INSERT INTO signals
                        (ts, direction, quality, module, session, regime, vol_state,
                         entry, sl, tp1, tp2, net_score, struct_score, confirm_score,
                         struct_reasons, confirm_reasons)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    ts,
                    getattr(sig, "direction",      ""),
                    getattr(sig, "quality",         ""),
                    getattr(sig, "active_modules",  ""),
                    getattr(sig, "session",         ""),
                    getattr(sig, "regime",          ""),
                    getattr(sig, "vol_state",       ""),
                    _fv(getattr(sig, "price",  0)),
                    _fv(getattr(sig, "sl",     0)),
                    _fv(getattr(sig, "tp1",    0)),
                    _fv(getattr(sig, "tp2",    0)),
                    int(getattr(sig, "net_score",     0) or 0),
                    int(getattr(sig, "struct_score",  0) or 0),
                    int(getattr(sig, "confirm_score", 0) or 0),
                    getattr(sig, "struct_reasons",  ""),
                    getattr(sig, "confirm_reasons", ""),
                ))
                conn.commit()
                row_id = cur.lastrowid
                log.debug(f"[SignalStore] saved signal #{row_id}  {sig.direction} {sig.quality}")
                return row_id
            finally:
                conn.close()

    def save_outcome(self, signal_id: int, exit_price: float, exit_reason: str,
                     pnl_pts: float, pnl_rr: float, bars_held: int = 0):
        """Record the outcome of a previously saved signal."""
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("""
                    INSERT INTO outcomes (signal_id, exit_price, exit_reason,
                                         pnl_pts, pnl_rr, bars_held)
                    VALUES (?,?,?,?,?,?)
                """, (signal_id, exit_price, exit_reason, pnl_pts, pnl_rr, bars_held))
                conn.commit()
                log.debug(f"[SignalStore] outcome #{signal_id}: {exit_reason} {pnl_rr:+.2f}R")
            finally:
                conn.close()

    # ── Read ───────────────────────────────────────────────────────────────

    def recent_signals(self, n: int = 50) -> List[Dict]:
        """Return last n signals with their outcomes (if any)."""
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute("""
                    SELECT s.*, o.exit_price, o.exit_reason, o.pnl_pts, o.pnl_rr, o.bars_held
                    FROM signals s
                    LEFT JOIN outcomes o ON o.signal_id = s.id
                    ORDER BY s.id DESC LIMIT ?
                """, (n,)).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()

    def equity_curve(self, n: int = 100) -> List[float]:
        """Return cumulative R equity curve for last n closed trades."""
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute("""
                    SELECT o.pnl_rr FROM outcomes o
                    JOIN signals s ON s.id = o.signal_id
                    ORDER BY o.id DESC LIMIT ?
                """, (n,)).fetchall()
                rrs = [r["pnl_rr"] or 0.0 for r in reversed(rows)]
                eq = []
                cum = 0.0
                for r in rrs:
                    cum += r
                    eq.append(round(cum, 3))
                return eq
            finally:
                conn.close()

    def summary_stats(self) -> Dict[str, Any]:
        """Quick P&L summary for sidebar display."""
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute("""
                    SELECT COUNT(*) as total,
                           SUM(CASE WHEN pnl_rr > 0 THEN 1 ELSE 0 END) as wins,
                           SUM(pnl_rr) as total_rr,
                           AVG(pnl_rr) as avg_rr
                    FROM outcomes
                """).fetchone()
                if not row or not row["total"]:
                    return {"total": 0, "wins": 0, "win_rate": 0.0,
                            "total_rr": 0.0, "avg_rr": 0.0}
                total = row["total"] or 0
                wins  = row["wins"]  or 0
                return {
                    "total":    total,
                    "wins":     wins,
                    "losses":   total - wins,
                    "win_rate": round(wins / total * 100, 1) if total else 0.0,
                    "total_rr": round(row["total_rr"] or 0, 2),
                    "avg_rr":   round(row["avg_rr"]   or 0, 3),
                }
            finally:
                conn.close()

    def pending_signals(self) -> List[Dict]:
        """Signals without outcomes — need to be resolved."""
        with self._lock:
            conn = self._conn()
            try:
                rows = conn.execute("""
                    SELECT s.* FROM signals s
                    LEFT JOIN outcomes o ON o.signal_id = s.id
                    WHERE o.id IS NULL
                    ORDER BY s.id DESC LIMIT 20
                """).fetchall()
                return [dict(r) for r in rows]
            finally:
                conn.close()
