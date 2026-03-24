"""
Alerts — Signal notifications via console, sound, and webhooks.
"""
import json
import logging
from datetime import datetime

from config import AlertConfig

log = logging.getLogger("gold_terminal")


class AlertManager:
    """Manages signal notifications."""

    def __init__(self, cfg: AlertConfig):
        self.cfg = cfg
        self.alert_history: list = []

    def fire_signal(self, signal) -> None:
        """
        Fire alert for a trading signal.
        
        Args:
            signal: Signal dataclass from GoldEngine
        """
        self.alert_history.append(signal)

        if self.cfg.console_alerts:
            self._console_alert(signal)

        if self.cfg.sound_alerts:
            self._sound_alert(signal.direction)

        if self.cfg.webhook_enabled and self.cfg.webhook_url:
            self._webhook_alert(signal)

    def _console_alert(self, sig) -> None:
        """Rich console alert."""
        arr   = "▲" if sig.direction == "LONG" else "▼"
        color = "green" if sig.direction == "LONG" else "red"

        log.info(f"\n{'='*60}")
        log.info(f"[bold {color}]{arr} {sig.direction} SIGNAL — {sig.quality}[/bold {color}]")

        if sig.active_modules:
            log.info(f"  [MOD] Modules: {sig.active_modules}")

        log.info(f"  [S]  Structure: {sig.struct_score}pts | "
                 f"[C] Confirm: {sig.confirm_score}pts | "
                 f"[N] Net: {'+' if sig.net_score > 0 else ''}{sig.net_score}")
        log.info(f"  [EN] Entry: ${sig.price:,.2f}")
        log.info(f"  [SL] SL:    ${sig.sl:,.2f}")
        log.info(f"  [T1] TP1:   ${sig.tp1:,.2f} (1:{sig.rr1:.1f})")
        log.info(f"  [T2] TP2:   ${sig.tp2:,.2f} (1:{sig.rr2:.1f})")

        if sig.lot_size > 0:
            log.info(f"  [SZ] Size:  {sig.lot_size:.2f} lots")

        log.info(f"  [XAU] {sig.session} | {sig.regime} | {sig.vol_state}")
        log.info(f"{'='*60}\n")

    def _sound_alert(self, direction: str) -> None:
        """Play alert sound."""
        try:
            from playsound import playsound
            # Users can place custom sounds in ./sounds/
            sound = "buy.mp3" if direction == "LONG" else "sell.mp3"
            playsound(sound, block=False)
        except Exception:
            # Sound is non-critical
            print("\a")  # Terminal bell fallback

    def _webhook_alert(self, sig) -> None:
        """Send alert via webhook (Discord/Telegram)."""
        try:
            import requests

            payload = {
                "content": self._format_webhook(sig)
            }

            # Discord format
            if "discord" in self.cfg.webhook_url:
                payload = {"content": self._format_webhook(sig)}
            # Telegram format
            elif "telegram" in self.cfg.webhook_url:
                payload = {
                    "text": self._format_webhook(sig),
                    "parse_mode": "Markdown"
                }

            requests.post(
                self.cfg.webhook_url,
                json=payload,
                timeout=5
            )
            log.info("  [WH] Webhook sent")
        except Exception as e:
            log.warning(f"  Webhook failed: {e}")

    def _format_webhook(self, sig) -> str:
        """Format signal for webhook."""
        arr = "▲" if sig.direction == "LONG" else "▼"
        return (
            f"{arr} **GOLD V6.1 {sig.direction}** — {sig.quality}\n"
            f"Modules: {sig.active_modules or 'Classic'}\n"
            f"━━━━━━━━━━━━━━━━━\n"
            f"S:{sig.struct_score} C:{sig.confirm_score} Net:{sig.net_score:+d}\n"
            f"Entry: ${sig.price:,.2f}\n"
            f"SL:    ${sig.sl:,.2f}\n"
            f"TP1:   ${sig.tp1:,.2f} (1:{sig.rr1:.1f})\n"
            f"TP2:   ${sig.tp2:,.2f} (1:{sig.rr2:.1f})\n"
            f"Size:  {sig.lot_size:.2f} lots\n"
            f"━━━━━━━━━━━━━━━━━\n"
            f"{sig.session} | {sig.regime} | {sig.vol_state}\n"
            f"{datetime.utcnow().strftime('%H:%M UTC')}"
        )
