"""
YAML Config Loader for Gold Elite V6.1

Reads gold_config.yaml (if present) and overlays values onto Config dataclasses.
Allows changing parameters without touching Python source code.

Example gold_config.yaml:
────────────────────────────────
scoring:
  min_confirm_score: 14
  min_net_score: 6

risk:
  sl_mult: 1.2
  tp1_mult: 1.8
  tp2_mult: 3.0

protection:
  base_cooldown: 5
  max_signals_session: 2

structure:
  ema_fast: 9
  ema_mid: 21
  ema_slow: 50
────────────────────────────────
"""
from __future__ import annotations
import os
import logging
from typing import Any, Dict

log = logging.getLogger("gold_terminal")

_DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "gold_config.yaml"
)


def load_yaml_config(path: str = _DEFAULT_PATH) -> Dict[str, Any]:
    """Load YAML config file. Returns empty dict if file not found."""
    if not os.path.exists(path):
        return {}
    try:
        import yaml   # PyYAML
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        log.info(f"[Config] Loaded YAML overrides from {os.path.basename(path)}")
        return data
    except ImportError:
        log.warning("[Config] PyYAML not installed — YAML config ignored. Install: pip install pyyaml")
        return {}
    except Exception as e:
        log.warning(f"[Config] Failed to parse {path}: {e}")
        return {}


def apply_yaml_to_config(cfg, yaml_data: Dict[str, Any]):
    """
    Apply YAML key-value pairs onto a Config instance.
    Keys match dataclass attribute names (case-sensitive).

    Supports nested structure:
        yaml: {scoring: {min_confirm_score: 14}}
        → cfg.scoring.min_confirm_score = 14

    Also supports flat top-level keys matching any sub-config:
        yaml: {min_confirm_score: 14}
        → searches all sub-configs for the key
    """
    if not yaml_data:
        return cfg

    # Map sub-config names to their dataclass instances
    sub_configs = {
        "ib": cfg.ib, "instrument": cfg.instrument, "account": cfg.account,
        "structure": cfg.structure, "momentum": cfg.momentum, "trend": cfg.trend,
        "volume": cfg.volume, "mtf": cfg.mtf, "gold": cfg.gold,
        "modules": cfg.modules, "scoring": cfg.scoring,
        "protection": cfg.protection, "risk": cfg.risk,
        "dom": cfg.dom, "alerts": cfg.alerts,
    }

    changed = []

    for key, value in yaml_data.items():
        if key in sub_configs and isinstance(value, dict):
            # Nested: scoring: {min_confirm_score: 14}
            sub = sub_configs[key]
            for attr, val in value.items():
                if hasattr(sub, attr):
                    old = getattr(sub, attr)
                    setattr(sub, attr, type(old)(val) if old is not None else val)
                    changed.append(f"{key}.{attr}={val}")
                else:
                    log.warning(f"[Config] Unknown param: {key}.{attr}")
        elif isinstance(value, dict):
            log.warning(f"[Config] Unknown section: {key}")
        else:
            # Flat: try to find the attribute in any sub-config
            found = False
            for sec_name, sub in sub_configs.items():
                if hasattr(sub, key):
                    old = getattr(sub, key)
                    setattr(sub, key, type(old)(value) if old is not None else value)
                    changed.append(f"{sec_name}.{key}={value}")
                    found = True
                    break
            if not found:
                log.warning(f"[Config] Unknown flat key: {key}")

    if changed:
        log.info(f"[Config] Applied {len(changed)} YAML override(s): {', '.join(changed)}")

    return cfg


def load_config(yaml_path: str = _DEFAULT_PATH):
    """
    Convenience function: build Config with YAML overrides applied.

    Usage:
        from utils.yaml_config import load_config
        cfg = load_config()
    """
    from config import Config
    cfg = Config()
    yaml_data = load_yaml_config(yaml_path)
    if yaml_data:
        apply_yaml_to_config(cfg, yaml_data)
    return cfg


def generate_default_yaml(path: str = _DEFAULT_PATH, overwrite: bool = False):
    """
    Write a default gold_config.yaml with all current Config values.
    Useful for first-time setup.
    """
    if os.path.exists(path) and not overwrite:
        log.info(f"[Config] {path} already exists — use overwrite=True to regenerate")
        return

    from config import Config
    cfg = Config()

    lines = [
        "# Gold Elite V6.1 — Parameter Configuration",
        "# Edit these values to tune the system without touching Python code.",
        "# Restart the terminal after changes.",
        "",
        "scoring:",
        f"  min_confirm_score: {cfg.scoring.min_confirm_score}   # Min Gate 2 confirmation score",
        f"  min_net_score: {cfg.scoring.min_net_score}            # Min net (bull-bear) score",
        "",
        "risk:",
        f"  sl_mult: {cfg.risk.sl_mult}         # SL = entry ± ATR×sl_mult",
        f"  tp1_mult: {cfg.risk.tp1_mult}        # TP1 = entry ± SL_dist×tp1_mult",
        f"  tp2_mult: {cfg.risk.tp2_mult}        # TP2 = entry ± SL_dist×tp2_mult",
        f"  max_sl_atr_mult: {cfg.risk.max_sl_atr_mult}  # Maximum SL distance in ATR units",
        "",
        "protection:",
        f"  base_cooldown: {cfg.protection.base_cooldown}          # Bars between signals (min)",
        f"  max_signals_session: {cfg.protection.max_signals_session}  # Max signals per kill zone",
        f"  strict_chop: {str(cfg.protection.strict_chop).lower()}        # Block signals in choppy regime",
        f"  strict_lowvol: {str(cfg.protection.strict_lowvol).lower()}      # Block signals in low vol",
        f"  strict_repeats: {str(cfg.protection.strict_repeats).lower()}     # Block consecutive same-direction",
        "",
        "structure:",
        f"  ema_fast: {cfg.structure.ema_fast}",
        f"  ema_mid: {cfg.structure.ema_mid}",
        f"  ema_slow: {cfg.structure.ema_slow}",
        f"  bb_len: {cfg.structure.bb_len}",
        f"  bb_mult: {cfg.structure.bb_mult}",
        f"  swing_lb: {cfg.structure.swing_lb}",
        "",
        "momentum:",
        f"  rsi_len: {cfg.momentum.rsi_len}",
        f"  macd_fast: {cfg.momentum.macd_fast}",
        f"  macd_slow: {cfg.momentum.macd_slow}",
        f"  macd_sig: {cfg.momentum.macd_sig}",
        f"  stoch_len: {cfg.momentum.stoch_len}",
        "",
        "account:",
        f"  risk_per_trade_pct: {cfg.account.risk_per_trade_pct}  # % of balance per trade",
        f"  max_open_positions: {cfg.account.max_open_positions}",
        "",
        "gold:",
        f"  use_killzones: {str(cfg.gold.use_killzones).lower()}",
        f"  use_round_nums: {str(cfg.gold.use_round_nums).lower()}",
        f"  round_proximity: {cfg.gold.round_proximity}",
        "",
        "# news_filter_key: YOUR_FINNHUB_API_KEY  # Optional — get free key at finnhub.io",
    ]

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

    log.info(f"[Config] Generated default config at {path}")
    print(f"Default config written to: {path}")
