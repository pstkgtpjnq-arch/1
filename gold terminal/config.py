"""
Gold Elite Terminal V6.1 — Configuration
All settings mapped from PineScript indicator inputs + IB-specific config.
"""
from dataclasses import dataclass, field
from typing import Optional


# ═══════════════════════════════════════════════════════════════
# IB CONNECTION
# ═══════════════════════════════════════════════════════════════
@dataclass
class IBConfig:
    host: str = "127.0.0.1"
    port: int = 4002          # 4002=GW paper, 4001=GW live, 7497=TWS paper, 7496=TWS live
    client_id: int = 1
    timeout: int = 30
    readonly: bool = True     # True = no order placement
    account: str = ""         # Auto-detected if empty


# ═══════════════════════════════════════════════════════════════
# INSTRUMENT
# ═══════════════════════════════════════════════════════════════
@dataclass
class InstrumentConfig:
    symbol: str = "XAUUSD"
    sec_type: str = "CFD"
    exchange: str = "SMART"
    currency: str = "USD"
    # Bar sizes for analysis
    primary_bar: str = "5 mins"       # Main timeframe
    htf_bar: str = "1 hour"           # Higher timeframe
    macro_bar: str = "4 hours"        # Macro timeframe
    history_days: int = 5             # Days of history to load


# ═══════════════════════════════════════════════════════════════
# ACCOUNT & RISK (for $1,600 account)
# ═══════════════════════════════════════════════════════════════
@dataclass
class AccountConfig:
    balance: float = 1600.0
    risk_per_trade_pct: float = 1.5   # Risk 1.5% per trade = $24
    max_risk_per_trade_pct: float = 2.0
    max_open_positions: int = 1       # Conservative for small account
    min_lot_size: float = 0.01        # Min CFD lot
    max_lot_size: float = 1.0         # Max for safety
    cfd_margin_pct: float = 5.0       # Typical IB CFD margin


# ═══════════════════════════════════════════════════════════════
# STRUCTURE & DYNAMIC S/R (Section 1A)
# ═══════════════════════════════════════════════════════════════
@dataclass
class StructureConfig:
    ema_fast: int = 9
    ema_mid: int = 21
    ema_slow: int = 50
    bb_len: int = 20
    bb_mult: float = 2.0
    swing_lb: int = 5
    ob_lookback: int = 15


# ═══════════════════════════════════════════════════════════════
# MOMENTUM ENGINE (Section 1B)
# ═══════════════════════════════════════════════════════════════
@dataclass
class MomentumConfig:
    rsi_len: int = 14
    mfi_len: int = 14
    roc_len: int = 10
    macd_fast: int = 12
    macd_slow: int = 26
    macd_sig: int = 9
    stoch_len: int = 14
    stoch_smooth_k: int = 3
    stoch_smooth_d: int = 3


# ═══════════════════════════════════════════════════════════════
# TREND STRENGTH (Section 1C)
# ═══════════════════════════════════════════════════════════════
@dataclass
class TrendConfig:
    adx_len: int = 14
    adx_thresh: int = 25
    chop_len: int = 14
    chop_low: float = 38.2
    chop_high: float = 61.8


# ═══════════════════════════════════════════════════════════════
# VOLUME INTELLIGENCE (Section 1D)
# ═══════════════════════════════════════════════════════════════
@dataclass
class VolumeConfig:
    use_vwap: bool = True
    rvol_thresh: float = 1.3
    vol_ma_len: int = 20


# ═══════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME (Section 1E)
# ═══════════════════════════════════════════════════════════════
@dataclass
class MTFConfig:
    use_mtf: bool = True
    htf_timeframe: str = "1 hour"
    macro_timeframe: str = "4 hours"


# ═══════════════════════════════════════════════════════════════
# GOLD INTELLIGENCE (Section 1F)
# ═══════════════════════════════════════════════════════════════
@dataclass
class GoldConfig:
    use_killzones: bool = True
    use_asian_bias: bool = True
    use_round_nums: bool = True
    round_proximity: float = 5.0
    use_daily_levels: bool = True


# ═══════════════════════════════════════════════════════════════
# ENTRY MODULES (Section 1G)
# ═══════════════════════════════════════════════════════════════
@dataclass
class ModulesConfig:
    use_liquidity_sweep: bool = True
    use_fibonacci_zone: bool = True
    use_momentum_ignition: bool = True
    use_trend_continuation: bool = True
    use_volatility_expansion: bool = True


# ═══════════════════════════════════════════════════════════════
# SCORING & GATES (Section 1H)
# ═══════════════════════════════════════════════════════════════
@dataclass
class ScoringConfig:
    min_confirm_score: int = 12
    min_net_score: int = 5
    require_structure: bool = True
    use_candle_patterns: bool = True


# ═══════════════════════════════════════════════════════════════
# ANTI-OVERTRADING (Section 1I)
# ═══════════════════════════════════════════════════════════════
@dataclass
class ProtectionConfig:
    base_cooldown: int = 4
    use_dynamic_cooldown: bool = True
    strict_chop: bool = True
    strict_lowvol: bool = True
    strict_repeats: bool = True
    max_signals_session: int = 3


# ═══════════════════════════════════════════════════════════════
# RISK MANAGEMENT (Section 1J)
# ═══════════════════════════════════════════════════════════════
@dataclass
class RiskConfig:
    sl_mult: float = 1.5
    tp1_mult: float = 2.0
    tp2_mult: float = 3.5
    use_struct_sl: bool = True
    max_sl_atr_mult: float = 3.0


# ═══════════════════════════════════════════════════════════════
# DOM SETTINGS
# ═══════════════════════════════════════════════════════════════
@dataclass
class DOMConfig:
    enable_dom: bool = True
    dom_rows: int = 10          # Depth levels to request
    fallback_to_ticks: bool = True
    imbalance_threshold: float = 2.0   # Bid/ask imbalance ratio
    absorption_detection: bool = True


# ═══════════════════════════════════════════════════════════════
# ALERTS
# ═══════════════════════════════════════════════════════════════
@dataclass
class AlertConfig:
    console_alerts: bool = True
    sound_alerts: bool = False
    webhook_url: Optional[str] = None    # Discord/Telegram webhook
    webhook_enabled: bool = False


# ═══════════════════════════════════════════════════════════════
# MASTER CONFIG
# ═══════════════════════════════════════════════════════════════
@dataclass
class Config:
    ib: IBConfig = field(default_factory=IBConfig)
    instrument: InstrumentConfig = field(default_factory=InstrumentConfig)
    account: AccountConfig = field(default_factory=AccountConfig)
    structure: StructureConfig = field(default_factory=StructureConfig)
    momentum: MomentumConfig = field(default_factory=MomentumConfig)
    trend: TrendConfig = field(default_factory=TrendConfig)
    volume: VolumeConfig = field(default_factory=VolumeConfig)
    mtf: MTFConfig = field(default_factory=MTFConfig)
    gold: GoldConfig = field(default_factory=GoldConfig)
    modules: ModulesConfig = field(default_factory=ModulesConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    protection: ProtectionConfig = field(default_factory=ProtectionConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    dom: DOMConfig = field(default_factory=DOMConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)
