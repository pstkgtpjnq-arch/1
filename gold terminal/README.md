# 🏆 Gold Elite Terminal V6.1 — Python Trading Terminal

## Overview

Professional Python trading terminal connecting to **Interactive Brokers (TWS/Gateway)**
for **XAUUSD CFD** with the full Gold Elite Pro V6.1 multi-logic institutional system.

## Architecture Decisions

### Why `ib_insync`?
- Most mature Python wrapper for IB TWS API
- Async-ready, event-driven architecture
- Native support for: real-time bars, ticks, DOM (market depth), orders

### DOM Strategy
1. **Primary**: IB `reqMktDepth()` — needs Level II data subscription
2. **Fallback**: Bid/ask spread analysis from `reqMktData()` ticks
3. **Derived**: Volume delta and absorption from tick data

### XAUUSD CFD on IB
- Contract: `CFD("XAUUSD")` on SMART exchange
- Margin: ~5% → $1,600 supports careful position sizing
- Hours: Sunday 17:00 – Friday 17:00 ET

## Setup

```bash
pip install -r requirements.txt
# Start IB Gateway/TWS first, then:
python main.py                # Paper trading (port 4002)
python main.py --port 7497    # TWS paper
python main.py --live         # Live trading
```

## ⚠️ Disclaimer
Technical analysis tool only — not financial advice. CFDs carry significant risk.
