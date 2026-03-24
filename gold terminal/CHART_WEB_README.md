# GOLD ELITE — Web Chart Integration Guide
## Replacing the ASCII chart with `chart_web.py`

### 1. Install the one new dependency

```bash
pip install websockets
```

---

### 2. One-line swap in `ui/terminal.py`

Find line 36:
```python
from ui.chart import render_chart
```

Change it to:
```python
from ui.chart_web import render_chart
```

That's it. The function signature is **identical** — no other changes needed.

---

### 3. How it works

```
main.py  ──loop──►  terminal.py  ──►  render_chart(df, ...)
                                            │
                         ┌──────────────────┘
                         │  push_chart_data() → WebSocket broadcast
                         │
                         ▼
              Browser: http://127.0.0.1:8765
              (opens automatically on first run)
```

- A background thread starts an HTTP server (port 8765) and WebSocket server (port 8766).
- On first call, the browser opens automatically to `http://127.0.0.1:8765`.
- Every tick, the latest DataFrame + overlays are serialised to JSON and pushed to all connected browser tabs via WebSocket.
- The terminal layout slot now shows a compact **sparkline** + the chart URL instead of the ASCII chart.

---

### 4. Browser Chart Features

| Feature | Details |
|---------|---------|
| Candlesticks | Gradient bodies, glow on strong candles, doji detection |
| EMAs | EMA9 (cyan), EMA21 (gold), EMA50 (orange), VWAP (purple) — smooth bezier |
| Volume | Gradient bars, spike highlighting, buy/sell delta when available |
| Key Levels | Daily Open, PDH, PDL, Weekly Open — dashed lines with labels |
| Trade Levels | SL (red), TP1/TP2 (green), Entry — with right-axis labels |
| BOS / CHoCH | `B` / `C` markers above/below candles |
| Signal Markers | ▲ long, ▼ short triangles with glow |
| Current Price | Animated price tag on right axis, flash on change |
| Crosshair | Crosshair + OHLCV tooltip on hover |
| Zoom | Mouse wheel to zoom in/out |
| Pan | Click-drag to scroll history |
| Real-time | WebSocket push every tick |

---

### 5. Optional: disable auto-open browser

In `chart_web.py`, find and set:
```python
_browser_opened = True   # skip auto-open
```
Then navigate manually to `http://127.0.0.1:8765`.
