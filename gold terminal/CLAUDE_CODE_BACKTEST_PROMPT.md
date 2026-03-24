# PROMPT PARA CLAUDE CODE — Gold Elite V6.1 Backtesting Completo

## Contexto
Proyecto: `gold_terminal/` — sistema de trading algorítmico para XAU/USD en Python.

El engine ya está construido en `core/gold_engine.py` (GoldEngine) con 5 módulos de entrada
(Liquidity Sweep, Fibonacci Zone, Momentum Ignition, Trend Continuation, Volatility Expansion)
y sistema de scoring de 2 gates. El backtest básico está en `core/backtest.py`.

## Tarea: Ejecutar backtesting completo y generar reporte visual

### 1. Instalar dependencias
```bash
pip install yfinance pandas numpy rich matplotlib plotly
```

### 2. Descargar datos históricos (6 meses 5M XAUUSD)
```python
import yfinance as yf
import pandas as pd

# yfinance sólo da 60 días en 5M, usar períodos de 7 días y concatenar
# O usar datos de config.py que tiene Data Sources
from config import Config
from core.data_sources import DataFetcher  # el proyecto ya tiene fetcher
```

Si `DataFetcher` falla por no tener IB, usar esto directamente:
```python
import yfinance as yf
dfs = []
# Descargar en bloques de 7 días (límite de yfinance para 5M)
for i in range(8):  # ~8 semanas
    end = pd.Timestamp.now() - pd.Timedelta(days=7*i)
    start = end - pd.Timedelta(days=7)
    df_block = yf.download("GC=F", start=start, end=end, interval="5m", auto_adjust=True)
    dfs.append(df_block)
df_raw = pd.concat(dfs).sort_index().drop_duplicates()
df_raw.columns = [c.lower() for c in df_raw.columns]
df_raw = df_raw.rename(columns={"adj close": "close"})
df_raw["volume"] = df_raw["volume"].fillna(0)
```

### 3. Correr engine completo sobre los datos históricos
```python
from config import Config
from core.gold_engine import GoldEngine

cfg = Config()  # usa defaults
engine = GoldEngine(cfg)
df_signals = engine.analyze(df_raw)
```

### 4. Correr backtest
```python
from core.backtest import run_backtest, print_report, save_report

results = run_backtest(df_signals, partial_tp1_pct=0.5, max_hold_bars=48)
print_report(results)
save_report(results, "backtest_results.json")
```

### 5. Generar reporte visual HTML completo con plotly
Crear `backtest_report.html` con:
- **Equity curve** (línea acumulada de R)
- **Win rate por módulo** (barras: ①LIQ ②FIB ③IGN ④TREND ⑤VOLX)
- **Win rate por sesión** (NY Overlap, London Open, Asian Sweep, etc.)
- **Win rate por regime** (TRENDING, CHOPPY, TRANSITION)
- **Distribución P&L** (histograma de pnl_rr con bins cada 0.5R)
- **Tabla top 20 mejores trades** y **top 10 peores trades**
- **Monthly breakdown** (si hay suficientes datos)
- Stats summary panel: Total trades, Win Rate, Profit Factor, Expectancy, Max DD, Sharpe

Usar plotly con `make_subplots`, tema oscuro (`plotly_dark`), colores del proyecto:
- Verde: `#00E5A0`
- Rojo: `#FF4560`  
- Gold: `#FFD166`
- Fondo: `#070B14`
- Bordes/grid: `#1E2D45`

### 6. Análisis crítico de lógica
Después del backtest, evaluar:
1. ¿El win rate por módulo es razonable? (>45% mínimo viable, >55% bueno)
2. ¿Hay módulos con expectancy negativa? → desactivar o ajustar scoring
3. ¿Las kill zones mejoran o dañan los resultados? Comparar con/sin
4. ¿El profit factor es >1.3? Si no, identificar qué régimen/módulo lo daña
5. ¿El max drawdown en R es razonable (<10R)?

Generar un `analysis_notes.txt` con:
- Resumen de hallazgos
- Módulos recomendados ON/OFF según datos
- Parámetros sugeridos para ajustar (min_confirm_score, cooldown, etc.)
- ¿Tiene sentido la lógica general? ¿Por qué sí/no?

### 7. Monte Carlo (opcional pero valioso)
```python
import random
# Shufflear el orden de trades 1000 veces
# Calcular distribución de max drawdown y equity final
# Dar rango de confianza al 95%
```

### Archivos que debe crear/modificar:
- `backtest_results.json` — datos completos del backtest
- `backtest_report.html` — reporte visual interactivo
- `analysis_notes.txt` — análisis crítico
- `run_backtest.py` — script standalone ejecutable

### Notas importantes:
- El proyecto tiene `config.py` con todos los parámetros; usar `Config()` para crear defaults
- `core/gold_engine.py` tiene `GoldEngine.analyze(df)` que devuelve df con todas las columnas
- Columnas clave de señales: `long_signal`, `short_signal`, `sl_long`, `sl_short`, 
  `tp1_long`, `tp1_short`, `tp2_long`, `tp2_short`, `quality_long`, `quality_short`,
  `active_module_bull`, `active_module_bear`, `net_score`, `market_regime`
- El backtest en `core/backtest.py` ya está implementado y listo; sólo necesita datos con señales
- Si hay problemas de import, revisar `config.py` para ver estructura de Config
