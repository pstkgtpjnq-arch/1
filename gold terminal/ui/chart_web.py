"""
Gold Elite V6.1 — Web Chart Server
═══════════════════════════════════════════════════════════════════════════════
Drop-in replacement for ui/chart.py.  Zero impact on trading loop latency.

Architecture
────────────
  Background thread runs ONE asyncio event loop containing:
    • HTTP server  → port 8765  (serves the HTML page)
    • WebSocket    → port 8766  (pushes live JSON to browser)

  Trading loop calls render_chart() as before.
  render_chart() calls push_chart_data() which:
    1. Serialises state to JSON (fast, ~0.2 ms for 200-bar df)
    2. Schedules a coroutine on the BG loop with run_coroutine_threadsafe()
       → returns immediately — trading loop is NEVER blocked
    3. Rate-limits to MAX_PUSH_HZ pushes / second (default 10)
       so the browser never lags even if the engine ticks faster

  The Rich terminal slot is replaced by a compact 5-line sparkline panel
  with the chart URL.  No terminal real-estate is wasted.

Integration (one-line change)
────────────────────────────
  In ui/terminal.py, change:
      from ui.chart import render_chart
  to:
      from ui.chart_web import render_chart

Dependency
──────────
  pip install websockets
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import threading
import time
import webbrowser
from typing import Any

import pandas as pd
from rich.panel import Panel
from rich.text import Text

from ui.palette import CHART as _C

log = logging.getLogger("gold_terminal")

# ── Tunables ─────────────────────────────────────────────────────────────────
HTTP_PORT    = 8765
WS_PORT      = 8766
MAX_PUSH_HZ  = 10      # max WebSocket pushes / second
MAX_BARS_WS  = 300     # max candles per push
VOL_BARS     = "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"

# ── Global state ─────────────────────────────────────────────────────────────
_clients:        set                             = set()
_bg_loop:        asyncio.AbstractEventLoop|None  = None
_latest_payload: dict|None                       = None
_last_push_ts:   float                           = 0.0
_server_started: bool                            = False
_browser_opened: bool                            = False


# ═══════════════════════════════════════════════════════════════════════════════
#  HTML PAGE  (injected with WS_PORT at runtime)
# ═══════════════════════════════════════════════════════════════════════════════

_HTML_TMPL = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>GOLD ELITE \u00b7 XAU/USD \u00b7 5M</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&family=Orbitron:wght@700;900&display=swap');
:root{
  --bg:#070B14;--bg2:#0C1220;--bg3:#0F1725;
  --brd:#1E2D45;--brd2:#253650;
  --gold:#FFD166;--gold2:#F0A500;
  --grn:#00E5A0;--grn2:#00C870;
  --red:#FF4560;--red2:#CC2040;
  --blu:#00B4D8;--pur:#C77DFF;--org:#FF8C42;
  --dim:#2A3F5F;--txt:#C0CDE0;--txt2:#7A92B0;--txt3:#4A6080;
  --sb:310px;
}
*{margin:0;padding:0;box-sizing:border-box;}
html,body{width:100%;height:100%;overflow:hidden;background:var(--bg);
  color:var(--txt);font-family:'JetBrains Mono',monospace;}
#hdr{display:flex;align-items:center;gap:0;height:38px;flex-shrink:0;
  background:var(--bg2);border-bottom:1px solid var(--brd);padding:0 14px;
  user-select:none;overflow:hidden;}
#logo{font-family:'Orbitron',monospace;font-weight:900;font-size:10px;
  letter-spacing:3px;color:var(--gold);white-space:nowrap;padding-right:12px;}
.vsep{width:1px;height:20px;background:var(--brd);margin:0 11px;flex-shrink:0;}
#sym{font-family:'Orbitron',monospace;font-weight:700;font-size:11px;letter-spacing:1px;white-space:nowrap;}
#price-grp{display:flex;align-items:baseline;gap:7px;margin-left:12px;}
#cur-price{font-size:20px;font-weight:700;color:var(--gold);letter-spacing:1px;transition:color .12s;}
#cur-chg{font-size:11px;font-weight:500;}
.up{color:var(--grn);}.dn{color:var(--red);}
.ohlc-grp{display:flex;gap:10px;font-size:9px;color:var(--txt2);}
.ohlc-grp span{color:var(--txt);}
.hbadge{padding:2px 7px;border-radius:3px;font-size:9px;font-weight:600;letter-spacing:1px;border:1px solid;white-space:nowrap;}
.bear{color:var(--red);border-color:var(--red2);background:rgba(255,69,96,.07);}
.bull{color:var(--grn);border-color:var(--grn2);background:rgba(0,229,160,.07);}
.neut{color:var(--txt2);border-color:var(--dim);}
.hdr-right{margin-left:auto;display:flex;align-items:center;gap:10px;flex-shrink:0;}
/* BODY 2-col layout */
#body{display:flex;flex-direction:row;width:100%;height:calc(100vh - 38px);overflow:hidden;}
/* CHART COLUMN - takes all remaining space */
#chart-col{flex:1 1 0;min-width:0;display:flex;flex-direction:column;overflow:hidden;}
#leg{display:flex;align-items:center;gap:12px;flex-wrap:nowrap;padding:3px 10px;
  background:var(--bg);border-bottom:1px solid rgba(30,45,69,.35);
  flex-shrink:0;font-size:9px;overflow:hidden;}
.li{display:flex;align-items:center;gap:4px;white-space:nowrap;}
.ld{height:2px;width:10px;border-radius:1px;}
#cw{flex:1 1 0;position:relative;overflow:hidden;min-height:0;}
#cc{position:absolute;top:0;left:0;width:100%;height:100%;cursor:crosshair;display:block;}
#tip{position:absolute;background:rgba(6,10,20,.97);border:1px solid var(--brd);
  border-radius:4px;padding:6px 10px;font-size:9px;line-height:1.8;
  pointer-events:none;display:none;white-space:nowrap;box-shadow:0 4px 24px rgba(0,0,0,.6);z-index:20;}
#sb{padding:3px 10px;background:var(--bg2);border-top:1px solid var(--brd);flex-shrink:0;
  display:flex;align-items:center;gap:14px;font-size:9px;color:var(--txt2);}
.dot{width:5px;height:5px;border-radius:50%;background:var(--grn);
  box-shadow:0 0 5px var(--grn);animation:pulse 2s infinite;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.2}}
/* SIDEBAR - fixed width, scrollable */
#sidebar{width:var(--sb);flex-shrink:0;background:var(--bg2);
  border-left:1px solid var(--brd);display:flex;flex-direction:column;
  overflow-y:auto;overflow-x:hidden;}
#sidebar::-webkit-scrollbar{width:3px;}
#sidebar::-webkit-scrollbar-track{background:var(--bg);}
#sidebar::-webkit-scrollbar-thumb{background:var(--dim);border-radius:2px;}
.s-section{border-bottom:1px solid var(--brd);}
.s-title{display:flex;align-items:center;gap:5px;padding:5px 10px 4px;
  font-size:8px;font-weight:700;letter-spacing:2px;background:var(--bg3);color:var(--txt2);
  text-transform:uppercase;}
.s-row{display:flex;align-items:center;justify-content:space-between;
  padding:3px 10px;font-size:9px;border-bottom:1px solid rgba(30,45,69,.2);}
.s-row:last-child{border-bottom:none;}
.s-key{color:var(--txt2);}
.s-val{font-weight:500;text-align:right;max-width:150px;}
.good{color:var(--grn);}.bad{color:var(--red);}.warn{color:var(--org);}.gold{color:var(--gold);}.dim{color:var(--txt3);}
/* Signal box */
#sig-box{margin:6px 10px 8px;padding:8px 10px;border-radius:4px;
  border:1px solid var(--brd2);background:var(--bg3);}
#sig-box.sig-long{border-color:rgba(0,229,160,.4);background:rgba(0,229,160,.04);}
#sig-box.sig-short{border-color:rgba(255,69,96,.4);background:rgba(255,69,96,.04);}
#sig-direction{font-size:15px;font-weight:700;letter-spacing:2px;}
#sig-levels{display:flex;gap:10px;margin-top:6px;font-size:9px;}
.lvl-item{display:flex;flex-direction:column;gap:1px;}
.lvl-label{color:var(--txt3);font-size:8px;}
/* Score bars */
.score-row{display:flex;align-items:center;gap:6px;padding:3px 10px;font-size:9px;}
.bar-bg{flex:1;height:3px;background:var(--dim);border-radius:2px;overflow:hidden;}
.bar-fill{height:3px;border-radius:2px;transition:width .4s;}
/* Animations */
@keyframes fup{0%{color:var(--grn)}100%{color:var(--gold)}}
@keyframes fdn{0%{color:var(--red)} 100%{color:var(--gold)}}
.fup{animation:fup .35s ease;}.fdn{animation:fdn .35s ease;}
</style>
</head>
<body>

<div id="hdr">
  <div id="logo">GOLD ELITE V6.1</div><div class="vsep"></div>
  <div id="sym">XAU/USD \u00b7 5M</div>
  <div id="price-grp">
    <div id="cur-price">\u2014</div><div id="cur-chg">\u2014</div></div>
  <div class="vsep"></div>
  <div class="ohlc-grp">
    <div>O <span id="ho">\u2014</span></div><div>H <span id="hh">\u2014</span></div>
    <div>L <span id="hl">\u2014</span></div><div>C <span id="hc">\u2014</span></div></div>
  <div class="vsep"></div>
  <div style="font-size:9px;color:var(--txt2)">ATR <span id="atr" style="color:var(--gold)">\u2014</span></div>
  <div class="hdr-right">
    <div style="font-size:9px;color:var(--txt2)">SPD <span id="spd" style="color:var(--org)">\u2014</span></div>
    <div id="rbadge" class="hbadge neut">TRANSITION</div>
    <div id="sbadge" class="hbadge neut">\u2014</div>
  </div>
</div>

<div id="body">
  <!-- CHART -->
  <div id="chart-col">
    <div id="leg">
      <div class="li"><div class="ld" style="background:#00B4D8"></div>EMA9</div>
      <div class="li"><div class="ld" style="background:#FFD166"></div>EMA21</div>
      <div class="li"><div class="ld" style="background:#FF8C42"></div>EMA50</div>
      <div class="li"><div class="ld" style="background:#C77DFF"></div>VWAP</div>
      <div style="color:var(--dim)">|</div>
      <div class="li"><div class="ld" style="background:#F0A500"></div>DO</div>
      <div class="li"><div class="ld" style="background:#4DD0E1"></div>PDH/PDL</div>
      <div class="li"><div class="ld" style="background:#C77DFF"></div>WO</div>
      <div style="color:var(--dim)">|</div>
      <div class="li"><div class="ld" style="background:rgba(76,175,80,.6);height:5px;width:10px"></div>OB\u25b2</div>
      <div class="li"><div class="ld" style="background:rgba(244,67,54,.6);height:5px;width:10px"></div>OB\u25bc</div>
      <span style="margin-left:auto;color:var(--dim);font-size:8px">scroll=zoom \u00b7 drag=pan \u00b7 hover</span>
    </div>
    <div id="cw"><canvas id="cc"></canvas><div id="tip"></div></div>
    <div id="sb">
      <div class="dot"></div><span id="sb-st">Connecting\u2026</span>
      <span style="margin-left:auto" id="sb-n">\u2014</span><span id="sb-t">\u2014</span>
    </div>
  </div>

  <!-- SIDEBAR -->
  <div id="sidebar">
    <!-- SIGNAL -->
    <div class="s-section" style="padding-bottom:4px">
      <div class="s-title">\u26a1 SIGNAL</div>
      <div id="sig-box">
        <div id="sig-direction" style="color:var(--txt2)">WAIT</div>
        <div id="sig-quality" style="font-size:9px;color:var(--txt2);margin-top:2px"></div>
        <div id="sig-mod" style="font-size:8px;color:var(--pur);margin-top:1px"></div>
        <div id="sig-levels"></div>
      </div>
    </div>
    <!-- GATES -->
    <div class="s-section">
      <div class="s-title">▦ GATES</div>
      <div class="s-row"><span class="s-key">Gate 1 Structure</span><span id="g1" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Gate 2 Confirm</span><span id="g2" class="s-val dim">\u2014</span></div>
    </div>
    <!-- SCORES -->
    <div class="s-section">
      <div class="s-title">▣ SCORES</div>
      <div class="s-row"><span class="s-key">Bull S+C</span><span id="sc-bull" class="s-val dim">0+0=0</span></div>
      <div class="score-row">
        <span style="color:var(--grn);font-size:8px;min-width:20px" id="sc-bull-n">0</span>
        <div class="bar-bg"><div class="bar-fill" id="sc-bull-bar" style="width:0%;background:var(--grn)"></div></div>
      </div>
      <div class="s-row"><span class="s-key">Bear S+C</span><span id="sc-bear" class="s-val dim">0+0=0</span></div>
      <div class="score-row">
        <span style="color:var(--red);font-size:8px;min-width:20px" id="sc-bear-n">0</span>
        <div class="bar-bg"><div class="bar-fill" id="sc-bear-bar" style="width:0%;background:var(--red)"></div></div>
      </div>
      <div class="s-row"><span class="s-key">Net Score</span><span id="sc-net" class="s-val dim">0</span></div>
    </div>
    <!-- MODULES -->
    <div class="s-section">
      <div class="s-title">◉ MODULES</div>
      <div class="s-row"><span class="s-key">\u2460 Liq Sweep</span><span id="m1" class="s-val dim">\u2013</span></div>
      <div class="s-row"><span class="s-key">\u2461 Fib Zone</span><span id="m2" class="s-val dim">\u2013</span></div>
      <div class="s-row"><span class="s-key">\u2462 Ignition</span><span id="m3" class="s-val dim">\u2013</span></div>
      <div class="s-row"><span class="s-key">\u2463 Trend PB</span><span id="m4" class="s-val dim">\u2013</span></div>
      <div class="s-row"><span class="s-key">\u2464 Vol Exp</span><span id="m5" class="s-val dim">\u2013</span></div>
    </div>
    <!-- FILTERS -->
    <div class="s-section">
      <div class="s-title">◙ FILTERS</div>
      <div class="s-row"><span class="s-key">Chop Block</span><span id="f-chop" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Kill Zone</span><span id="f-kz" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Cooldown</span><span id="f-cd" class="s-val dim">\u2014</span></div>
    </div>
    <!-- GOLD CONTEXT -->
    <div class="s-section">
      <div class="s-title">◆ GOLD CONTEXT</div>
      <div class="s-row"><span class="s-key">Session</span><span id="ctx-sess" class="s-val gold">\u2014</span></div>
      <div class="s-row"><span class="s-key">Daily Bias</span><span id="ctx-bias" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Regime</span><span id="ctx-reg" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Vol State</span><span id="ctx-vol" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Round #</span><span id="ctx-round" class="s-val dim">\u2014</span></div>
    </div>
    <!-- STRUCTURE -->
    <div class="s-section">
      <div class="s-title">▤ STRUCTURE</div>
      <div class="s-row"><span class="s-key">EMA Stack</span><span id="st-ema" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">ADX</span><span id="st-adx" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">OB Zone</span><span id="st-ob" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">BOS/CHoCH</span><span id="st-bos" class="s-val dim">\u2014</span></div>
    </div>
    <!-- MOMENTUM -->
    <div class="s-section">
      <div class="s-title">\u26a1 MOMENTUM</div>
      <div class="s-row"><span class="s-key">RSI</span><span id="mo-rsi" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">MACD</span><span id="mo-macd" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Stoch %K</span><span id="mo-stoch" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">RVOL</span><span id="mo-rvol" class="s-val dim">\u2014</span></div>
    </div>
    <!-- MTF -->
    <div class="s-section">
      <div class="s-title">△ MTF ALIGN</div>
      <div class="s-row"><span class="s-key">1H Bias</span><span id="mtf-1h" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">4H / Macro</span><span id="mtf-4h" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">HTF bars</span><span id="mtf-bars" class="s-val dim">\u2014</span></div>
    </div>

    <!-- NEWS FILTER -->
    <div class="s-section">
      <div class="s-title">\u26a0 NEWS FILTER</div>
      <div class="s-row"><span class="s-key">Status</span><span id="news-status" class="s-val good">\u2713 CLEAR</span></div>
      <div class="s-row" id="news-reason-row" style="display:none">
        <span id="news-reason" class="s-val bad" style="font-size:8px;text-align:left;max-width:100%">\u2014</span>
      </div>
      <div class="s-row"><span class="s-key">Next event</span><span id="news-next" class="s-val dim">\u2014</span></div>
    </div>

    <!-- P&L / EQUITY -->
    <div class="s-section">
      <div class="s-title">&#9698; P&amp;L TRACKER</div>
      <div class="s-row"><span class="s-key">Trades / Win%</span><span id="pnl-wr" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Total R</span><span id="pnl-total" class="s-val dim">\u2014</span></div>
      <div class="s-row"><span class="s-key">Avg R/trade</span><span id="pnl-avg" class="s-val dim">\u2014</span></div>
      <!-- Equity sparkline -->
      <div style="padding:4px 10px 6px">
        <canvas id="eq-spark" width="270" height="32" style="width:100%;height:32px;display:block"></canvas>
      </div>
    </div>

    <!-- FEED HEALTH -->
    <div class="s-section">
      <div class="s-title">&#9679; FEED HEALTH</div>
      <div class="s-row"><span class="s-key">IB Feed</span><span id="feed-status" class="s-val good">OK</span></div>
      <div class="s-row"><span class="s-key">Last bar</span><span id="feed-age" class="s-val dim">\u2014</span></div>
    </div>
  </div>
</div>

<script>
const canvas=document.getElementById('cc'),ctx=canvas.getContext('2d');
const tip=document.getElementById('tip');
const WS_URL='ws://127.0.0.1:__WS_PORT__';
let S={candles:[],forming:null,levels:{},trade:{},bid:null,ask:null,atr:0,regime:'TRANSITION',session:'\u2014',dash:{},extra:{}};
let V={n:90,offset:0,drag:false,dragX:0,mx:-1,my:-1,prevPrice:null,tf:'5M'};
const PL=6,PR=70,PT=8,VF=0.17;
// Timeframe button wiring
document.querySelectorAll('.tf-btn').forEach(btn=>{
  btn.addEventListener('click',()=>{
    document.querySelectorAll('.tf-btn').forEach(b=>b.classList.remove('active'));
    btn.classList.add('active');V.tf=btn.textContent.trim();
    // Adjust candle count hint per TF
    const hints={'5M':90,'15M':60,'1H':48,'4H':30};
    V.n=hints[V.tf]||90;V.offset=0;requestAnimationFrame(draw);
    document.getElementById('sym').textContent=`XAU/USD \u00b7 ${V.tf}`;
  });
});
const C={bg:'#070B14',bg2:'#0C1220',grid:'#0E1520',gTxt:'#2A3C58',ax:'#253650',
  bullS:'#00E5A0',bull:'#00C870',bullD:'#1A6040',bearS:'#FF4560',bear:'#CC2040',bearD:'#5A1020',
  doji:'#4A6080',fBull:'rgba(0,200,112,.28)',fBear:'rgba(200,40,60,.28)',cur:'#FFD166',
  e9:'#00B4D8',e21:'#FFD166',e50:'#FF8C42',vwap:'#C77DFF',
  vbull:'rgba(0,180,100,.45)',vbear:'rgba(200,40,60,.45)',vspike:'rgba(255,140,66,.6)',
  sl:'#FF4560',tp1:'#00E5A0',tp2:'#69F0AE',entry:'#E0E8F0',
  ldo:'#F0A500',pdh:'#4DD0E1',pdl:'#80CBC4',wo:'#C77DFF',
  bos:'#00E5A0',choch:'#FF8C42',ls:'#00E5A0',ss:'#FF4560'};
function connect(){
  const ws=new WebSocket(WS_URL);
  ws.onopen=()=>document.getElementById('sb-st').textContent='Live \u00b7 XAUUSD 5M';
  ws.onmessage=e=>{try{applyData(JSON.parse(e.data));requestAnimationFrame(draw);}catch(ex){}};
  ws.onclose=()=>{document.getElementById('sb-st').textContent='Reconnecting\u2026';setTimeout(connect,1500);};
  ws.onerror=()=>ws.close();
}
function applyData(d){
  if(d.candles)S.candles=d.candles;if(d.forming!==undefined)S.forming=d.forming;
  if(d.levels)S.levels=d.levels;if(d.trade)S.trade=d.trade;
  if(d.bid!=null)S.bid=d.bid;if(d.ask!=null)S.ask=d.ask;
  if(d.atr!=null)S.atr=d.atr;if(d.regime)S.regime=d.regime;if(d.session)S.session=d.session;
  if(d.dash)S.dash=d.dash;if(d.extra)S.extra=d.extra;
  updateHeader();updateSidebar();
}
function updateHeader(){
  const cs=S.candles;if(!cs||cs.length<2)return;
  const last=cs[cs.length-1],prev=cs[cs.length-2];
  const price=S.forming?S.forming.c:last.c;
  const chg=price-prev.c,pct=(chg/prev.c*100).toFixed(2);
  const el=document.getElementById('cur-price');
  if(V.prevPrice!==null&&V.prevPrice!==price){el.classList.remove('fup','fdn');void el.offsetWidth;el.classList.add(price>V.prevPrice?'fup':'fdn');}
  V.prevPrice=price;el.textContent=price.toFixed(2);
  const ce=document.getElementById('cur-chg');
  ce.textContent=`${chg>=0?'\u25b2':'\u25bc'} ${Math.abs(chg).toFixed(2)}  (${chg>=0?'+':''}${pct}%)`;
  ce.className=chg>=0?'up':'dn';
  document.getElementById('ho').textContent=last.o.toFixed(1);document.getElementById('hh').textContent=last.h.toFixed(1);
  document.getElementById('hl').textContent=last.l.toFixed(1);document.getElementById('hc').textContent=last.c.toFixed(1);
  if(S.atr)document.getElementById('atr').textContent=S.atr.toFixed(2);
  if(S.bid&&S.ask)document.getElementById('spd').textContent=(S.ask-S.bid).toFixed(2);
  const rb=document.getElementById('rbadge');rb.textContent=S.regime||'TRANSITION';
  rb.className='hbadge '+(/BEAR/.test(S.regime)?'bear':/TREND/.test(S.regime)?'bull':'neut');
  document.getElementById('sbadge').textContent=S.session||'\u2014';
  document.getElementById('sb-n').textContent=S.candles.length+' bars';
  document.getElementById('sb-t').textContent=new Date().toUTCString().slice(17,25)+' UTC';
}
function sv(id,txt,cls){const el=document.getElementById(id);if(!el)return;el.textContent=txt;el.className='s-val '+(cls||'dim');}
function updateSidebar(){
  const d=S.dash||{};const cs=S.candles;if(!cs.length)return;
  const last=cs[cs.length-1];
  // Signal box
  const hasSig=last.long_sig||last.short_sig;
  const box=document.getElementById('sig-box');
  const dir=document.getElementById('sig-direction');
  if(hasSig){
    const isL=last.long_sig;
    box.className='sig-long';dir.textContent=isL?'\u2191 BUY':'\u2193 SELL';dir.style.color=isL?'var(--grn)':'var(--red)';
    const qual=last.sig_qual||'';
    const qualEl=document.getElementById('sig-quality');
    qualEl.textContent=qual;
    qualEl.style.color=qual.includes('A+')?'#FFD166':qual.includes('A STRONG')?(isL?'var(--grn)':'var(--red)'):'var(--txt2)';
    document.getElementById('sig-mod').textContent=last.sig_mod||'';
    const sl=document.getElementById('sig-levels');
    sl.innerHTML=last.sig_sl>0?
      `<div class="lvl-item"><div class="lvl-label">SL</div><div style="color:var(--red)">${last.sig_sl.toFixed(1)}</div></div>`+
      `<div class="lvl-item"><div class="lvl-label">TP1</div><div style="color:var(--grn)">${last.sig_tp1.toFixed(1)}</div></div>`+
      (last.sig_tp2?`<div class="lvl-item"><div class="lvl-label">TP2</div><div style="color:#69F0AE">${last.sig_tp2.toFixed(1)}</div></div>`:''): '';
  }else{box.className='';dir.textContent='WAIT';dir.style.color='var(--txt2)';
    document.getElementById('sig-quality').textContent='';document.getElementById('sig-mod').textContent='';
    document.getElementById('sig-levels').innerHTML='';}
  // Gates
  const g1b=d.gate1_bull,g1be=d.gate1_bear,g2b=d.gate2_bull,g2be=d.gate2_bear;
  sv('g1',g1b&&g1be?'\u25cf BULL+BEAR':g1b?'\u25cf BULL':g1be?'\u25cf BEAR':'\u25cb NONE',g1b||g1be?'good':'dim');
  sv('g2',g2b&&g2be?'\u25cf BULL+BEAR':g2b?'\u25cf BULL':g2be?'\u25cf BEAR':'\u25cb NONE',g2b||g2be?'good':'dim');
  // Scores
  const sb2=d.struct_bull||0,cb=d.confirm_bull||0,sbe=d.struct_bear||0,cbe=d.confirm_bear||0;
  const net=d.net_score!=null?d.net_score:(last.net||0);
  sv('sc-bull',`S:${sb2} C:${cb} = ${sb2+cb}`,sb2+cb>12?'good':'dim');
  sv('sc-bear',`S:${sbe} C:${cbe} = ${sbe+cbe}`,sbe+cbe>12?'bad':'dim');
  sv('sc-net',(net>0?'+':'')+net,net>0?'good':net<0?'bad':'dim');
  document.getElementById('sc-bull-n').textContent=sb2+cb;
  document.getElementById('sc-bear-n').textContent=sbe+cbe;
  const mx=Math.max(sb2+cb,sbe+cbe,20);
  const bb=document.getElementById('sc-bull-bar');if(bb)bb.style.width=Math.min(100,(sb2+cb)/mx*100)+'%';
  const brb=document.getElementById('sc-bear-bar');if(brb)brb.style.width=Math.min(100,(sbe+cbe)/mx*100)+'%';
  // Modules
  const mb=(d.active_module_bull||last.sig_mod||'')+' '+(d.active_module_bear||'');
  ['m1','\u2460','m2','\u2461','m3','\u2462','m4','\u2463','m5','\u2464'].reduce((acc,v,i,a)=>{if(i%2===0)acc.push([a[i],a[i+1]]);return acc;},[])
    .forEach(([id,ch])=>sv(id,mb.includes(ch)?'\u2713 ACTIVE':'\u2013','dim'.replace('dim',mb.includes(ch)?'good':'dim')));
  // Filters
  sv('f-chop',(d.regime||S.regime)==='CHOPPY'?'\u26d4 BLOCK':'\u2713 OK',(d.regime||S.regime)==='CHOPPY'?'bad':'good');
  const kzIn=d.in_kill_zone||(last.kz_ny||last.kz_ldn||last.kz_asia);
  sv('f-kz',kzIn?'\u2713 IN':'\u26d4 OUT',kzIn?'good':'bad');
  sv('f-cd',d.cooldown_bars>0?`\u23f3 ${d.cooldown_bars}b`:'\u2713 OK',d.cooldown_bars>0?'warn':'good');
  // Gold Context — prefer session_str from dash (populated from df column), fall back to header
  const sessName=d.session_str||S.session||'\u2014';
  sv('ctx-sess',sessName,'gold');
  // Update header badge too
  document.getElementById('sbadge').textContent=sessName;
  const bias=d.daily_bias||0;
  sv('ctx-bias',bias===1?'\u25b2 BULL':bias===-1?'\u25bc BEAR':'\u25cb NONE',bias===1?'good':bias===-1?'bad':'dim');
  const reg=d.regime||S.regime||'';
  sv('ctx-reg',reg||'\u2014',reg==='TRENDING'?'good':reg==='CHOPPY'?'bad':'warn');
  const vs=d.vol_state||'';
  sv('ctx-vol',vs||'\u2014',vs==='HIGH'?'warn':vs==='LOW'?'dim':'good');
  sv('ctx-round',d.near_round?'\u2022 '+(d.nearest_round?d.nearest_round.toFixed(0):''):'\u2014',d.near_round?'gold':'dim');
  // Structure
  const emaBull=d.ema_bull_stack,emaBear=d.ema_bear_stack;
  sv('st-ema',emaBull?'\u25b2 BULL':emaBear?'\u25bc BEAR':'\u25c6 MIX',emaBull?'good':emaBear?'bad':'warn');
  const adxStr=d.adx!=null?d.adx.toFixed(1)+(d.strong_trend?' \u2605':'')+(d.adx_rising?' \u2191':''):'\u2014';
  sv('st-adx',adxStr,(d.adx||0)>25?'good':'dim');
  const obB=d.in_bull_ob||last.ob_bull,obBe=d.in_bear_ob||last.ob_bear;
  sv('st-ob',obB?'\u25a0 BULL':obBe?'\u25a0 BEAR':'\u2014',obB?'good':obBe?'bad':'dim');
  const bos=last.bos_bull||last.bos_bear,choc=last.choch_bull||last.choch_bear;
  sv('st-bos',choc?'\u25cf CHoCH':bos?'\u25cf BOS':'\u2014',choc?'warn':bos?'good':'dim');
  // Momentum
  if(d.rsi!=null)sv('mo-rsi',d.rsi.toFixed(1)+(d.rsi<30?'★':d.rsi>70?'❄':''),d.rsi<30?'good':d.rsi>70?'bad':'dim');
  sv('mo-macd',d.macd_cross_bull?'\u25b2 CROSS':d.macd_cross_bear?'\u25bc CROSS':d.macd_bull?'\u25b2':d.macd_bull===false?'\u25bc':'\u2014',d.macd_bull?'good':d.macd_bull===false?'bad':'dim');
  if(d.stoch_k!=null){
    const sOB=d.stoch_overbought,sOS=d.stoch_oversold;
    sv('mo-stoch',d.stoch_k.toFixed(1)+'%'+(sOS?'★':sOB?'❄':''),sOS?'good':sOB?'bad':'dim');}
  if(d.rvol!=null)sv('mo-rvol',d.rvol.toFixed(1)+'x'+(d.vol_spike?'★':d.vol_dry?'□':''),d.rvol>1.8?'warn':d.vol_dry?'dim':'good');
  // MTF — show alignment + indicator value
  const htfBull=d.htf_bull,htfBear=d.htf_bear;
  sv('mtf-1h',htfBull!=null?(htfBull?'\u25b2 BULL':'\u25bc BEAR'):'\u2014 (no data)',
     htfBull?'good':htfBull===false?'bad':'dim');
  const macBull=d.macro_bull,macBear=d.macro_bear;
  sv('mtf-4h',macBull!=null?(macBull?'\u25b2 BULL':'\u25bc BEAR'):'\u2014 (no data)',
     macBull?'good':macBull===false?'bad':'dim');
  const ex=S.extra||{};
  sv('mtf-bars',
     (ex.htf_bars||0)>0?`${ex.htf_bars}×1H / ${ex.macro_bars||0}×4H`:'\u2014','dim');

  // ── News filter ────────────────────────────────────────────────────────
  const newsBlocked=ex.news_blocked,newsReason=ex.news_reason||'',nextNews=ex.next_news||'';
  const newsEl=document.getElementById('news-status');
  const newsRowEl=document.getElementById('news-reason-row');
  if(newsEl){newsEl.textContent=newsBlocked?'\u26d4 BLOCKED':'\u2713 CLEAR';
    newsEl.className='s-val '+(newsBlocked?'bad':'good');}
  if(newsRowEl){newsRowEl.style.display=newsBlocked?'flex':'none';
    const nr=document.getElementById('news-reason');if(nr)nr.textContent=newsReason;}
  sv('news-next',nextNews||'\u2014',nextNews?'warn':'dim');

  // ── P&L tracker ────────────────────────────────────────────────────────
  const ss=ex.sig_stats||{};
  if(ss.total>0){
    sv('pnl-wr',`${ss.total} / ${ss.win_rate}%`,ss.win_rate>=50?'good':'bad');
    const totR=ss.total_rr||0;
    sv('pnl-total',(totR>=0?'+':'')+totR.toFixed(2)+'R',totR>=0?'good':'bad');
    sv('pnl-avg',(ss.avg_rr>=0?'+':'')+((ss.avg_rr)||0).toFixed(3)+'R',ss.avg_rr>=0?'good':'bad');
  }
  // Draw equity sparkline
  const eq=ex.equity_curve||[];
  if(eq.length>1){
    const spark=document.getElementById('eq-spark');
    if(spark){
      const sc=spark.getContext('2d'),sw=spark.clientWidth||270,sh=32;
      spark.width=sw*2;spark.height=sh*2;sc.setTransform(2,0,0,2,0,0);
      sc.clearRect(0,0,sw,sh);
      const mn=Math.min(...eq),mx2=Math.max(...eq),rng=mx2-mn||1;
      const toSY=v=>sh-4-((v-mn)/rng)*(sh-8);
      sc.strokeStyle=eq[eq.length-1]>=0?'#00E5A0':'#FF4560';
      sc.lineWidth=1.2;sc.lineJoin='round';
      sc.beginPath();
      eq.forEach((v,i)=>{const x=i/(eq.length-1)*(sw-2)+1;const y=toSY(v);i===0?sc.moveTo(x,y):sc.lineTo(x,y);});
      sc.stroke();
      // Zero line
      const zy=toSY(0);
      if(zy>2&&zy<sh-2){sc.strokeStyle='rgba(255,255,255,.15)';sc.lineWidth=0.5;sc.setLineDash([2,3]);
        sc.beginPath();sc.moveTo(1,zy);sc.lineTo(sw-1,zy);sc.stroke();sc.setLineDash([]);}}}

  // ── Feed health ────────────────────────────────────────────────────────
  const feedSt=ex.feed_status||'OK',feedAge=ex.feed_age_s||0;
  sv('feed-status',feedSt,feedSt==='OK'?'good':feedSt.includes('STALE')||feedSt==='DISCONNECTED'?'bad':'warn');
  sv('feed-age',feedAge>0?`${feedAge.toFixed(0)}s ago`:'\u2014',feedAge>15?'bad':feedAge>5?'warn':'good');
}
function rsz(){const w=canvas.parentElement.clientWidth,h=canvas.parentElement.clientHeight,dpr=window.devicePixelRatio||1;
  canvas.width=w*dpr;canvas.height=h*dpr;canvas.style.width=w+'px';canvas.style.height=h+'px';
  ctx.setTransform(dpr,0,0,dpr,0,0);return{W:w,H:h};}
function pm(vis,H){const cH=H*(1-VF)-PT;let hi=-Infinity,lo=Infinity;
  for(const c of vis){if(c.h>hi)hi=c.h;if(c.l<lo)lo=c.l;}
  for(const v of[S.trade.sl,S.trade.tp1,S.trade.tp2,S.trade.entry,S.bid,S.ask]){if(v){if(v>hi)hi=v;if(v<lo)lo=v;}}
  const r0=(hi-lo)||S.atr*5||10,mid=(hi+lo)/2;
  for(const v of Object.values(S.levels)){if(v&&Math.abs(v-mid)<=r0*3){if(v>hi)hi=v;if(v<lo)lo=v;}}
  const pad=Math.max(S.atr*1.5,(hi-lo)*0.04,2);hi+=pad;lo-=pad;const sp=hi-lo||1;
  return{hi,lo,sp,cH,toY:p=>PT+(1-(p-lo)/sp)*cH};}
let dOff=0;
function draw(){
  if(!S.candles.length)return;const{W,H}=rsz();
  const all=[...S.candles,...(S.forming?[S.forming]:[])];
  const total=all.length,n=Math.min(V.n,total);
  const end=Math.max(n,total-V.offset),start=Math.max(0,end-n);
  const vis=all.slice(start,end);if(!vis.length)return;
  const p=pm(vis,H);const{cH}=p;
  const vH=H*VF,vTop=cH+PT+1,cW=W-PL-PR,bW=cW/n,bw=Math.max(1.5,bW*0.64);
  const xOf=i=>PL+(i+0.5)*bW;
  ctx.fillStyle=C.bg;ctx.fillRect(0,0,W,H);
  // Kill zone BGs
  for(let i=0;i<vis.length;i++){const c=vis[i];let zc=null;
    if(c.kz_ny)zc='rgba(76,175,80,.045)';else if(c.kz_ldn)zc='rgba(33,150,243,.045)';else if(c.kz_asia)zc='rgba(156,39,176,.038)';
    if(zc){ctx.fillStyle=zc;ctx.fillRect(xOf(i)-bW/2,PT,bW,cH);}}
  ctx.fillStyle=C.bg2;ctx.fillRect(W-PR,0,PR,H);
  ctx.strokeStyle=C.ax;ctx.lineWidth=0.5;ctx.beginPath();ctx.moveTo(W-PR,0);ctx.lineTo(W-PR,H);ctx.stroke();
  // Grid
  const sp=p.hi-p.lo,raw=sp/Math.max(1,cH/50);
  const mag=Math.pow(10,Math.floor(Math.log10(raw+1e-9)));
  const step=Math.round(raw/mag)*mag||1;let t0=Math.ceil(p.lo/step)*step;
  ctx.font='9px "JetBrains Mono"';ctx.textAlign='right';
  while(t0<=p.hi){const y=p.toY(t0);ctx.strokeStyle=C.grid;ctx.lineWidth=0.5;
    ctx.beginPath();ctx.moveTo(PL,y);ctx.lineTo(W-PR,y);ctx.stroke();
    ctx.fillStyle=C.gTxt;ctx.fillText(t0.toFixed(1),W-PR-3,y+3);t0+=step;}
  // Bollinger Bands
  {let buP=[],blP=[],ok=false;
  for(let i=0;i<vis.length;i++){const c=vis[i];if(!c.bbu||isNaN(c.bbu)){ok=false;continue;}
    if(!ok){buP=[[xOf(i),p.toY(c.bbu)]];blP=[[xOf(i),p.toY(c.bbl||c.bbu)]];ok=true;}
    else{buP.push([xOf(i),p.toY(c.bbu)]);blP.push([xOf(i),p.toY(c.bbl||c.bbu)]);}}
  if(buP.length>1){ctx.save();ctx.globalAlpha=0.05;ctx.fillStyle='#9E9E9E';
    ctx.beginPath();ctx.moveTo(buP[0][0],buP[0][1]);for(const[x,y]of buP)ctx.lineTo(x,y);
    for(let i=blP.length-1;i>=0;i--)ctx.lineTo(blP[i][0],blP[i][1]);ctx.closePath();ctx.fill();
    ctx.globalAlpha=0.22;ctx.lineWidth=0.6;ctx.setLineDash([3,3]);
    ctx.strokeStyle='#EF5350';ctx.beginPath();ctx.moveTo(buP[0][0],buP[0][1]);for(const[x,y]of buP)ctx.lineTo(x,y);ctx.stroke();
    ctx.strokeStyle='#4CAF50';ctx.beginPath();ctx.moveTo(blP[0][0],blP[0][1]);for(const[x,y]of blP)ctx.lineTo(x,y);ctx.stroke();
    ctx.setLineDash([]);ctx.restore();}}
  // OB zones
  for(let i=0;i<vis.length;i++){const c=vis[i];if(!c.ob_bull&&!c.ob_bear)continue;
    const col=c.ob_bull?'rgba(76,175,80,.1)':'rgba(244,67,54,.1)';
    const bcol=c.ob_bull?'rgba(76,175,80,.28)':'rgba(244,67,54,.28)';
    const x1=xOf(i)-bW/2,yT=p.toY(c.h),yB=p.toY(c.l);
    ctx.fillStyle=col;ctx.fillRect(x1,yT,bW,yB-yT);
    ctx.strokeStyle=bcol;ctx.lineWidth=0.4;ctx.strokeRect(x1,yT,bW,yB-yT);}
  // Key levels
  for(const[k,col,lbl,dash]of[['weekly_open',C.wo,'WO',[4,4]],['prev_day_low',C.pdl,'PDL',[5,3]],['prev_day_high',C.pdh,'PDH',[5,3]],['daily_open',C.ldo,'DO',[7,3]]]){
    const v=S.levels[k];if(!v||v<p.lo||v>p.hi)continue;const y=p.toY(v);
    ctx.save();ctx.strokeStyle=col;ctx.lineWidth=0.8;ctx.globalAlpha=0.6;ctx.setLineDash(dash);
    ctx.beginPath();ctx.moveTo(PL,y);ctx.lineTo(W-PR,y);ctx.stroke();ctx.setLineDash([]);ctx.globalAlpha=1;
    ctx.fillStyle=col;ctx.font='9px "JetBrains Mono"';ctx.textAlign='left';ctx.fillText(lbl,W-PR+3,y+3.5);ctx.restore();}
  // Trade levels
  for(const[k,col,lbl]of[['entry',C.entry,'ENTRY'],['sl',C.sl,'SL'],['tp1',C.tp1,'TP1'],['tp2',C.tp2,'TP2']]){
    const v=S.trade[k];if(!v||v<p.lo||v>p.hi)continue;const y=p.toY(v);
    ctx.save();ctx.strokeStyle=col;ctx.lineWidth=1;ctx.setLineDash([4,3]);
    ctx.beginPath();ctx.moveTo(PL,y);ctx.lineTo(W-PR,y);ctx.stroke();ctx.setLineDash([]);
    ctx.fillStyle=col;ctx.font='bold 9px "JetBrains Mono"';ctx.textAlign='left';ctx.fillText(lbl,W-PR+3,y+3.5);ctx.restore();}
  // EMAs
  for(const[k,col,lw]of[['ema50',C.e50,1.3],['ema21',C.e21,1.2],['ema9',C.e9,1.0],['vwap',C.vwap,1.0]]){
    ctx.save();ctx.strokeStyle=col;ctx.lineWidth=lw;ctx.globalAlpha=0.85;ctx.lineJoin='round';ctx.lineCap='round';
    ctx.beginPath();let st=false;
    for(let i=0;i<vis.length;i++){const v=vis[i][k];if(!v||isNaN(v)){st=false;continue;}
      const x=xOf(i),y=p.toY(v);if(!st){ctx.moveTo(x,y);st=true;}else ctx.lineTo(x,y);}
    ctx.stroke();ctx.restore();}
  // Volume
  const mV=Math.max(...vis.map(c=>c.v||0))||1,aV=vis.reduce((s,c)=>s+(c.v||0),0)/vis.length;
  for(let i=0;i<vis.length;i++){const c=vis[i],v=c.v||0;if(!v)continue;
    const r=v/mV,vh=r*(vH-2),x=xOf(i),spike=v>aV*1.8;
    const col=spike?C.vspike:(c.c>=c.o?C.vbull:C.vbear);
    const g=ctx.createLinearGradient(x,vTop,x,vTop+vh);g.addColorStop(0,col);g.addColorStop(1,'rgba(0,0,0,0)');
    ctx.fillStyle=g;ctx.fillRect(x-bw/2,vTop,bw,vh);}
  ctx.strokeStyle=C.ax;ctx.lineWidth=0.4;ctx.beginPath();ctx.moveTo(PL,vTop);ctx.lineTo(W-PR,vTop);ctx.stroke();
  // Candles
  for(let i=0;i<vis.length;i++){const c=vis[i];
    const isF=(S.forming&&i===vis.length-1&&c===S.forming),bull=c.c>=c.o,x=xOf(i);
    const yH=p.toY(c.h),yL=p.toY(c.l),yO=p.toY(c.o),yC=p.toY(c.c);
    const yT=Math.min(yO,yC),yB=Math.max(yO,yC),bh=Math.max(1.2,yB-yT);
    const fr=(c.h-c.l)||0.001,bs=Math.abs(c.c-c.o),doji=bs<fr*0.05,strong=(bs/(S.atr||fr))>0.45;
    ctx.save();
    ctx.strokeStyle=isF?(bull?'rgba(0,200,112,.4)':'rgba(200,40,60,.4)'):(bull?C.bull:C.bear);
    ctx.lineWidth=Math.max(0.7,bW*0.07);ctx.beginPath();ctx.moveTo(x,yH);ctx.lineTo(x,yL);ctx.stroke();
    if(doji){ctx.strokeStyle=C.doji;ctx.lineWidth=1.1;ctx.beginPath();ctx.moveTo(x-bw/2,yC);ctx.lineTo(x+bw/2,yC);ctx.stroke();}
    else if(isF){ctx.fillStyle=bull?C.fBull:C.fBear;ctx.fillRect(x-bw/2,yT,bw,bh);
      ctx.strokeStyle=bull?C.bullS:C.bearS;ctx.lineWidth=0.8;ctx.strokeRect(x-bw/2,yT,bw,bh);}
    else{const g=ctx.createLinearGradient(x,yT,x,yB);
      if(bull){g.addColorStop(0,strong?C.bullS:C.bull);g.addColorStop(1,strong?C.bull:C.bullD);}
      else{g.addColorStop(0,strong?C.bearS:C.bear);g.addColorStop(1,strong?C.bear:C.bearD);}
      ctx.fillStyle=g;
      if(strong&&bW>3.5){ctx.shadowColor=bull?'rgba(0,230,160,.28)':'rgba(255,50,80,.28)';ctx.shadowBlur=6;}
      ctx.fillRect(x-bw/2,yT,bw,bh);ctx.shadowBlur=0;}
    ctx.restore();
    if(c.sh&&bW>2){ctx.fillStyle='rgba(255,87,34,.5)';ctx.beginPath();ctx.arc(x,yH-7,2.5,0,Math.PI*2);ctx.fill();}
    if(c.sl2&&bW>2){ctx.fillStyle='rgba(0,188,212,.5)';ctx.beginPath();ctx.arc(x,yL+7,2.5,0,Math.PI*2);ctx.fill();}
    if(c.bos_bull){ctx.fillStyle=C.bos;ctx.font='bold 8px "JetBrains Mono"';ctx.textAlign='center';ctx.fillText('B',x,yH-13);}
    if(c.bos_bear){ctx.fillStyle=C.sl;ctx.font='bold 8px "JetBrains Mono"';ctx.textAlign='center';ctx.fillText('B',x,yL+17);}
    if(c.choch_bull||c.choch_bear){ctx.fillStyle=C.choch;ctx.font='bold 8px "JetBrains Mono"';ctx.textAlign='center';ctx.fillText('C',x,c.choch_bull?yH-13:yL+17);}
    if(c.long_sig)drawTri(x,yL-14,true,C.ls);
    if(c.short_sig)drawTri(x,yH+14,false,C.ss);
    if((c.long_sig||c.short_sig)&&c.sig_sl>0){
      const ys=p.toY(c.sig_sl),yt1=p.toY(c.sig_tp1),yt2=c.sig_tp2?p.toY(c.sig_tp2):null;
      const rx=Math.min(xOf(i)+bW*10,W-PR-2);
      ctx.save();ctx.lineWidth=0.8;ctx.setLineDash([3,2]);
      if(ys>=PT&&ys<=cH+PT){ctx.strokeStyle=C.sl;ctx.beginPath();ctx.moveTo(x,ys);ctx.lineTo(rx,ys);ctx.stroke();}
      if(yt1>=PT&&yt1<=cH+PT){ctx.strokeStyle=C.tp1;ctx.beginPath();ctx.moveTo(x,yt1);ctx.lineTo(rx,yt1);ctx.stroke();}
      if(yt2&&yt2>=PT&&yt2<=cH+PT){ctx.strokeStyle=C.tp2;ctx.setLineDash([2,3]);ctx.beginPath();ctx.moveTo(x,yt2);ctx.lineTo(rx,yt2);ctx.stroke();}
      ctx.setLineDash([]);ctx.restore();}
    if((c.long_sig||c.short_sig)&&c.sig_qual&&bW>4){
      const q=c.sig_qual.replace(/[^A-Za-z0-9+ -]/g,'').trim()||'SIGNAL';
      const m=(c.sig_mod||'').trim().slice(0,16);
      const isL=c.long_sig;
      // Color by quality tier
      const isSniper=q.includes('A+');
      const isStrong=q.includes('A STRONG');
      const bgc=isSniper?(isL?'rgba(0,100,60,.95)':'rgba(140,0,20,.95)'):
                isStrong?(isL?'rgba(0,80,45,.92)':'rgba(120,10,10,.92)'):
                (isL?'rgba(27,94,32,.88)':'rgba(183,28,28,.88)');
      const borderC=isSniper?'#FFD166':isStrong?(isL?'#00E5A0':'#FF4560'):'rgba(255,255,255,.2)';
      const yLbl=isL?yL-40:yH+18;
      ctx.save();ctx.font='bold 8px "JetBrains Mono"';
      const tw=Math.max(ctx.measureText(q).width,m?ctx.measureText(m).width:0)+12;
      const lh=m?26:16;
      ctx.fillStyle=bgc;rrect(x-tw/2,yLbl,tw,lh,3);ctx.fill();
      ctx.strokeStyle=borderC;ctx.lineWidth=0.8;rrect(x-tw/2,yLbl,tw,lh,3);ctx.stroke();
      ctx.fillStyle=isSniper?'#FFD166':'#FFF';ctx.textAlign='center';
      ctx.fillText(q,x,yLbl+10);
      if(m){ctx.fillStyle='rgba(199,125,255,.85)';ctx.font='7px "JetBrains Mono"';ctx.fillText(m,x,yLbl+22);}
      ctx.restore();}}
  // Bid
  if(S.bid&&S.bid>=p.lo&&S.bid<=p.hi){const y=p.toY(S.bid);
    ctx.save();ctx.strokeStyle=C.ls;ctx.lineWidth=0.5;ctx.globalAlpha=0.28;ctx.setLineDash([2,5]);
    ctx.beginPath();ctx.moveTo(PL,y);ctx.lineTo(W-PR,y);ctx.stroke();ctx.setLineDash([]);ctx.restore();}
  // Current price
  const curP=S.forming?S.forming.c:(S.candles.length?S.candles[S.candles.length-1].c:null);
  if(curP&&curP>=p.lo&&curP<=p.hi){const y=p.toY(curP);dOff=(dOff+0.15)%8;
    ctx.save();ctx.strokeStyle=C.cur;ctx.lineWidth=0.8;ctx.setLineDash([4,4]);ctx.lineDashOffset=-dOff;
    ctx.globalAlpha=0.7;ctx.beginPath();ctx.moveTo(PL,y);ctx.lineTo(W-PR,y);ctx.stroke();
    ctx.setLineDash([]);ctx.globalAlpha=1;
    const tH=16,tX=W-PR+1,g=ctx.createLinearGradient(tX,0,tX+PR,0);
    g.addColorStop(0,'#C8980A');g.addColorStop(1,'#FFD166');ctx.fillStyle=g;
    ctx.beginPath();ctx.moveTo(tX,y-tH/2);ctx.lineTo(tX+PR-2,y-tH/2);ctx.lineTo(tX+PR-2,y+tH/2);ctx.lineTo(tX,y+tH/2);ctx.closePath();ctx.fill();
    ctx.fillStyle='#050A12';ctx.font='bold 9px "JetBrains Mono"';ctx.textAlign='center';
    ctx.fillText(curP.toFixed(2),tX+(PR-2)/2,y+3.5);ctx.restore();}
  // Time axis
  const tSt=Math.max(1,Math.floor(vis.length/10));
  ctx.fillStyle=C.gTxt;ctx.font='9px "JetBrains Mono"';ctx.textAlign='center';
  for(let i=0;i<vis.length;i+=tSt){const c=vis[i];if(!c.t)continue;
    const d2=new Date(c.t*1000),lbl=d2.getUTCHours().toString().padStart(2,'0')+':'+d2.getUTCMinutes().toString().padStart(2,'0');
    if(c.kz_ny||c.kz_ldn||c.kz_asia){ctx.strokeStyle=c.kz_ny?'rgba(76,175,80,.35)':c.kz_ldn?'rgba(33,150,243,.35)':'rgba(156,39,176,.35)';
      ctx.lineWidth=0.7;ctx.beginPath();ctx.moveTo(xOf(i),cH+PT);ctx.lineTo(xOf(i),cH+PT+4);ctx.stroke();}
    ctx.fillText(lbl,xOf(i),cH+PT+vH+11);}
  // Crosshair
  if(V.mx>=PL&&V.mx<=W-PR&&V.my>=PT&&V.my<=cH+PT){
    ctx.save();ctx.strokeStyle='rgba(140,180,255,.18)';ctx.lineWidth=0.6;ctx.setLineDash([3,3]);
    ctx.beginPath();ctx.moveTo(V.mx,PT);ctx.lineTo(V.mx,cH+PT);ctx.moveTo(PL,V.my);ctx.lineTo(W-PR,V.my);ctx.stroke();
    ctx.setLineDash([]);const pr2=p.hi-(V.my-PT)/cH*p.sp;
    ctx.fillStyle='rgba(140,180,255,.65)';ctx.font='9px "JetBrains Mono"';ctx.textAlign='left';ctx.fillText(pr2.toFixed(2),W-PR+3,V.my+3.5);
    const idx=Math.floor((V.mx-PL)/bW);if(idx>=0&&idx<vis.length)showTip(V.mx,V.my,vis[idx]);
    ctx.restore();}else tip.style.display='none';
}
function drawTri(x,y,up,col){const s=5;ctx.save();ctx.fillStyle=col;ctx.shadowColor=col;ctx.shadowBlur=7;
  ctx.beginPath();if(up){ctx.moveTo(x,y-s);ctx.lineTo(x+s,y+s*.6);ctx.lineTo(x-s,y+s*.6);}
  else{ctx.moveTo(x,y+s);ctx.lineTo(x+s,y-s*.6);ctx.lineTo(x-s,y-s*.6);}ctx.closePath();ctx.fill();ctx.restore();}
function rrect(x,y,w,h,r){ctx.beginPath();ctx.moveTo(x+r,y);ctx.lineTo(x+w-r,y);
  ctx.quadraticCurveTo(x+w,y,x+w,y+r);ctx.lineTo(x+w,y+h-r);ctx.quadraticCurveTo(x+w,y+h,x+w-r,y+h);
  ctx.lineTo(x+r,y+h);ctx.quadraticCurveTo(x,y+h,x,y+h-r);ctx.lineTo(x,y+r);ctx.quadraticCurveTo(x,y,x+r,y);ctx.closePath();}
function showTip(x,y,c){const bull=c.c>=c.o,col=bull?'#00E5A0':'#FF4560';
  tip.style.display='block';tip.style.left=(x+14)+'px';tip.style.top=Math.max(8,y-90)+'px';
  const sess=c.kz_ny?'★ NY OVL':c.kz_ldn?'★ LDN':c.kz_asia?'★ ASIA':'';
  const obStr=c.ob_bull?'\u25a0 Bull OB ':c.ob_bear?'\u25a0 Bear OB ':'';
  const sigStr=(c.long_sig||c.short_sig)?`<br><span style="color:${c.long_sig?'#00E5A0':'#FF4560'};font-weight:700">${c.long_sig?'BUY':'SELL'}</span>`+(c.sig_qual?` <span style="color:#aaa">${c.sig_qual}</span>`:''):'';
  tip.innerHTML=`<span style="color:#7A92B0">O</span><span style="color:${col}"> ${c.o.toFixed(2)}</span>  `+
    `<span style="color:#7A92B0">H</span><span style="color:${col}"> ${c.h.toFixed(2)}</span>  `+
    `<span style="color:#7A92B0">L</span><span style="color:${col}"> ${c.l.toFixed(2)}</span>  `+
    `<span style="color:#7A92B0">C</span><span style="color:${col}"> ${c.c.toFixed(2)}</span><br>`+
    `<span style="color:#7A92B0">Vol</span> ${(c.v||0).toLocaleString()}`+
    (sess?`<br><span style="color:#888;font-size:8px">${sess}</span>`:'')+
    (obStr?`<br><span style="color:${c.ob_bull?'#4CAF50':'#F44336'};font-size:8px">${obStr}</span>`:'')+sigStr;}
window.addEventListener('resize',()=>requestAnimationFrame(draw));
canvas.addEventListener('mousemove',e=>{const r=canvas.getBoundingClientRect();V.mx=e.clientX-r.left;V.my=e.clientY-r.top;requestAnimationFrame(draw);});
canvas.addEventListener('mouseleave',()=>{V.mx=-1;V.my=-1;tip.style.display='none';requestAnimationFrame(draw);});
canvas.addEventListener('wheel',e=>{e.preventDefault();V.n=Math.max(15,Math.min(300,V.n+Math.sign(e.deltaY)*Math.ceil(V.n*0.07)));requestAnimationFrame(draw);},{passive:false});
canvas.addEventListener('mousedown',e=>{V.drag=true;V.dragX=e.clientX;});
window.addEventListener('mouseup',()=>{V.drag=false;});
window.addEventListener('mousemove',e=>{if(!V.drag)return;const dx=e.clientX-V.dragX;V.dragX=e.clientX;
  const total=S.candles.length+(S.forming?1:0),bw2=(canvas.parentElement.clientWidth-PL-PR)/V.n;
  V.offset=Math.max(0,Math.min(total-V.n,V.offset-Math.round(dx/bw2)));requestAnimationFrame(draw);});
function animLoop(){if(S.candles.length)requestAnimationFrame(draw);setTimeout(animLoop,100);}
connect();animLoop();
</script></body></html>"""



# ═══════════════════════════════════════════════════════════════════════════════
#  BACKGROUND SERVER
# ═══════════════════════════════════════════════════════════════════════════════

def _find_free_port(start: int) -> int:
    import socket
    for p in range(start, start + 30):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


async def _ws_handler(websocket):
    _clients.add(websocket)
    try:
        if _latest_payload:
            await websocket.send(json.dumps(_latest_payload))
        async for _ in websocket:
            pass
    except Exception:
        pass
    finally:
        _clients.discard(websocket)


async def _broadcast(payload: dict):
    if not _clients:
        return
    msg = json.dumps(payload)
    dead: set = set()
    for ws in list(_clients):
        try:
            await ws.send(msg)
        except Exception:
            dead.add(ws)
    _clients.difference_update(dead)


def _run_bg_loop():
    global _bg_loop, HTTP_PORT, WS_PORT
    try:
        import websockets
    except ImportError:
        log.error("chart_web: websockets not installed — run: pip install websockets")
        return

    import http.server, socketserver

    _bg_loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_bg_loop)
    HTTP_PORT = _find_free_port(8765)
    WS_PORT   = _find_free_port(HTTP_PORT + 1)

    # Sanitise: strip any surrogate code points that crept in as \uD8xx\uDCxx
    # (can happen when Python writes emoji as surrogate pairs on some platforms)
    _tmpl_clean = _HTML_TMPL.replace("__WS_PORT__", str(WS_PORT))
    _tmpl_clean = _tmpl_clean.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="replace")
    html_bytes  = _tmpl_clean.encode("utf-8", errors="replace")

    class _H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                self.wfile.write(html_bytes)
            else:
                self.send_error(404)

    class _S(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    httpd = _S(("127.0.0.1", HTTP_PORT), _H)

    async def _main():
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, httpd.serve_forever)
        async with websockets.serve(_ws_handler, "127.0.0.1", WS_PORT):
            log.info("Gold Elite Web Chart → http://127.0.0.1:%d", HTTP_PORT)
            await asyncio.Future()

    _bg_loop.run_until_complete(_main())


def _ensure_server():
    global _server_started, _browser_opened
    if _server_started:
        return
    _server_started = True
    threading.Thread(target=_run_bg_loop, name="chart-web", daemon=True).start()
    time.sleep(0.65)
    if not _browser_opened:
        _browser_opened = True
        try:
            webbrowser.open(f"http://127.0.0.1:{HTTP_PORT}")
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
#  DATA PUSH
# ═══════════════════════════════════════════════════════════════════════════════

def _fv(x) -> float:
    try:
        v = float(x)
        return 0.0 if math.isnan(v) else v
    except Exception:
        return 0.0


def _bv(x) -> bool:
    try:
        return bool(x)
    except Exception:
        return False


def push_chart_data(
    df:            pd.DataFrame,
    forming_bar:   dict|None  = None,
    bid:           float|None = None,
    ask:           float|None = None,
    daily_levels:  dict|None  = None,
    trade:         dict|None  = None,
    atr:           float      = 0.0,
    regime:        str        = "TRANSITION",
    session:       str        = "—",
    extra:         dict|None  = None,
) -> None:
    """
    Serialise state and push to browser.
    Non-blocking: run_coroutine_threadsafe returns immediately.
    Rate-limited to MAX_PUSH_HZ to avoid browser frame-rate issues.
    extra: dict with equity_curve, sig_stats, news_*, feed_status, etc.
    """
    global _latest_payload, _last_push_ts

    _ensure_server()
    if df is None or df.empty or len(df) < 2:
        return

    now = time.monotonic()
    if now - _last_push_ts < 1.0 / MAX_PUSH_HZ:
        return
    _last_push_ts = now

    tail = df.tail(MAX_BARS_WS)
    candles = []
    for ts, row in tail.iterrows():
        t_epoch = int(ts.timestamp()) if hasattr(ts, "timestamp") else 0
        is_long  = _bv(row.get("long_signal",  False))
        is_short = _bv(row.get("short_signal", False))
        candles.append({
            "t":          t_epoch,
            "o":          _fv(row.get("open")),
            "h":          _fv(row.get("high")),
            "l":          _fv(row.get("low")),
            "c":          _fv(row.get("close")),
            "v":          _fv(row.get("volume",    0)),
            "bv":         _fv(row.get("buy_vol",   0)),
            "sv":         _fv(row.get("sell_vol",  0)),
            # EMAs
            "ema9":       _fv(row.get("ema_fast",  float("nan"))),
            "ema21":      _fv(row.get("ema_mid",   float("nan"))),
            "ema50":      _fv(row.get("ema_slow",  float("nan"))),
            "vwap":       _fv(row.get("vwap",      float("nan"))),
            # Bollinger Bands
            "bbu":        _fv(row.get("bb_upper",  float("nan"))),
            "bbl":        _fv(row.get("bb_lower",  float("nan"))),
            # Structure
            "bos_bull":   _bv(row.get("bos_bull",  False)),
            "bos_bear":   _bv(row.get("bos_bear",  False)),
            "choch_bull": _bv(row.get("choch_bull",False)),
            "choch_bear": _bv(row.get("choch_bear",False)),
            "sh":         _bv(row.get("is_swing_high", False)),
            "sl2":        _bv(row.get("is_swing_low",  False)),
            # Order Blocks
            "ob_bull":    _bv(row.get("in_bull_ob", False)),
            "ob_bear":    _bv(row.get("in_bear_ob", False)),
            # Session zone
            "kz_ny":      _bv(row.get("kz_ny_overlap",  False)),
            "kz_ldn":     _bv(row.get("kz_london_open",  False)),
            "kz_asia":    _bv(row.get("kz_asian_sweep",  False)),
            # Signals
            "long_sig":   is_long,
            "short_sig":  is_short,
            "sig_qual":   str(row.get("quality_long",  "") if is_long else row.get("quality_short", "")),
            "sig_mod":    str(row.get("active_module_bull", "") if is_long else row.get("active_module_bear", "")),
            "sig_sl":     _fv(row.get("sl_long",  0) if is_long else row.get("sl_short", 0)),
            "sig_tp1":    _fv(row.get("tp1_long", 0) if is_long else row.get("tp1_short", 0)),
            "sig_tp2":    _fv(row.get("tp2_long", 0) if is_long else row.get("tp2_short", 0)),
            "net":        int(row.get("net_score", 0)) if "net_score" in row.index else 0,
        })

    fb = None
    if forming_bar and forming_bar.get("close"):
        lc = float(df["close"].iloc[-1])
        fb = {
            "t": 0,
            "o": _fv(forming_bar.get("open",  lc)),
            "h": _fv(forming_bar.get("high",  lc)),
            "l": _fv(forming_bar.get("low",   lc)),
            "c": _fv(forming_bar.get("close", lc)),
            "v": _fv(forming_bar.get("volume", 0)),
            "ema9":  candles[-1]["ema9"]  if candles else 0,
            "ema21": candles[-1]["ema21"] if candles else 0,
            "ema50": candles[-1]["ema50"] if candles else 0,
            "vwap":  candles[-1]["vwap"]  if candles else 0,
        }

    dl = daily_levels or {}

    # ── Dashboard data for sidebar (from last row of df) ─────────────────────
    def _col(name, default=None):
        if name in df.columns:
            v = df[name].iloc[-1]
            try:
                f = float(v)
                return None if math.isnan(f) else f
            except Exception:
                return v if v is not None else default
        return default

    dash = {
        # Gates
        "gate1_bull":   _bv(_col("gate1_bull",  False)),
        "gate1_bear":   _bv(_col("gate1_bear",  False)),
        "gate2_bull":   _bv(_col("gate2_bull",  False)),
        "gate2_bear":   _bv(_col("gate2_bear",  False)),
        # Scores
        "struct_bull":  int(_col("struct_bull_score",  0) or 0),
        "struct_bear":  int(_col("struct_bear_score",  0) or 0),
        "confirm_bull": int(_col("final_bull_score",   0) or 0),
        "confirm_bear": int(_col("final_bear_score",   0) or 0),
        "net_score":    int(_col("net_score",          0) or 0),
        # Modules
        "active_module_bull": str(_col("active_module_bull", "") or ""),
        "active_module_bear": str(_col("active_module_bear", "") or ""),
        # Context — read session from df column (populated by session_intel) or fall back to param
        "session_str":  str(_col("session_str",  session) or session),
        "daily_bias":   int(_col("daily_bias", 0) or 0),
        "near_round":   _bv(_col("near_round_number", False)),
        "nearest_round":_fv(_col("nearest_round", 0) or 0),
        "vol_state":    str(_col("vol_state", "") or ""),
        "ema_bull_stack": _bv(_col("ema_bull_stack", False)),
        "ema_bear_stack": _bv(_col("ema_bear_stack", False)),
        "adx":          _col("adx"),
        "adx_rising":   _bv(_col("adx_rising", False)),
        "strong_trend": _bv(_col("strong_trend", False)),
        "in_bull_ob":   _bv(_col("in_bull_ob", False)),
        "in_bear_ob":   _bv(_col("in_bear_ob", False)),
        "regime":       str(regime),
        "in_kill_zone": _bv(_col("in_kill_zone", False)),
        # Momentum
        "rsi":          _col("rsi"),
        "macd_bull":    _bv(_col("macd_bull",       False)),
        "macd_cross_bull": _bv(_col("macd_cross_bull", False)),
        "macd_cross_bear": _bv(_col("macd_cross_bear", False)),
        "stoch_k":      _col("stoch_k"),
        "stoch_oversold":  _bv(_col("stoch_oversold",  False)),
        "stoch_overbought": _bv(_col("stoch_overbought", False)),
        "rvol":         _col("rvol"),
        "vol_spike":    _bv(_col("vol_spike", False)),
        "vol_dry":      _bv(_col("vol_dry",   False)),
        "mfi":          _col("mfi"),
        "cooldown_bars": int(_col("cooldown_remaining", 0) or 0),
        # MTF — these may be None if HTF not yet populated
        "htf_bull":     (_bv(_col("htf_bull",         False))
                         if "htf_bull" in df.columns else None),
        "htf_bear":     (_bv(_col("htf_bear",         False))
                         if "htf_bear" in df.columns else None),
        "macro_bull":   (_bv(_col("macro_trend_bull", False))
                         if "macro_trend_bull" in df.columns else None),
        "macro_bear":   (_bv(_col("macro_trend_bear", False))
                         if "macro_trend_bear" in df.columns else None),
    }

    payload = {
        "candles": candles,
        "forming": fb,
        "levels":  {
            "daily_open":    _fv(dl.get("daily_open",    0)) or None,
            "prev_day_high": _fv(dl.get("prev_day_high", 0)) or None,
            "prev_day_low":  _fv(dl.get("prev_day_low",  0)) or None,
            "weekly_open":   _fv(dl.get("weekly_open",   0)) or None,
        },
        "trade":   trade or {},
        "bid":     bid,
        "ask":     ask,
        "atr":     atr,
        "regime":  regime,
        "session": session,
        "dash":    dash,
        "extra":   extra or {},
    }
    _latest_payload = payload

    if _bg_loop is not None and _bg_loop.is_running():
        asyncio.run_coroutine_threadsafe(_broadcast(payload), _bg_loop)


# ═══════════════════════════════════════════════════════════════════════════════
#  DROP-IN render_chart()  (identical signature to ui/chart.py)
# ═══════════════════════════════════════════════════════════════════════════════

def render_chart(
    df:             pd.DataFrame,
    n_bars:         int        = 70,
    sl:             float|None = None,
    tp1:            float|None = None,
    tp2:            float|None = None,
    entry:          float|None = None,
    direction:      str|None   = None,
    width:          int|None   = None,
    height:         int|None   = None,
    forming_bar:    dict|None  = None,
    bid:            float|None = None,
    ask:            float|None = None,
    daily_levels:   dict|None  = None,
    volume_profile: Any        = None,
) -> Panel:
    """
    Drop-in replacement for ui/chart.render_chart().
    Pushes data to browser; returns a compact sparkline Rich Panel.
    """
    atr_val = 0.0
    if df is not None and not df.empty and "atr" in df.columns:
        try:
            v = float(df["atr"].iloc[-1])
            if not math.isnan(v):
                atr_val = v
        except Exception:
            pass

    if df is not None and not df.empty:
        push_chart_data(
            df=df, forming_bar=forming_bar, bid=bid, ask=ask,
            daily_levels=daily_levels,
            trade={"sl": sl, "tp1": tp1, "tp2": tp2,
                   "entry": entry, "direction": direction},
            atr=atr_val,
        )

    body = Text(no_wrap=True)

    if df is None or df.empty or len(df) < 3:
        body.append("  Waiting for data…", style="dim")
        return Panel(body, title="◈ [bold]XAUUSD · 5M[/bold]",
                     border_style="blue", padding=(0, 0))

    tw, _ = shutil.get_terminal_size(fallback=(180, 46))
    sw     = max(30, tw - 24)
    lc     = df.iloc[-1]
    pc     = df.iloc[-2]
    price  = (_fv(forming_bar["close"])
              if forming_bar and forming_bar.get("close")
              else _fv(lc["close"]))
    chg    = price - _fv(pc["close"])
    pct    = chg / max(_fv(pc["close"]), 0.01) * 100
    cc     = "bright_green" if chg >= 0 else "bright_red"
    ca     = "▲" if chg >= 0 else "▼"

    body.append(f"  {ca} {price:,.2f}  ", style=f"bold {cc}")
    body.append(f"({chg:+.2f} / {pct:+.2f}%)", style=cc)
    if bid and ask:
        body.append(f"   Bid:{bid:.2f}  Ask:{ask:.2f}", style="dim")

    body.append("\n\n  ")
    vals = df["close"].tail(sw).values.astype(float)
    mn, mx = vals.min(), vals.max()
    rng = mx - mn or 1.0
    for v in vals:
        body.append(VOL_BARS[min(7, int((v - mn) / rng * 8))], style=cc)

    if "volume" in df.columns and df["volume"].sum() > 0:
        body.append("\n  ")
        vols = df["volume"].tail(sw).values.astype(float)
        vmn, vmx = vols.min(), vols.max()
        vrng = vmx - vmn or 1.0
        for v in vols:
            body.append(VOL_BARS[min(7, int((v - vmn) / vrng * 8))],
                        style=_C["vol_bull"])

    body.append(f"\n\n  [dim]→ Web chart:[/dim]  "
                f"[bold cyan]http://127.0.0.1:{HTTP_PORT}[/bold cyan]  "
                f"[dim](opens automatically)[/dim]")

    atr_s = (f"  [dim]ATR:{atr_val:.1f}[/dim]" if atr_val else "")
    pos_s = ""
    if direction:
        dc    = "bright_green" if direction == "LONG" else "bright_red"
        pos_s = f"  │  [{dc}]{direction}[/{dc}]"
        if sl:  pos_s += f"  [red]SL:{sl:.0f}[/red]"
        if tp1: pos_s += f"  [green]TP:{tp1:.0f}[/green]"

    title = (f"◈ [bold]XAUUSD · 5M[/bold]  "
             f"[bold]{price:,.2f}[/bold]  [{cc}]{ca}{abs(chg):.2f}[/{cc}]"
             f"{atr_s}{pos_s}")

    return Panel(body, title=title, border_style="blue", padding=(0, 0))


def sparkline(series: pd.Series, width: int = 20) -> str:
    if series.empty:
        return "─" * width
    vals = series.tail(width).values.astype(float)
    mn, mx = vals.min(), vals.max()
    rng = mx - mn or 1.0
    return "".join(VOL_BARS[min(7, int((v - mn) / rng * 8))] for v in vals)
