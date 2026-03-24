"""Bookmap / Volume Profile panel — price ladder with volume heat."""
from __future__ import annotations

from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ui.palette import GOLD, GREEN, RED, DIM, BLUE, PURPLE, CYAN, BG
from ui.panels.base import CachedPanel, hbar, nan_safe


class BookmapPanel(CachedPanel):

    def _extract(self, state) -> tuple:
        vp = state.volume_profile
        return (
            round(state.price_now(), 1),
            id(state.volume_profile),
            len(state.dom_raw.get("bids", [])),
            len(state.dom_raw.get("asks", [])),
            tuple((p, s) for p, s in state.dom_raw.get("bids", [])[:5]),
            tuple((p, s) for p, s in state.dom_raw.get("asks", [])[:5]),
        )

    def _build(self, state) -> Panel:
        price  = state.price_now()
        atr    = nan_safe(state.last("atr"), 5.0)
        title  = f"[bold {PURPLE}]VOL PROFILE  ·  BOOKMAP[/bold {PURPLE}]"
        dom    = state.dom_raw
        has_l2 = bool(dom and (dom.get("bids") or dom.get("asks")))
        vp     = state.volume_profile

        if vp and vp.poc:
            price_step = max(0.25, round(atr * 0.2, 2))
            bm_rows    = vp.bookmap_rows(center=price, n_rows=12, price_step=price_step)

            t = Table(show_header=False, expand=True, box=None, padding=(0, 0), style=BG)
            t.add_column("Price", width=9,  justify="right")
            t.add_column("Bar",   width=16)
            t.add_column("Vol",   width=6,  justify="right")
            t.add_column("Mrk",   width=5)

            l2_ask_map: dict = {}
            l2_bid_map: dict = {}
            if has_l2:
                for p_l2, sz_l2 in dom.get("asks", []):
                    l2_ask_map[round(p_l2, 1)] = sz_l2
                for p_l2, sz_l2 in dom.get("bids", []):
                    l2_bid_map[round(p_l2, 1)] = sz_l2

            for row in bm_rows:
                p      = row["price"]
                vol    = row["volume"]
                bar    = row["bar"]
                is_cur = abs(p - price) <= price_step * 0.55
                is_poc = row["is_poc"]
                is_vah = row["is_vah"]
                is_val = row["is_val"]
                is_hvn = row["is_hvn"]

                if is_cur:       pc = GOLD
                elif is_poc:     pc = CYAN
                elif is_vah or is_val: pc = BLUE
                elif is_hvn:     pc = PURPLE
                else:            pc = DIM

                bc = CYAN if is_poc else (RED if p > price else GREEN)

                l2_key     = round(p, 1)
                l2_ask_sz  = l2_ask_map.get(l2_key, 0)
                l2_bid_sz  = l2_bid_map.get(l2_key, 0)

                if is_cur:       mrk = f"[bold {GOLD}]◄──[/bold {GOLD}]"
                elif is_poc:     mrk = f"[bold {CYAN}]POC[/bold {CYAN}]"
                elif is_vah:     mrk = f"[{BLUE}]VAH[/{BLUE}]"
                elif is_val:     mrk = f"[{BLUE}]VAL[/{BLUE}]"
                elif is_hvn:     mrk = f"[{PURPLE}]HVN[/{PURPLE}]"
                elif l2_ask_sz:  mrk = f"[{RED}]{int(l2_ask_sz):,}[/{RED}]"
                elif l2_bid_sz:  mrk = f"[{GREEN}]{int(l2_bid_sz):,}[/{GREEN}]"
                else:            mrk = ""

                p_str   = (f"[bold {pc}]{p:,.1f}[/bold {pc}]" if is_cur
                           else f"[{pc}]{p:,.1f}[/{pc}]")
                bar_str = (f"[{bc}]{bar}[/{bc}]" if vol > 0
                           else f"[{DIM}]{bar}[/{DIM}]")
                vol_str = (f"[{DIM}]{int(vol):,}[/{DIM}]" if vol > 0 else "")

                t.add_row(p_str, bar_str, vol_str, mrk)

            footer = Text.from_markup(
                f" [{CYAN}]POC {vp.poc:,.1f}[/{CYAN}]"
                f"  [{BLUE}]VA {vp.val:,.1f}–{vp.vah:,.1f}[/{BLUE}]"
                f"  [{DIM}]step {price_step:.2f}[/{DIM}]"
                + (f"  [{GREEN}]L2[/{GREEN}]" if has_l2 else "")
            )
            return Panel(Group(t, footer), title=title, style=BG, border_style=PURPLE)

        if has_l2:
            return _raw_dom_panel(state)

        lines = [Text.from_markup(f"[{DIM}]Initializing volume profile...[/{DIM}]")]
        for a in state.manip_alerts[-3:]:
            ac = GREEN if a.direction == "BULL" else RED
            lines.append(Text.from_markup(
                f"  [bold {DIM}]{a.label[:12]}[/bold {DIM}]"
                f" [{ac}]{a.price:,.1f}[/{ac}]"
            ))
        return Panel(Group(*lines), title=title, style=BG, border_style=PURPLE)


def _raw_dom_panel(state) -> Panel:
    dom   = state.dom_raw
    walls = state.dom_walls
    bids  = dom.get("bids", [])[:8]
    asks  = dom.get("asks", [])[:8]
    price = state.price_now()
    imb   = dom.get("imbalance", 1.0)
    all_s = [s for _, s in bids + asks] or [1]
    max_sz = max(all_s)

    t = Table(show_header=False, expand=True, box=None, padding=(0, 0), style=BG)
    t.add_column("Size",  width=7,  justify="right")
    t.add_column("Heat",  width=12)
    t.add_column("Price", width=10, justify="right")
    t.add_column("",      width=4)

    for pv, sv in sorted(asks, reverse=True)[:7]:
        is_w = pv in [p for p, (sd, _) in walls.items() if sd == "ASK"]
        col  = PURPLE if is_w else RED
        t.add_row(f"[{col}]{int(sv):,}[/{col}]",
                  hbar(sv, max_sz, 12, col),
                  f"[{col}]{pv:,.2f}[/{col}]",
                  f"[{PURPLE}]W[/{PURPLE}]" if is_w else "")

    imb_c = GREEN if imb > 1.3 else RED if imb < 0.7 else DIM
    t.add_row(f"[{imb_c}]{imb:.2f}×[/{imb_c}]",
              f"[{DIM}]{'─'*12}[/{DIM}]",
              f"[bold {GOLD}]{price:,.2f}[/bold {GOLD}]", "")

    for pv, sv in sorted(bids, reverse=True)[:7]:
        is_w = pv in [p for p, (sd, _) in walls.items() if sd == "BID"]
        col  = PURPLE if is_w else GREEN
        t.add_row(f"[{col}]{int(sv):,}[/{col}]",
                  hbar(sv, max_sz, 12, col),
                  f"[{col}]{pv:,.2f}[/{col}]",
                  f"[{PURPLE}]W[/{PURPLE}]" if is_w else "")

    src = dom.get("source", "L2")
    return Panel(t,
                 title=f"[bold {PURPLE}]DOM  ·  BOOKMAP  [{src}][/bold {PURPLE}]",
                 style=BG, border_style=PURPLE)
