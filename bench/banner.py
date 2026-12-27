#!/usr/bin/env python3
"""Draws assets/banner.svg: one machine, two servers of four cards, one gateway, 2 x 64 streams. Standard library only."""
import re
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
W, H, CX, CW, CH = 1200, 460, 578, 262, 30
TOPS = [[82 + i * 38 for i in range(4)], [262 + i * 38 for i in range(4)]]
GX, GW, DOT_X = 960, 44, 1150


def card(y):
    fins = "".join(f'<rect x="{CX + 14 + i * 6}" y="{y + 6}" width="2.6" height="{CH - 12}" rx="1" fill="#3f454e"/>' for i in range(40) if not 10 <= i <= 28)
    pins = "".join(f'<rect x="{CX + 40 + i * 4}" y="{y + CH}" width="2.4" height="4" fill="#d6a84a"/>' for i in range(24) if i != 5)
    return (f'<rect x="{CX - 9}" y="{y - 3}" width="5" height="{CH + 7}" rx="1.5" fill="#8d949e"/><rect x="{CX - 4}" y="{y + 3}" width="6" height="{CH - 6}" fill="#5b616b"/>{pins}'
            f'<rect x="{CX}" y="{y}" width="{CW}" height="{CH}" rx="5" fill="url(#shell)" stroke="#4b515b"/>{fins}'
            f'<rect x="{CX + 72}" y="{y + 5}" width="116" height="{CH - 10}" rx="3" fill="#14171b" stroke="#c9a45c" stroke-opacity=".7"/>'
            f'<text x="{CX + 130}" y="{y + 19.5}" text-anchor="middle" font-size="12" font-weight="600" fill="#e8d3a2">RTX PRO 6000</text>')


left = right = dots = ""
for i in range(128):
    k, j = divmod(i, 16)
    y0 = TOPS[k // 4][k % 4] + 5 + (CH - 10) * j / 15
    ym = 150 + 180 * i / 127          # where it enters and leaves the gateway
    y1 = 40 + (H - 80) * i / 127
    left += f'<path d="M{CX + CW} {y0:.1f}C{CX + CW + 60} {y0:.1f} {GX - 60} {ym:.1f} {GX} {ym:.1f}"/>'
    right += f'<path d="M{GX + GW} {ym:.1f}C{GX + GW + 60} {ym:.1f} {DOT_X - 60} {y1:.1f} {DOT_X - 3} {y1:.1f}"/>'
    dots += f'<circle cx="{DOT_X}" cy="{y1:.1f}" r="1.25"/>'

servers = "".join(
    f'<rect x="{CX - 24}" y="{t[0] - 24}" width="{CW + 38}" height="176" rx="9" fill="#ffffff" fill-opacity=".035" stroke="#6aabf1" stroke-opacity=".35"/>'
    f'<text x="{CX - 12}" y="{t[0] - 9}" font-size="11.5" fill="#9dc8f7">Server {n} · 4 cards · 64 streams</text>' for n, t in zip("AB", TOPS))
logo = re.sub(r"<desc>.*?</desc>", "", (ASSETS / "deepseek-logo.svg").read_text(), flags=re.S)
logo = re.sub(r'^\s*<svg width="[\d.]+" height="[\d.]+"', '<svg x="52" y="58" width="207" height="44"', logo, count=1)

(ASSETS / "banner.svg").write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Chorus-64 and Hyperflare: DeepSeek-V4.1-Flash-1214 on eight RTX PRO 6000 cards in one Supermicro AS-5126GS-TNRT, two servers of 64 streams behind one gateway">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0b1020"/><stop offset="1" stop-color="#101a33"/></linearGradient>
<linearGradient id="shell" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2b2f36"/><stop offset="1" stop-color="#1b1e23"/></linearGradient>
<linearGradient id="flow" gradientUnits="userSpaceOnUse" x1="{CX + CW}" y1="0" x2="{DOT_X}" y2="0"><stop offset="0" stop-color="#4d6bfe" stop-opacity=".25"/><stop offset="1" stop-color="#6aabf1"/></linearGradient></defs>
<rect width="{W}" height="{H}" rx="16" fill="url(#bg)"/>
<g font-family="system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif">
<rect x="{CX - 40}" y="22" width="{GX + GW + 22 - (CX - 40)}" height="{H - 44}" rx="12" fill="#ffffff" fill-opacity=".03" stroke="#5b6476"/>
<text x="{CX - 24}" y="46" font-size="14" font-weight="600" fill="#cfd8ea">Supermicro AS-5126GS-TNRT</text>{servers}
<g fill="none" stroke="url(#flow)" stroke-width=".9">{left}{right}</g><g fill="#cce3fd">{dots}</g>
{"".join(card(y) for t in TOPS for y in t)}
<rect x="{GX}" y="138" width="{GW}" height="204" rx="8" fill="#16213f" stroke="#6aabf1"/>
<text transform="translate({GX + GW / 2 + 5.5} 240) rotate(-90)" text-anchor="middle" font-size="16" font-weight="600" fill="#e6eefc">Gateway</text>
<text x="50" y="192" font-size="66" font-weight="700" fill="#ffffff">Chorus-64</text>
<text x="52" y="232" font-size="19" fill="#cfd8ea">DeepSeek-V4.1-Flash-1214 for a crowd:</text>
<text x="52" y="259" font-size="19" fill="#cfd8ea">64 streams on every four RTX PRO 6000</text>
<text x="52" y="314" font-size="13" font-weight="600" fill="#93a0b8">Chorus-64 (vLLM-Moet)</text>
<text x="52" y="350" font-size="30" font-weight="700" fill="#9dc8f7">4,044 tok/s</text>
<text x="52" y="373" font-size="13.5" fill="#93a0b8">64 streams code · 4 cards</text>
<line x1="274" y1="300" x2="274" y2="380" stroke="#3b4d70" stroke-width="1"/>
<text x="294" y="314" font-size="13" font-weight="600" fill="#93a0b8">Hyperflare (1214-FLARE)</text>
<text x="294" y="350" font-size="30" font-weight="700" fill="#e8d3a2">4,372 tok/s</text>
<text x="294" y="373" font-size="13.5" fill="#93a0b8">64 streams code · 92K prefill</text>
<text x="52" y="414" font-size="13.5" fill="#7d8ca8">2× TP4 behind one sticky gateway · 128 streams · 1M context</text></g>
{logo}</svg>
''')
