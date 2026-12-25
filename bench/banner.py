#!/usr/bin/env python3
"""Draws assets/banner.svg: four cards, 64 streams. Standard library only. The DeepSeek logo is read from assets/deepseek-logo.svg."""
import re
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
W, H, CX, CW, CH = 1200, 420, 560, 330, 58
CARDS = [54, 137, 220, 303]
DOT_X = 1128


def card(y):
    fins = "".join(f'<rect x="{CX + 20 + i * 7}" y="{y + 9}" width="3" height="{CH - 18}" rx="1" fill="#3a3f47"/>' for i in range(43) if not 11 <= i <= 31)
    pins = "".join(f'<rect x="{CX + 46 + i * 5}" y="{y + CH}" width="3" height="8" fill="#d6a84a"/>' for i in range(26) if i != 5)
    return (f'<rect x="{CX - 12}" y="{y - 7}" width="6" height="{CH + 18}" rx="2" fill="#8d949e"/>'
            f'<rect x="{CX - 6}" y="{y + 6}" width="8" height="{CH - 12}" fill="#5b616b"/>{pins}'
            f'<rect x="{CX}" y="{y}" width="{CW}" height="{CH}" rx="7" fill="url(#shell)" stroke="#4b515b"/>{fins}'
            f'<rect x="{CX + 96}" y="{y + 9}" width="146" height="{CH - 18}" rx="4" fill="#14171b" stroke="#c9a45c" stroke-opacity=".7"/>'
            f'<text x="{CX + 169}" y="{y + 34}" text-anchor="middle" font-size="16" font-weight="600" fill="#e8d3a2">RTX PRO 6000</text>')


lines, dots = "", ""
for i in range(64):
    k, j = divmod(i, 16)
    y0 = CARDS[k] + 9 + (CH - 18) * j / 15
    y1 = 34 + (H - 68) * i / 63
    lines += f'<path d="M{CX + CW} {y0:.1f}C{CX + CW + 110} {y0:.1f} {DOT_X - 110} {y1:.1f} {DOT_X - 4} {y1:.1f}"/>'
    dots += f'<circle cx="{DOT_X}" cy="{y1:.1f}" r="2.1"/>'

logo = re.sub(r"<desc>.*?</desc>", "", (ASSETS / "deepseek-logo.svg").read_text(), flags=re.S)
logo = re.sub(r'^\s*<svg width="[\d.]+" height="[\d.]+"', '<svg x="56" y="58" width="207" height="44"', logo, count=1)

(ASSETS / "banner.svg").write_text(f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Chorus-64: 64 streams of DeepSeek-V4.1-Flash-1214 on four RTX PRO 6000 cards">
<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0b1020"/><stop offset="1" stop-color="#101a33"/></linearGradient>
<linearGradient id="shell" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#2b2f36"/><stop offset="1" stop-color="#1b1e23"/></linearGradient>
<linearGradient id="flow" gradientUnits="userSpaceOnUse" x1="{CX + CW}" y1="0" x2="{DOT_X}" y2="0"><stop offset="0" stop-color="#4d6bfe" stop-opacity=".15"/><stop offset="1" stop-color="#6aabf1"/></linearGradient></defs>
<rect width="{W}" height="{H}" rx="16" fill="url(#bg)"/>
<g fill="none" stroke="url(#flow)" stroke-width="1.2">{lines}</g><g fill="#cce3fd">{dots}</g>
<g font-family="system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif">{"".join(card(y) for y in CARDS)}
<text x="54" y="196" font-size="68" font-weight="700" fill="#ffffff">Chorus-64</text>
<text x="56" y="240" font-size="21" fill="#cfd8ea">64 streams of DeepSeek-V4.1-Flash-1214</text>
<text x="56" y="270" font-size="21" fill="#cfd8ea">on four RTX PRO 6000 cards</text>
<text x="56" y="342" font-size="34" font-weight="700" fill="#9dc8f7">4,044 tokens/s</text>
<text x="56" y="368" font-size="15" fill="#93a0b8">code, 64 streams at once</text></g>
{logo}</svg>
''')
