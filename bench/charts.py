#!/usr/bin/env python3
"""Draws assets/*.svg from results/*.csv. Standard library only."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STYLE = """<style>
  svg { --bg:#ffffff; --ink:#191919; --soft:#666666; --grid:#e4e4e4; --s1:#257de0; --s2:#f47230 }
  @media (prefers-color-scheme: dark) { svg { --bg:#191919; --ink:#efefef; --soft:#9c9c9c; --grid:#383838; --s1:#338ced; --s2:#e76624 } }
  text { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; fill: var(--soft); font-size: 12px }
  .t { fill: var(--ink); font-size: 16px; font-weight: 600 } .p { fill: var(--ink); font-size: 13px; font-weight: 600 } .v { fill: var(--ink); paint-order: stroke; stroke: var(--bg); stroke-width: 4px }
  .bg { fill: var(--bg) } .g { stroke: var(--grid) } .s1 { fill: var(--s1) } .s2 { fill: var(--s2) }
</style>"""


def column(x, y, w, h, cls, tip):   # 4 px rounded cap (less on a very low column), square at the baseline
    r = round(min(4, h), 1)
    return (f'<path class="{cls}" d="M{x:.1f} {y + h:.1f}V{y + r:.1f}q0-{r} {r}-{r}h{w - 2 * r}q{r} 0 {r} {r}V{y + h:.1f}z"><title>{tip}</title></path>')


def plot(x0, y0, w, h, top, step, groups, show=lambda v: f"{int(v + .5):,}", unit="tok/s", bw=24, gap=16):
    """groups: [(label, [(value, class, name), ...]), ...]"""
    out = []
    for v in range(0, top + 1, step):
        y = y0 + h - h * v / top
        out.append(f'<line class="g" x1="{x0}" x2="{x0 + w}" y1="{y:.1f}" y2="{y:.1f}"/><text x="{x0 - 8}" y="{y + 4:.1f}" text-anchor="end">{v:,}</text>')
    slot = w / len(groups)
    for i, (label, bars) in enumerate(groups):
        g = gap if len(bars) > 1 else 0
        left = x0 + slot * (i + .5) - (len(bars) * bw + (len(bars) - 1) * g) / 2
        for j, (v, cls, name) in enumerate(bars):
            bh, x = h * v / top, left + j * (bw + g)
            out.append(column(x, y0 + h - bh, bw, bh, cls, f"{name}, {label}: {show(v)} {unit}"))
            out.append(f'<text class="v" x="{x + bw / 2:.1f}" y="{y0 + h - bh - 6:.1f}" text-anchor="middle">{show(v)}</text>')
        out.append(f'<text x="{x0 + slot * (i + .5):.1f}" y="{y0 + h + 18}" text-anchor="middle">{label}</text>')
    return "".join(out)


def save(name, w, h, title, sub, body):
    (ROOT / "assets" / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{title}">{STYLE}'
        f'<rect class="bg" width="{w}" height="{h}" rx="8"/><text class="t" x="24" y="32">{title}</text><text x="24" y="52">{sub}</text>{body}</svg>\n')


rows = [r for r in csv.DictReader(open(ROOT / "results/streams.csv")) if r["tool"] == "bench/streams.py"]
get = {(r["task"], r["streams"], r["config"]): float(r["total_tok_s"]) for r in rows}
body = ('<rect class="s2" x="24" y="66" width="10" height="10" rx="2"/><text x="40" y="75">Baseline: 8 streams, fixed draft of 5</text>'
        '<rect class="s1" x="300" y="66" width="10" height="10" rx="2"/><text x="316" y="75">Chorus-64</text>')
for k, (task, name) in enumerate((("code", "Code"), ("prose", "Prose"))):
    x = 70 + k * 390
    body += f'<text class="p" x="{x}" y="108">{name}</text>' + plot(x, 130, 320, 220, 5000, 1000, [
        (f"{n} streams", [(get[task, n, "baseline"], "s2", "Baseline"), (get[task, n, "chorus"], "s1", "Chorus-64")]) for n in ("16", "32", "64")])
save("streams.svg", 810, 390, "Total output speed on four cards", "Tokens per second, all streams together. Higher is better.", body)

short = lambda v: "0" if v == 0 else f"{v // 1000}K"
rows = list(csv.DictReader(open(ROOT / "results/real-traffic.csv")))
save("context.svg", 810, 330, "Output speed barely depends on conversation length", "Median tokens per second of one answer in real traffic, by prompt length in tokens.",
     plot(70, 90, 710, 190, 600, 200, [(f'{short(int(r["prompt_tokens_from"]))}–{short(int(r["prompt_tokens_to"]))}', [(float(r["decode_p50_tok_s"]), "s1", "Median")]) for r in rows]))

rows = [r for r in csv.DictReader(open(ROOT / "results/kv-ram.csv")) if r["test"].startswith("back_after")]
get = {(r["prompt_tokens"], r["kv_ram_gib"]): float(r["first_token_s"]) for r in rows}
body = ('<rect class="s2" x="24" y="66" width="10" height="10" rx="2"/><text x="40" y="75">Read again from the start</text>'
        '<rect class="s1" x="250" y="66" width="10" height="10" rx="2"/><text x="266" y="75">Copied back from host memory (KV_RAM=64)</text>')
save("kv-ram.svg", 810, 370, "A conversation that was pushed off the cards comes back", "Seconds until the first token, by length of the conversation. Lower is better.",
     body + plot(70, 110, 710, 210, 30, 10, [(f"{int(n) // 1000}K tokens", [(get[n, "0"], "s2", "Read again"), (get[n, "64"], "s1", "From host memory")])
                                             for n in ("100384", "401311", "782484")], lambda v: f"{v:.1f}", "s"))

rows = {(r["suite"], r["metric"]): r for r in csv.DictReader(open(ROOT / "results/nvreg-and-flare-ab.csv"))}
ab = lambda suite, metric: (float(rows[suite, metric]["vllm_post_nvreg"]), float(rows[suite, metric]["flare_1214_ram"]))
body = ('<rect class="s2" x="24" y="66" width="10" height="10" rx="2"/><text x="40" y="75">Chorus-64 (vLLM-Moet, post-NVreg)</text>'
        '<rect class="s1" x="290" y="66" width="10" height="10" rx="2"/><text x="306" y="75">Hyperflare 1214-FLARE (RAM Engram)</text>')
body += '<text class="p" x="58" y="108">Cold prompt wait (s, lower is better)</text>' + plot(
    58, 130, 328, 220, 40, 10, [
        (lbl, [(ab("needle_think_on", m)[0], "s2", "Chorus-64"), (ab("needle_think_on", m)[1], "s1", "Hyperflare")])
        for lbl, m in (("64K", "ctx_64k_cold_ttft_s"), ("162K", "ctx_162k_cold_ttft_s"),
                       ("512K", "ctx_512k_cold_ttft_s"), ("950K", "ctx_950k_cold_ttft_s"))
    ], lambda v: f"{v:.1f}", "s", bw=20, gap=14)
body += '<text class="p" x="458" y="108">Code speed (tok/s, t=1.0, higher is better)</text>' + plot(
    458, 130, 328, 220, 5000, 1000, [
        (lbl, [(ab(s, m)[0], "s2", "Chorus-64"), (ab(s, m)[1], "s1", "Hyperflare")])
        for lbl, s, m in (("N=1 ON", "speed_think_on_t1", "n1_code_agg"),
                          ("N=16 ON", "speed_think_on_t1", "n16_code_agg"),
                          ("N=32 OFF", "speed_think_off_t1", "n32_code_agg"),
                          ("N=64 OFF", "speed_think_off_t1", "n64_code_agg"))
    ], lambda v: f"{int(v + .5):,}", "tok/s", bw=20, gap=16)
save("hyperflare-ab.svg", 810, 395, "Chorus-64 vs Hyperflare on the same four cards",
     "Post-PCIe-tuning 1:1 comparison on four RTX PRO 6000 GPUs. ON/OFF = thinking mode.", body)
