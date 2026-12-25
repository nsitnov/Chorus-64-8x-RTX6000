"""Champion 64-lane 3-tier acceptance-aware adaptive DSpark width (deepseq-1214-ultra:v1).

Empirical calibration across DeepSeek-V4.1-Flash-1214 on 4x RTX PRO 6000 (SM120):
  - Low acceptance (prose, avg3 < 1.75):          K=3  (even at C=1 greedy -> +4% C1 prose, +46% C2, +229% C64)
  - Medium acceptance (real 167K agentic, ~3.46): K=5  (optimal tokens/step vs verify rows up to C=64)
  - High acceptance (code ~4.25, edit ~4.88):     K=7  (for C<=48, 48x8=384 in CG) / K=5 (C=49..64, 64x6=384 in CG)
"""
TAG = "deepseq-1214-ultra-v1"
MAX_K = 7
SCHEDULE = [[1, 1, 7], [2, 2, 3], [3, 4, 5], [5, 48, 7], [49, 64, 5]]

def observe(req, drafted, accepted):
    if drafted >= 3:
        p3 = getattr(req, "_ds_p3", 2.0)
        req._ds_p3 = p3 + 0.22 * (min(3, accepted) - p3)
    if drafted >= 5:
        p5 = getattr(req, "_ds_p5", 3.5)
        req._ds_p5 = p5 + 0.22 * (min(5, accepted) - p5)

def width(requests, scheduled, default):
    n = len(scheduled)
    if n < 1 or n > 64:
        return default
    if n == 1:
        r = requests[next(iter(scheduled))]
        p3 = getattr(r, "_ds_p3", 2.0)
        if p3 < 1.75:
            return 3
        if not r.sampling_params or r.sampling_params.temperature == 0:
            return 7
    tot3 = 0.0
    tot5 = 0.0
    for key in scheduled:
        r = requests[key]
        tot3 += getattr(r, "_ds_p3", 2.0)
        tot5 += getattr(r, "_ds_p5", 3.5)
    avg3 = tot3 / n
    avg5 = tot5 / n
    if avg3 < 1.75:
        return 3
    if n <= 48 and avg5 >= 3.95:
        return 7
    return 5
