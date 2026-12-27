#!/usr/bin/env python3
"""N chats at once against one or more servers: total speed, speed of each stream, wait for the first token.

  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 16,32,64
  python3 bench/streams.py --urls http://127.0.0.1:8001,http://127.0.0.1:8002 --streams 128 --tasks mixed --unique-prefix

Greedy, thinking off, at most 512 tokens, natural endings, a different last word in each prompt by default. Total speed
is all output tokens over the time from the first send to the last end. A stream's speed excludes its wait for the first
token. Use an otherwise idle server: anything else running on it lowers the numbers. Standard library only.
"""
import argparse
import collections
import json
import math
import statistics as st
import threading
import time
import urllib.parse
import urllib.request
import uuid

PROMPTS = {
    "code": "Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, type hints, docstrings and unit tests.",
    "prose": "Write a long, detailed history of the bicycle, from the first draisine to modern carbon racing frames, covering inventors, materials, safety, and culture.",
}


def check_url(url):
    u = (url or "").strip().rstrip("/")
    p = urllib.parse.urlsplit(u)
    if not u or p.scheme not in ("http", "https") or not p.hostname or p.query or p.fragment or p.username or p.password:
        raise ValueError(f"invalid server URL: {url!r}")
    return u


def percentile(vals, q):
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def one(url, model, prompt, limit, out, i, *, temperature=0.0, thinking=False, prefix=""):
    body = {"model": model, "messages": [{"role": "user", "content": f"{prefix}{prompt} (stream {i})"}], "temperature": temperature,
            "max_tokens": limit, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, usage, done, reason = time.monotonic(), None, None, False, None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].lstrip(b" ")
                if payload == b"[DONE]":
                    done = True
                    continue
                d = json.loads(payload)
                if d.get("error"):
                    raise RuntimeError(f"stream error: {d['error']!r}")
                usage = d.get("usage") or usage
                for c in d.get("choices", []):
                    if c.get("finish_reason") is not None:
                        reason = c["finish_reason"]
                        if reason == "error":
                            raise RuntimeError("stream finished with finish_reason='error'")
                    delta = c.get("delta") or {}
                    if first is None and (delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")):
                        first = time.monotonic()
        if not done:
            raise RuntimeError("SSE stream ended before [DONE]")
        if not usage or usage.get("completion_tokens") is None:
            raise RuntimeError("SSE stream missing completion_tokens usage")
        end, n = time.monotonic(), int(usage["completion_tokens"])
        if n <= 0 or first is None:
            raise RuntimeError(f"SSE stream produced no output tokens (completion_tokens={n})")
        pt = usage.get("prompt_tokens") or 0
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        out[i] = (start, end, n, (n - 1) / max(end - first, 1e-6), first - start, reason or "unknown", pt, cached)
    except Exception as e:
        out[i] = e


def mixed_tasks(n, k):
    """Balanced code/prose mix across both the aggregate run and each server."""
    if k == 1:   # paired for a 2-backend round-robin gateway so each backend gets both code and prose
        paired = n - (n % 4)
        return [("code", "prose")[(i // 2) % 2 if i < paired else (i - paired) % 2] for i in range(n)]
    return [("code", "prose")[((i // k) + (i % k)) % 2] for i in range(n)]


def run(url, model, task, n, limit, *, urls=None, temperature=0.0, sampled=0, thinking=False, unique_prefix=False):
    if n <= 0 or limit <= 0 or not math.isfinite(temperature) or temperature < 0 or sampled < 0:
        raise ValueError("invalid benchmark parameters")
    targets = [check_url(u) for u in (urls if urls is not None else [url]) if u and u.strip()]
    if not targets:
        raise ValueError("at least one server URL is required")
    if task not in (*PROMPTS, "mixed"):
        raise ValueError(f"unknown task: {task!r}")
    run_id = uuid.uuid4().hex[:8] if unique_prefix else ""
    mixed = mixed_tasks(n, len(targets)) if task == "mixed" else None
    out = [None] * n
    per_url = collections.Counter()
    threads = []
    for i in range(n):
        target = targets[i % len(targets)]
        per_url[target] += 1
        prompt_key = mixed[i] if mixed is not None else task
        temp = 0.6 if (temperature == 0.0 and i < sampled) else temperature
        prefix = f"[run {run_id}-{i}] " if unique_prefix else ""
        threads.append(threading.Thread(
            target=one,
            args=(target, model, PROMPTS[prompt_key], limit, out, i),
            kwargs={"temperature": temp, "thinking": thinking, "prefix": prefix},
        ))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    bad = [x for x in out if not isinstance(x, tuple)]
    if bad:
        raise SystemExit(f"{len(bad)} of {n} streams failed, first: {bad[0]!r}")
    total = sum(x[2] for x in out) / max(max(x[1] for x in out) - min(x[0] for x in out), 1e-6)
    speeds = [x[3] for x in out]
    ttfts = [x[4] for x in out]
    row = {
        "streams": n,
        "task": task,
        "total_tok_s": round(total, 1),
        "stream_tok_s": round(st.median(speeds), 1),
        "stream_p10_tok_s": round(percentile(speeds, 0.10), 1),
        "stream_p90_tok_s": round(percentile(speeds, 0.90), 1),
        "first_token_s": round(st.median(ttfts), 2),
        "first_token_p90_s": round(percentile(ttfts, 0.90), 2),
        "finish_reasons": dict(sorted(collections.Counter(x[5] for x in out).items())),
    }
    if len(targets) > 1:
        row["per_url"] = dict(per_url)
    if all(x[7] is not None for x in out) and sum(x[6] for x in out) > 0:
        row["cached_prompt_pct"] = round(100.0 * sum(x[7] for x in out) / sum(x[6] for x in out), 1)
    return row


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--urls", default=None, help="comma-separated server URLs for simultaneous direct runs (overrides --url)")
    p.add_argument("--model", default="deepseek")
    p.add_argument("--streams", default="16,32,64")
    p.add_argument("--tasks", default="code,prose", help="comma-separated tasks from: code, prose, mixed")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--sampled", type=int, default=0, help="when --temperature is 0, run the first N streams at temperature 0.6")
    p.add_argument("--thinking", action="store_true", help="set chat_template_kwargs.enable_thinking=true")
    p.add_argument("--unique-prefix", action="store_true", help="prepend a unique per-stream prefix to bust prefix caching")
    a = p.parse_args(argv)
    raw_urls = [u.strip() for u in (a.urls.split(",") if a.urls is not None else [a.url]) if u.strip()]
    if not raw_urls:
        p.error("at least one server URL is required")
    try:
        urls = [check_url(u) for u in raw_urls]
    except ValueError as e:
        p.error(str(e))
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    if not tasks or any(t not in (*PROMPTS, "mixed") for t in tasks):
        p.error(f"invalid --tasks value: {a.tasks!r}")
    try:
        streams = [int(x.strip()) for x in a.streams.split(",") if x.strip()]
    except ValueError:
        p.error(f"invalid --streams value: {a.streams!r}")
    if not streams or any(n <= 0 for n in streams):
        p.error("--streams must contain positive integers")
    if a.max_tokens <= 0 or a.repeats <= 0 or not math.isfinite(a.temperature) or a.temperature < 0 or a.sampled < 0:
        p.error("invalid numeric benchmark argument")
    return a, urls, tasks, streams


if __name__ == "__main__":
    a, urls, tasks, streams = parse_args()
    for n in streams:
        for task in tasks:
            for _ in range(a.repeats):
                print(json.dumps(run(
                    urls[0], a.model, task, n, a.max_tokens,
                    urls=urls, temperature=a.temperature, sampled=a.sampled,
                    thinking=a.thinking, unique_prefix=a.unique_prefix,
                )), flush=True)
