#!/usr/bin/env python3
"""N chats at once against one server: total speed, speed of each stream, wait for the first token.

  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 16,32,64

Greedy, thinking off, at most 512 tokens, natural endings, a different last word in each prompt. Total speed is all
output tokens over the time from the first send to the last end. A stream's speed excludes its wait for the first token.
Use an otherwise idle server: anything else running on it lowers the numbers. Standard library only.
"""
import argparse
import json
import statistics as st
import threading
import time
import urllib.request

PROMPTS = {
    "code": "Write a complete Python module implementing a thread-safe LRU cache with TTL expiry, type hints, docstrings and unit tests.",
    "prose": "Write a long, detailed history of the bicycle, from the first draisine to modern carbon racing frames, covering inventors, materials, safety, and culture.",
}


def one(url, model, prompt, limit, out, i):
    body = {"model": model, "messages": [{"role": "user", "content": f"{prompt} (stream {i})"}], "temperature": 0, "max_tokens": limit,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, usage = time.time(), None, None
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[6:])
                usage = d.get("usage") or usage
                if first is None and any((c.get("delta") or {}).get("content") for c in d.get("choices", [])):
                    first = time.time()
        end, n = time.time(), usage["completion_tokens"]
        out[i] = (start, end, n, (n - 1) / max(end - first, 1e-6), first - start)
    except Exception as e:
        out[i] = e


def run(url, model, task, n, limit):
    out = [None] * n
    threads = [threading.Thread(target=one, args=(url, model, PROMPTS[task], limit, out, i)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    bad = [x for x in out if not isinstance(x, tuple)]
    if bad:
        raise SystemExit(f"{len(bad)} of {n} streams failed, first: {bad[0]!r}")
    total = sum(x[2] for x in out) / (max(x[1] for x in out) - min(x[0] for x in out))
    return {"streams": n, "task": task, "total_tok_s": round(total, 1), "stream_tok_s": round(st.median(x[3] for x in out), 1),
            "first_token_s": round(st.median(x[4] for x in out), 2)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--model", default="deepseek")
    p.add_argument("--streams", default="16,32,64")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    for n in (int(x) for x in a.streams.split(",")):
        for task in PROMPTS:
            for _ in range(a.repeats):
                print(json.dumps(run(a.url.rstrip("/"), a.model, task, n, a.max_tokens)), flush=True)
