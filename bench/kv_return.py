#!/usr/bin/env python3
"""Does a conversation that was pushed off the cards come back from host memory, or is it read again from the start?

  python3 bench/kv_return.py --url http://127.0.0.1:8001

  first   three long documents (100K, 400K, 780K tokens) with three hidden codes each: nothing is cached
  again   the same three at once: still on the cards
  flood   seven other documents of 780K tokens, 5.5M in all: more than the 3.56M the cards hold
  back    the first three again. Without KV_RAM they are read from the start, with it they are copied back

Prints one JSON line per request: first-token time, cached tokens, whether all three codes were right. Greedy, thinking
off, synthetic words. Takes about five minutes on an otherwise idle server and empties the cards' cache, so do not run it
beside users. Restart the server or change --seed before a second run. Standard library only.
"""
import argparse
import json
import random
import time
import urllib.request

WORDS = ("time year people way day thing life child world school state family student group country problem hand part place case week "
         "company system program question work night point home water room mother area money story fact month lot right study book eye "
         "job word business issue side kind").split()
SIZES = {"100K": 100_000, "400K": 400_000, "780K": 780_000}
QUESTION = ("\n\nList the three secret codes in this document in order, then write a story of about 150 words that uses the words "
            "river, clock and lantern.")


def document(name, tokens, seed):
    r = random.Random(f"{seed}-{name}")
    n = max(300, int(tokens / 1.08))
    words = [r.choice(WORDS) for _ in range(n)]
    codes = [str(r.randrange(10**6, 10**7)) for _ in range(3)]
    for code, at, nth in zip(codes, (0.05, 0.5, 0.93), ("first", "second", "third")):
        words[int(n * at)] += f". The {nth} secret code is {code}. "
    return f"Document {name} {seed}.\n" + "\n".join(" ".join(words[i:i + 12]) for i in range(0, n, 12)), codes


def ask(url, model, text, limit):
    body = {"model": model, "messages": [{"role": "user", "content": text + QUESTION}], "temperature": 0, "max_tokens": limit,
            "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, usage, out = time.monotonic(), None, None, []
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            piece = "".join((c.get("delta") or {}).get("content") or "" for c in d.get("choices", []))
            if piece:
                first = first or time.monotonic()
                out.append(piece)
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    return {"prompt_tokens": usage["prompt_tokens"], "cached_tokens": cached, "first_token_s": round(first - start, 2)}, "".join(out)


def run(url, model, seed, scale=1.0, flood=7):
    docs = {name: document(name, tokens * scale, seed) for name, tokens in SIZES.items()}
    for step in ("first", "again", "flood", "back"):
        if step == "flood":
            start = time.monotonic()
            for i in range(flood):
                ask(url, model, document(f"flood{i}", 780_000 * scale, seed)[0], 8)
            yield {"step": step, "documents": flood, "seconds": round(time.monotonic() - start, 1)}
            continue
        for name, (text, codes) in docs.items():
            row, answer = ask(url, model, text, 300)
            yield {"step": step, "document": name, **row, "codes_right": all(c in answer for c in codes)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8001")
    p.add_argument("--model", default="deepseek")
    p.add_argument("--seed", default="1")
    a = p.parse_args()
    for row in run(a.url.rstrip("/"), a.model, a.seed):
        print(json.dumps(row), flush=True)
