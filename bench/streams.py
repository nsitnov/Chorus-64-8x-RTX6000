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
import http.client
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


_HEX = frozenset(b"0123456789abcdefABCDEF")
_TCHAR = frozenset(b"!#$%&'*+-.^_`|~0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")


def _valid_chunk_exts(raw, i):
    n = len(raw)
    while i < n:
        while i < n and raw[i] in (0x20, 0x09):
            i += 1
        if i >= n or raw[i] != 0x3B:   # ';'
            return False
        i += 1
        while i < n and raw[i] in (0x20, 0x09):
            i += 1
        start = i
        while i < n and raw[i] in _TCHAR:
            i += 1
        if i == start:
            return False
        while i < n and raw[i] in (0x20, 0x09):
            i += 1
        if i < n and raw[i] == 0x3D:   # '='
            i += 1
            while i < n and raw[i] in (0x20, 0x09):
                i += 1
            if i >= n:
                return False
            if raw[i] == 0x22:   # '"' quoted-string
                i += 1
                closed = False
                while i < n:
                    c = raw[i]
                    if c == 0x22:
                        i += 1
                        closed = True
                        break
                    if c == 0x5C:   # '\' quoted-pair
                        i += 1
                        if i >= n or not (raw[i] == 0x09 or 0x20 <= raw[i] <= 0x7E or raw[i] >= 0x80):
                            return False
                        i += 1
                    elif c == 0x09 or 0x20 <= c <= 0x7E or c >= 0x80:
                        i += 1
                    else:
                        return False
                if not closed:
                    return False
            else:
                vstart = i
                while i < n and raw[i] in _TCHAR:
                    i += 1
                if i == vstart:
                    return False
    return True


class _StrictHTTPResponse(http.client.HTTPResponse):
    def begin(self):
        super().begin()
        tes = self.headers.get_all("Transfer-Encoding") or []
        cls = self.headers.get_all("Content-Length") or []
        if tes:
            codings = [c.strip(" \t").lower() for h in tes for c in h.split(",") if c.strip(" \t")]
            if codings != ["chunked"] or cls:
                self._close_conn()
                raise http.client.BadStatusLine("invalid Transfer-Encoding")
            self.chunked = True
            self.chunk_left = None
            self.length = None
        elif cls:
            vals = [v.strip(" \t") for h in cls for v in h.split(",")]
            if not vals or any(not (v.isascii() and v.isdigit()) or len(v) > 20 for v in vals) or len(set(vals)) != 1:
                self._close_conn()
                raise http.client.BadStatusLine("invalid Content-Length")
            if self.status not in (204, 304) and not (100 <= self.status < 200) and self._method != "HEAD":
                self.length = int(vals[0])

    def _get_chunk_left(self):
        chunk_left = self.chunk_left
        if not chunk_left:
            if chunk_left is not None:
                if self._safe_read(2) != b"\r\n":
                    self._close_conn()
                    raise http.client.IncompleteRead(b"")
            chunk_left = self._read_next_chunk_size()
            if chunk_left == 0:
                self._read_and_discard_trailer()
                self._close_conn()
                chunk_left = None
            self.chunk_left = chunk_left
        return chunk_left

    def _read_next_chunk_size(self):
        line = self.fp.readline(65537)
        if len(line) > 65536:
            raise http.client.LineTooLong("chunk size")
        if not line.endswith(b"\r\n"):
            self._close_conn()
            raise http.client.IncompleteRead(b"")
        raw = line[:-2]
        i = 0
        while i < len(raw) and raw[i] in _HEX:
            i += 1
        if i == 0 or i > 16 or (i < len(raw) and not _valid_chunk_exts(raw, i)):
            self._close_conn()
            raise http.client.IncompleteRead(b"")
        return int(raw[:i], 16)

    def _read_and_discard_trailer(self):
        while True:
            line = self.fp.readline(65537)
            if len(line) > 65536:
                raise http.client.LineTooLong("trailer line")
            if not line or not line.endswith(b"\r\n"):
                self._close_conn()
                raise http.client.IncompleteRead(b"")
            if line == b"\r\n":
                break
            name, sep, val = line[:-2].partition(b":")
            if not sep or not name or any(c not in _TCHAR for c in name) or any((c < 0x20 and c != 0x09) or c >= 0x7F for c in val):
                self._close_conn()
                raise http.client.IncompleteRead(b"")


class _StrictHTTPConnection(http.client.HTTPConnection):
    response_class = _StrictHTTPResponse


class _StrictHTTPSConnection(http.client.HTTPSConnection):
    response_class = _StrictHTTPResponse


class _StrictHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(_StrictHTTPConnection, req)


class _StrictHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(_StrictHTTPSConnection, req)


_OPENER = urllib.request.build_opener(_StrictHTTPHandler, _StrictHTTPSHandler)


def _valid_percent(s):
    i = 0
    while (i := s.find("%", i)) >= 0:
        if i + 2 >= len(s) or any(ord(c) not in _HEX for c in s[i + 1:i + 3]):
            return False
        i += 3
    return True


def _check_url(url):
    u = (url or "").strip()
    if not u:
        raise ValueError("invalid server URL: empty")
    try:
        p = urllib.parse.urlsplit(u.rstrip("/"))
    except ValueError:
        raise ValueError("invalid server URL") from None
    if "@" in p.netloc or p.username is not None or p.password is not None:
        raise ValueError("invalid server URL: credentials are not supported")
    if any(c.isspace() or c in "?#\\" for c in u):
        raise ValueError("invalid server URL")
    u = u.rstrip("/")
    if (p.scheme not in ("http", "https") or not p.hostname or p.query or p.fragment
            or "%" in p.netloc or not _valid_percent(p.path)):
        raise ValueError("invalid server URL")
    hostport = p.netloc
    if hostport.startswith("["):
        _, sep, rest = hostport[1:].partition("]")
        if not sep or (rest and (not rest.startswith(":") or not (rest[1:].isascii() and rest[1:].isdigit()))):
            raise ValueError("invalid server URL")
    elif ":" in hostport:
        if hostport.count(":") > 1:
            raise ValueError("invalid server URL")
        _, port_s = hostport.rsplit(":", 1)
        if not (port_s.isascii() and port_s.isdigit()):
            raise ValueError("invalid server URL")
    try:
        port = p.port
        p.hostname.encode("idna")
    except (ValueError, UnicodeError):
        raise ValueError("invalid server URL") from None
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("invalid server URL")
    return u


def percentile(vals, q):
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def _iter_lines(r, counter):
    buf = b""
    bom_checked = False
    skip_lf = False
    while chunk := r.read1(65536):
        counter[0] += len(chunk)
        if skip_lf:
            skip_lf = False
            if chunk.startswith(b"\n"):
                chunk = chunk[1:]
                if not chunk:
                    continue
        buf += chunk
        if not bom_checked:
            if len(buf) < 3 and b"\xef\xbb\xbf".startswith(buf):
                continue
            bom_checked = True
            if buf.startswith(b"\xef\xbb\xbf"):
                buf = buf[3:]
        while buf:
            lf = buf.find(b"\n")
            cr = buf.find(b"\r")
            if cr >= 0 and (lf < 0 or cr < lf):
                if cr + 1 == len(buf):
                    yield buf
                    buf = b""
                    skip_lf = True
                    break
                end = cr + 2 if buf[cr + 1] == 10 else cr + 1
                yield buf[:end]
                buf = buf[end:]
            elif lf >= 0:
                yield buf[:lf + 1]
                buf = buf[lf + 1:]
            else:
                break
    if not bom_checked and buf.startswith(b"\xef\xbb\xbf"):
        buf = buf[3:]
    if buf:
        raise RuntimeError("unterminated SSE line")


def one(url, model, prompt, limit, out, i, *, temperature=0.0, thinking=False, prefix=""):
    content = f"{prefix}{prompt} (stream {i})"
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": temperature,
            "max_tokens": limit, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, first, usage, done, reason = time.monotonic(), None, None, False, None
    try:
        with _OPENER.open(req, timeout=900) as r:
            expected = None if getattr(r, "chunked", False) else getattr(r, "length", None)
            received = [0]
            event_data, event_type = [], None
            for raw in _iter_lines(r, received):
                line = raw.rstrip(b"\r\n")
                if not line:
                    if not event_data:
                        event_type = None
                        continue
                    payload = b"\n".join(event_data)
                    cur_type = event_type
                    event_data.clear()
                    event_type = None
                    if cur_type == "error":
                        raise RuntimeError(f"SSE error event: {payload.decode(errors='replace')}")
                    if done:
                        raise RuntimeError("unexpected SSE event after [DONE]")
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
                    continue
                if line.startswith(b":"):
                    continue
                field, _, value = line.partition(b":")
                if value.startswith(b" "):
                    value = value[1:]
                if field == b"data":
                    event_data.append(value)
                elif field == b"event":
                    event_type = value.decode(errors="replace")
            if event_data:
                raise RuntimeError("unterminated SSE event at EOF")
            if expected is not None and received[0] != expected:
                raise RuntimeError(f"truncated HTTP response ({received[0]} of {expected} bytes)")
        if not done:
            raise RuntimeError("SSE stream ended before [DONE]")
        if not usage or usage.get("completion_tokens") is None:
            raise RuntimeError("SSE stream missing completion_tokens usage")
        end, n = time.monotonic(), int(usage["completion_tokens"])
        if n <= 0 or first is None:
            raise RuntimeError(f"SSE stream produced no output tokens (completion_tokens={n})")
        pt = usage.get("prompt_tokens") or 0
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        out[i] = (start, end, n, (n - 1) / max(end - first, 1e-6), first - start, reason or "unknown", pt, cached)
    except Exception as e:
        out[i] = e


def _mixed_tasks(n, k):
    if k == 1:
        paired = n - (n % 4)
        return [("code", "prose")[(i // 2) % 2 if i < paired else (i - paired) % 2] for i in range(n)]
    return [("code", "prose")[((i // k) + (i % k)) % 2] for i in range(n)]


def run(url, model, task, n, limit, *, urls=None, temperature=0.0, sampled=0, thinking=False, unique_prefix=False):
    if n <= 0:
        raise ValueError("streams must be positive")
    if limit <= 0:
        raise ValueError("max_tokens must be positive")
    if not math.isfinite(temperature) or temperature < 0 or sampled < 0:
        raise ValueError("temperature must be finite and non-negative, and sampled non-negative")
    raw_targets = urls if urls is not None else [url]
    targets = [_check_url(u) for u in raw_targets if u and u.strip()]
    if not targets:
        raise ValueError("at least one server URL is required")
    if task not in (*PROMPTS, "mixed"):
        raise ValueError(f"unknown task: {task!r}")
    run_id = uuid.uuid4().hex[:8] if unique_prefix else ""
    mixed = _mixed_tasks(n, len(targets)) if task == "mixed" else None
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
    reasons = dict(sorted(collections.Counter(x[5] for x in out).items()))
    row = {
        "streams": n,
        "task": task,
        "total_tok_s": round(total, 1),
        "stream_tok_s": round(st.median(speeds), 1),
        "stream_p10_tok_s": round(percentile(speeds, 0.10), 1),
        "stream_p90_tok_s": round(percentile(speeds, 0.90), 1),
        "first_token_s": round(st.median(ttfts), 2),
        "first_token_p90_s": round(percentile(ttfts, 0.90), 2),
        "finish_reasons": reasons,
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
    p.add_argument("--unique-prefix", action="store_true", help="prepend a unique per-stream prefix to bust cross-run and within-run prefix cache")
    a = p.parse_args(argv)
    raw_urls = a.urls.split(",") if a.urls is not None else [a.url]
    raw_non_empty = [u.strip() for u in raw_urls if u.strip()]
    if not raw_non_empty:
        p.error("at least one non-empty server URL is required")
    try:
        urls = [_check_url(u) for u in raw_non_empty]
    except ValueError as e:
        p.error(str(e))
    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    valid = {*PROMPTS, "mixed"}
    if not tasks:
        p.error("at least one task is required")
    for t in tasks:
        if t not in valid:
            p.error(f"unknown task {t!r}; choose from {', '.join(sorted(valid))}")
    try:
        streams = [int(x.strip()) for x in a.streams.split(",") if x.strip()]
    except ValueError:
        p.error(f"invalid --streams value: {a.streams!r}")
    if not streams or any(n <= 0 for n in streams):
        p.error("--streams must contain positive integers")
    if a.max_tokens <= 0:
        p.error("--max-tokens must be positive")
    if a.repeats <= 0:
        p.error("--repeats must be positive")
    if not math.isfinite(a.temperature) or a.temperature < 0:
        p.error("--temperature must be finite and non-negative")
    if a.sampled < 0:
        p.error("--sampled must be non-negative")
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
