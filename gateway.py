#!/usr/bin/env python3
"""One address in front of several Chorus-64 servers. Each conversation stays on the server that has it in its cache.

  python3 gateway.py --backends 127.0.0.1:8001,127.0.0.1:8002 --port 8000

A conversation is recognised by its system prompt, its first user message and the caller's Authorization header. A known one
goes back to its server; a new one goes to the server with fewer requests running. A server that does not answer /health gets
no requests, and a request whose server refuses the connection is sent to another one.

There is no password and no limit per user, so it listens on 127.0.0.1 unless you say otherwise: put an authenticating proxy in
front. Standard library only.
"""
import argparse
import collections
import hashlib
import http.client
import http.server
import json
import threading
import time

MAX_BODY = 64 << 20
FORGET_S, REMEMBER = 1800, 20000   # a conversation is forgotten after 30 idle minutes; at most this many are kept
PASS_ON = ("content-type", "accept", "authorization", "x-api-key", "anthropic-version", "anthropic-beta")


_HEX = frozenset(b"0123456789abcdefABCDEF")


class _StrictHTTPResponse(http.client.HTTPResponse):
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
        size_part = raw.split(b";", 1)[0].rstrip(b" \t") if b";" in raw else raw
        if not size_part or any(c not in _HEX for c in size_part):
            self._close_conn()
            raise http.client.IncompleteRead(b"")
        return int(size_part, 16)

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


class _Conn(http.client.HTTPConnection):
    response_class = _StrictHTTPResponse


class Backend:
    def __init__(self, addr):
        self.addr, self.running, self.up = _check_addr(addr), 0, True


def _check_addr(addr):
    if not addr or any(c.isspace() or c in "/?#" for c in addr):
        raise ValueError(f"invalid backend address: {addr!r}")
    try:
        c = _Conn(addr)
        if not c.host or c.port is None or not (1 <= c.port <= 65535):
            raise ValueError(f"invalid backend address: {addr!r}")
        c.host.encode("idna")
    except (http.client.InvalidURL, UnicodeError) as e:
        raise ValueError(f"invalid backend address: {addr!r}") from e
    return addr


class Router:
    def __init__(self, addrs):
        if not addrs:
            raise ValueError("at least one backend is required")
        self.backends = [Backend(a) for a in addrs]
        self.known, self.lock, self.turn, self.gen = collections.OrderedDict(), threading.Lock(), 0, 0

    def order(self, talk):
        """Healthy backends to try, best first."""
        with self.lock:
            self.turn += 1
            n = len(self.backends)
            out = sorted(
                (b for b in self.backends if b.up),
                key=lambda b: (b.running, (self.backends.index(b) + self.turn) % n),
            )
            b, seen, _ = self.known.get(talk, (None, 0, 0))
            if b in out and time.monotonic() - seen < FORGET_S:
                out.remove(b)
                out.insert(0, b)
            return out

    def acquire_gen(self, talk, tried=(), req_gen=None):
        """Pick the best healthy untried backend, increment running, and allocate or reuse a monotonic generation."""
        with self.lock:
            self.turn += 1
            n = len(self.backends)
            up = [b for b in self.backends if b.up and b not in tried]
            if not up:
                return None, req_gen or 0
            b, seen, _ = self.known.get(talk, (None, 0, 0))
            if b in up and time.monotonic() - seen < FORGET_S:
                chosen = b
            else:
                chosen = min(up, key=lambda x: (x.running, (self.backends.index(x) + self.turn) % n))
            chosen.running += 1
            if req_gen is None:
                self.gen += 1
                req_gen = self.gen
            return chosen, req_gen

    def acquire(self, talk, tried=()):
        """Pick the best healthy untried backend and increment its running count atomically."""
        return self.acquire_gen(talk, tried)[0]

    def remember(self, talk, backend, req_gen=None):
        if not talk:
            return False
        with self.lock:
            if req_gen is None:
                self.gen += 1
                req_gen = self.gen
            cur = self.known.get(talk)
            if cur and cur[2] > req_gen:
                return False
            self.known[talk] = (backend, time.monotonic(), req_gen)
            self.known.move_to_end(talk)
            while len(self.known) > REMEMBER:
                self.known.popitem(last=False)
            return True

    def forget(self, talk, backend, max_gen=None):
        if talk:
            with self.lock:
                cur = self.known.get(talk)
                if cur and cur[0] is backend and (max_gen is None or cur[2] <= max_gen):
                    del self.known[talk]

    def set_up(self, backend, up):
        with self.lock:
            backend.up = up

    def count(self, backend, n):
        with self.lock:
            backend.running += n

    def probe_once(self):
        for b in self.backends:
            c = _Conn(b.addr, timeout=3)
            try:
                c.request("GET", "/health")
                self.set_up(b, c.getresponse().status == 200)
            except (OSError, http.client.HTTPException, UnicodeError):
                self.set_up(b, False)
            finally:
                c.close()

    def watch(self, every=5):
        while True:
            self.probe_once()
            time.sleep(every)


def conversation(body, who):
    """What stays the same from one turn of a conversation to the next, hashed; None if there is nothing to go by."""
    try:
        j = json.loads(body)
        items = j.get("messages", j.get("input"))
        system, first = j.get("system", j.get("instructions")), None
        if not isinstance(items, list):
            first = items if items is not None else j.get("prompt")
        else:
            for m in items:
                if m.get("role") == "user":
                    first = m.get("content")
                    break
                system = m.get("content") if system is None else system
    except (ValueError, AttributeError, RecursionError):
        return None
    if system is None and first is None:
        return None

    def clean(x):   # some clients move their cache marks from turn to turn
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items() if k != "cache_control"}
        return [clean(v) for v in x] if isinstance(x, list) else x

    parts = [json.dumps(clean(x), sort_keys=True)[:16384] for x in (system, first)]
    return hashlib.sha256("\0".join([who or "", *parts]).encode()).hexdigest()


def _valid_raw_requestline(raw_line):
    if raw_line.endswith(b"\r\n"):
        body = raw_line[:-2]
    elif raw_line.endswith(b"\n"):
        body = raw_line[:-1]
    else:
        return False
    if any(b < 0x20 or b >= 0x7F for b in body):
        return False
    parts = body.split(b" ")
    return len(parts) == 3 and all(parts)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    router = None

    def log_message(self, *args):
        pass

    def parse_request(self):
        if not _valid_raw_requestline(self.raw_requestline):
            self.request_version = self.protocol_version
            self.requestline = ""
            self.fail(400, "invalid request line")
            return False
        return super().parse_request()

    def fail(self, status, text):
        data = json.dumps({"error": {"message": text, "code": status}}).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def _check_requestline(self):
        raw_line = getattr(self, "raw_requestline", b"")
        if raw_line and not _valid_raw_requestline(raw_line):
            self.fail(400, "invalid request line")
            return False
        if not self.path.isascii() or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in self.path):
            self.fail(400, "invalid request target")
            return False
        return True

    def do_GET(self):
        if self._check_requestline():
            self.forward(b"")

    def do_POST(self):
        if not self._check_requestline():
            return
        size = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not (size.isascii() and size.isdigit()):
            return self.fail(411, "send a Content-Length")
        if int(size) > MAX_BODY:
            return self.fail(413, f"the request is larger than {MAX_BODY >> 20} MiB")
        body = self.rfile.read(int(size))
        if len(body) == int(size):
            self.forward(body)

    def forward(self, body):
        if not self._check_requestline():
            return
        if not self.path.startswith("/v1/") and self.path != "/health":
            return self.fail(404, "not found")
        talk = conversation(body, self.headers.get("Authorization") or self.headers.get("x-api-key")) if body else None
        headers = {k: self.headers[k] for k in PASS_ON if self.headers.get(k)}
        tried, req_gen = set(), None
        while True:
            b, req_gen = self.router.acquire_gen(talk, tried, req_gen)
            if b is None:
                break
            tried.add(b)
            conn = _Conn(b.addr, timeout=1800)
            try:
                try:
                    conn.connect()
                except (OSError, UnicodeError):
                    self.router.set_up(b, False)
                    self.router.forget(talk, b, max_gen=req_gen)
                    continue   # nothing was sent yet: another server can take it
                try:
                    conn.request(self.command, self.path, body or None, headers)
                    r = conn.getresponse()
                except (OSError, http.client.HTTPException, UnicodeError):
                    self.router.forget(talk, b, max_gen=req_gen)
                    return self.fail(502, "the model server ended the connection")
                pinned = False
                if 200 <= r.status < 400:
                    pinned = self.router.remember(talk, b, req_gen)
                elif r.status >= 500:
                    self.router.forget(talk, b, max_gen=req_gen)
                if not self.relay(r) and pinned:
                    self.router.forget(talk, b, max_gen=req_gen)
                return
            finally:
                self.router.count(b, -1)
                conn.close()
        self.fail(503, "no model server answers")

    def relay(self, r):
        """Relay response as chunked HTTP/1.1. Returns True unless the upstream failed or truncated."""
        self.close_connection = True   # one request a connection: simple, and nothing can be left over on it
        try:
            self.send_response(r.status)
            if r.status in (204, 304):
                self.send_header("Connection", "close")
                self.end_headers()
                return True
            self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            return True
        expected = None if r.chunked else r.length
        sent = 0
        while True:
            try:
                data = r.read1(65536)
            except (OSError, http.client.HTTPException):
                return False   # upstream broke mid-reply: omit final chunk
            if not data:
                break
            sent += len(data)
            try:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            except OSError:
                return True   # client went away: stop relaying without blaming backend
        if expected is not None and sent != expected:
            return False   # upstream truncated a fixed-length reply: omit final chunk
        try:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            pass
        return True


class Server(http.server.ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 256


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", default="127.0.0.1:8001,127.0.0.1:8002")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    try:
        Handler.router = Router([x.strip() for x in a.backends.split(",") if x.strip()])
    except ValueError as e:
        p.error(str(e))
    threading.Thread(target=Handler.router.watch, daemon=True).start()
    print(f"gateway on http://{a.host}:{a.port} -> {a.backends}", flush=True)
    Server((a.host, a.port), Handler).serve_forever()
