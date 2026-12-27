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


class Backend:
    def __init__(self, addr):
        self.addr, self.running, self.up = addr, 0, True


class Router:
    def __init__(self, addrs, forget_s=FORGET_S):
        self.backends = [Backend(a) for a in addrs]
        self.known, self.lock, self.turn, self.forget_s = collections.OrderedDict(), threading.Lock(), 0, forget_s

    def order(self, talk):
        """The backends to try, best first."""
        with self.lock:
            self.turn += 1
            n = len(self.backends)
            out = sorted(self.backends, key=lambda b: (not b.up, b.running, (self.backends.index(b) + self.turn) % n))
            b, seen = self.known.get(talk, (None, 0))
            if b and b.up and time.monotonic() - seen < self.forget_s:
                out.remove(b)
                out.insert(0, b)
            return out

    def remember(self, talk, backend):
        if talk:
            with self.lock:
                self.known[talk] = (backend, time.monotonic())
                self.known.move_to_end(talk)
                while len(self.known) > REMEMBER:
                    self.known.popitem(last=False)

    def forget(self, talk, backend):
        """The server failed this conversation: its next message is placed like a new one."""
        with self.lock:
            if self.known.get(talk, (None, 0))[0] is backend:
                del self.known[talk]

    def count(self, backend, n):
        with self.lock:
            backend.running += n

    def watch(self, every=5):
        while True:
            for b in self.backends:
                c = http.client.HTTPConnection(b.addr, timeout=3)
                try:
                    c.request("GET", "/health")
                    b.up = c.getresponse().status == 200
                except (OSError, http.client.HTTPException):
                    b.up = False
                finally:
                    c.close()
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

    parts = [json.dumps(x[:16384] if isinstance(x, str) else clean(x), sort_keys=True)[:16384] for x in (system, first)]
    return hashlib.sha256("\0".join([who or "", *parts]).encode()).hexdigest()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 60
    router = None

    def log_message(self, *args):
        pass

    def fail(self, status, text):
        data = json.dumps({"error": {"message": text, "code": status}}).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.forward(b"")

    def do_POST(self):
        size = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not (size.isascii() and size.isdigit()):
            return self.fail(411, "send a Content-Length")
        if int(size) > MAX_BODY:
            return self.fail(413, f"the request is larger than {MAX_BODY >> 20} MiB")
        body = self.rfile.read(int(size))
        if len(body) == int(size):
            self.forward(body)

    def forward(self, body):
        if not self.path.startswith("/v1/") and self.path != "/health":
            return self.fail(404, "not found")
        talk = conversation(body, self.headers.get("Authorization") or self.headers.get("x-api-key")) if body else None
        headers = {k: self.headers[k] for k in PASS_ON if self.headers.get(k)}
        for b in self.router.order(talk):
            conn = http.client.HTTPConnection(b.addr, timeout=1800)
            self.router.count(b, 1)
            try:
                try:
                    conn.connect()
                except OSError:
                    b.up = False
                    continue   # nothing was sent yet: another server can take it
                self.router.remember(talk, b)
                try:
                    conn.request(self.command, self.path, body or None, headers)
                    r = conn.getresponse()
                except (OSError, http.client.HTTPException):
                    self.router.forget(talk, b)
                    return self.fail(502, "the model server ended the connection")
                if r.status >= 500:
                    self.router.forget(talk, b)
                return self.relay(r)
            finally:
                self.router.count(b, -1)
                conn.close()
        self.fail(503, "no model server answers")

    def relay(self, r):
        self.close_connection = True   # one request a connection: simple, and nothing can be left over on it
        self.send_response(r.status)
        self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while data := r.read1(65536):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
            if not r.length:   # what is left of a promised Content-Length: a cut reply must not get a proper end
                self.wfile.write(b"0\r\n\r\n")
        except (OSError, http.client.HTTPException):
            pass   # either side went away: closing both ends the generation, and the client sees an unfinished reply


class Server(http.server.ThreadingHTTPServer):
    daemon_threads, request_queue_size = True, 256


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backends", default="127.0.0.1:8001,127.0.0.1:8002")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--forget-s", type=int, default=FORGET_S, help="seconds to remember a conversation's backend (default 1800)")
    a = p.parse_args()
    if a.forget_s <= 0:
        p.error("--forget-s must be positive")
    Handler.router = Router(a.backends.split(","), forget_s=a.forget_s)
    threading.Thread(target=Handler.router.watch, daemon=True).start()
    print(f"gateway on http://{a.host}:{a.port} -> {a.backends}", flush=True)
    Server((a.host, a.port), Handler).serve_forever()
