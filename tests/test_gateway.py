"""The gateway against two stand-in model servers. No GPU."""
import http.client
import http.server
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import gateway as G  # noqa: E402


class Model(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.reply(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(self.headers.get("Authorization"))
        time.sleep(body.get("wait", 0))
        if body.get("die"):
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"5\r\nhello\r\n")
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        if self.server.broken:
            return self.reply(b"broken", 500)
        self.reply(self.server.name.encode(), more=body.get("short", 0))

    def reply(self, data, status=200, more=0):   # more: bytes that are promised and never sent
        self.send_response(status)
        self.send_header("Content-Length", str(len(data) + more))
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = self.close_connection or more > 0


def start(cls, handler):
    s = cls(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def chat(user, *later, system="s", **kw):
    return dict(messages=[{"role": "system", "content": system}, {"role": "user", "content": user}, *later], **kw)


class Gateway(unittest.TestCase):
    def setUp(self):
        self.models = [start(http.server.ThreadingHTTPServer, Model) for _ in "ab"]
        for s, n in zip(self.models, "ab"):
            s.name, s.seen, s.broken = n, [], False
        self.router = G.Router([f"127.0.0.1:{s.server_port}" for s in self.models])
        self.gw = start(G.Server, type("H", (G.Handler,), {"router": self.router}))
        self.addCleanup(lambda: [(s.shutdown(), s.server_close()) for s in [self.gw, *self.models]])

    def call(self, body, path="/v1/chat/completions", key="k", method="POST", headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.gw.server_port, timeout=10)
        c.request(method, path, json.dumps(body) if body is not None else None, headers or {"Authorization": key})
        r = c.getresponse()
        return r.status, r.read().decode()

    def test_a_conversation_stays_and_new_ones_spread(self):
        first = [self.call(chat(f"q{i}"))[1] for i in range(10)]
        self.assertEqual(set(first), {"a", "b"})
        for _ in range(3):
            again = [self.call(chat(f"q{i}", {"role": "assistant", "content": "x"}, {"role": "user", "content": "more"}))[1] for i in range(10)]
            self.assertEqual(again, first)
        self.assertEqual(self.router.backends[0].running + self.router.backends[1].running, 0)

    def test_new_ones_go_to_the_freer_server(self):
        t = threading.Thread(target=self.call, args=(chat("slow", wait=1),))
        t.start()
        time.sleep(.3)
        busy = next(i for i, b in enumerate(self.router.backends) if b.running)
        self.assertEqual({self.call(chat(f"n{i}"))[1] for i in range(6)}, {"ab"[1 - busy]})
        t.join()

    def test_a_dead_server_is_passed_over(self):
        where = self.call(chat("q"))[1]
        s = self.models["ab".index(where)]
        s.shutdown(), s.server_close()
        self.assertEqual(self.call(chat("q")), (200, "ba"["ab".index(where)]))

    def test_nobody_answers(self):
        for s in self.models:
            s.shutdown(), s.server_close()
        self.assertEqual(self.call(chat("q"))[0], 503)

    def test_a_cut_reply_looks_cut(self):
        with self.assertRaises(http.client.IncompleteRead):
            self.call(chat("q", die=True))
        with self.assertRaises(http.client.IncompleteRead):
            self.call(chat("q", short=100))
        self.assertEqual(self.call(chat("q"))[0], 200)

    def test_a_conversation_leaves_a_server_that_fails(self):
        where = self.call(chat("q"))[1]
        self.models["ab".index(where)].broken = True
        got = [self.call(chat("q")) for _ in range(8)]
        self.assertEqual(got[0], (500, "broken"))
        self.assertEqual(set(got[2:]), {(200, "ba"["ab".index(where)])})   # its turn may come once more, then never again

    def test_refusals(self):
        self.assertEqual(self.call(None, "/metrics", method="GET")[0], 404)
        self.assertEqual(self.call(None, "/v1/models", method="GET"), (200, "ok"))
        self.assertEqual(self.call(None, headers={"Transfer-Encoding": "chunked"})[0], 411)
        self.assertEqual(self.call(None, headers={"Content-Length": str(1 << 40)})[0], 413)

    def test_what_makes_a_conversation(self):
        f = lambda b, who="k": G.conversation(json.dumps(b).encode(), who)
        marked = chat([{"type": "text", "text": "q", "cache_control": {"type": "ephemeral"}}])
        self.assertEqual(f(marked), f(chat([{"type": "text", "text": "q"}])))
        self.assertEqual(len({f(chat("q")), f(chat("q"), "other"), f(chat("r")), f(chat("q", system="t")), f({"prompt": "q"})}), 5)
        self.assertEqual([G.conversation(b, "k") for b in (b"{", b"[]", b"{}", b'{"messages": [1]}')], [None] * 4)

    def test_bounded_encoding_matches_full_json_hash(self):
        import hashlib
        def ref(sys_val, first_val, who="k"):
            parts = [json.dumps(x, sort_keys=True)[:16384] for x in (sys_val, first_val)]
            return hashlib.sha256("\0".join([who, *parts]).encode()).hexdigest()
        cases = [
            ("s", "a" * 16382), ("s", "a" * 16383), ("s", "a" * 16384), ("s", "a" * 16385),
            ("a" * 20000, "b" * 20000),
            ("s", "line\n\"quote\"\\slash\t" * 2000),
            ("s", "café naïve 🚀 " * 2000),
            ("s", "x" * 200_000),
        ]
        for sv, fv in cases:
            body = json.dumps(chat(fv, system=sv)).encode()
            self.assertEqual(G.conversation(body, "k"), ref(sv, fv, "k"), len(fv))

    def test_forget_s_configurable(self):
        r = G.Router(["127.0.0.1:8001", "127.0.0.1:8002"], forget_s=0.05)
        b0 = r.backends[0]
        r.remember("t1", b0)
        self.assertIs(r.order("t1")[0], b0)
        time.sleep(0.08)
        r.backends[0].running = 1   # expired: falls back to the freer backend
        self.assertIs(r.order("t1")[0], r.backends[1])


if __name__ == "__main__":
    unittest.main()
