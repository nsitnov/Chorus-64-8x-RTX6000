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
        if self.path == "/health":
            st = getattr(self.server, "health_status", 200)
            if getattr(self.server, "huge_health_cl", False):
                self.send_response(200)
                self.send_header("Content-Length", "9" * 4401)
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return
            if getattr(self.server, "stall_health_body", False):
                self.send_response(st)
                self.send_header("Content-Length", "100")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                time.sleep(2)
                return
            return self.reply(b"ok", st)
        self.reply(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(self.headers.get("Authorization"))
        time.sleep(body.get("wait", 0))
        if body.get("drop"):
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        if body.get("die"):
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b"5\r\nhello\r\n")
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        if "raw_chunked" in body:
            self.send_response(200)
            self.send_header("Transfer-Encoding", body.get("te_val", "chunked"))
            for v in body.get("extra_cl", []):
                self.send_header("Content-Length", v)
            self.end_headers()
            self.wfile.write(body["raw_chunked"].encode("latin-1"))
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        if "bad_cl" in body:
            self.send_response(200)
            for v in body["bad_cl"]:
                self.send_header("Content-Length", v)
            self.end_headers()
            self.wfile.write(b"hello")
            self.wfile.flush()
            self.close_connection = True
            return
        if body.get("cut_cl"):
            self.send_response(200)
            self.send_header("Content-Length", "15")
            self.end_headers()
            self.wfile.write(b"hello")
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_RDWR)
            self.close_connection = True
            return
        if body.get("slow_stream"):
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for _ in range(10):
                try:
                    self.wfile.write(b"5\r\nhello\r\n")
                    self.wfile.flush()
                except OSError:
                    return
                time.sleep(0.05)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        if self.server.broken:
            return self.reply(b"broken", 500)
        status = body.get("status", 200)
        self.reply(self.server.name.encode(), status=status, more=body.get("short", 0))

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

    def test_a_cut_content_length_reply_clears_affinity(self):
        talk = G.conversation(json.dumps(chat("cut_cl_q")).encode(), "k")
        with self.assertRaises(http.client.IncompleteRead):
            self.call(chat("cut_cl_q", cut_cl=True))
        self.assertNotIn(talk, self.router.known)

    def test_malformed_chunked_framing_looks_cut_and_clears_affinity(self):
        for label, wire in (
            ("zero_only", "5\r\nhello\r\n0"),
            ("bad_sep", "5\r\nhelloXX0\r\n\r\n"),
            ("plus_zero", "5\r\nhello\r\n+0\r\n\r\n"),
            ("hex_prefix", "5\r\nhello\r\n0x0\r\n\r\n"),
            ("empty_ext", "5;\r\nhello\r\n0\r\n\r\n"),
            ("empty_ext_trail", "5;ok;\r\nhello\r\n0\r\n\r\n"),
            ("empty_ext_mid", "5;;x\r\nhello\r\n0\r\n\r\n"),
            ("quoted_ext_garbage", '5;ok;note="a"b"\r\nhello\r\n0\r\n\r\n'),
            ("quoted_ext_vtab", '5;ok;note="a\x0bb"\r\nhello\r\n0\r\n\r\n'),
            ("bad_trailer", "5\r\nhello\r\n0\r\nbad-trailer\r\n\r\n"),
        ):
            talk = G.conversation(json.dumps(chat(f"chunk_{label}")).encode(), "k")
            with self.assertRaises(http.client.IncompleteRead, msg=label):
                self.call(chat(f"chunk_{label}", raw_chunked=wire))
            self.assertNotIn(talk, self.router.known, label)

        # Valid quoted chunk extension containing embedded semicolon must pass cleanly.
        self.assertEqual(self.call(chat("quoted_semi", raw_chunked='5;ok;note="a;b"\r\nhello\r\n0\r\n\r\n')), (200, "hello"))

        talk_ws = G.conversation(json.dumps(chat("te_ws")).encode(), "k")
        with self.assertRaises(http.client.IncompleteRead):
            self.call(chat("te_ws", raw_chunked="5\r\nhello\r\n", te_val="chunked "))
        self.assertNotIn(talk_ws, self.router.known)

        talk_both = G.conversation(json.dumps(chat("te_cl")).encode(), "k")
        self.assertEqual(self.call(chat("te_cl", raw_chunked="5\r\nhello\r\n0\r\n\r\n", extra_cl=["5"]))[0], 502)
        self.assertNotIn(talk_both, self.router.known)

        for label, vals in (("conflicting", ["5", "6"]), ("comma", ["5, 6"]), ("plus", ["+5"]),
                            ("vtab", ["\x0b5"]), ("huge", ["9" * 4401])):
            talk = G.conversation(json.dumps(chat(f"cl_{label}")).encode(), "k")
            self.assertEqual(self.call(chat(f"cl_{label}", bad_cl=vals))[0], 502, label)
            self.assertNotIn(talk, self.router.known, label)

    def test_client_cancel_preserves_affinity(self):
        where = self.call(chat("cancel_me"))[1]
        talk = G.conversation(json.dumps(chat("cancel_me")).encode(), "k")
        payload = json.dumps(chat("cancel_me", slow_stream=True)).encode()
        req = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.gw.server_port}\r\n"
            f"Authorization: k\r\n"
            f"Content-Length: {len(payload)}\r\n\r\n"
        ).encode() + payload
        with socket.create_connection(("127.0.0.1", self.gw.server_port), timeout=10) as s:
            s.sendall(req)
            buf = b""
            while b"hello" not in buf:
                chunk = s.recv(4096)
                self.assertTrue(chunk, "expected body chunk before cancelling")
                buf += chunk
            self.assertIn(b"200", buf)
        time.sleep(0.25)
        self.assertIn(talk, self.router.known)
        self.assertEqual(self.call(chat("cancel_me"))[1], where)
        self.assertEqual([b.running for b in self.router.backends], [0, 0])

    def test_invalid_raw_request_lines_return_400_without_backend_touch(self):
        host = f"Host: 127.0.0.1:{self.gw.server_port}\r\n\r\n".encode("ascii")
        orig_acquire = self.router.acquire_gen
        calls = []

        def spy_acquire(*args, **kwargs):
            calls.append((args, kwargs))
            return orig_acquire(*args, **kwargs)

        self.router.acquire_gen = spy_acquire
        try:
            bad_lines = (
                (b"GET /v1/models/\xc3\xa9 HTTP/1.1\r\n", host),
                (b"GET /v1/models\xa0 HTTP/1.1\r\n", host),
                (b"GET /v1/models HTTP/1.1\xa0\r\n", host),
                (b"GET /v1/models HTTP/1.1\x85\r\n", host),
                (b"GET /v1/models HTTP/1.1\x1c\r\n", host),
                (b"GET /v1/models HTTP/1.1\x1f\r\n", host),
                (b"GET /v1/models \r\n", host),
                (b"GET  /v1/models\r\n", host),
                (b"GET /v1/models HTTP/1.11\r\n", host),
                (b"GET /v1/models FOO/1.1\r\n", host),
                (b"GET /v1/models#frag HTTP/1.1\r\n", host),
                (b"GET /v1/models/%2 HTTP/1.1\r\n", host),
                (b"GET /v1/models HTTP/1.1", b""),   # unterminated EOF
            )
            for line, extra in bad_lines:
                with socket.create_connection(("127.0.0.1", self.gw.server_port), timeout=10) as s:
                    s.sendall(line + extra)
                    if not extra:
                        s.shutdown(socket.SHUT_WR)
                    resp = s.recv(4096)
                self.assertTrue(resp.startswith(b"HTTP/1.1 400 "), (line, resp))
        finally:
            self.router.acquire_gen = orig_acquire
        self.assertEqual(calls, [])
        self.assertEqual([m.seen for m in self.models], [[], []])
        self.assertEqual([b.running for b in self.router.backends], [0, 0])

    def test_unhealthy_backend_gets_no_requests(self):
        self.router.set_up(self.router.backends[0], False)
        self.assertEqual({self.call(chat(f"q{i}"))[1] for i in range(8)}, {"b"})
        self.router.set_up(self.router.backends[1], False)
        self.assertEqual(self.call(chat("none"))[0], 503)

    def test_health_probe_marks_and_recovers_backend_without_body_stall(self):
        self.models[0].health_status = 503
        self.models[0].stall_health_body = True
        t0 = time.monotonic()
        self.router.probe_once()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.0)
        self.assertFalse(self.router.backends[0].up)
        self.assertTrue(self.router.backends[1].up)
        self.assertEqual({self.call(chat(f"h{i}"))[1] for i in range(6)}, {"b"})
        self.models[0].health_status = 200
        self.models[0].stall_health_body = False
        self.router.probe_once()
        self.assertTrue(self.router.backends[0].up)

        self.models[0].huge_health_cl = True
        self.router.probe_once()
        self.assertFalse(self.router.backends[0].up)
        self.models[0].huge_health_cl = False
        self.router.probe_once()
        self.assertTrue(self.router.backends[0].up)

    def test_5xx_and_disconnect_do_not_pin_and_clear_stale_affinity(self):
        talk = G.conversation(json.dumps(chat("fail_new")).encode(), "k")
        self.assertEqual(self.call(chat("fail_new", status=503))[0], 503)
        self.assertNotIn(talk, self.router.known)

        self.call(chat("sticky"))
        stale_talk = G.conversation(json.dumps(chat("sticky")).encode(), "k")
        self.assertIn(stale_talk, self.router.known)
        self.assertEqual(self.call(chat("sticky", drop=True))[0], 502)
        self.assertNotIn(stale_talk, self.router.known)

    def test_delayed_503_and_delayed_truncated_200_do_not_erase_newer_success(self):
        where = self.call(chat("race_talk"))[1]
        talk = G.conversation(json.dumps(chat("race_talk")).encode(), "k")
        slow_res = []
        t = threading.Thread(target=lambda: slow_res.append(self.call(chat("race_talk", status=503, wait=0.4))))
        t.start()
        time.sleep(0.1)
        self.assertEqual(self.call(chat("race_talk")), (200, where))
        t.join()
        self.assertEqual(slow_res[0][0], 503)
        self.assertIn(talk, self.router.known)
        self.assertEqual(self.call(chat("race_talk"))[1], where)

        cut_err = []

        def slow_cut():
            try:
                self.call(chat("race_talk", cut_cl=True, wait=0.4))
            except http.client.IncompleteRead as e:
                cut_err.append(e)

        t2 = threading.Thread(target=slow_cut)
        t2.start()
        time.sleep(0.1)
        self.assertEqual(self.call(chat("race_talk")), (200, where))
        t2.join()
        self.assertEqual(len(cut_err), 1)
        self.assertIn(talk, self.router.known)
        self.assertEqual(self.call(chat("race_talk"))[1], where)

    def test_retry_preserves_original_generation_against_newer_success(self):
        talk = G.conversation(json.dumps(chat("retry_race")).encode(), "k")
        a_addr = self.router.backends[0].addr
        started_a, release_a = threading.Event(), threading.Event()
        orig_connect = G._Conn.connect
        failed_once = [False]

        def patched_connect(conn):
            if f"{conn.host}:{conn.port}" == a_addr and not failed_once[0]:
                failed_once[0] = True
                started_a.set()
                release_a.wait(timeout=5)
                raise OSError("simulated connect failure on A")
            return orig_connect(conn)

        self.router.turn = -1
        G._Conn.connect = patched_connect
        try:
            older_err = []

            def run_older():
                try:
                    self.call(chat("retry_race", cut_cl=True))
                except http.client.IncompleteRead as e:
                    older_err.append(e)

            t = threading.Thread(target=run_older)
            t.start()
            self.assertTrue(started_a.wait(timeout=5))
            self.assertEqual(self.call(chat("retry_race")), (200, "b"))
            release_a.set()
            t.join(timeout=5)
            self.assertEqual(len(older_err), 1)
            self.assertIn(talk, self.router.known)
            self.assertIs(self.router.known[talk][0], self.router.backends[1])
        finally:
            G._Conn.connect = orig_connect

    def test_4xx_does_not_create_or_evict_affinity(self):
        talk_new = G.conversation(json.dumps(chat("bad_new")).encode(), "k")
        self.assertEqual(self.call(chat("bad_new", status=400))[0], 400)
        self.assertNotIn(talk_new, self.router.known)

        where = self.call(chat("keep_me"))[1]
        talk_old = G.conversation(json.dumps(chat("keep_me")).encode(), "k")
        self.assertEqual(self.call(chat("keep_me", status=400))[0], 400)
        self.assertIn(talk_old, self.router.known)
        self.assertEqual(self.call(chat("keep_me"))[1], where)

    def test_concurrent_acquire_and_http_load_balance(self):
        a, b = self.router.backends
        self.router.count(a, 1)
        barrier = threading.Barrier(2)
        picked = [None, None]

        def worker(idx):
            barrier.wait()
            picked[idx] = self.router.acquire(f"conc-{idx}")

        ts = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual(set(picked), {a, b})
        self.assertEqual([a.running, b.running], [2, 1])
        for x in picked:
            self.router.count(x, -1)
        self.router.count(a, -1)

        hbarrier = threading.Barrier(8)
        results = [None] * 8

        def hworker(idx):
            hbarrier.wait()
            results[idx] = self.call(chat(f"burst-{idx}", wait=0.15))

        hts = [threading.Thread(target=hworker, args=(i,)) for i in range(8)]
        for t in hts:
            t.start()
        for t in hts:
            t.join()
        self.assertEqual([r[0] for r in results], [200] * 8)
        self.assertEqual(sum(1 for _, body in results if body == "a"), 4)
        self.assertEqual(sum(1 for _, body in results if body == "b"), 4)
        self.assertEqual([a.running, b.running], [0, 0])

    def test_invalid_backend_addresses_rejected(self):
        for bad in ([], [""], ["127.0.0.1:abc"], ["127.0.0.1:+8001"], ["127.0.0.1:"], ["127.0.0.1:70000"],
                    ["http://127.0.0.1:8001"], ["host:abc:8001"], ["%ZZ.invalid:8000"],
                    ["bad host:8001"], ["a..b.invalid:8000"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                G.Router(bad)
        for cred_input in (["user:supersecret@127.0.0.1:8001"], ["user:supersecret", "other@host:8001"]):
            with self.assertRaises(ValueError, msg=repr(cred_input)) as ctx:
                G.Router(cred_input)
            self.assertNotIn("supersecret", str(ctx.exception))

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


if __name__ == "__main__":
    unittest.main()
