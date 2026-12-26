"""bench/kv_return.py against a stand-in server that knows which documents it has seen. No GPU."""
import http.server
import json
import re
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import kv_return as K  # noqa: E402


class Model(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
        n, seen = len(text.split()), self.server.seen
        cached = n if text in seen else 0
        seen.append(text)
        del seen[:-self.server.holds]
        codes = re.findall(r"secret code is (\d+)", text)[:self.server.finds]
        self.send_response(200)
        self.end_headers()
        for d in ({"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"content": " ".join(codes) or "none"}}]},
                  {"choices": [], "usage": {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}}}):
            self.wfile.write(b"data: " + json.dumps(d).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


class Return(unittest.TestCase):
    def rows(self, holds, finds=3):
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
        s.seen, s.holds, s.finds = [], holds, finds
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return list(K.run(f"http://127.0.0.1:{s.server_port}", "deepseek", "t", scale=0.001))

    def cached(self, rows, step):
        return [r["cached_tokens"] > 0 for r in rows if r["step"] == step]

    def test_tells_a_return_from_a_new_reading(self):
        small, large = self.rows(holds=5), self.rows(holds=50)
        self.assertEqual([self.cached(small, s) for s in ("first", "again", "back")], [[False] * 3, [True] * 3, [False] * 3])
        self.assertEqual([self.cached(large, s) for s in ("first", "again", "back")], [[False] * 3, [True] * 3, [True] * 3])
        self.assertTrue(all(r["codes_right"] for r in large if "codes_right" in r))
        self.assertEqual([r["documents"] for r in large if r["step"] == "flood"], [7])

    def test_a_missing_code_is_reported(self):
        self.assertFalse(any(r["codes_right"] for r in self.rows(holds=50, finds=2) if "codes_right" in r))

    def test_documents_are_repeatable_and_differ(self):
        self.assertEqual(K.document("a", 1000, "1"), K.document("a", 1000, "1"))
        self.assertNotEqual(K.document("a", 1000, "1")[1], K.document("a", 1000, "2")[1])

    def test_ask_rejects_bad_urls_and_broken_sse(self):
        for bad_url in ("/", "http://127.0.0.1:8001#", "http://a..b.invalid:8001"):
            with self.assertRaises(ValueError, msg=bad_url):
                K.ask(bad_url, "deepseek", "hi", 16)

        class BrokenSSE(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a):
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                m = self.server.mode
                ok_events = (
                    b'data: {"choices": [{"delta": {"content": "ok"}}]}\n\n'
                    b'data: {"choices": [], "usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}}\n\n'
                )
                if m == "no_done":
                    body = ok_events
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "short_cl":
                    body = ok_events + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body) + 50))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "zero_only_chunk":
                    body = ok_events + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"%x\r\n%s\r\n0" % (len(body), body))
                elif m == "conflicting_cl":
                    body = ok_events + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Content-Length", str(len(body) + 1))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "empty_ext":
                    body = ok_events + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"%x;\r\n%s\r\n0\r\n\r\n" % (len(body), body))
                elif m == "bad_trailer":
                    body = ok_events + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"%x\r\n%s\r\n0\r\nbad-trailer\r\n\r\n" % (len(body), body))
                elif m == "missing_cache_details":
                    body = (
                        b'data: {"choices": [{"delta": {"content": "ok"}}]}\n\n'
                        b'data: {"choices": [], "usage": {"prompt_tokens": 10}}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "error":
                    body = b'data: {"error": {"message": "kv failure"}}\n\n' + ok_events + b"data: [DONE]\n\n"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "finish_error":
                    body = (
                        b'data: {"choices": [{"delta": {"content": "ok"}, "finish_reason": "error"}]}\n\n'
                        b'data: {"choices": [], "usage": {"prompt_tokens": 10}}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif m == "no_content":
                    body = (
                        b'data: {"choices": [{"delta": {}}]}\n\n'
                        b'data: {"choices": [], "usage": {"prompt_tokens": 10}}\n\n'
                        b"data: [DONE]\n\n"
                    )
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True

        for mode, exc_cls, needle in (
            ("no_done", RuntimeError, "before [DONE]"),
            ("short_cl", RuntimeError, "truncated HTTP response"),
            ("conflicting_cl", K._S.http.client.BadStatusLine, "invalid Content-Length"),
            ("zero_only_chunk", K._S.http.client.IncompleteRead, ""),
            ("empty_ext", K._S.http.client.IncompleteRead, ""),
            ("bad_trailer", K._S.http.client.IncompleteRead, ""),
            ("error", RuntimeError, "kv failure"),
            ("finish_error", RuntimeError, "finish_reason='error'"),
            ("no_content", RuntimeError, "no content"),
        ):
            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BrokenSSE)
            srv.mode = mode
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(lambda s=srv: (s.shutdown(), s.server_close()))
            with self.assertRaises(exc_cls, msg=mode) as ctx:
                K.ask(f"http://127.0.0.1:{srv.server_port}", "deepseek", "hi", 16)
            if needle:
                self.assertIn(needle, str(ctx.exception), mode)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BrokenSSE)
        srv.mode = "missing_cache_details"
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda s=srv: (s.shutdown(), s.server_close()))
        row, ans = K.ask(f"http://127.0.0.1:{srv.server_port}", "deepseek", "hi", 16)
        self.assertIsNone(row["cached_tokens"])
        self.assertEqual(ans, "ok")


if __name__ == "__main__":
    unittest.main()
