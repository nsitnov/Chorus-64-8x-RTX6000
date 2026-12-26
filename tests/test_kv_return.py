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


if __name__ == "__main__":
    unittest.main()
