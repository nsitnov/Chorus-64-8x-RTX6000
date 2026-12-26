"""python3 -m unittest discover tests   (no GPU, no network, no vLLM)"""
import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "docker"))
sys.path.insert(0, str(ROOT / "bench"))
import feedback as F  # noqa: E402
import install as I  # noqa: E402
import streams as S  # noqa: E402
import trap_on_timeout as T  # noqa: E402


def _bash():
    if os.name == "nt":
        return next(
            (p for p in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe") if Path(p).is_file()),
            None,
        )
    return shutil.which("bash")


def batch(n, accepted, temperature=1.0, steps=60, drafted=7):
    reqs = {str(i): NS(sampling_params=NS(temperature=temperature)) for i in range(n)}
    for r in reqs.values():
        for _ in range(steps):
            F.observe(r, drafted, accepted)
    return reqs


def width(reqs):
    return F.width(reqs, dict.fromkeys(reqs, 1), 99)


class Width(unittest.TestCase):
    def test_follows_acceptance(self):
        for n in (2, 8, 32, 48):
            self.assertEqual([width(batch(n, a)) for a in (1, 3, 5, 7)], [3, 5, 7, 7], n)

    def test_above_48_streams_never_7(self):
        self.assertEqual([width(batch(n, 7)) for n in (48, 49, 64)], [7, 5, 5])

    def test_rows_fit_the_largest_graph(self):
        for n in range(1, 65):
            for a in range(8):
                self.assertLessEqual(n * (width(batch(n, a)) + 1), 384)

    def test_one_greedy_stream_takes_7_unless_it_reads_like_prose(self):
        self.assertEqual([width(batch(1, a, 0)) for a in (1, 3)], [3, 7])
        self.assertEqual(width(batch(1, 3, 1.0)), 5)

    def test_new_requests_start_in_the_middle(self):
        self.assertEqual(width({str(i): NS(sampling_params=NS(temperature=1)) for i in range(8)}), 5)

    def test_outside_its_range_the_default_stands(self):
        self.assertEqual((F.width({}, {}, 99), width(batch(65, 7))), (99, 99))

    def test_a_short_draft_does_not_touch_the_five_token_average(self):
        r = NS()
        F.observe(r, 3, 3)
        self.assertTrue(hasattr(r, "_ds_p3") and not hasattr(r, "_ds_p5"))


class Files(unittest.TestCase):
    def test_serve_uses_the_table_the_feedback_wants(self):
        s = (ROOT / "serve.sh").read_text()
        spec = json.loads(re.search(r"^SPEC='(.*)'$", s, re.M).group(1))
        self.assertEqual((spec["num_speculative_tokens_per_batch_size"], spec["num_speculative_tokens"]), (F.SCHEDULE, F.MAX_K))
        self.assertIn("--max-num-seqs 64", s)

    def serve(self, **env):
        bash = _bash()
        if not bash:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "config.json").write_text("{}")
            run_env = {"PATH": os.environ["PATH"], "MODEL_DIR": dp.as_posix(), "CACHE_DIR": dp.as_posix(), "DRYRUN": "1", **env}
            r = subprocess.run([bash, "./serve.sh"], cwd=ROOT, env=run_env, capture_output=True, text=True)
            return r.returncode, shlex.split(r.stdout)

    def test_host_memory_is_off_unless_asked_for(self):
        for env in ({}, {"KV_RAM": "0"}):
            code, cmd = self.serve(**env)
            self.assertEqual((code, cmd[cmd.index("--shm-size") + 1], [x for x in cmd if x.startswith("--kv-")]), (0, "32g", ["--kv-cache-dtype"]))

    def test_host_memory(self):
        code, cmd = self.serve(KV_RAM="64")
        after = lambda flag: cmd[cmd.index(flag) + 1]
        self.assertEqual((code, after("--shm-size"), after("--kv-offloading-size")), (0, "100g", "64"))
        self.assertEqual(json.loads(after("--kv-transfer-config"))["kv_connector"], "OffloadingConnector")
        for bad in ("64G", "-1", "6.4"):
            self.assertNotEqual(self.serve(KV_RAM=bad)[0], 0)

    def test_gpu_validation_and_numa_optional_arrays(self):
        for good in ("0,1,2,3", "GPU-a,GPU-b,GPU-c,GPU-d"):
            code, cmd = self.serve(GPUS=good)
            self.assertEqual(code, 0, good)
            self.assertIn("docker", cmd)
            self.assertNotIn("--numa-bind", cmd)
        code, cmd = self.serve(GPUS="0,1,2,3", NUMA="0")
        self.assertEqual(code, 0)
        self.assertIn("--numa-bind", cmd)
        for bad in ("0,0,0,0", "0,1,2,3,", ",0,1,2", "0,1,,2", "0,1,2", "0, 1,2,3"):
            self.assertNotEqual(self.serve(GPUS=bad)[0], 0, f"expected failure for GPUS={bad!r}")

    def test_eight_cards_dry_run_starts_nothing(self):
        bash = _bash()
        if not bash:
            self.skipTest("bash not available")
        path_sep = ";" if os.name == "nt" else ":"
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d)
            (dp / "config.json").write_text("{}")
            called = dp / "called"
            for tool in ("docker", "curl"):   # stand-ins: a dry run may call neither
                (dp / tool).write_text(f"#!/bin/sh\necho {tool} >> \"{called.as_posix()}\"\nexit 1\n")
                (dp / tool).chmod(0o755)
            env = {"PATH": f"{d}{path_sep}{os.environ['PATH']}", "MODEL_DIR": dp.as_posix(), "CACHE_DIR": dp.as_posix(), "DRYRUN": "1"}
            r = subprocess.run([bash, "./serve-8-cards.sh"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
            a, b, gateway = r.stdout.splitlines()
            self.assertEqual((r.returncode, called.exists()), (0, False))
        self.assertTrue("chorus-a" in a and ":8001:" in a and "chorus-b" in b and ":8002:" in b)
        self.assertTrue(gateway.startswith("python3 gateway.py --backends 127.0.0.1:8001,127.0.0.1:8002"))

    def test_eight_cards_timeout_validation_deadline_and_cleanup(self):
        bash = _bash()
        if not bash:
            self.skipTest("bash not available")
        path_sep = ";" if os.name == "nt" else ":"
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            stub_dir = td_p / "stub"
            bin_dir = td_p / "bin"
            stub_dir.mkdir()
            bin_dir.mkdir()
            shutil.copy2(ROOT / "serve-8-cards.sh", stub_dir / "serve-8-cards.sh")
            log_file = td_p / "calls.log"
            (stub_dir / "serve.sh").write_text(
                "#!/usr/bin/env bash\n"
                "echo \"serve:$NAME\" >> \"$STUB_LOG\"\n"
                "[ \"${FAIL_B:-0}\" = 1 ] && [ \"$NAME\" = chorus-b ] && exit 1\n"
                "exit 0\n"
            )
            (bin_dir / "docker").write_text(
                "#!/usr/bin/env bash\n"
                "echo \"docker:$*\" >> \"$STUB_LOG\"\n"
                "if [ \"$1\" = inspect ]; then\n"
                "  [ \"${STUB_IGNORE_TERM:-0}\" = 1 ] && trap '' TERM\n"
                "  [ -n \"${STUB_INSPECT_SLEEP:-}\" ] && sleep \"$STUB_INSPECT_SLEEP\"\n"
                "  echo true\n"
                "fi\n"
                "exit 0\n"
            )
            (bin_dir / "curl").write_text(
                "#!/usr/bin/env bash\n"
                "printf '%s' \"${STUB_HTTP_CODE:-503}\"\n"
                "exit \"${STUB_CURL_RC:-0}\"\n"
            )
            for script in (stub_dir / "serve.sh", bin_dir / "docker", bin_dir / "curl"):
                script.chmod(0o755)
            stub_env = {**os.environ, "PATH": f"{bin_dir}{path_sep}{os.environ.get('PATH', '')}", "STUB_LOG": log_file.as_posix()}
            stub_env.pop("DRYRUN", None)

            for bad_t in ("0", "-5", "abc", "999999999999999999999"):
                log_file.write_text("")
                pr = subprocess.run([bash, "./serve-8-cards.sh"], cwd=stub_dir, env={**stub_env, "WAIT_TIMEOUT_S": bad_t}, capture_output=True, text=True)
                self.assertNotEqual(pr.returncode, 0, bad_t)
                self.assertEqual(log_file.read_text(), "")

            log_file.write_text("")
            pr = subprocess.run([bash, "./serve-8-cards.sh"], cwd=stub_dir, env={**stub_env, "FAIL_B": "1"}, capture_output=True, text=True)
            self.assertNotEqual(pr.returncode, 0)
            self.assertIn("docker:rm -f chorus-a", log_file.read_text())

            for label, extra in (
                ("http_302", {"STUB_HTTP_CODE": "302", "STUB_CURL_RC": "0"}),
                ("curl_28_with_200", {"STUB_HTTP_CODE": "200", "STUB_CURL_RC": "28"}),
            ):
                t0 = time.monotonic()
                pr = subprocess.run([bash, "./serve-8-cards.sh"], cwd=stub_dir, env={**stub_env, "WAIT_TIMEOUT_S": "2", **extra}, capture_output=True, text=True)
                elapsed = time.monotonic() - t0
                self.assertNotEqual(pr.returncode, 0, label)
                self.assertIn("not ready after 2s", pr.stderr, label)
                self.assertLess(elapsed, 4.5, label)

            for label, extra in (
                ("inspect_sleep", {"STUB_INSPECT_SLEEP": "3"}),
                ("inspect_ignore_term", {"STUB_INSPECT_SLEEP": "3", "STUB_IGNORE_TERM": "1"}),
            ):
                t0 = time.monotonic()
                pr = subprocess.run(
                    [bash, "./serve-8-cards.sh"], cwd=stub_dir,
                    env={**stub_env, "WAIT_TIMEOUT_S": "1", "STUB_HTTP_CODE": "503", **extra},
                    capture_output=True, text=True,
                )
                elapsed = time.monotonic() - t0
                self.assertNotEqual(pr.returncode, 0, label)
                self.assertIn("not ready after 1s", pr.stderr, label)
                self.assertLess(elapsed, 2.5, label)

            # Missing timeout command fails before launching either container.
            log_file.write_text("")
            no_timeout_env = {**stub_env, "TIMEOUT_CMD": "nonexistent-timeout-bin", "WAIT_TIMEOUT_S": "2"}
            pr = subprocess.run([bash, "./serve-8-cards.sh"], cwd=stub_dir, env=no_timeout_env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(pr.returncode, 0)
            self.assertIn("timeout command is required", pr.stderr)
            self.assertEqual(log_file.read_text(), "")

    def test_install_patch_and_guard_survive_python_O(self):
        sample = (
            "class Scheduler(SchedulerInterface):\n"
            "    def __init__(self):\n"
            "        self.dynamic_sd_lookup: list[int] | None = None\n"
            "    def step(self):\n"
            "        if True:\n"
            "            num_spec_tokens_to_schedule = self.dynamic_sd_lookup[\n"
            "                len(num_scheduled_tokens)\n"
            "            ]\n"
            "            if True:\n"
            "                num_rejected = num_draft_tokens - num_accepted\n"
        )
        patched = I.patch(sample)
        compile(patched, "<scheduler>", "exec")
        self.assertIn("DSpark acceptance feedback active", patched)
        self.assertIn("_feedback.width(", patched)
        self.assertIn("_feedback.observe(", patched)
        with self.assertRaises(SystemExit):
            I.patch(sample.replace("num_rejected = num_draft_tokens - num_accepted", "pass"))
        with tempfile.TemporaryDirectory() as td:
            bogus = Path(td) / "scheduler.py"
            bogus.write_text(sample)
            p = subprocess.run(
                [sys.executable, "-O", "-c",
                 f"import sys; sys.path.insert(0, {str(ROOT / 'docker')!r}); import install; from pathlib import Path; install.install(Path({str(bogus)!r}))"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("unexpected scheduler.py sha256", p.stderr)

    def test_trap(self):
        loop = "if (++spins > (1u << 27)) { atomicOr(timeout_flag, 1u << threadIdx.x); break; }\n"
        out = T.patch(loop * 7)
        self.assertEqual((out.count("__trap();"), out.count("break;")), (7, 0))
        with self.assertRaises(SystemExit):
            T.patch(loop * 6)


class _MockSSE(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(body)
        mode = self.server.mode
        if mode == "error":
            self._send_cl(b'data: {"error": {"message": "engine failure"}}\n\ndata: [DONE]\n\n')
            return
        if mode == "bom_error":
            self._send_cl(
                b'\xef\xbb\xbfdata: {"error": {"message": "bom failure"}}\n\n'
                b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n'
                b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
                b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\n\n'
                b"data: [DONE]\n\n"
            )
            return
        if mode == "cr_error":
            self._send_cl(
                b'data: {"error": {"message": "cr failure"}}\r\r'
                b'data: {"choices": [{"delta": {"content": "hi"}}]}\r\r'
                b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\r\r'
                b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\r\r'
                b"data: [DONE]\r\r"
            )
            return
        if mode == "cr_delayed":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            p1 = b'data: {"choices": [{"delta": {"content": "hi"}}]}\r\r'
            p2 = (
                b'data: {"choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}]}\r\r'
                b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\r\r'
                b"data: [DONE]\r\r"
            )
            self.wfile.write(b"%x\r\n%s\r\n" % (len(p1), p1))
            self.wfile.flush()
            time.sleep(0.25)
            self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(p2), p2))
            self.wfile.flush()
            self.close_connection = True
            return
        if mode == "split_crlf":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            parts = (
                b'data: {"choices": [\r',
                b'\ndata: {"delta": {"content": "hi"}, "finish_reason": "stop"}]}\r\n\r\n',
                b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\r',
                b'\n\r\ndata: [DONE]\r',
                b'\n\r\n',
            )
            for part in parts:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(part), part))
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            self.close_connection = True
            return
        if mode == "finish_error":
            self._send_cl(
                b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n'
                b'data: {"choices": [{"delta": {}, "finish_reason": "error"}]}\n\n'
                b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}\n\n'
                b"data: [DONE]\n\n"
            )
            return
        if mode == "no_content":
            self._send_cl(
                b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
                b'data: {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}\n\n'
                b"data: [DONE]\n\n"
            )
            return
        delta_key = "reasoning_content" if mode == "reasoning_only" else "content"
        events = (
            f'data: {{"choices": [{{"delta": {{"{delta_key}": "hi"}}}}]}}\n\n'.encode()
            + b'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}\n\n'
            + b'data: {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10, '
              b'"prompt_tokens_details": {"cached_tokens": 75}}}\n\n'
        )
        if mode == "no_done":
            self._send_cl(events)
        elif mode == "unterminated_event":
            self._send_cl(events + b"data: [DONE]\n")
        elif mode == "bom_ok":
            self._send_cl(b"\xef\xbb\xbf" + events + b"data: [DONE]\n\n")
        elif mode == "short_cl":
            payload = events + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload) + 50))
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            self.close_connection = True
        elif mode in ("conflicting_cl", "vtab_cl", "huge_cl"):
            payload = events + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            if mode == "conflicting_cl":
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Length", str(len(payload) + 1))
            elif mode == "vtab_cl":
                self.send_header("Content-Length", f"\x0b{len(payload)}")
            else:
                self.send_header("Content-Length", "9" * 4401)
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()
            self.close_connection = True
        elif mode in ("cut_chunked_after_done", "zero_only_chunk", "bad_sep_chunk", "plus_zero_chunk",
                      "hex_prefix_zero_chunk", "empty_ext_chunk", "empty_ext_trail_chunk", "empty_ext_mid_chunk",
                      "quoted_ext_garbage_chunk", "quoted_ext_vtab_chunk", "quoted_ext_semi_ok",
                      "bad_trailer_chunk", "te_ws_cut", "te_and_cl"):
            payload = events + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked " if mode == "te_ws_cut" else "chunked")
            if mode == "te_and_cl":
                self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            ext = {
                "empty_ext_chunk": b";",
                "empty_ext_trail_chunk": b";ok;",
                "empty_ext_mid_chunk": b";;x",
                "quoted_ext_garbage_chunk": b';ok;note="a"b"',
                "quoted_ext_vtab_chunk": b';ok;note="a\x0bb"',
                "quoted_ext_semi_ok": b';ok;note="a;b"',
            }.get(mode, b"")
            sep = b"XX" if mode == "bad_sep_chunk" else b"\r\n"
            tail = {
                "cut_chunked_after_done": b"",
                "te_ws_cut": b"",
                "zero_only_chunk": b"0",
                "bad_sep_chunk": b"0\r\n\r\n",
                "plus_zero_chunk": b"+0\r\n\r\n",
                "hex_prefix_zero_chunk": b"0x0\r\n\r\n",
                "empty_ext_chunk": b"0\r\n\r\n",
                "empty_ext_trail_chunk": b"0\r\n\r\n",
                "empty_ext_mid_chunk": b"0\r\n\r\n",
                "quoted_ext_garbage_chunk": b"0\r\n\r\n",
                "quoted_ext_vtab_chunk": b"0\r\n\r\n",
                "quoted_ext_semi_ok": b"0\r\n\r\n",
                "bad_trailer_chunk": b"0\r\nbad-trailer\r\n\r\n",
                "te_and_cl": b"0\r\n\r\n",
            }[mode]
            self.wfile.write(b"%x%s\r\n%s%s%s" % (len(payload), ext, payload, sep, tail))
            self.wfile.flush()
            self.close_connection = True
        else:
            self._send_cl(events + b"data: [DONE]\n\n")

    def _send_cl(self, payload):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(payload)
        self.wfile.flush()
        self.close_connection = True


class BenchStreams(unittest.TestCase):
    def _start(self, mode="ok"):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockSSE)
        srv.mode, srv.requests = mode, []
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        return srv, f"http://127.0.0.1:{srv.server_port}"

    def test_rejects_incomplete_truncated_errored_and_empty_sse(self):
        cases = (
            ("no_done", "before [DONE]", False),
            ("unterminated_event", "unterminated SSE event", False),
            ("short_cl", "truncated HTTP response", False),
            ("conflicting_cl", "invalid Content-Length", False),
            ("vtab_cl", "invalid Content-Length", False),
            ("huge_cl", "invalid Content-Length", False),
            ("te_and_cl", "invalid Transfer-Encoding", False),
            ("te_ws_cut", "IncompleteRead", False),
            ("cut_chunked_after_done", "IncompleteRead", False),
            ("zero_only_chunk", "IncompleteRead", False),
            ("bad_sep_chunk", "IncompleteRead", False),
            ("plus_zero_chunk", "IncompleteRead", False),
            ("hex_prefix_zero_chunk", "IncompleteRead", False),
            ("empty_ext_chunk", "IncompleteRead", False),
            ("empty_ext_trail_chunk", "IncompleteRead", False),
            ("empty_ext_mid_chunk", "IncompleteRead", False),
            ("quoted_ext_garbage_chunk", "IncompleteRead", False),
            ("quoted_ext_vtab_chunk", "IncompleteRead", False),
            ("bad_trailer_chunk", "IncompleteRead", False),
            ("error", "2 of 2 streams failed, first: RuntimeError(\"stream error: {'message': 'engine failure'}\")", True),
            ("bom_error", "2 of 2 streams failed, first: RuntimeError(\"stream error: {'message': 'bom failure'}\")", True),
            ("cr_error", "2 of 2 streams failed, first: RuntimeError(\"stream error: {'message': 'cr failure'}\")", True),
            ("finish_error", "2 of 2 streams failed, first: RuntimeError(\"stream finished with finish_reason='error'\")", True),
            ("no_content", "no output tokens", False),
        )
        for mode, expected, exact in cases:
            _, url = self._start(mode)
            with self.assertRaises(SystemExit, msg=mode) as ctx:
                S.run(url, "deepseek", "code", 2, 16)
            if exact:
                self.assertEqual(str(ctx.exception), expected, mode)
            else:
                self.assertIn(expected, str(ctx.exception), mode)

    def test_cr_only_timing_and_split_crlf(self):
        _, url = self._start("cr_delayed")
        res = S.run(url, "deepseek", "code", 1, 16)
        self.assertLess(res["stream_tok_s"], 20.0)
        _, url2 = self._start("split_crlf")
        res2 = S.run(url2, "deepseek", "code", 2, 16)
        self.assertEqual(res2["finish_reasons"], {"stop": 2})

    def test_rejects_truncated_sse_through_gateway_and_balances_mixed(self):
        sys.path.insert(0, str(ROOT))
        import gateway as G  # noqa: E402
        for mode, expected, exact in (
            ("short_cl", "IncompleteRead", False),
            ("conflicting_cl", "502", False),
            ("vtab_cl", "502", False),
            ("huge_cl", "502", False),
            ("te_and_cl", "502", False),
            ("te_ws_cut", "IncompleteRead", False),
            ("cut_chunked_after_done", "IncompleteRead", False),
            ("zero_only_chunk", "IncompleteRead", False),
            ("bad_sep_chunk", "IncompleteRead", False),
            ("plus_zero_chunk", "IncompleteRead", False),
            ("hex_prefix_zero_chunk", "IncompleteRead", False),
            ("empty_ext_chunk", "IncompleteRead", False),
            ("empty_ext_trail_chunk", "IncompleteRead", False),
            ("empty_ext_mid_chunk", "IncompleteRead", False),
            ("quoted_ext_garbage_chunk", "IncompleteRead", False),
            ("quoted_ext_vtab_chunk", "IncompleteRead", False),
            ("bad_trailer_chunk", "IncompleteRead", False),
            ("bom_error", "2 of 2 streams failed, first: RuntimeError(\"stream error: {'message': 'bom failure'}\")", True),
            ("cr_error", "2 of 2 streams failed, first: RuntimeError(\"stream error: {'message': 'cr failure'}\")", True),
        ):
            srv, _ = self._start(mode)
            router = G.Router([f"127.0.0.1:{srv.server_port}"])
            gw = G.Server(("127.0.0.1", 0), type("H", (G.Handler,), {"router": router}))
            threading.Thread(target=gw.serve_forever, daemon=True).start()
            self.addCleanup(lambda g=gw: (g.shutdown(), g.server_close()))
            with self.assertRaises(SystemExit, msg=f"gateway:{mode}") as ctx:
                S.run(f"http://127.0.0.1:{gw.server_port}", "deepseek", "code", 2, 16)
            if exact:
                self.assertEqual(str(ctx.exception), expected, f"gateway:{mode}")
            else:
                self.assertIn(expected, str(ctx.exception), f"gateway:{mode}")

        s1, _ = self._start("ok")
        s2, _ = self._start("ok")
        router = G.Router([f"127.0.0.1:{s1.server_port}", f"127.0.0.1:{s2.server_port}"])
        gw = G.Server(("127.0.0.1", 0), type("H", (G.Handler,), {"router": router}))
        threading.Thread(target=gw.serve_forever, daemon=True).start()
        self.addCleanup(lambda g=gw: (g.shutdown(), g.server_close()))
        res = S.run(f"http://127.0.0.1:{gw.server_port}", "deepseek", "mixed", 8, 16, unique_prefix=True)
        self.assertEqual(res["streams"], 8)
        self.assertEqual(len(s1.requests) + len(s2.requests), 8)

    def test_valid_run_reports_tails_finish_reasons_and_cache_pct(self):
        for mode in ("ok", "bom_ok", "quoted_ext_semi_ok"):
            _, url = self._start(mode)
            res = S.run(url, "deepseek", "code", 4, 16)
            for key in ("streams", "task", "total_tok_s", "stream_tok_s", "stream_p10_tok_s",
                        "stream_p90_tok_s", "first_token_s", "first_token_p90_s", "finish_reasons"):
                self.assertIn(key, res)
            self.assertEqual(res["finish_reasons"], {"stop": 4})
            self.assertEqual(res["cached_prompt_pct"], 75.0)

    def test_mixed_multi_url_sampled_thinking_and_unique_prefix(self):
        s1, u1 = self._start("reasoning_only")
        s2, u2 = self._start("reasoning_only")
        res = S.run(u1, "deepseek", "mixed", 4, 16, urls=[u1, u2], sampled=2, thinking=True, unique_prefix=True)
        self.assertEqual(res["streams"], 4)
        self.assertEqual(res["task"], "mixed")
        self.assertEqual(res["per_url"], {u1: 2, u2: 2})
        all_prefixes = []
        for s in (s1, s2):
            self.assertEqual(len(s.requests), 2)
            prompts = [r["messages"][0]["content"] for r in s.requests]
            self.assertTrue(any("LRU cache" in p for p in prompts))
            self.assertTrue(any("bicycle" in p for p in prompts))
            self.assertTrue(all(p.startswith("[run ") for p in prompts))
            all_prefixes.extend(p.split("] ", 1)[0] for p in prompts)
            self.assertTrue(all(r["chat_template_kwargs"]["enable_thinking"] is True for r in s.requests))
            self.assertEqual(sorted(r["temperature"] for r in s.requests), [0.0, 0.6])
        self.assertEqual(len(set(all_prefixes)), 4)

    def test_mixed_task_balance_across_small_and_uneven_counts(self):
        for k in (1, 2, 3):
            for n in (2, 3, 4, 6, 7, 128):
                tasks = S._mixed_tasks(n, k)
                self.assertEqual(len(tasks), n)
                c = tasks.count("code")
                p = tasks.count("prose")
                self.assertLessEqual(abs(c - p), 1, (k, n, tasks))
                if n % 2 == 0:
                    self.assertEqual(c, p, (k, n, tasks))

    def test_cli_validation_rejects_bad_inputs(self):
        for bad in (
            ["--url", "/"],
            ["--url", "http://127.0.0.1:8001#"],
            ["--url", "http://127.0.0.1:8001?"],
            ["--url", "http://127.0.0.1:8001/a b"],
            ["--url", "http://127.0.0.1:"],
            ["--url", "http://127.0.0.1:+8001"],
            ["--url", "http://user:pass@127.0.0.1:8001"],
            ["--url", "http://127.0.0.1:8001/%ZZ"],
            ["--url", "http://%ZZ.invalid:8000"],
            ["--url", "http://host%2:123"],
            ["--url", "http://host:abc:8001"],
            ["--url", "http://a..b.invalid:8001"],
            ["--urls", " , "],
            ["--urls", "http://127.0.0.1:8001,/"],
            ["--tasks", " , "],
            ["--tasks", "bogus"],
            ["--streams", "0"],
            ["--streams", "-2"],
            ["--max-tokens", "0"],
            ["--repeats", "0"],
            ["--temperature", "-1"],
            ["--temperature", "nan"],
            ["--temperature", "inf"],
            ["--sampled", "-1"],
        ):
            with self.assertRaises(SystemExit, msg=repr(bad)):
                S.parse_args(bad)
        import contextlib
        import io
        for argv in (
            ["--url", "user:supersecret@host:8001"],
            ["--url", "http://user:supersecret@host\uff1a8001"],
            ["--urls", "http://user:supersecret,other@host:8001"],
        ):
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf), self.assertRaises(SystemExit, msg=repr(argv)):
                S.parse_args(argv)
            self.assertNotIn("supersecret", buf.getvalue())
        with self.assertRaises(ValueError) as ctx:
            S._check_url("http://user:supersecret@127.0.0.1:8001")
        self.assertNotIn("supersecret", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
