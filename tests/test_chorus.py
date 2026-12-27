"""python3 -m unittest discover tests   (no GPU, no network, no vLLM)"""
import http.server
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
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

    def test_one_greedy_stream_follows_acceptance(self):
        self.assertEqual([width(batch(1, a, 0)) for a in (1, 3, 5, 7)], [3, 5, 7, 7])
        self.assertEqual([width(batch(1, a, 1.0)) for a in (1, 3, 5, 7)], [3, 5, 7, 7])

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
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{}")
            env = {"PATH": os.environ["PATH"], "MODEL_DIR": d, "CACHE_DIR": d, "DRYRUN": "1", **env}
            r = subprocess.run(["bash", str(ROOT / "serve.sh")], env=env, capture_output=True, text=True)
            return r.returncode, shlex.split(r.stdout)

    def test_host_memory_is_off_unless_asked_for(self):
        for env in ({}, {"KV_RAM": "0"}):
            code, cmd = self.serve(**env)
            self.assertEqual((code, cmd[cmd.index("--shm-size") + 1], [x for x in cmd if x.startswith("--kv-")]), (0, "32g", ["--kv-cache-dtype"]))
            self.assertNotIn("VLLM_MOET_KV_SWAP_ASYNC=1", cmd)

    def test_host_memory(self):
        code, cmd = self.serve(KV_RAM="64")
        after = lambda flag: cmd[cmd.index(flag) + 1]
        self.assertEqual((code, after("--shm-size"), after("--kv-offloading-size")), (0, "100g", "64"))
        self.assertIn("VLLM_MOET_KV_SWAP_ASYNC=1", cmd)
        self.assertEqual(json.loads(after("--kv-transfer-config"))["kv_connector"], "OffloadingConnector")
        for bad in ("64G", "-1", "6.4"):
            self.assertNotEqual(self.serve(KV_RAM=bad)[0], 0)

    def test_eight_cards_dry_run_starts_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{}")
            for tool in ("docker", "curl"):   # stand-ins: a dry run may call neither
                Path(d, tool).write_text(f"#!/bin/sh\necho {tool} >> {d}/called\nexit 1\n")
                Path(d, tool).chmod(0o755)
            env = {"PATH": f"{d}:{os.environ['PATH']}", "MODEL_DIR": d, "CACHE_DIR": d, "DRYRUN": "1"}
            r = subprocess.run(["bash", str(ROOT / "serve-8-cards.sh")], env=env, capture_output=True, text=True, timeout=30)
            a, b, gateway = r.stdout.splitlines()
            self.assertEqual((r.returncode, Path(d, "called").exists()), (0, False))
        self.assertTrue("chorus-a" in a and ":8001:" in a and "chorus-b" in b and ":8002:" in b)
        self.assertTrue(gateway.startswith("python3 gateway.py --backends 127.0.0.1:8001,127.0.0.1:8002"))
        self.assertNotIn("--forget-s", gateway)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{}")
            env = {"PATH": os.environ["PATH"], "MODEL_DIR": d, "CACHE_DIR": d, "DRYRUN": "1", "KV_RAM": "64"}
            r = subprocess.run(["bash", str(ROOT / "serve-8-cards.sh")], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0)
            self.assertIn("--forget-s 86400", r.stdout.splitlines()[2])

    def test_trap(self):
        loop = "if (++spins > (1u << 27)) { atomicOr(timeout_flag, 1u << threadIdx.x); break; }\n"
        out = T.patch(loop * 7)
        self.assertEqual((out.count("__trap();"), out.count("break;")), (7, 0))
        with self.assertRaises(SystemExit):
            T.patch(loop * 6)

    def test_gpus_validation(self):
        self.assertEqual(self.serve(GPUS="0,1,2,3")[0], 0)
        self.assertEqual(self.serve(GPUS="GPU-a,GPU-b,GPU-c,GPU-d")[0], 0)
        self.assertEqual(self.serve(GPUS="")[0], 0)
        for bad in ("0,0,1,2", "0,1,2,", ",1,2,3", "0, 1,2,3", "0,1,2", ",,,", "   "):
            self.assertNotEqual(self.serve(GPUS=bad)[0], 0, bad)

    def test_eight_cards_cleans_up_first_container_and_enforces_timeout(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{}")
            # chorus-a succeeds, chorus-b fails: docker rm -f chorus-a must be called
            Path(d, "docker").write_text(
                f"#!/bin/sh\necho \"$*\" >> {d}/docker.log\n"
                "case \"$*\" in *chorus-b*) exit 1 ;; esac\nexit 0\n"
            )
            Path(d, "docker").chmod(0o755)
            env = {"PATH": f"{d}:{os.environ['PATH']}", "MODEL_DIR": d, "CACHE_DIR": d}
            r = subprocess.run(["bash", str(ROOT / "serve-8-cards.sh")], env=env, capture_output=True, text=True, timeout=30)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("rm -f chorus-a", Path(d, "docker.log").read_text())

        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{}")
            Path(d, "docker").write_text("#!/bin/sh\ncase \"$1\" in inspect) echo true ;; esac\nexit 0\n")
            Path(d, "curl").write_text("#!/bin/sh\nexit 7\n")
            for tool in ("docker", "curl"):
                Path(d, tool).chmod(0o755)
            env = {"PATH": f"{d}:{os.environ['PATH']}", "MODEL_DIR": d, "CACHE_DIR": d, "WAIT_TIMEOUT_S": "1"}
            r = subprocess.run(["bash", str(ROOT / "serve-8-cards.sh")], env=env, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("not ready after 1s", r.stderr)
            r_bad = subprocess.run(["bash", str(ROOT / "serve-8-cards.sh")], env={**env, "WAIT_TIMEOUT_S": "0", "DRYRUN": "1"}, capture_output=True, text=True, timeout=15)
            self.assertNotEqual(r_bad.returncode, 0)

    def test_install_guards_survive_optimize(self):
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
        out = I.patch(sample)
        compile(out, "scheduler.py", "exec")
        self.assertIn("_feedback.width(", out)
        self.assertIn("_feedback.observe(", out)
        with self.assertRaises(SystemExit):
            I.patch("class Scheduler(SchedulerInterface):\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d, "scheduler.py")
            p.write_text(sample)
            r = subprocess.run([sys.executable, "-O", "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'docker')!r}); import install; from pathlib import Path; install.install(Path({str(p)!r}))"], capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("unexpected scheduler.py sha256", r.stderr)


class StreamsBench(unittest.TestCase):
    def start_mock(self, send_done=True):
        seen = []
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                delta = {"reasoning_content": "think"} if body.get("chat_template_kwargs", {}).get("enable_thinking") else {"content": "ok"}
                for ev in (
                    {"choices": [{"delta": delta, "finish_reason": None}]},
                    {"choices": [{"delta": {}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 50}}},
                ):
                    self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\n")
                if send_done:
                    self.wfile.write(b"data: [DONE]\n\n")
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return f"http://127.0.0.1:{s.server_port}", seen

    def test_multi_url_mixed_sampled_and_unique_prefix(self):
        u1, seen1 = self.start_mock()
        u2, seen2 = self.start_mock()
        row = S.run(u1, "deepseek", "mixed", 8, 64, urls=[u1, u2], sampled=2, unique_prefix=True)
        self.assertEqual(row["per_url"], {u1: 4, u2: 4})
        self.assertEqual(row["finish_reasons"], {"stop": 8})
        self.assertEqual(row["cached_prompt_pct"], 50.0)
        for k in ("stream_p10_tok_s", "stream_p90_tok_s", "first_token_p90_s"):
            self.assertIn(k, row)
        # balanced code/prose on each backend
        for seen in (seen1, seen2):
            codes = sum("LRU cache" in m["messages"][0]["content"] for m in seen)
            self.assertEqual(codes, 2)
        all_reqs = seen1 + seen2
        self.assertEqual(sum(r["temperature"] == 0.6 for r in all_reqs), 2)
        prefixes = {r["messages"][0]["content"].split("] ", 1)[0] for r in all_reqs}
        self.assertEqual(len(prefixes), 8)

    def test_missing_done_fails_loudly(self):
        u, _ = self.start_mock(send_done=False)
        with self.assertRaises(SystemExit):
            S.run(u, "deepseek", "code", 1, 32)

    def test_parse_args(self):
        a, urls, tasks, streams = S.parse_args(["--urls", "http://127.0.0.1:8001,http://127.0.0.1:8002", "--streams", "64,128", "--tasks", "mixed", "--sampled", "1", "--unique-prefix"])
        self.assertEqual((urls, tasks, streams, a.sampled, a.unique_prefix), (["http://127.0.0.1:8001", "http://127.0.0.1:8002"], ["mixed"], [64, 128], 1, True))
        self.assertEqual(S.mixed_tasks(8, 1), ["code", "code", "prose", "prose", "code", "code", "prose", "prose"])


if __name__ == "__main__":
    unittest.main()
