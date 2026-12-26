"""python3 -m unittest discover tests   (no GPU, no network, no vLLM)"""
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "docker"))
import feedback as F  # noqa: E402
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
        with tempfile.TemporaryDirectory() as d:
            Path(d, "config.json").write_text("{}")
            env = {"PATH": os.environ["PATH"], "MODEL_DIR": d, "CACHE_DIR": d, "DRYRUN": "1", **env}
            r = subprocess.run(["bash", str(ROOT / "serve.sh")], env=env, capture_output=True, text=True)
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

    def test_trap(self):
        loop = "if (++spins > (1u << 27)) { atomicOr(timeout_flag, 1u << threadIdx.x); break; }\n"
        out = T.patch(loop * 7)
        self.assertEqual((out.count("__trap();"), out.count("break;")), (7, 0))
        with self.assertRaises(SystemExit):
            T.patch(loop * 6)


if __name__ == "__main__":
    unittest.main()
