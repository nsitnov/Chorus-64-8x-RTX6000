# Follow-Up Hardening & GPU Experiment Notes (Draft PR #2)

> *Draft discussion document branched cleanly on top of `dfe5e5d` (after `89af7d1` `KV_RAM` and `dfe5e5d`). Drop this file before merging if you want to keep only the code and test changes.*

Thanks for picking up the first three fixes in `dfe5e5d` and shipping `KV_RAM=64` in `89af7d1` — those 782K return numbers (`26.09 s -> 1.96 s`) are great. This Draft PR collects the **remaining locally verified hardening/benchmark fixes** cleanly rebased on `dfe5e5d`, plus the **open GPU/serving experiments** still worth measuring on your 4×/8× RTX PRO 6000 hardware.

---

## 1. Remaining Locally Verified Code & Test Changes (No GPU Required)

| File | What's not yet in `main` (`dfe5e5d`) | Tests |
|---|---|---|
| [`gateway.py`](gateway.py) | Exclude unhealthy (`up=False`) backends in `order()`/`acquire_gen()` instead of sorting them last (matching `gateway.py:7-8`); validate backend addresses (decimal ports, IDNA, no credentials); reject invalid raw request lines (method tokens, fragments, bad percent-escapes, malformed HTTP versions, control/non-ASCII bytes) before stdlib parsing; validate upstream `Content-Length` (conflicting/non-decimal) and chunked framing (hex sizes, non-empty extensions, CRLF separators, well-formed trailers); make backend pick + `running` increment + request generation atomic (`acquire_gen()`, preserved across retries) so delayed `5xx`, disconnects, or upstream truncation cannot erase newer successes and `4xx`/client cancels keep affinity intact; handle `204`/`304`; mark non-200 health probes down without blocking on a body. | [`tests/test_gateway.py`](tests/test_gateway.py) |
| [`bench/streams.py`](bench/streams.py) | Full SSE event parsing (leading UTF-8 BOM, `\r`/`\n`/`\r\n` with immediate CR dispatch) + strict HTTP framing drain (conflicting/short `Content-Length`, hex chunk sizes/extensions/separators/trailers); add `--urls` (simultaneous `64+64` direct), `--tasks mixed` (aggregate-balanced code+prose), `--temperature`, `--sampled N`, `--thinking`, `--unique-prefix` (per-stream cache buster), CLI/URL validation, `p10`/`p90` tails, `finish_reasons`, `per_url`, and `cached_prompt_pct`. | [`tests/test_chorus.py`](tests/test_chorus.py) |
| [`bench/kv_return.py`](bench/kv_return.py) | Reuse strict SSE/HTTP framing and URL validation from `bench/streams.py`, switch to `time.monotonic()`, and distinguish unavailable `cached_tokens` telemetry (`None`) from explicit zero hits (`0`) so missing `[DONE]`, short/conflicting `Content-Length`, malformed chunks, SSE errors, `finish_reason="error"`, or empty output fail loudly. | [`tests/test_kv_return.py`](tests/test_kv_return.py) |
| [`serve.sh`](serve.sh) | Reject duplicate or empty entries and whitespace in `GPUS` (preserving UUIDs and default `0,1,2,3`), and expand optional empty arrays (`CAPS`, `KV`, `NUMA_ARGS`) safely on Bash 3.2+ while keeping `KV_RAM` intact. | [`tests/test_chorus.py`](tests/test_chorus.py) |
| [`serve-8-cards.sh`](serve-8-cards.sh) | Validate `WAIT_TIMEOUT_S` (`1..99999999`) before launching containers; enforce the readiness deadline strictly (curl exit `0` + HTTP `200`, bounded `docker inspect` via `timeout`, capped sleeps); remove `chorus-a` if `chorus-b` fails to start; keep your `DRYRUN=1` output intact. | [`tests/test_chorus.py`](tests/test_chorus.py) |
| [`docker/install.py`](docker/install.py) | Replace `assert` with unconditional `SystemExit` guards (matching [`docker/trap_on_timeout.py`](docker/trap_on_timeout.py)) so `python -O` cannot skip SHA-256 or anchor checks, and expose `patch()`/`install()` for tests. | [`tests/test_chorus.py`](tests/test_chorus.py) |

*`docker/feedback.py` and all GPU/kernel switches in `serve.sh` remain untouched.*

---

## 2. Open GPU & Serving Experiments for 4× / 8× RTX PRO 6000

Ranked by signal-to-effort ratio.

### 2.1 Static `SCHEDULE` vs. Adaptive Runtime CUDA Graph Coverage for `K=3` *(highest-signal lead)*

- **Observation:** [`serve.sh`](serve.sh) (`SPEC`) and [`docker/feedback.py`](docker/feedback.py) declare:
  ```python
  SCHEDULE = [[1, 1, 7], [2, 2, 3], [3, 4, 5], [5, 48, 7], [49, 64, 5]]
  ```
  In the static schedule, `K=3` (`query_len=4`) only appears up to batch size **2**, whereas `feedback.width()` selects `K=3` up to batch size **64**.
- **Hypothesis to verify on `r43`:** Upstream vLLM's `get_decode_cudagraph_query_lens()` ([`vllm/config/vllm.py`](https://docs.vllm.ai/en/v0.34.0/api/vllm/config/vllm/), [`cudagraph_utils.py`](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/worker/gpu/cudagraph_utils/)) derives the maximum batch size per uniform-decode query length from the *static* schedule — mapping this `SCHEDULE` to `{4: 2, 6: 64, 8: 48}`. Meanwhile, [`tests/test_chorus.py`](tests/test_chorus.py) checks only `n * (width + 1) <= 384`, not actual graph existence or replay. Whether `dsv41-r43` replays a uniform FULL decode CUDA graph for `K=3` at `C > 2` is experimental until traced on the pinned image.
- **Experiment:** On `dsv41-r43`, dump the resolved uniform-decode CUDA graph inventory at startup and trace actual dispatch during prose decoding (`K=3`) at `C = 8, 16, 32, 64`: selected `K`, verified draft count, graph mode (FULL vs PIECEWISE/eager), replayed batch/row shape, GPU step time, and accepted tokens/step.

### 2.2 Marginal Acceptance Beyond Position 5 (`extra67`)

- **Observation:** [`docker/feedback.py`](docker/feedback.py) updates only `min(3, accepted)` (`_ds_p3`) and `min(5, accepted)` (`_ds_p5`). Accepting `5/7` drafts and accepting `7/7` drafts produce identical updates (`p3` sees `3`, `p5` sees `5`).
- **Why it matters:** In [`results/fixed-width-sweep.csv`](results/fixed-width-sweep.csv) at `C=32`, moving from `K=5` to `K=7` changed editing by **+9.13%** (`3,189.8 -> 3,481.0`), code by **+1.08%** (`2,603.2 -> 2,631.4`), and prose by **−9.55%** (`1,417.3 -> 1,281.9`). The controller cannot currently observe whether positions 6 and 7 pay for the extra verify rows.
- **Experiment:** First collect telemetry only (policy unchanged): when `drafted >= 7`, track `extra67 = max(0, min(accepted, 7) - 5)` alongside measured step time per `(batch_size, K)`, then evaluate gating `K=7` on `E[tokens | K] / E[step_time | K]`.

### 2.3 Same-Build (`r43` vs `r43`) Controller Ablation, Lone Greedy `C=1`, and Batch Composition

- **Observation 1 (attribution gap):** [`results/streams.csv`](results/streams.csv) compares `r40` / 8-seq / fixed `K=5` against `r43` / 64-seq / adaptive width, combining engine upgrade, concurrency/queue removal, graph config, and adaptive width.
- **Observation 2 (`C=1` greedy rule):** In [`docker/feedback.py`](docker/feedback.py), at `n == 1` with `temperature == 0`, any `p3 >= 1.75` selects `K=7` regardless of `_ds_p5` (`K=5` is unreachable). A stream consistently accepting 2 drafts converges near `p3=2, p5=2` and stays at `K=7`.
- **Observation 3 (mixed-step averaging & stale `p5`):** [`docker/install.py`](docker/install.py) passes all keys in `num_scheduled_tokens` into `feedback.width()`. In upstream vLLM ([`scheduler.py`](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/core/sched/scheduler/)), `num_scheduled_tokens` includes newly admitted/prefilling requests, which contribute defaults `2.0`/`3.5` and dilute established decode averages. Separately, while `K=3` is active, `_ds_p5` stops updating (`K=3` does **not** lock the controller since `_ds_p3` recovers to `>= 1.75`, but `_ds_p5` can lag on prose→code shifts).
- **Experiment:** On identical `r43` weights, graphs, and `--max-num-seqs 64` (overriding *only* runtime width selection so captured graphs and KV budget stay fixed), compare:
  1. Current adaptive controller (`C = 1, 8, 16, 32, 48, 64`).
  2. Forced `K=5` (`C = 1, 8, 16, 32, 48, 64`).
  3. Forced `K=7` (**`C <= 48` only** — `64 × 8 = 512` exceeds the 384-row graph and P2P limit).
  4. `C=1` greedy with the normal `_ds_p5` gate restored (and separately, excluding unfinished prefills from acceptance averaging while retaining the full active count for the 384-row budget).

  Log actual `K` histogram, acceptance per position, graph dispatch, and step time alongside throughput so controller attribution is grounded in step telemetry.

### 2.4 Short-Prompt TTFT Inversion & p90 Reversal in Real Traffic

- **Observation:** In [`results/real-traffic.csv`](results/real-traffic.csv):
  - `0–8K`: **1,847 ms** p50 TTFT / **4,055 ms** p90 on **990** median new tokens (`4,521` answers).
  - `8–32K`: **255 ms** p50 TTFT / **5,565 ms** p90 on **2,983** median new tokens (`2,492` answers).
  - The shortest bucket's median TTFT is **7.24× slower** than `8–32K` despite ~3× fewer median new tokens — and slower than `512–888K` (`1,667 ms`) — while the ordering **reverses at p90** (`8–32K` has the worst p90 of all 7 buckets).
- **Note:** Production traffic ran through your own gateway (not [`gateway.py`](gateway.py)), and `18,802` vision prompts have no per-bucket split in the CSV.
- **Experiment:** Cross-tabulate gateway logs by `prompt_bucket × image_present × cached_token_fraction × thinking_enabled × active_requests × backend`, separating ingress/queue wait from vision/prefill time and first visible content token.

### 2.5 Simultaneous 8-Card Scaling (`64+64` Direct vs `128` Gateway), Sampled Paths, & `KV_RAM=64` Follow-Ups

- **Observation 1 (8-card & sampled paths):** [`README.md`](README.md) notes both TP4 servers have not been benchmarked under simultaneous full load (with or without `KV_RAM=64`). Also, [`serve.sh`](serve.sh) enables `VLLM_MOET_SHARDED_MARKOV=1` and `VLLM_MOET_SHARDED_VERIFY=1`, which in [vLLM-Moet's SM120 docs](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/dsv41-sm120.md) use greedy-specific fast paths — all-greedy runs can hide step-time shifts when sampled requests enter a batch.
- **Observation 2 (`KV_RAM=64` follow-ups from `89af7d1`):**
  - In [`results/kv-ram.csv`](results/kv-ram.csv), cold `new` prefill added **`+1.33 s` at 100K** (`2.56 -> 3.89 s`, `+52%`), `+0.96 s` at 401K (`11.43 -> 12.39 s`, `+8.4%`), and `+0.69 s` at 782K (`26.11 -> 26.80 s`, `+2.6%`) — worth checking whether pre-touching the `/dev/shm` offload pool eliminates a first-touch page-fault penalty.
  - In [`results/kv-ram-speed.csv`](results/kv-ram-speed.csv), `code` ran `1,422.4 -> 1,287.1` (`−9.5%`) at `C=8` and `2,708.7 -> 2,473.8` (`−8.7%`) at `C=32` (README notes run-to-run variance). Since [`serve.sh`](serve.sh) sets `"offload_prompt_only": false`, comparing `"offload_prompt_only": true` vs `false` over repeated runs — and benchmarking both sockets simultaneously at `KV_RAM=64` (~610 GB of 768 GB host RAM) — would confirm whether continuous decode offload costs throughput at high concurrency.
- **Commands using the extended [`bench/streams.py`](bench/streams.py) in this PR:**
  ```bash
  # 1. Socket baselines (isolated)
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 64 --tasks code,prose,mixed --unique-prefix --repeats 3
  python3 bench/streams.py --url http://127.0.0.1:8002 --streams 64 --tasks code,prose,mixed --unique-prefix --repeats 3

  # 2. Simultaneous 64+64 direct (isolates host NUMA / PCIe / Engram / KV_RAM contention: eta = T_direct / (T_A + T_B))
  python3 bench/streams.py --urls http://127.0.0.1:8001,http://127.0.0.1:8002 --streams 128 --tasks code,prose,mixed --unique-prefix --repeats 3

  # 3. Simultaneous 128 through gateway (verify per-backend task split in server logs)
  python3 bench/streams.py --url http://127.0.0.1:8000 --streams 128 --tasks code,prose,mixed --unique-prefix --repeats 3

  # 4. Greedy vs 1 sampled stream injected vs all sampled (checks SHARDED_VERIFY batch fast path)
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 32 --tasks code --unique-prefix --repeats 3
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 32 --tasks code --sampled 1 --unique-prefix --repeats 3
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 32 --tasks code --temperature 0.6 --unique-prefix --repeats 3
  ```

---

## 3. Upstream `vLLM-Moet` Notes & Optional External Leads

- **Post-`r43` BF16 replica GEMM SASS patcher *(kernel-level lead only — end-to-end impact unmeasured)*:** [`kacper-daftcode/vLLM-Moet@802980c0`](https://github.com/kacper-daftcode/vLLM-Moet/commit/802980c0848217fdfdc8c76380c7054534af3212) / [`tools/dsv41_sm120/README.md`](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/tools/dsv41_sm120/README.md) (`patch_dsv41_so_sasskit.py`). Chorus enables `VLLM_MOET_BF16_GEMM_SITES=indexer,wk,router` ([`serve.sh`](serve.sh)); upstream reports +7.5% to +15.1% bit-exact kernel-level gains on the served `weights_proj` shape (up to +23.2% at `N=16384`). End-to-end gain on Chorus-64 requires profiling.
- **Rebase reminder for [`docker/trap_on_timeout.py`](docker/trap_on_timeout.py):** Upstream merged the P2P timeout fail-closed fix in [`3355472b`](https://github.com/kacper-daftcode/vLLM-Moet/commit/3355472bddd7358d0900054f3b5fd2353365b350) (from [issue #34](https://github.com/kacper-daftcode/vLLM-Moet/issues/34)). Drop `trap_on_timeout.py` only once the replacement base image demonstrably includes that fix — removing it prematurely would lose the fail-closed timeout guard, while reapplying it to an already-fixed image makes its 7-loop check fail loudly as intended.
- **Startup log sanity check on dual-socket boot:** Verify `ce_v2` (`VLLM_MOET_PREFILL_PIPE_CE_COMM_V2=1`, `VLLM_MOET_CE_COMM_V2_ARENA_MB=48`, matching Moet's 128 GiB BAR1 benchmark in [`docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md`](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md)), `VLLM_MOET_HOST_2M_PTE=uvm`, THP, and NUMA bindings activate as expected under simultaneous 8-card launch.
- **Optional external leads *(not evaluated on Chorus-64 / DeepSeek-V4.1-Flash)*:**
  - [`joshuaswarren/neuralsplice`](https://github.com/joshuaswarren/neuralsplice) *(Apache-2.0, Zig)*: prefix-aware multi-backend LLM router with host-RAM conversation parking and KV handoff — relevant only if scaling beyond two TP4 instances.
  - [`sgl-project/sglang#57122`](https://github.com/sgl-project/sglang/issues/57122): open MoE proposal for test-time TopK norm calibration ("Watch Your Norms", per-token weight calibration under an overridden expert count; the issue author reports Qwen4 tests on an RTX PRO 6000) — orthogonal to DSpark width and untested on DeepSeek-V4.1-Flash.
  - [`NVlabs/nanolize`](https://github.com/NVlabs/nanolize) *(NVIDIA Research)*: behavior-verified codebase slimming for coding-agent contexts — client-side and tangential to serving, included only in case coding agents send large repo contexts to the cluster.
