# Optimization & Hardening Notes (Draft Discussion)

> *Draft discussion document included for review in git. Drop this file before merging if you want to keep only the code and test changes.*

We audited `Chorus-64-8x-RTX6000` alongside the pinned `vLLM-Moet:dsv41-r43` documentation/launcher and upstream vLLM scheduler and CUDA-graph paths. Locally reproducible fixes and tests are in this Draft PR; GPU- and workload-dependent hypotheses are framed below as concrete experiments to measure on your 4×/8× RTX PRO 6000 hardware.

---

## 1. Included in This Draft PR (No GPU Required)

| File | Change | Tests |
|---|---|---|
| [`gateway.py`](gateway.py) | Validate backend addresses on startup; preserve upstream truncation on fixed `Content-Length` responses (omit `0\r\n\r\n` when `sent != expected`); exclude `up=False` backends instead of sorting them last; use generation-aware affinity updates so `5xx`, pre-header disconnects, and upstream mid-stream truncation do not pin or erase newer successful mappings (while leaving `4xx` and client cancellations untouched); make backend selection + `running` increment atomic under `Router.lock` and lock `b.up` updates; handle `204`/`304` cleanly; mark non-200 health probes down without blocking on a body. | [`tests/test_gateway.py`](tests/test_gateway.py) |
| [`bench/streams.py`](bench/streams.py) | Parse complete SSE events and drain HTTP framing to EOF so missing `[DONE]`, short `Content-Length`, missing final HTTP chunks, unterminated SSE events, explicit SSE errors, `finish_reason="error"`, and zero-output streams fail loudly; add `--urls` (simultaneous direct `64+64`), `--tasks mixed` (paired code+prose), `--temperature`, `--sampled N`, `--thinking`, and `--unique-prefix` (unique per-stream prefix cache buster); validate CLI flags; report `first_token_p90_s`, `stream_p10_tok_s`, `stream_p90_tok_s`, `finish_reasons`, `per_url` (multi-URL), and `cached_prompt_pct`. | [`tests/test_chorus.py`](tests/test_chorus.py) |
| [`serve.sh`](serve.sh) | Validate `GPUS` names four distinct non-empty IDs (rejects duplicates, trailing commas, empty entries, and whitespace; preserves UUIDs) and expand optional empty arrays (`CAPS`, `NUMA_ARGS`) safely on Bash 3.2+. | [`tests/test_chorus.py`](tests/test_chorus.py) |
| [`serve-8-cards.sh`](serve-8-cards.sh) | Validate `WAIT_TIMEOUT_S` as a positive integer before launching containers; honor `DRYRUN=1` cleanly; enforce the deadline strictly before and during polling (capping `curl --max-time` and `sleep` to remaining time, requiring HTTP `200`); remove `chorus-a` if `chorus-b` fails to launch. | [`tests/test_chorus.py`](tests/test_chorus.py) |
| [`docker/install.py`](docker/install.py) | Replace `assert` with unconditional `SystemExit` guards (matching [`docker/trap_on_timeout.py`](docker/trap_on_timeout.py)) so `python -O` cannot skip SHA-256 or anchor checks, and expose `patch()`/`install()` for unit tests. | [`tests/test_chorus.py`](tests/test_chorus.py) |

*`docker/feedback.py` and all GPU/kernel switches in `serve.sh` are intentionally untouched — changes there belong behind live RTX PRO 6000 measurements.*

---

## 2. Five GPU & Serving Experiments to Run on 4× / 8× RTX PRO 6000

Ranked by signal-to-effort ratio.

### 2.1 Static `SCHEDULE` vs. Adaptive Runtime CUDA Graph Coverage for `K=3` *(highest-signal lead)*

- **Observation:** [`serve.sh`](serve.sh) (`SPEC`) and [`docker/feedback.py`](docker/feedback.py) declare:
  ```python
  SCHEDULE = [[1, 1, 7], [2, 2, 3], [3, 4, 5], [5, 48, 7], [49, 64, 5]]
  ```
  In the static schedule, `K=3` (`query_len=4`) only appears up to batch size **2**, whereas `feedback.width()` selects `K=3` up to batch size **64**.
- **Hypothesis to verify on `r43`:** Upstream vLLM's `get_decode_cudagraph_query_lens()` ([`vllm/config/vllm.py`](https://docs.vllm.ai/en/v0.34.0/api/vllm/config/vllm/), [`cudagraph_utils.py`](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/worker/gpu/cudagraph_utils/)) derives the maximum batch size per uniform-decode query length from the *static* schedule — mapping this `SCHEDULE` to `{4: 2, 6: 64, 8: 48}`. Meanwhile, [`tests/test_chorus.py`](tests/test_chorus.py) checks only `n * (width + 1) <= 384`, not actual graph existence or replay. Whether `dsv41-r43` actually replays a uniform FULL decode CUDA graph for `K=3` at `C > 2` is experimental until traced on the pinned image.
- **Experiment:** On `dsv41-r43`, log the resolved uniform-decode CUDA graph inventory at startup and trace actual dispatch during prose decoding (`K=3`) at `C = 8, 16, 32, 64`: selected `K`, verified draft count, graph mode (FULL vs PIECEWISE/eager), replayed batch/row shape, GPU step time, and accepted tokens/step.

### 2.2 Marginal Acceptance Beyond Position 5 (`extra67`)

- **Observation:** [`docker/feedback.py`](docker/feedback.py) updates only `min(3, accepted)` (`_ds_p3`) and `min(5, accepted)` (`_ds_p5`). Accepting `5/7` drafts and accepting `7/7` drafts produce identical updates (`p3` sees `3`, `p5` sees `5`).
- **Why it matters:** In [`results/fixed-width-sweep.csv`](results/fixed-width-sweep.csv) at `C=32`, moving from `K=5` to `K=7` changed editing by **+9.13%** (`3,189.8 -> 3,481.0`), code by **+1.08%** (`2,603.2 -> 2,631.4`), and prose by **−9.55%** (`1,417.3 -> 1,281.9`). The controller cannot currently observe whether positions 6 and 7 pay for the extra verify rows.
- **Experiment:** First collect telemetry only (policy unchanged): when `drafted >= 7`, track `extra67 = max(0, min(accepted, 7) - 5)` alongside measured step time per `(batch_size, K)`. Use that trace to evaluate gating `K=7` on `E[tokens | K] / E[step_time | K]`.

### 2.3 Same-Build (`r43` vs `r43`) Controller Ablation, Lone Greedy `C=1`, and Batch Composition

- **Observation 1 (attribution gap):** [`results/streams.csv`](results/streams.csv) compares `r40` / 8-seq / fixed `K=5` against `r43` / 64-seq / adaptive width, combining engine upgrade, concurrency/queue removal, graph config, and the adaptive controller.
- **Observation 2 (`C=1` greedy rule):** In [`docker/feedback.py`](docker/feedback.py), at `n == 1` with `temperature == 0`, any `p3 >= 1.75` selects `K=7` regardless of `_ds_p5` (`K=5` is unreachable). A stream consistently accepting 2 drafts converges near `p3=2, p5=2` and stays at `K=7`.
- **Observation 3 (mixed-step averaging & stale `p5`):** [`docker/install.py`](docker/install.py) passes all keys in `num_scheduled_tokens` into `feedback.width()`. In upstream vLLM ([`scheduler.py`](https://docs.vllm.ai/en/v0.34.0/api/vllm/v1/core/sched/scheduler/)), `num_scheduled_tokens` includes newly admitted/prefilling requests, which contribute defaults `2.0`/`3.5` and dilute established decode averages. Separately, while `K=3` is active, `_ds_p5` stops updating (`K=3` does **not** lock the controller since `_ds_p3` still recovers to `>= 1.75`, but `_ds_p5` can lag during prose→code transitions).
- **Experiment:** On identical `r43` weights, graphs, and `--max-num-seqs 64` (overriding *only* runtime width selection so captured graphs and KV budget stay fixed), compare:
  1. Current adaptive controller (`C = 1, 8, 16, 32, 48, 64`).
  2. Forced `K=5` (`C = 1, 8, 16, 32, 48, 64`).
  3. Forced `K=7` (**`C <= 48` only** — `64 × 8 = 512` exceeds the 384-row graph and P2P limit).
  4. `C=1` greedy with the normal `_ds_p5` gate restored (and separately, excluding unfinished prefills from acceptance averaging while retaining the full active count for the 384-row budget).

  Log actual `K` histogram, acceptance per position, graph dispatch, and step time alongside throughput so controller attribution is grounded in step telemetry rather than wall-clock rate alone.

### 2.4 Short-Prompt TTFT Inversion & p90 Reversal in Real Traffic

- **Observation:** In [`results/real-traffic.csv`](results/real-traffic.csv):
  - `0–8K`: **1,847 ms** p50 TTFT / **4,055 ms** p90 on **990** median new tokens (`4,521` answers).
  - `8–32K`: **255 ms** p50 TTFT / **5,565 ms** p90 on **2,983** median new tokens (`2,492` answers).
  - The shortest bucket's median TTFT is **7.24× slower** than `8–32K` despite ~3× fewer median new tokens — and slower than `512–888K` (`1,667 ms`) — while the ordering **reverses at p90** (`8–32K` has the worst p90 of all 7 buckets).
- **Note:** Production traffic ran through your own gateway (not [`gateway.py`](gateway.py)), and `18,802` vision prompts have no per-bucket breakdown in the CSV.
- **Experiment:** Cross-tabulate gateway logs by `prompt_bucket × image_present × cached_token_fraction × thinking_enabled × active_requests × backend`, separating ingress/queue wait from vision/prefill time and first visible content token.

### 2.5 Simultaneous 8-Card Scaling (`64+64` Direct vs `128` Gateway) & Greedy/Sampled Fast Paths

- **Observation:** [`README.md`](README.md) notes both TP4 servers have not been benchmarked under simultaneous full load. Also, [`serve.sh`](serve.sh) enables `VLLM_MOET_SHARDED_MARKOV=1` and `VLLM_MOET_SHARDED_VERIFY=1`, which in [vLLM-Moet's SM120 docs](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/dsv41-sm120.md) use greedy-specific fast paths — all-greedy runs can hide step-time shifts when sampled requests join a batch.
- **Commands using the extended [`bench/streams.py`](bench/streams.py) in this PR:**
  ```bash
  # 1. Socket baselines (isolated)
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 64 --tasks code,prose,mixed --unique-prefix --repeats 3
  python3 bench/streams.py --url http://127.0.0.1:8002 --streams 64 --tasks code,prose,mixed --unique-prefix --repeats 3

  # 2. Simultaneous 64+64 direct (isolates host NUMA / PCIe / Engram contention: eta = T_direct / (T_A + T_B))
  python3 bench/streams.py --urls http://127.0.0.1:8001,http://127.0.0.1:8002 --streams 128 --tasks code,prose,mixed --unique-prefix --repeats 3

  # 3. Simultaneous 128 through gateway (verify per-backend task split in server logs)
  python3 bench/streams.py --url http://127.0.0.1:8000 --streams 128 --tasks code,prose,mixed --unique-prefix --repeats 3

  # 4. Greedy vs 1 sampled stream injected vs all sampled (checks SHARDED_VERIFY batch fast path)
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 32 --tasks code --unique-prefix --repeats 3
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 32 --tasks code --sampled 1 --unique-prefix --repeats 3
  python3 bench/streams.py --url http://127.0.0.1:8001 --streams 32 --tasks code --temperature 0.6 --unique-prefix --repeats 3
  ```
  *Note on gateway mixed runs: `streams.py` pairs `mixed` tasks (`code, code, prose, prose, ...`) to avoid lockstep segregation under 2-backend round-robin, and `--unique-prefix` prepends a unique per-stream prefix to bust both cross-run and within-run prefix caching. Confirm actual per-backend code/prose balance in server logs when running through a gateway.*
- **Optional asymmetric 8-card test (only if future concurrency pressures KV):** Real traffic had 0 preemptions and 96% cached prompt tokens at ≤8 concurrent requests, showing no KV pressure yet. If simultaneous high-concurrency + long-context load ever starts evicting prefixes, testing one 64-stream server paired with one lower-concurrency larger-KV server (routing new conversations by prompt size) is worth comparing.

---

## 3. Upstream `vLLM-Moet` Levers & Rebase Notes

Checked against [`kacper-daftcode/vLLM-Moet`](https://github.com/kacper-daftcode/vLLM-Moet):

1. **Replicated-MLA KV offload is already built into `dsv41-r43`:**
   - [`docs/dsv41-sm120.md`](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/dsv41-sm120.md) and [`docker/sm120/run-dsv41.sh`](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docker/sm120/run-dsv41.sh) support single-copy host-RAM offload (`KV_OFFLOAD_GIB` -> `--kv-offloading-size` + `OffloadingConnector`) and optional NVMe tiering (`KV_OFFLOAD_FS_DIR` -> `TieringOffloadingSpec`). Not needed at ≤8 concurrent requests (0 preemptions), and subject to the ~480 GB host memory footprint from dual Engram instances, but already available in the pinned image if heavier 64-stream long-context traffic triggers KV evictions.
2. **Post-`r43` BF16 replica GEMM SASS patcher *(kernel-level lead only — end-to-end impact unmeasured)*:**
   - Commit [`802980c0`](https://github.com/kacper-daftcode/vLLM-Moet/commit/802980c0848217fdfdc8c76380c7054534af3212) & [`tools/dsv41_sm120/README.md`](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/tools/dsv41_sm120/README.md) (`patch_dsv41_so_sasskit.py`).
   - Chorus enables `VLLM_MOET_BF16_GEMM_SITES=indexer,wk,router` ([`serve.sh`](serve.sh)). Upstream reports bit-exact kernel-level speedups (+7.5% to +15.1% on the served `weights_proj` shape; up to +23.2% across shapes). End-to-end gain on Chorus-64 depends on that kernel's share of step time and requires live profiling.
3. **Rebase reminder for [`docker/trap_on_timeout.py`](docker/trap_on_timeout.py):**
   - Upstream merged the P2P timeout fail-closed fix in commit [`3355472b`](https://github.com/kacper-daftcode/vLLM-Moet/commit/3355472bddd7358d0900054f3b5fd2353365b350) (from [issue #34](https://github.com/kacper-daftcode/vLLM-Moet/issues/34)). Drop `trap_on_timeout.py` only once the replacement base image demonstrably includes that fix — removing it prematurely would lose the fail-closed timeout guard, while reapplying it to an already-fixed image makes its 7-loop check fail loudly as intended.
4. **Startup log sanity check on 8-card simultaneous boot:**
   - `serve.sh` sets `VLLM_MOET_PREFILL_PIPE_CE_COMM_V2=1` and `VLLM_MOET_CE_COMM_V2_ARENA_MB=48` (matching Moet's 128 GiB BAR1 benchmark in [`docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md`](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/benchmarks/dsv41-sm120-r43-1214-2026-12-14.md)). Worth confirming in startup logs under simultaneous dual-socket boot that `ce_v2`, `VLLM_MOET_HOST_2M_PTE=uvm`, THP, and NUMA bindings activate as expected.

---

## 4. Optional External Research Leads *(Not Evaluated on Chorus-64 / DeepSeek-V4.1-Flash)*

- **[`joshuaswarren/neuralsplice`](https://github.com/joshuaswarren/neuralsplice)** *(Apache-2.0, Zig)*: prefix-aware multi-backend LLM router with host-RAM conversation parking and KV handoff — relevant only if scaling beyond two TP4 instances or replacing the internal routing layer.
- **[`sgl-project/sglang#57122`](https://github.com/sgl-project/sglang/issues/57122)**: open MoE proposal for test-time TopK norm calibration ("Watch Your Norms", per-token weight calibration under an overridden expert count; the issue author reports Qwen4 tests on an RTX PRO 6000) — orthogonal to DSpark width and untested on DeepSeek-V4.1-Flash.
- **[`NVlabs/nanolize`](https://github.com/NVlabs/nanolize)** *(NVIDIA Research)*: behavior-verified codebase slimming for coding-agent contexts — client-side and tangential to serving, included only in case coding agents send large repo contexts to the cluster.
