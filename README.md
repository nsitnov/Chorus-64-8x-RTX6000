![Chorus-64: DeepSeek-V4.1-Flash-1214 on eight RTX PRO 6000 cards in one Supermicro AS-5126GS-TNRT, two servers of 64 streams behind one gateway](assets/banner.svg)

# Chorus-64

**64 people talking to DeepSeek-V4.1-Flash at once on four RTX PRO 6000 cards. 128 on eight.**

Chorus-64 is a serving recipe for DeepSeek-V4.1-Flash-1214 built on [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet).
It runs 64 streams per server instead of 8, and decides at every step how far ahead the model should guess, based on how
well its recent guesses did. In our benchmark that gave up to 4,044 tokens per second from four cards. Prompts can be up to
1M tokens long.

We ran it on one Supermicro AS-5126GS-TNRT with eight cards: two servers of four cards each, and one gateway that gives them a
single address. On 27 December 2026 we moved production on the same eight-card topology to NVIDIA Hyperflare (`1214-FLARE`, up to
4,372 tokens/s at 64 streams and 92K tok/s cold prefill), while keeping Chorus-64 here for vLLM-Moet and custom weight checkpoints.

**New, 27 December 2026:**
- **Host-RAM KV offload (`KV_RAM=64`) now enables `VLLM_MOET_KV_SWAP_ASYNC=1` automatically:** pins all 4/4 TP ranks cleanly instead of falling back to unpinned synchronous DMA on 3 of 4 ranks. Measured on four cards: RAM-to-GPU load rose **10×** (`4.9 → 49.2 GB/s`), GPU-to-RAM store rose **6.2×** (`3.8 → 23.5 GB/s`), and returning a pushed-out 782K-token conversation dropped from **2.52 s to 1.85 s** (vs 26.1 s read anew). [More below](#old-conversations-stay-in-host-memory).
- **Single-stream greedy code fixed (`docker/feedback.py` v2):** lone greedy requests now use the same acceptance-priced thresholds (`K=3 / 5 / 7`) instead of forcing `K=7`, lifting lone greedy code by **+18%** (`454 → 537` tok/s aggregate, `468 → 554` per stream).
- **24-hour gateway stickiness & host sysctl:** `serve-8-cards.sh` uses `--forget-s 86400` when `KV_RAM != 0`; `kernel.numa_balancing = 0` and `vm.swappiness = 1` keep both NUMA sockets balanced.
- **Host PCIe P2P / ACS tuning & moving to Hyperflare (`1214-FLARE`, `gb202-tp4`, RAM Engram):** enabling NVIDIA PCIe Relaxed Ordering, ReBAR, `ForceP2P`, and disabling PCIe ACS on the eight GPU root ports lifted Chorus-64's mixed 32K/128K prefill by **+4.5–5.0%** (`−16.9%` max ITL stall) and unlocked NVIDIA Hyperflare (`v0.7.11`) on the same eight cards. Head-to-head on four cards, Hyperflare delivered **2.4–2.9× faster cold prefill** (950K tokens in **11.3 s**, up to **92K tok/s**), **6.45× larger VRAM KV cache** (**22.97M** tokens per server), **+10–50% faster decode** with thinking on, **~2.3 min** cold startup, and **10× lower real-traffic median TTFT** (`801 ms → 79 ms`). We now run two Hyperflare servers in production behind the same sticky gateway, while keeping Chorus-64 here for vLLM-Moet and custom weight checkpoints. [Full comparison and recipe below](#host-pcie-tuning-and-moving-to-hyperflare).

The adaptive draft width and the 64-stream tuning were created by **sero ([@0xSero](https://x.com/0xSero))**.

![Total output speed at 16, 32 and 64 streams: Chorus-64 against the baseline](assets/streams.svg)

| Streams | Code, baseline | Code, Chorus-64 | Prose, baseline | Prose, Chorus-64 | Wait for the first token, baseline | Wait, Chorus-64 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1,304 | **1,888** (1.4×) | 712 | **1,225** (1.7×) | 1.5–2.7 s | **0.16 s** |
| 32 | 1,250 | **2,499** (2.0×) | 722 | **1,710** (2.4×) | 4.7–8.5 s | **0.17 s** |
| 64 | 1,278 | **4,044** (3.2×) | 710 | **2,470** (3.5×) | 11–20 s | **0.33–0.42 s** |

Total tokens per second on four cards, one run per cell. The baseline is the configuration we ran before: vLLM-Moet `-r40`,
8 streams, a fixed draft of 5 tokens. Above 8 requests it queues, so part of the gain comes from no longer waiting in line.

**On all eight cards** the machine takes 128 streams. The two servers share neither cards nor CPU sockets, so we expect about twice
these speeds in total, but we have not measured both under full load at the same time.

## The model

[DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) is DeepSeek's December release: open weights
under the MIT license, pictures as input and a 1M-token context. In DeepSeek's own tests it solves more coding tasks than the
October version, in less time:

![DeepSeek's chart: share of tasks solved against time per task on DeepSWE v1.1 and Terminal-Bench 4.1, for the 1214 and 1017 releases](assets/deepseek-1214-pareto.png)

*Chart from DeepSeek's model card, © DeepSeek, MIT license. Not measured by us.*

## How it works

DeepSeek-V4.1-Flash ships with a small draft model, DSpark. It guesses the next few tokens and the big model checks them
all in one step. Long guesses pay off for code, which is predictable. In prose most of them are thrown away, and with many
streams that wasted checking is expensive.

No fixed length is right for everything. Sero measured this at 32 streams (tokens per second on four cards):

| Fixed draft length | Code | Prose | Editing a file |
|---:|---:|---:|---:|
| 3 | 2,514 | **1,653** | 2,897 |
| 5 | 2,603 | 1,417 | 3,190 |
| 7 | **2,631** | 1,282 | **3,481** |

Chorus-64 picks the length at every step. The rule is 38 lines, in [`docker/feedback.py`](docker/feedback.py):

1. Each request keeps two running averages: how many of its first 3 and of its first 5 guesses were accepted.
2. Before each step the averages of all running requests are combined.
3. Low acceptance gives a draft of 3, medium gives 5, high gives 7. Above 48 streams the limit is 5.

The limits are chosen so that a step never exceeds 384 rows: 48 streams × 8, or 64 streams × 6. The precompiled GPU graphs
and the card-to-card transfers are sized for exactly that. Accepted tokens still go through DSpark's own verification,
which is unchanged.

## Old conversations stay in host memory

The cards of one server hold the cache of 3.56M tokens. With several long conversations that fills up, and the oldest is thrown out.
When its user comes back, the model has to read everything again, which takes 26 s for 782K tokens.

With `KV_RAM=64` the server also keeps a copy of the cache in 64 GiB of ordinary host memory. This model needs only 896 bytes per
token, so that is room for about 74M tokens, some 20 times what fits on the cards. A returning conversation is copied back:

![Seconds until the first token when a conversation returns: read again from the start, or copied back from host memory](assets/kv-ram.svg)

| Conversation | Read again from the start | Copied back from host memory | Never left the cards |
|---:|---:|---:|---:|
| 100K tokens | 2.57 s | **0.29 s** | 0.24 s |
| 401K tokens | 11.5 s | **1.16 s** | 1.01 s |
| 782K tokens | 26.1 s | **1.96 s** | 2.08 s |
| 782K tokens, while another answer is being written | 27.8 s | **2.66 s** | |

Time to the first token, one run each. Before each return, 5.5M tokens of other documents had pushed the conversation off the cards.

- **The answers stay right.** All hidden codes were found. After a return the answer was letter for letter the one given from the
  cards' own cache, in 3 of 3 tests. When five conversations came back at once the wording differed, as it also does without this
  option.
- **Writing is about as fast as before.** One stream: 291 against 287 tokens/s for prose, 628 against 624 for code. At 32 streams
  prose was 1,673 against 1,696. Code was 2,474 against 2,709, but the server without the option also gave 2,389 in another run.
- **Reading a new long prompt takes a little longer:** 3 % at 782K tokens and 8 % at 401K. At 100K it was 3.9 s against 2.6 s.
- **It costs memory:** about 64 GiB more per server. A restart empties it.

**The first day of real use** (26 hours, one of our two servers): 5,433 answers with no errors, and about 2 million tokens copied
back. The long conversations among them, 500K–780K tokens, gave their first token after 1.4–4.9 s, except one that took 10.8 s because
263K of its tokens had to be read anew. One day is too short for conclusions about the gain.

After 35 hours without a server error, and with the same writing speed as the server beside it, we switched the option on for the
other server too.

**Pinned async offload (`VLLM_MOET_KV_SWAP_ASYNC=1`, 27 December 2026):** without this switch, three of four TP workers failed
`cudaHostRegister` at startup and stayed pageable (synchronous DMA at ~4–5 GB/s). Turning on `VLLM_MOET_KV_SWAP_ASYNC=1`
(built into vLLM-Moet `-r43`, now set automatically by `serve.sh` whenever `KV_RAM != 0`) serializes host registration in 2 GiB
chunks so all 4/4 ranks pin cleanly in ~34 s:

| Metric (4 cards, `KV_RAM=64`, same synthetic suite) | Unpinned (1/4 ranks) | Pinned (`VLLM_MOET_KV_SWAP_ASYNC=1`, 4/4 ranks) | Change |
|---|---:|---:|---:|
| Host-RAM → GPU load throughput (`7.57 GB`) | `4.90 GB/s` (`1.55 s`) | **`49.20 GB/s`** (`0.15 s`) | **10.0×** |
| GPU → host-RAM store throughput (`11.21 GB`) | `3.82 GB/s` (`2.93 s`) | **`23.51 GB/s`** (`0.48 s`) | **6.2×** |
| Returning TTFT — 100K / 401K / 782K tokens | `0.30 / 1.29 / 2.52 s` | **`0.23 / 0.94 / 1.85 s`** | **−23% to −28%** |
| Cold 5.5M-token prefill + offload flood (`7 × 782K`) | `196.0 s` | **`186.9 s`** | **−4.6%** |

**Controlled A/B on four cards (`feedback.py` v2 + `VLLM_MOET_KV_SWAP_ASYNC=1`, without `CUBLAS_WORKSPACE_CONFIG=:4096:1`, full table in [`results/v2-async-kv-ab.csv`](results/v2-async-kv-ab.csv)):**

| Benchmark (4 cards, `KV_RAM=64`, median) | v1 (`KV_SWAP_ASYNC=0`) | v2 + `KV_SWAP_ASYNC=1` (shipped) | Change |
|---|---:|---:|---:|
| Lone greedy code, 16-prompt panel (agg / per stream) | `454.4` / `467.7` tok/s | **`536.6` / `554.0` tok/s** | **+18.1% / +18.5%** |
| Lone greedy code, 3-prompt panel (`n=6`) | `622.2` tok/s | **`632.7` tok/s** | **+1.7%** |
| Lone greedy prose, 16-prompt panel (agg / per stream) | `298.4` / `302.9` tok/s | **`299.9` / `304.8` tok/s** | +0.5% |
| Mixed 32K cold prefill beside decode (prefill / decode) | `32.1K` / `271.4` tok/s | `31.3K` / **`283.1` tok/s** | −2.5% / **+4.3%** |
| Mixed 128K cold prefill beside decode (prefill / decode) | `31.7K` / `224.5` tok/s | **`32.9K` / `232.2` tok/s** | **+3.6% / +3.4%** |
| 16 streams (`bench/streams.py`, code / prose) | `1,832` / `1,190` tok/s | **`1,874` / `1,218` tok/s** | **+2.3% / +2.4%** |
| 32 streams (`bench/streams.py`, code / prose) | `2,660` / `1,661` tok/s | `2,447` / **`1,680` tok/s** | −8.0% / +1.1% *(1 run)* |

Both production servers now run `feedback.py` v2 + `VLLM_MOET_KV_SWAP_ASYNC=1` (`KV_RAM=64`) with 4/4 pinned ranks each.

This is vLLM's own offloading connector together with vLLM-Moet's single-copy and async-pinning patches.
We only switched them on, sized the region and measured them.

## Results from real use

We ran both servers behind one gateway for almost nine days of everyday use, with many very long conversations.

| | |
|---|---:|
| Answers | 52,853 |
| Prompt tokens | 14.7 billion, 96 % of them from the prefix cache |
| Generated tokens | 68.6 million |
| Split between the two servers | 55 % and 45 % |
| Requests sent back to the server that knew the conversation | 91 % |
| Prompts with pictures | 18,802 |
| Longest prompt | 888,244 tokens |
| Engine errors, restarts, preempted requests | 0 |
| Output speed of one answer, median | 445 tokens/s |
| Output speed of one answer, slowest 10 % / fastest 10 % | below 285 / above 631 tokens/s |
| Tokens per model step, average | 3.5 |

![Median output speed by prompt length in real traffic](assets/context.svg)

| Prompt length | Answers | First token, median | First token, 90th percentile | Output speed, median |
|---|---:|---:|---:|---:|
| up to 8K | 4,521 | 1.85 s | 4.06 s | 446 tok/s |
| 8K–32K | 2,492 | 0.26 s | 5.57 s | 415 tok/s |
| 32K–64K | 3,837 | 0.22 s | 1.33 s | 433 tok/s |
| 64K–128K | 6,903 | 0.30 s | 1.51 s | 438 tok/s |
| 128K–256K | 11,178 | 0.50 s | 0.86 s | 446 tok/s |
| 256K–512K | 14,157 | 0.94 s | 1.29 s | 449 tok/s |
| 512K–888K | 9,765 | 1.67 s | 2.09 s | 457 tok/s |

Most of each long prompt was already cached; the median long request brought only 300–600 new tokens. This traffic never put
more than 8 requests on one server at the same time. It shows stability and speed over long conversations, while the
64-stream numbers above come from the benchmark.

**Uncached long prompts.** A hidden phrase was found in 9 of 9 tests. First token after 1.6–1.7 s at 64K tokens, 4.1–4.5 s at
162K, and 35.6–35.8 s at 994K.

## What it costs

- **Half the KV cache.** 3.56M tokens per server instead of 7.26M: more streams need more memory for GPU graphs. That is still
  3.4 full 1M-token conversations, and [host memory](#old-conversations-stay-in-host-memory) can hold the ones that no longer fit. If you
  serve a few users with huge contexts, 8 streams may suit you better.
- **Fixed in `feedback.py` v2 (27 December 2026): lone greedy code is no longer slower.** In v1, forcing `K=7` for a single
  greedy request gave `454` against `511` tokens/s on medium-acceptance code. Removing that override lets `n == 1` follow the
  same `K=3 / 5 / 7` acceptance rule, raising lone greedy code to **`537` tok/s aggregate (`554` per stream, +18%)**, while
  keeping high-acceptance editing (`604–612` / `686–702`), prose (`300`), and `abrun` code (`633` vs `622`) fast.
- **Little gain at low load.** From 1 to 8 streams, code and editing stay within a few percent (apart from the +18% lone greedy
  code fix above) and prose gains 3–14 %.
- **Tested and skipped:** `CUBLAS_WORKSPACE_CONFIG=:4096:1` freed `+143 MiB/GPU` (`+3%` GPU KV: `3.56M → 3.67M` tokens),
  but slowed mixed 32K/128K cold prefill beside decode by `12–19%` (`32.1K → 26.0K` tok/s) and short decode by `2–3%` on
  `vLLM-Moet`, so it is intentionally left off (without it, 128K prefill beside decode runs at `32.9K tok/s` / `3.91 s`).
- **Each stream slows down as more join.** At 64 streams one stream gets about 69 tokens/s for code and 41 for prose.
- **A start can crash.** 2 of our 7 recorded starts stopped while capturing the GPU graphs, with `CUDA_ERROR_LAUNCH_FAILED` in the log: one
  with `KV_RAM`, one without. We do not know the cause. Starting again worked.
- **Quality was not measured on this exact build.** The same engine without the adaptive width scored 196/200 on
  GSM8K in sero's test.

## Host PCIe tuning and moving to Hyperflare

On direct-attach dual-socket PCIe Gen5 hosts (like our Supermicro AS-5126GS-TNRT with AMD EPYC 9555), default Linux and NVIDIA
driver settings leave PCIe Relaxed Ordering off, ReBAR off, and PCIe ACS redirection enabled on the eight GPU root ports.

### 1. Host PCIe P2P, ACS, and GRUB settings

We applied three persistent host changes in one reboot (following [`local-inference-lab/rtx6kpro`](https://github.com/local-inference-lab/rtx6kpro)):

```ini
# /etc/modprobe.d/nvidia-p2p-override.conf  (then run: sudo update-initramfs -u)
options nvidia NVreg_EnablePCIERelaxedOrderingMode=1 NVreg_EnableResizableBar=1 NVreg_RegistryDwords="ForceP2P=0x11;RMForceP2PType=1;RMPcieP2PType=2;GrdmaPciTopoCheckOverride=1"
options nvidia_uvm uvm_disable_hmm=1
```

```sh
# /etc/default/grub.d/95-pcie-perf.cfg  (alongside iommu=pt; then run: sudo update-grub)
GRUB_CMDLINE_LINUX_DEFAULT="$GRUB_CMDLINE_LINUX_DEFAULT pcie_aspm=off pcie_port_pm=off nvme_core.default_ps_max_latency_us=0"
```

And a small boot oneshot unit (`Before=nvidia-persistenced.service docker.service`) clears `ECAP_ACS+0x6.w=0000` on the eight GPU
root ports via `setpci` (avoiding a BIOS visit), so `sudo flare doctor --gpus 0,1,2,3,4,5,6,7` reports **8/8 PASS**.

**Effect on Chorus-64 (vLLM-Moet, same four cards before vs after reboot):**
- Mixed cold prefill beside live decode: **32K `31.3K → 32.8K tok/s` (+5.0%)** with max ITL stall dropping **`283.5 → 235.6 ms` (−16.9%)**; **128K `32.9K → 34.4K tok/s` (+4.5%)**.
- Concurrency: `N=8` prose `+1.7%` (95% CI `[+1.2%, +4.2%]`), `N=8` edit `+4.9%`, `N=32` greedy code `+2.0%` (`2,447 → 2,496 tok/s`); no regressions.

### 2. Head-to-head on four cards: Chorus-64 (`vLLM-Moet`) vs Hyperflare (`1214-FLARE`)

With `flare doctor` passing 8/8, we tested NVIDIA Hyperflare `v0.7.11` serving [`local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE`](https://huggingface.co/local-inference-lab/DeepSeek-V4.1-Flash-1214-FLARE)
(`gb202-tp4`, RAM Engram `188.8 GiB` + `64G` host prefix cache, `max_concurrency=64`, `mtp_draft_tokens=7`) head-to-head against
post-tuning Chorus-64 on the exact same four cards (full raw numbers in [`results/nvreg-and-flare-ab.csv`](results/nvreg-and-flare-ab.csv)):

![Chorus-64 (vLLM-Moet, post-NVreg) against Hyperflare (1214-FLARE, RAM Engram) on four RTX PRO 6000 cards: cold prompt wait and code throughput](assets/hyperflare-ab.svg)

| Metric (4× RTX PRO 6000, one TP4 server) | Chorus-64 (`vLLM-Moet`, post-NVreg) | **Hyperflare `1214-FLARE` (RAM Engram)** | Change |
|---|---:|---:|---|
| Cold startup time | `~770 s` (~13 min) | **`134.8 s`** (~2.3 min) | **~5.7× faster** |
| Resident GPU KV cache (VRAM) | `3,563,423` tok (`4.57 GiB`/GPU) | **`22,966,656` tok** (`19.23 GiB`/GPU, `76.9 GiB`) | **6.45× larger** (+`56 GiB` DRAM cache) |
| Idle power per GPU | `~102 W` | **`~92 W`** | ~10 W lower/GPU |
| **64K** cold / warm needle TTFT (`thinking=ON`) | `1.75 s` (`36.9K`) / `0.153 s` | **`0.74 s` (`86.7K`) / `0.040 s`** | **2.35×** cold / **3.8×** warm |
| **162K** cold / warm needle TTFT (`thinking=ON`) | `4.34 s` (`37.5K`) / `0.399 s` | **`1.77 s` (`92.1K`) / `0.049 s`** | **2.46×** cold / **8.1×** warm |
| **512K** cold / warm needle TTFT (`thinking=ON`) | `15.14 s` (`33.9K`) / `1.319 s` | **`5.79 s` (`88.7K`) / `0.079 s`** | **2.61×** cold / **16.7×** warm |
| **950K (~1M)** cold needle TTFT (`thinking=ON`) | `33.19 s` (`28.7K`) | **`11.34 s` (`84.1K tok/s`)** | **2.93× faster** (4/4 needles exact) |
| **`thinking=ON` (`xhigh`, `t=1.0`) `N=1` code** (agg / stream) | `461.3` / `476.7` tok/s | **`522.8` / `550.3` tok/s** | **+13.3% / +15.4%** |
| **`thinking=ON` (`xhigh`, `t=1.0`) `N=1` prose** (agg / stream) | `264.2` / `269.4` tok/s | **`290.5` / `298.7` tok/s** | **+10.0% / +10.9%** |
| **`thinking=ON` (`xhigh`, `t=1.0`) `N=4` code / prose** | `824.9` / `555.9` tok/s | **`918.0` / `737.9` tok/s** | **+11.3% / +32.7%** |
| **`thinking=ON` (`xhigh`, `t=1.0`) `N=8` code / prose** | `1,209.1` / `827.5` tok/s | **`1,521.3` / `1,156.9` tok/s** | **+25.8% / +39.8%** |
| **`thinking=ON` (`xhigh`, `t=1.0`) `N=16` code / prose** | `1,622.4` / `1,128.9` tok/s | **`2,295.8` / `1,689.3` tok/s** | **+41.5% / +49.6%** |
| **`thinking=OFF` (`t=1.0`) `N=32` code / prose** | `2,413.8` / `1,571.5` tok/s | **`3,157.0` / `2,380.9` tok/s** | **+30.8% / +51.5%** |
| **`thinking=OFF` (`t=1.0`) `N=64` code / prose** | `3,653.8` / `2,407.8` tok/s | **`4,372.3` / `3,287.3` tok/s** | **+19.7% / +36.5%** |
| **Mixed 32K** prefill beside decode (`thinking=ON`) | `0.95 s`, dec `303`, p99 `237 ms` | **`0.54 s` (`59.7K`), dec `330`, p99 `135 ms`** | **1.76×** prefill, **−43%** ITL stall |
| **Mixed 128K** prefill beside decode (`thinking=ON`) | `3.71 s`, dec `234`, p99 `243 ms` | **`1.86 s` (`69.2K`), dec `287`, p99 `179 ms`** | **2.00×** prefill, **+23%** dec, **−27%** stall |
| API gate (`/v1/models`, `chat xhigh`, `tools`, `vision 1&4`, `/v1/responses` 1+2, `/v1/messages`) | **8/8 PASS** | **8/8 PASS** | Full gateway compatibility |

### 3. First production traffic on all eight cards (two servers behind the same gateway)

We cut over both four-card servers to Hyperflare with zero downtime (`45.93M` GPU KV tokens + `112 GiB` host DRAM prefix cache +
`128` streams across the box; `~223 GiB` host RAM still available across the two sockets). Comparing the first 1.1 h of dual-server
Hyperflare traffic (`1,049` answers, `109M` prompt tokens, `1.20M` generated tokens, `0` errors) against the 3.0 h of Chorus-64
traffic earlier the same day (`1,782` answers, `474M` prompt tokens):

| Real traffic (8 cards, sticky gateway) | Chorus-64 (`vLLM-Moet`, 3.0 h) | **Hyperflare `1214-FLARE` (1.1 h)** | Change |
|---|---:|---:|---|
| First token, median (`p50`) | `0.801 s` | **`0.079 s` (79 ms)** | **10.1× lower** |
| First token, `p90` / `p99` | `1.881 s` / `7.133 s` | **`0.151 s` / `1.078 s`** | **12.5× / 6.6× lower** |
| First token, max (cold giant prompt) | `28.41 s` (~680K) | **`11.61 s` (845K cold)** | **~2.5× lower** |
| Output speed `p50` / `p90` / `p10` (`out ≥ 50`) | `441.8 / 640.3 / 274.5` tok/s | **`465.9 / 645.8 / 341.6` tok/s** | **+5.5% p50, +24.4% p10** |
| Prefix cache hit share | `97.4 %` | `95.7 %` *(cold start)* | `0` DRAM restores (all fit in VRAM) |
| GPU temperatures / wall power | `35–54 °C` | `33–60 °C`, avg `1,669 W` (peak `3,256 W`) | Quiet & cool |

### 4. Running two Hyperflare servers on eight cards behind `gateway.py`

Each server binds to one CPU socket (`NUMA 0` for GPUs `0–3`, `NUMA 1` for GPUs `4–7`) with `LimitMEMLOCK=infinity` and
`LimitNOFILE=1048576` (and optional `IPAddressDeny=any` + `IPAddressAllow=localhost` for zero egress):

```bash
# Server A (GPUs 0-3, NUMA 0, port 8001) — repeat with CUDA_VISIBLE_DEVICES=4,5,6,7, --cpunodebind=1 --preferred=1, --port 8002
CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_MAX_CONNECTIONS=32 \
  numactl --cpunodebind=0 --preferred=0 \
  flare run /srv/flare/1214-gb202/model.safetensors \
    --deployment gb202-tp4 --gpus 0,1,2,3 \
    --max-concurrency 64 --mtp-draft-tokens 7 --scheduler-policy balanced \
    --embedding-table-storage ram --prefix-cache-memory 64G \
    --served-model-name deepseek --no-advertise \
    --host 127.0.0.1 --port 8001
```

Then run [`gateway.py`](gateway.py) unchanged in front of `127.0.0.1:8001` and `127.0.0.1:8002` with `--forget-s 86400`.
When running under `systemd` at cold boot, order the unit `After=network.target pcie-disable-acs-gpus.service nvidia-persistenced.service nvidia-cdi-refresh.service`
so `/dev/nvidia-uvm` and ACS-off are guaranteed before Flare starts (without waiting on `network-online.target`).

### 5. Trade-offs: when to pick Chorus-64 vs Hyperflare

- **Checkpoints / weights:** the prebuilt Hugging Face `1214-FLARE` core contains the **official** `DeepSeek-V4.1-Flash-1214`
  weights (on a 20-prompt JailbreakBench sample: `18/20` harmful and `2/20` benign refused, vs `0/20` and `0/20` on our community
  weight-edited checkpoint on Chorus-64). If you need custom or weight-edited safetensors without compiling your own Flare core,
  stay on **Chorus-64 (`vLLM-Moet`)**.
- **Sampling parameters:** the prebuilt `gb202-tp4` core is compiled with fixed `temperature = 1.0` and `top_p = 1.0`. Clients
  sending `temperature = 0` do not get HTTP 400 — Hyperflare clamps them silently to `1.0` (`flare_sampling_parameter_clamped_total`).
  If you require strict greedy decoding (`temperature = 0`), use **Chorus-64 (`vLLM-Moet`)**.
- **Response layout note for gateways:** Hyperflare's `/v1/responses` `response.completed` event emits `"usage": {...}` *before*
  the echoed `"tools": [...]` array; proxies that parse token counts from a fixed small tail buffer should capture `"usage"`
  as chunks stream past when clients send hundreds of tools.

## Run it

You need:

- Four RTX PRO 6000 Blackwell cards (96 GB) that can reach each other over PCIe peer-to-peer.
- About 240 GB of free host memory for every four cards, or about 305 GB with `KV_RAM=64`.
- Docker with the NVIDIA container toolkit, and the DeepSeek-V4.1-Flash-1214 checkpoint (about 510 GB).

Host setup is described in [vLLM-Moet's guide](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/dsv41-sm120.md).
On dual-socket hosts running two NUMA-pinned servers with `KV_RAM=64`, disable automatic NUMA balancing and minimize swapping
(takes effect immediately without reboot):

```bash
printf 'kernel.numa_balancing = 0\nvm.swappiness = 1\n' | sudo tee /etc/sysctl.d/99-llm-inference.conf
sudo sysctl -p /etc/sysctl.d/99-llm-inference.conf
```

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /srv/models/DeepSeek-V4.1-Flash-1214
docker build -t chorus-64:r43 docker

export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214 CACHE_DIR=/srv/cache/chorus
GMU=0.92 ./serve.sh              # first start: tunes itself into CACHE_DIR, allow about 20 minutes
docker logs -f chorus-64         # wait for "Application startup complete"

docker rm -f chorus-64
NUMA=0 ./serve.sh                # every later start, about 12 minutes; NUMA = the node your four cards sit on
```

To keep old conversations in host memory, add `KV_RAM=64` (GiB):

```bash
NUMA=0 KV_RAM=64 ./serve.sh
```

It is working when this counter grows after a conversation comes back. It counts the tokens taken from host memory:

```bash
curl -s http://127.0.0.1:8001/metrics | grep external_prefix_cache_hits_total
```

With `KV_RAM=64`, `serve.sh` sets `VLLM_MOET_KV_SWAP_ASYNC=1` automatically, so all four workers serialize and pin the 64 GiB
`/dev/shm` region in 2 GiB chunks (look for `Host-registered mmap region ... 68.72 GB in 33 chunk(s)` on all four ranks).

Check that the adaptive width is on. If this line is missing, the server runs on the fixed table instead:

```bash
docker logs chorus-64 2>&1 | grep "DSpark acceptance feedback active"
```

Then talk to it like any OpenAI-compatible API, with the model name `deepseek`:

```bash
curl http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "deepseek", "messages": [{"role": "user", "content": "Hello!"}]}'
```

The server listens on this machine only and has no password. Put an authenticating proxy in front before you open it to anyone.

### Eight cards: two servers, one gateway

After that first start, stop the single server and start the whole machine with one command:

```bash
docker rm -f chorus-64
./serve-8-cards.sh               # needs MODEL_DIR and CACHE_DIR as above; then use port 8000
```

With `KV_RAM=64` in front, both servers keep old conversations in host memory, about 610 GB in total, and `serve-8-cards.sh`
passes `--forget-s 86400` (24 hours) to [`gateway.py`](gateway.py) so overnight conversations return to the server that holds
their host-RAM cache (without `KV_RAM`, the gateway defaults to 30 minutes).

It starts one server on cards 0–3 and one on cards 4–7, each on its own CPU socket, waits for both and then runs
[`gateway.py`](gateway.py). The gateway sends every message of a conversation to the server that already has it in its cache.
Otherwise a 500K-token conversation would have to be read again from the start. A new conversation goes to the server with fewer
requests running, and if one server stops, the other takes over new requests.

This gateway is a small version written for this repository. Ours follows the same rule and adds user keys and limits. The
real-use numbers above were measured with ours.

**Measure it yourself** on an otherwise idle server: `python3 bench/streams.py --streams 16,32,64` for speed, and
`python3 bench/kv_return.py` for returning conversations.

## How we measured

- **Hardware:** Supermicro AS-5126GS-TNRT with eight RTX PRO 6000 Blackwell Server Edition cards at 600 W (four per CPU socket),
  driver 595.112.07, two AMD EPYC 9555, 768 GB of memory. All benchmark numbers are for one server of four cards.
- **16, 32 and 64 streams (table and chart at the top):** `bench/streams.py`. Greedy, thinking off, up to 512 tokens, natural
  endings, one run per cell.
- **1 to 8 streams:** a separate set of 16 prompts per task, median of three runs. It was also run at 16 streams and gave
  1.4× for code, 1.6× for prose and 1.3× for editing.
- **Returning conversations:** the steps of `bench/kv_return.py`, a tidied copy of the script we used. Synthetic documents with three hidden
  codes each, greedy, on the same four cards with and without the option.
- **Fixed-length table:** sero's own sweep with his own tool, on the same machine. We did not repeat it.
- **Real use:** output speed is output tokens divided by the time from first to last token, for answers of at least 50 tokens.
  It was measured at our API gateway, so first-token times include it.
- **Weights:** a community weight-edited copy of the 1214 checkpoint, with the same shapes and number formats as the official
  one. Speed should carry over, but draft acceptance may differ slightly.

All numbers are in [`results/`](results).

## What is in this repository

| File | Purpose |
|---|---|
| [`docker/feedback.py`](docker/feedback.py) | The adaptive draft width |
| [`docker/install.py`](docker/install.py) | Hooks it into vLLM's scheduler; refuses any version other than the tested one |
| [`docker/trap_on_timeout.py`](docker/trap_on_timeout.py) | Stops the server if a card hangs, instead of continuing with stale data. Now also in vLLM-Moet's main branch |
| [`serve.sh`](serve.sh) | Starts one server on four cards |
| [`serve-8-cards.sh`](serve-8-cards.sh), [`gateway.py`](gateway.py) | Two servers behind one address |
| [`bench/`](bench), [`results/`](results), [`tests/`](tests) | Benchmark, raw numbers, checks that need no GPU |

## Credits

- **sero ([@0xSero](https://x.com/0xSero))**: the adaptive draft width, the 64-stream configuration and the sweeps behind it.
- **[vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet)** by kacper-daftcode: the engine, its RTX PRO 6000 kernels and the
  base image. Most of the speed comes from there, and so does the compact copy in host memory.
- **[local-inference-lab](https://github.com/local-inference-lab)** (`rtx6kpro`, `DeepSeek-V4.1-Flash-1214-FLARE`) and **NVIDIA Hyperflare**: the host PCIe/ACS tuning notes and the compiled `gb202-tp4` Flare core we benchmarked and moved to.
- **[vLLM](https://github.com/vllm-project/vllm)** and **DeepSeek**, for the server and the model.
- **[vicitooo](https://github.com/vicitooo)** found two faults in the gateway and one in `serve-8-cards.sh` (pull request 1).

This is an independent project. DeepSeek's name and logo belong to DeepSeek, and NVIDIA and RTX PRO are trademarks of NVIDIA, and
Supermicro is a trademark of Super Micro Computer; none of them is involved. The cards in the banner are our own drawing.

Licensed under [Apache 2.0](LICENSE).
