![Chorus-64: DeepSeek-V4.1-Flash-1214 on eight RTX PRO 6000 cards in one Supermicro AS-5126GS-TNRT, two servers of 64 streams behind one gateway](assets/banner.svg)

# Chorus-64

**64 people talking to DeepSeek-V4.1-Flash at once on four RTX PRO 6000 cards. 128 on eight.**

Chorus-64 is a serving recipe for DeepSeek-V4.1-Flash-1214 built on [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet).
It runs 64 streams per server instead of 8, and decides at every step how far ahead the model should guess, based on how
well its recent guesses did. In our benchmark that gave up to 4,044 tokens per second from four cards. Prompts can be up to
1M tokens long.

We run it on one Supermicro AS-5126GS-TNRT with eight cards: two servers of four cards each, and one gateway that gives them a
single address.

**New, 27 December 2026:**
- **Host-RAM KV offload (`KV_RAM=64`) now enables `VLLM_MOET_KV_SWAP_ASYNC=1` automatically:** pins all 4/4 TP ranks cleanly instead of falling back to unpinned synchronous DMA on 3 of 4 ranks. Measured on four cards: RAM-to-GPU load rose **10×** (`4.9 → 49.2 GB/s`), GPU-to-RAM store rose **6.2×** (`3.8 → 23.5 GB/s`), and returning a pushed-out 782K-token conversation dropped from **2.52 s to 1.85 s** (vs 26.1 s read anew). [More below](#old-conversations-stay-in-host-memory).
- **Single-stream greedy code fixed (`docker/feedback.py` v2):** lone greedy requests now use the same acceptance-priced thresholds (`K=3 / 5 / 7`) instead of forcing `K=7`, lifting lone greedy code by **+18%** (`454 → 537` tok/s aggregate, `468 → 554` per stream).
- **24-hour gateway stickiness & host sysctl:** `serve-8-cards.sh` uses `--forget-s 86400` when `KV_RAM != 0`; `kernel.numa_balancing = 0` and `vm.swappiness = 1` keep both NUMA sockets balanced.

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
- **[vLLM](https://github.com/vllm-project/vllm)** and **DeepSeek**, for the server and the model.
- **[vicitooo](https://github.com/vicitooo)** found two faults in the gateway and one in `serve-8-cards.sh` (pull request 1).

This is an independent project. DeepSeek's name and logo belong to DeepSeek, and NVIDIA and RTX PRO are trademarks of NVIDIA, and
Supermicro is a trademark of Super Micro Computer; none of them is involved. The cards in the banner are our own drawing.

Licensed under [Apache 2.0](LICENSE).
