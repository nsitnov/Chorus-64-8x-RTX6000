![Chorus-64: DeepSeek-V4.1-Flash-1214 on eight RTX PRO 6000 cards in one Supermicro AS-5126GS-TNRT, two servers of 64 streams behind one gateway](assets/banner.svg)

# Chorus-64

**64 people talking to DeepSeek-V4.1-Flash at once on four RTX PRO 6000 cards. 128 on eight.**

Chorus-64 is a serving recipe for DeepSeek-V4.1-Flash-1214 built on [vLLM-Moet](https://github.com/kacper-daftcode/vLLM-Moet).
It runs 64 streams per server instead of 8, and decides at every step how far ahead the model should guess, based on how
well its recent guesses did. In our benchmark that gave up to 4,044 tokens per second from four cards. Prompts can be up to
1M tokens long.

We run it on one Supermicro AS-5126GS-TNRT with eight cards: two servers of four cards each, and one gateway that gives them a
single address.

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

Chorus-64 picks the length at every step. The rule is 43 lines, in [`docker/feedback.py`](docker/feedback.py):

1. Each request keeps two running averages: how many of its first 3 and of its first 5 guesses were accepted.
2. Before each step the averages of all running requests are combined.
3. Low acceptance gives a draft of 3, medium gives 5, high gives 7. Above 48 streams the limit is 5.

The limits are chosen so that a step never exceeds 384 rows: 48 streams × 8, or 64 streams × 6. The precompiled GPU graphs
and the card-to-card transfers are sized for exactly that. Accepted tokens still go through DSpark's own verification,
which is unchanged.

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
  3.4 full 1M-token conversations. If you serve a few users with huge contexts, 8 streams may suit you better.
- **A lone greedy code request can be slower.** 455 against 511 tokens/s in one of our two tests, 603 against 593 in the other.
- **Little gain at low load.** From 1 to 8 streams, code and editing stay within a few percent and prose gains 3–14 %. The
  exception is the greedy case above.
- **Each stream slows down as more join.** At 64 streams one stream gets about 69 tokens/s for code and 41 for prose.
- **Quality was not measured on this exact build.** The same engine without the adaptive width scored 196/200 on
  GSM8K in sero's test.

## Run it

You need:

- Four RTX PRO 6000 Blackwell cards (96 GB) that can reach each other over PCIe peer-to-peer.
- About 240 GB of free host memory for every four cards.
- Docker with the NVIDIA container toolkit, and the DeepSeek-V4.1-Flash-1214 checkpoint (about 510 GB).

Host setup is described in [vLLM-Moet's guide](https://github.com/kacper-daftcode/vLLM-Moet/blob/main/docs/dsv41-sm120.md).

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 --local-dir /srv/models/DeepSeek-V4.1-Flash-1214
docker build -t chorus-64:r43 docker

export MODEL_DIR=/srv/models/DeepSeek-V4.1-Flash-1214 CACHE_DIR=/srv/cache/chorus
GMU=0.92 ./serve.sh              # first start: tunes itself into CACHE_DIR, allow about 20 minutes
docker logs -f chorus-64         # wait for "Application startup complete"

docker rm -f chorus-64
NUMA=0 ./serve.sh                # every later start, about 12 minutes; NUMA = the node your four cards sit on
```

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

It starts one server on cards 0–3 and one on cards 4–7, each on its own CPU socket, waits for both and then runs
[`gateway.py`](gateway.py). The gateway sends every message of a conversation to the server that already has it in its cache.
Otherwise a 500K-token conversation would have to be read again from the start. A new conversation goes to the server with fewer
requests running, and if one server stops, the other takes over new requests.

This gateway is a small version written for this repository. Ours follows the same rule and adds user keys and limits. The
real-use numbers above were measured with ours.

**Measure it yourself** on an otherwise idle server: `python3 bench/streams.py --streams 16,32,64`

## How we measured

- **Hardware:** Supermicro AS-5126GS-TNRT with eight RTX PRO 6000 Blackwell Server Edition cards at 600 W (four per CPU socket),
  driver 595.112.07, two AMD EPYC 9555, 768 GB of memory. All benchmark numbers are for one server of four cards.
- **16, 32 and 64 streams (table and chart at the top):** `bench/streams.py`. Greedy, thinking off, up to 512 tokens, natural
  endings, one run per cell.
- **1 to 8 streams:** a separate set of 16 prompts per task, median of three runs. It was also run at 16 streams and gave
  1.4× for code, 1.6× for prose and 1.3× for editing.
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
  base image. Most of the speed comes from there.
- **[vLLM](https://github.com/vllm-project/vllm)** and **DeepSeek**, for the server and the model.

This is an independent project. DeepSeek's name and logo belong to DeepSeek, and NVIDIA and RTX PRO are trademarks of NVIDIA, and
Supermicro is a trademark of Super Micro Computer; none of them is involved. The cards in the banner are our own drawing.

Licensed under [Apache 2.0](LICENSE).
