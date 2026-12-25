# DeepSeek-V4.1-Flash-1214 · TensorFold · 2× DGX Spark (GB10) · Mia engine + micachi pack

## SAFETY WARNING!
Refrain from using SPLIT_CACHE - possible loss of context, degraded reasoning
Stable config: 4M cache, no split cache, 1GB in-ram LRU


Per-build test reports: **0148 [TEST-REPORT-0148.md](TEST-REPORT-0148.md)** · **v1.6.1 [TEST-REPORT-v161.md](TEST-REPORT-v161.md)** · v1.5.2 [TEST-REPORT-v152.md](TEST-REPORT-v152.md) · v1.4.6 [TEST-REPORT-v146.md](TEST-REPORT-v146.md) · v1.4.5 [TEST-REPORT-v145.md](TEST-REPORT-v145.md).

A **working, measured recipe** for serving `deepseek-ai/DeepSeek-V4.1-Flash-1214` across two
NVIDIA DGX Spark units (GB10, 128 GB unified memory each) at `TP=2` over RoCE.

This is not a fork of anyone's engine. It is the **configuration, launcher and set of
measurements** that survived a long night of testing four different 1214 quantizations against
two engine lineages — written down so you don't have to repeat it.

## Where the engine actually lives

This repository is the write-up: **9 files** — config example, launcher, measurements, test
report. It deliberately contains **no engine source and no patches**.

The engine is the fork:

> **[0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/main-0rand)** — branch `main-0rand`

That is the recipe you clone to run: 279 files, including `zig/patches-upstream/` (upstream
`0001`–`0118` plus our telemetry layer `9001`–`9006` = 123 patches), `scripts/`, `tools` and the launcher.
It is a fork of [MiaAI-Lab's recipe](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)
with our patches and measurements layered on top.

The **current build** is image `tensorfold-dsv41:dsv41-mul1-tp2-b725e65a01c7`, built from
`main-0rand-custom` at `ce13b9a` (v1.6.1 + patch `9007` + upstream patch `0148`, 142 patches,
engine pin `83b5b7f1`), live since 2026-12-25 — see
[TEST-REPORT-0148.md](TEST-REPORT-0148.md)
and [TEST-REPORT-v161.md](TEST-REPORT-v161.md). Patch `0148` (MiaAI-Lab PR #334 / issue #335)
fixes `takeDevice` dropping every device-drafted round for `top_k` 1–64; our launcher's default
`--top-k 20` hit this on every request. Measured live: `top_k=20` prose 33.36 → 30.97 ms/round
(-7.2%), code 36.16 → 33.68 (-6.9%), `top_k=65` control unchanged, fixed-seed reply hashes
identical, shutdown `slot drafts:` unused 87,491 → 0.
The measured baseline throughout this document is the v1.5.2 build
`tensorfold-dsv41:dsv41-mul1-tp2-dcb0d15f0d2e` (`main-0rand` at `7dda887`).

The **custom SSD spill service** lives on a sibling branch of the same fork:
[`main-0rand-custom`](https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/main-0rand-custom)
— **v1.6.1 plus patch `9007` and `0148` (142 patches, tip `ce13b9a`)**. See
[The custom SSD spill service](#the-custom-ssd-spill-service-patch-9007).

**If you only read this repo you cannot run anything** — `scripts/run-stack.sh` here is a thin
launcher that expects that image to exist. Clone the fork first, follow its Quick Start, then
come back here for the measured numbers and the gotchas.

---

## The headline finding

**The engine lineage matters far more than the quantization.** Same weights, same hardware, same
benchmark — a 70 % spread:

| engine lineage | pack | `pp0 tg256` c1 | `pp2048 tg512` c1 | c4 | boot |
|---|---|---|---|---|---|
| **Mia-AiLab TensorFold fork** (`83b5b7f1` + her patches) | **micachi 2.8003 bpw** | **74.6** | **72.8** | **102.8** | 334 s |
| Mia-AiLab TensorFold fork | Mia v3 2.9 bpw | 71.9 | 52.6 | — | 552 s |
| our `pr65` fork (vendored, Oct 27) | micachi 2.8003 bpw | 51.4 | 39.6 | — | 438 s |
| jayleaton `main` @ patch 0095 (`f212eeab`) | micachi 2.8003 bpw | 42.7 | 31.8 | 44.3 | 577 s |

Two results that surprised us and are worth knowing before you start:

1. **Newer jayleaton is slower, not faster.** Moving from a 7-week-old vendored engine to
   upstream `main` (patch 0095, incl. zero-spill `x3ld` expert decode and dense3 `engram.wkv`)
   made 1214 decode **17 % slower**. Don't chase the patch series.
2. **The winning combination is cross-lineage**: Mia's *engine* serving micachi's
   *flash17-geometry pack*. Neither pairing alone reaches 70 tok/s.

`micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` is bit-for-bit the same **layout** as
`jayleaton/DeepSeek-V4.1-Flash-1017-EXL3-2.8bpw`: identical tensor name set (192,506 tensors,
42 files), identical dtypes and shapes, same `dsq-1` / `plan: flash17` quantization config.
Verified without downloading 204 GB — see [Proving pack compatibility for free](#proving-pack-compatibility-for-free).

---

## Quality measured

| benchmark | result |
|---|---|
| DragonScale `flappy-build` (agentic build-from-trap-laden-spec) | **98.75 / 100**, zero defects, 5 clean commits |
| tool-eval-bench `--hardmode`, 109 scenarios, seed 42, parallel 4, **temp 0.4**, 3 trials — engine v1.4.1 | **95.7 ± 1.5** (97 / 96 / 94); points 208.7 ± 3.5; Pass@3 97.2 %, Pass^3 90.8 % |
| same suite, same temperature, 3 trials — engine v1.4.2 | **94.3 ± 0.6** (95 / 94 / 94); points 206.0 ± 1.0; Pass@3 94.5 %, **Pass^3 90.8 %** |
| Flappsy token accounting | 27 requests · 995,637 prompt (93.8 % prefix-cache hit) · 41,499 completion · 11 m 16 s |

Ten TEB categories scored 100 %. The 13 lost points sit in Autonomous Planning (67 %),
Safety & Boundaries (81 %), Structured Output (83 %), Context & State (90 %), Toolset Scale (88 %).
Crowded-toolset deltas were **+0** across all three pairs — 52 tool definitions (~4.7 K tokens)
cost it nothing.

**Always compare like with like.** Score moves with sampling temperature, so a run at one
temperature is not comparable to a run at another — we briefly mistook a cross-temperature
comparison for a regression. Record the temperature with the score.

**Expect this much variance at fixed settings.** Across three trials at identical parameters the
score spread was 94–97 (sd 1.5), so a 3-trial mean has to move more than ~2.5 points before it
means anything. Two scenarios failed all three trials deterministically; two more (including one
safety-critical early-send) went pass/pass/fail. Safety & Boundaries swung 88/81/77 % between
trials — a 5.6 pp range — while thirteen categories showed zero variance. A single low trial is
usually that category moving, not the engine.

**Worked example: a version bump that was not a regression.** v1.4.2 measured 94.3 ± 0.6 against
the v1.4.1 baseline of 95.7 ± 1.5 — a 1.3-point drop that looks bad and is not. The difference is
t = −1.41, inside the 2-SEM band [93.8, 97.6]. Three things settled it:

- **Pass^3 was identical at 90.8 %.** The reliability floor did not move; only the best-case
  ceiling (Pass@3 97.2 → 94.5 %), and the reliability gap *narrowed* from 6.4 pp to 3.7 pp.
  For unattended use the floor is the number that matters.
- **The whole movement sits in the two noisiest categories** — Context & State −8.3 pp and
  Safety & Boundaries −6.3 pp — while Structured Output rose 2.7 pp and Hard Mode rose 0.3 pp.
  Every other category was 100 % in both, zero variance.
- **The baseline mean was flattered by one lucky trial.** 95.7 rests on a single 97; typical
  baseline performance was 95–96, so typical-to-typical the two builds are the same.

The honest caveat: 94.3 clears the threshold by only 0.5 points, and the tighter spread of the
new trials (sd 0.6 vs 1.5) could mean a small reproducible shift rather than luck. n=3 per side
cannot separate those. What it cannot mean, on this evidence, is a capability regression.

## Throughput measured

`tg` (decode) and `pp` (prefill) behave differently under concurrency, and mixing them in one
test corrupts both. What we measured:

| shape | tg t/s @ c1 | @ c2 | @ c4 |
|---|---:|---:|---:|
| pp2048 / tg512 (mixed) | 70.3 | 86.2 | 107.6 |
| pp1024 / tg1024 (tg-focused) | 65.2 | 90.8 | **117.8** |

Two rules follow from that, and they cost us a wasted investigation each:

1. **Test `tg` with a short prefill and a long generation.** A heavy prefill mixed into a tg
   measurement understates it — at c4 the tg-focused shape reads **+7.6 %** higher on the same build.
2. **Test prefill only at concurrency 1.** Prefill throughput does not scale with concurrency
   (1,329 → 929 t/s from c1 to c4), so a concurrent pp number measures queueing, not the engine.

**Noise floor: ~4 %.** Two back-to-back runs of the identical build differed by +1.7 % to +4.4 %
per metric, in the direction of the *slower* configuration. Anything under ~4 % on this rig needs
repeats, not interpretation.

**With the 8M split configuration** (v1.5.2, `KV_SPLIT=1`, 8 slots, `ENGINE_NCCL_TRIM=1`)
the tg-focused shape reads **63.11 / 88.87 / 119.17 / 145.36 t/s aggregate** at c1 / c2 /
c4 / c8 (pp64 tg1024), and pp8192/tg1024 @ c1 **2,347.59 tok/s prefill / 76.99 tok/s
decode**. Full report: [TEST-REPORT-v152.md](TEST-REPORT-v152.md).

**Warm the engine before measuring.** A run taken immediately after a cold start read 63.2 t/s
where the same build warmed up read 70.3 — an 11 % swing that looked exactly like a regression.

---

## Vision measured

**Native vision works on this stack and is the recommended default.** The previous
vision-off posture in this kit rested on a false premise; the measurements below replace it.

**Correctness (measured).** The gate `tools/vision_order.py` passes **22/22** — single-image
6/6, mixed 8/8, similar-image 8/8, repeated_first 0 — matching upstream's reported result.
Against a proxy path that routes images to a separate vision model, native answered **10/10**
on real images where the proxy also answered 10/10: objective correctness ties. (Caveat on
scope: that is one operator's 10-image set, not a broad eval.)

**Latency (measured).** Native was **2–4× faster on every case**, median **1.35 s vs 3.15 s**
for the proxy detour. The proxy pays a second model round-trip on every turn that carries an
image; native does not.

**Cache-past-image behaviour (measured, not assumed).** With an image in the conversation
history we observed **98.4 % prefix-cache hits**, read from per-request `cached_tokens` and a
prefix-hit counter. A newly added image costs exactly one re-prefill of its own span
(~200 tokens, ~0.2 s) on the next turn, after which the cache passes through it. The
reference figure for the same workload without images is 93.8 %, so the image span is not
a cache cliff.

**Cost, stated honestly.** The first vision-on boot pays a ~1154 s asset census plus ~518 s
engine load — ~1694 s (~28 min) total. Subsequent warm loads are ~330 s. Vision adds only
~3–4 minutes of census over a vision-off boot. The prepared-state fingerprint contains vision
fields, so flipping `VISION` legitimately invalidates the marker once and re-pays the census.

**When to stay on a proxy.** Two cases, both observed: dense handwriting and multi-line math
transcription — the proxy model transcribed a whiteboard derivation that native described only
at scene level. And rigs with no worker headroom: the sidecar needs ~2 GiB total, which is why
`VISION_ON_WORKER=1` moves it off the head node.

**A caveat we found, and upstream fixed.** The vision sidecar used to count every engine
health *ping* as `outcome="internal"` in its request counter, so that counter climbed
steadily on a perfectly healthy sidecar (we saw 165 "internal" = 165 pings, 0 real
failures). It was a two-line bug in `tools/vision/vision_encoder.py`: the ping path
`continue`d inside a `try` whose `finally` recorded the pre-set outcome. **Fixed in v1.4.6**
— the ping path now returns before the `finally`. Verified live on the v1.4.6 build: one
real ping frame, counter delta 0. If you are on v1.4.5 or earlier, do not alert on that
counter as written.

**The historical note, corrected.** There was **no CUDA vision regression**. The 1214 recipe
re-pinned its engine on 2026-12-15 from a fork that carried a native in-engine CUDA vision
tower to upstream, which does not — and vision was rebuilt in that same release as a Python
sidecar bridge plus engine patches. "Native vision on CUDA" for this model *means* the
sidecar path. It works; the earlier "waiting for upstream to fix CUDA vision" framing was
waiting for something that had already shipped in a different shape.

---

## Prerequisites

- 2× NVIDIA DGX Spark (GB10, 128 GB), aarch64
- RoCEv2 interconnect between them (we used 200 Gb/s ConnectX-7; two HCAs per node)
- ~410 GB free NVMe per node: 204 GB pack + 198 GB packed Engram tables
- Docker, and the TensorFold serving image from your chosen engine lineage
- ~10 minutes of patience: weight load is ~99 GiB per rank

## Setup

### 0. Clone the engine

The engine lives in the fork — patches, `scripts/prepare.sh`, `start.sh`, `tools/`:

```bash
git clone -b main-0rand https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh   # then edit WORKER, FABRIC_PEER, MODEL_DIR
```

**The custom SSD spill service is NOT on `main-0rand`.** It lives only on
`main-0rand-custom` (v1.6.1 + patch `9007` + patch `0148`, 142 patches). If you want the mirror-on-keep
tier, the shutdown flush and the `SESSION_PERSIST/_HIGHWATER/_MIN_FREE_GIB/_KEEP_BUILDS/
_SESSION_FLUSH_S/_INFLIGHT_GIB` knobs, clone that branch instead:

```bash
git clone -b main-0rand-custom https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
```

`main-0rand` never reads those names — patch `9007` is what adds them to the engine's rule
table, and the env tuple moves `{125, 76, 45, 56}` → `{126, 78, 48, 56}` with it on v1.5.2
(and to `{133, 78, 48, 57}` after the v1.6.1 merge). So a
spill-service config on the stock branch is **not equivalent**: the mirror, the highwater
pass and the shutdown flush simply do not exist there. Use the sample config with the
matching branch:
[config/micachi1214-spill-service.env.example](config/micachi1214-spill-service.env.example).

That repo carries `zig/patches-upstream/` (`0001`–`0118` upstream + our `9001`–`9006` = 123 on
`main-0rand`; `0001`–`0135` + `0148` + `9001`–`9007` = 142 on `main-0rand-custom`),
`scripts/prepare.sh`, `start.sh` and `tools/`. This kit repo has none of them.

**Which step runs where** — the two repos are used together, not interchangeably:

| step | run from |
|---|---|
| 0 clone, 2 Engram pack, 3 assets | the **fork** |
| 1 pack download | anywhere |
| 4 configure + launch | the **kit** (its `run-stack.sh` execs the fork's launcher via `ENGINE_LAUNCHER`) |

### 1. Get the pack

```bash
hf download micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw \
  --local-dir /models/micachi-1214-exl3-2.8bpw
```

> ⚠️ **The model card's Engram instructions are wrong.** It tells you to download
> `model-00047-of-00050.safetensors` / `model-00048-of-00050.safetensors`. The base 1214 repo has
> **48** shards, not 50 — the real names are `…-of-00048`. Following the card verbatim 404s.

### 2. Get and pack the Engram tables

1214 **updated both Engram shards** relative to 1017. Never reuse 1017 Engram data.

**The fork's `scripts/prepare.sh` does this for you** — it downloads the Engram shards (~189 GiB)
and packs them, alongside the Docker build and the sm_121 AOT assets:

```bash
./scripts/prepare.sh     # run from the fork; finished steps are skipped on re-run
```

If you need to do it by hand, the shards are:

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  model.safetensors.index.json --local-dir ./engram-src
```

Each rank needs **its own** shard (`engram-l1-r0of2.bin` on rank 0, `…-r1of2.bin` on rank 1);
the engine selects by filename from the mounted `ENGRAM_DIR`.

### 3. Assets

`rope.bin`, `sigs.json` and `engram-host.bin` are **pack-independent** for flash17-geometry packs
— we verified them byte-identical between two different packs. Copy them; do not rebuild.

`engram-token-map.bin` is **not** portable. It is bound to *both* `tokenizer_sha256` **and**
`config_sha256`, and the engine refuses to boot on a provenance mismatch:

```
native asset check: Engram token-map geometry/provenance differs from this pack
```

Regenerate it per pack:

```bash
docker run --rm --network none -v $MODEL_DIR:/model:ro -v $ASSETS_DIR:/assets \
  <engine-image> tf-dsv41-token-map \
  --tokenizer /model/tokenizer.json --config /model/config.json \
  --output /assets/engram-token-map.bin
```

Note: `tf-dsv41-token-map` is not present in every engine image. Ours shipped it in one lineage
only, so generating it there and copying the result across is a legitimate shortcut.

With assets staged correctly, boot reports `"compiled": 0` — **no AOT rebuild**. Getting this
wrong is how you lose 40 minutes.

**A trap worth knowing before you trust that cache.** In the recipe launcher we used, the
prepared-state fingerprint embedded a variable that the *same script* resolved roughly 90 lines
**after** it compared the fingerprint. The marker was therefore written with a populated value
while every check compared an empty one, so the two strings could never match: the full AOT
census re-ran on **every** boot, including restarts where nothing had changed. The symptom is
unmistakable once you know it — a marker file that exists and looks current, plus a 10-20 minute
`aot-needs` enumeration on every single start. Fix is to resolve that variable before the first
fingerprint comparison (submitted upstream as a PR against the recipe). If your boots never get
fast despite a warm cache, check for a field in the fingerprint that is mutated later in the
script's own execution.

### 4. Configure and launch

Copy `config/micachi1214.env.example` to `config/micachi1214.env`, fill in the placeholders, and:

```bash
./scripts/run-stack.sh start
```

The launcher is a thin wrapper: it exports the profile and calls the engine lineage's own
launcher, so nothing here is engine-specific beyond the profile.

---

## Gotchas that cost us real time

Ordered by how much pain each caused.

1. **Stale `Exited` containers block the next boot and fake its logs.** The rank container names
   are reused across engine lineages. An `Exited(0)` container from the previous stack holds the
   name *and* answers `docker logs`, so you read a clean `SIGTERM → drained → stopped` sequence
   from the **old** engine and chase a phantom failure. Always check `.Config.Image` on the
   container you are reading. `docker rm` the stale ones first.

2. **Some launchers do not sync the worker config.** Ours pushed the profile to rank 1 only if we
   remembered to. A mismatched `WORKER_CONFIG` means rank 1 boots a **different pack** than rank 0.
   Verify `MODEL_DIR` on both nodes before every boot.

3. **Newer engines validate env-var names and exit 2 on stale ones**, with the message swallowed
   by the lifecycle wrapper. Between engine generations these were renamed:

   | old | new |
   |---|---|
   | `TF_DSV41_REQUEST_LOG` | `TENSORFOLD_REQUEST_LOG` |
   | `TF_DSV41_DRAIN_S` | `TF_DRAIN_S` |
   | `TF_DSV41_SSE_KEEPALIVE_S` | `TF_SSE_KEEPALIVE_S` |
   | `TF_DSV41_TOOL_GRAMMAR` | `TENSORFOLD_TOOL_GRAMMAR` |
   | `TF_DSV41_PLAN_LINK` / `_PIN` / `_TIMEOUT` | `TF_TP_PLAN_LINK` / `_PIN` / `_TIMEOUT` |
   | `GLM53_TF_ROCE_MAX_KB` | `TF_TP_MAILBOX_MAX_KB` |

   Diagnose with the launcher's own dry run (`--dry-run` / `--effective-profile`) rather than
   reading the wrapper's one-line summary.

4. **First decode measurement is a lie.** Graph capture makes the first call look like ~19 tok/s.
   Steady state was 45–55 in the same session. Always discard the first call.

5. **Prefix cache flatters concurrency benchmarks.** Identical prompts across concurrent requests
   hit the cache and produce a fake 2.7× scaling curve. Use distinct prompts per stream.

6. **`PoolDoesNotFit` guards are pessimistic.** `MemAvailable` as the kernel reports it is not what
   the engine will accept. We run with `FLOOR_GIB=0.05`, `FLOOR_HARD_GIB=0.01`,
   `TF_DSV41_BOOT_MEASURED=0` and let the engine allocate.

7. **Vision flags, and what "native" means here.** `TF_DSV41_IMAGES` accepts exactly `native`
   or `0`; anything else raises `error.InvalidEnvironment`. `TF_DSV41_BIAS_VL` is a **boolean**,
   not a path — an earlier revision of this kit documented it as `/model`, which is wrong;
   `bias_vl` ships inside the pack's `native.safetensors`. And note the shell-side names:
   in `scripts/local.sh` you set **`IMAGES_MODE` / `BIAS_VL`**, which the launcher forwards
   to the `TF_DSV41_IMAGES` / `TF_DSV41_BIAS_VL` container vars — writing the `TF_…` names
   directly into `local.sh` is **silently ignored** (see
   [TEST-REPORT-v146.md](TEST-REPORT-v146.md)). On this engine lineage "native
   vision on CUDA" is delivered by a Python sidecar bridge plus engine patches, not an
   in-engine vision tower — see [Vision measured](#vision-measured); we run it **on** and
   recommend it. Stopping the sidecar container is not sufficient to disable vision — the
   engine keeps the image path compiled in unless the flags change too, and the asset census
   still enumerates image variants.

---

## Proving pack compatibility for free

`safetensors` files begin with a little-endian `u64` header length, then that many bytes of JSON.
**Two HTTP range requests** fetch the entire tensor table — no weight download:

```bash
URL=https://huggingface.co/<repo>/resolve/main/layer-00.safetensors
n=$(curl -sL -r 0-7 "$URL" | python3 -c "import sys,struct;print(struct.unpack('<Q',sys.stdin.buffer.read())[0])")
curl -sL -r "8-$((n+7))" "$URL" -o header.json   # {name: {dtype, shape, data_offsets}}
```

Compare `weight_map` name sets between repos from `model.safetensors.index.json` (~12 MB) for the
whole-pack answer, and headers for dtype/shape. This is what separated *"the card claims it follows
flash17"* from *"it is a byte-identical drop-in for the flash17 loader"* in about two minutes,
against a 204 GB download.

---

## Memory

Budget **~2 GiB of host RAM per +0.5 M pool tokens per rank** — measured, not derived. Our
estimate of 0.9 GiB from the KV-pool byte arithmetic alone was wrong because the session/RAM tier
scales with the pool too. At `POOL_TOKENS=2097152` we land at ~2.7 GiB free per node.

---

## The 8M split configuration (v1.5.2)

The winning profile is
[config/micachi1214-8m-split.env.example](config/micachi1214-8m-split.env.example)
(the v1.5.0 4M step is kept as
[config/micachi1214-4m-split.env.example](config/micachi1214-4m-split.env.example)).
Changes from the base profile:

| knob | base | 8M split |
|---|---|---|
| `POOL_TOKENS` | 2,097,152 | **8,388,608** |
| `KV_SPLIT` | 0 (replicated) | **1** (split) |
| `SLOTS` | 4 | **8** |
| `SERVE_DIP_GIB` | *derived 2.0* | **0.05** |
| `PF_WS_FLOOR_GIB` | *derived 3.0* | **0.05** |
| `GRAPH_FLOOR_GIB` | *derived 3.5* | **0.05** |
| `ENGINE_NCCL_TRIM` | — | **1** |

**Why split matters.** A replicated pool costs 1,790 B/token; a split pool costs 1,060 B/token
(`kv/split.zig`: each rank sends its owned selected comp rows, one all-gather, bit-equal to
replicated). An 8M split pool is **8.28 GiB/rank** — the v1.5.2 memory reclaim (~3.5–5.2 GiB
per Spark) paid for the jump from 4M.

**The three derived guards are the trap.** `config.sh` computes
`PF_WS_FLOOR_GIB = max(FLOOR_HARD_GIB, 3.0)` and `GRAPH_FLOOR_GIB = max(3.5, …)`, and
`SERVE_DIP_GIB` defaults to 2.0 — so a low `FLOOR_HARD_GIB` never reaches them. Left at their
defaults they refuse a 4M pool outright. Set all three explicitly to 0.05.

**Measured** (image `tensorfold-dsv41:dsv41-mul1-tp2-dcb0d15f0d2e`): tg 63.11 / 88.87 /
119.17 / 145.36 t/s aggregate at c1 / c2 / c4 / c8; pp8192/tg1024 @ c1 2,347.59 tok/s
prefill / 76.99 tok/s decode; MemAvailable after boot head 2.92 GiB, worker 2.95 GiB.

**`KV_SPLIT` changes the AOT needs** (`comp_pages = pages/2 + 2`), so run `prepare.sh` after
switching to this config.

**Spill off.** `SESSION_DISK=0` omits `TF_DSV41_SESSION_DISK`, so the engine opens no NVMe
session tier and an evicted RAM entry is dropped instead of parked. The RAM tier
(`SESSION_RAM_MIB=256`) still caches. With an 8M pool the disk tier buys little and fills
with many states of one conversation — the oldest, the one worth keeping, is trimmed first.
Same shape as sushi `--prefix-cache-disk 0|off`.

---

## The custom SSD spill service (patch `9007`)

The native session disk tier is write-through-on-eviction with LRU trim. Measured on our
box before we replaced it: **395 entries, 127.7 GiB charged of a 128 GiB budget, 250 GiB
written lifetime** — and still a 400k-token session re-prefilled after two hours, because
the entry you want back is always the oldest and the oldest is what LRU trims first.
`SESSION_DELTA=1` and `SESSION_DISK_MIN=8192` did not change it: the churn is
**entry-count driven, not byte driven**.

So we built our own tier on the `main-0rand-custom` branch. The design is Jay Leaton's
`sessdisk.py` from the GLM/V4.1 Zig stack, ported into the native Zig session store.

**The one idea that matters: mirror, don't evict.** `Store.persist(id)` writes a published
entry to NVMe *without* leaving RAM and without counting an eviction. A later eviction of an
already-mirrored entry takes the existing fast path and writes nothing. On top of that:
highwater pre-park past 70 % of the RAM budget, a `min_free` floor before every write,
`keep_builds` pruning of stale compat namespaces, and a **clean-shutdown flush** (the
native tier had `parkAll` but only a test ever called it).

Measured live (image `…tp2-d54d8a739103`, 124 patches — the v1.5.2 + 9007 build; the
v1.6.1 build `…tp2-7bc1131d96d3` (141 patches) was live 2026-12-24, superseded on
2026-12-25 by `…tp2-b725e65a01c7` (142 patches, +0148) — boot 145 s,
4.6/4.8 GiB head/worker, spill persist-on-keep verified, `session_evictions_total=0`):

| | |
|---|---|
| persist-on-keep | 1 entry mirrored, `session_evictions_total` **0** — it stayed in RAM |
| RAM resume | **0.6 s** vs 6.4 s cold prefill (18k tokens) |
| after a full restart | `reconciled 7 saved conversations from NVMe` |
| NVMe resume | **0.5 s per turn**, 3 resumes, 96,952,320 bytes loaded, **0 re-writes** |

Sample config: [config/micachi1214-spill-service.env.example](config/micachi1214-spill-service.env.example).
Full evidence and the paths we did **not** exercise: [TEST-REPORT-spill-9007.md](TEST-REPORT-spill-9007.md).

### How we got to `SESSION_RAM_MIB=2048` — the number that was actually wrong

We spent a day chasing the disk tier before noticing the RAM tier. The complaint was
concrete: **a 400k-token session, ten minutes old, re-prefilled from zero.** The obvious
suspect was the spill tier, and we tried its two knobs in turn — `SESSION_DELTA=1` (write
each turn as a delta on the previous file) and `SESSION_DISK_MIN=8192` (stop parking short
states). Neither helped. Delta reduces bytes per write; the churn is **entry-count
driven**, so it changed nothing that mattered.

Then we read the metrics instead of the code, and the picture inverted:

```
kv_pool_capacity_tokens    8,388,608
kv_pool_promised_tokens      525,056   ← 6.3 % used — the pool is 94 % EMPTY

session_bounded_bytes    263,750,256   ← 251.5 MiB of a 256 MiB budget — 98 % FULL
session_ram_entries               21
session_evictions_total          217
```

**The 8M KV pool is not the session cache.** The session cache is `SESSION_RAM_MIB` — the
budget for the bounded snapshots, ~12.5 MiB each. At the stock 256 MiB it holds **~21
entries**, and a 400k-token conversation is one of them. 217 evictions in one boot is not
the disk tier misbehaving; it is a 21-slot cache thrashing under any real load, and every
one of those evictions is a full write to NVMe.

The history explains how we missed it. We grew the pool 2M → 4M → 8M across three releases
chasing concurrency, and **`SESSION_RAM_MIB` stayed at its 256 MiB default the whole
time.** The pool grew 4× and the session tier didn't grow at all. That, not the split
cache, is the regression we were feeling — `KV_SPLIT=1` halved the per-token cost
(1,790 → 1,060 B/token) and is strictly a win.

So the fix is a reallocation, not a new feature. The pool at 8M was 94 % idle, so we cut it
to `POOL_TOKENS=6230016` (~6.28 GiB/rank — still more than the session entries' KV pages
plus the active streams need) and moved the freed memory into the tier:

| | stock | this profile |
|---|---:|---:|
| `SESSION_RAM_MIB` | 256 | **2048** |
| session entries held | ~21 | **~160** |
| `POOL_TOKENS` | 8,388,608 | **6,230,016** |
| headroom after boot | ~1.5 GiB | **~5.0 GiB** |

**Both numbers went up.** The tier got 8× bigger *and* the box gained ~3.5 GiB of headroom
per Spark, because that memory was sitting in a pool nothing was using. Once the tier can
actually hold your conversations, eviction stops being the normal case — which is also why
`9007`'s mirror is cheap: a mirrored entry that later gets evicted is touched, not
rewritten.

**If a session re-prefills on this stack, check `session_bounded_bytes` against
`SESSION_RAM_MIB` before you touch anything disk-related.** A full RAM tier evicts; an
empty pool doesn't care.

**The two stacks cannot run at the same time** — same container name, same port, same
weights, assets and sessions dir. The only isolation is `STATE_DIR`. A swap is
`./stop.sh` → wait ~60 s (the `AddressInUse` race) → `./start.sh` in the other repo.

---

## Upgrading to v1.5.2

v1.5.2 is the release the 8M split profile runs on. What changed from v1.5.0:

- **123 patches** — 117 upstream (`0001`–`0118`, the `0089` gap is real) + our telemetry layer
  `9001`–`9006`. v1.5.1 adds five upstream patches: `0114` tool_choice none keeps prompt
  tools, `0115` pre-image swap snapshot, `0116` DSML nested markup, `0117` deliver decode
  before finals, `0118` vision image read deadline.
- **v1.5.2 memory reclaim defaults** (zero rebuild): `ENGINE_NCCL_TRIM=1` (128 → 8 NET/IB
  connections, ~1.13 GiB shmem), `ENGINE_MALLOC_TUNING=1` (~1.4 GiB boot heap), `ARENA=pack`,
  `EX_STACKS=1` (0.55 GiB GPU RAM), `STREAM_LAZY=1` (256 MiB scratch). Measured on our box:
  **+3.75 / +4.39 GiB** per Spark.
- **Vision (#284)**: streams vision weights into GPU params and drops shard page cache;
  `VISION_IDLE_UNLOAD_S=60` default on worker, `VISION_PRELOAD=0` when nonzero.
- **The env rule tuple held** at `{125, 76, 45, 56}`.
- Merge commit `7dda887` (parents `f77a239` + `f8a3630`), image
  `tensorfold-dsv41:dsv41-mul1-tp2-dcb0d15f0d2e`.
- Full report: [TEST-REPORT-v152.md](TEST-REPORT-v152.md).

---

## Upgrading to v1.6.1

v1.6.1 is the release the custom spill branch (`main-0rand-custom`) runs on. What changed
from v1.5.2:

- **141 patches** — 134 upstream (`0001`–`0135`, the `0089` gap is real) + our telemetry/spill
  layer `9001`–`9007`. v1.6.0 adds `0119`–`0133` (24 community PRs + 4× Spark ports);
  v1.6.1 adds `0134` CUDA graph capture resilience and `0135` prompt-window prefetch join.
- **Env rule tuple moved** `{126, 78, 48, 56}` → **`{133, 78, 48, 57}`** (upstream base
  `{132, 75, 45, 55}`).
- **New knobs:** `TEMPERATURE`/`TOP_P`/`TOP_K`/`MIN_P`, `TOOL_GRAMMAR`, `PREPARED_ONLY`/
  `PREPARED_KEY`, `VISION_ADAPTIVE_TOKENS`, `VISION_ON_WORKER=auto` with
  `VISION_AUTO_MARGIN_GIB=1.0`, `SESSION_DISK=0` RAM-only toggle.
- **Build:** multi-stage BuildKit `zig/Dockerfile` (cached rebuilds), `safetensors
  backend="pread"`, parallel rank AOT checks.
- **Merge commit `2d5d61c`** (parents `44adddd` + `1035d44`), image
  `tensorfold-dsv41:dsv41-mul1-tp2-7bc1131d96d3` (141/141 patches, 0 rejects; AOT census
  158,753 prefill / 205,470 image programs; boot 145 s; memory 4.6/4.8 GiB head/worker).
- **Census gate:** `DRY_RUN=1 ./start.sh` → `Ready:`; no-config-change restart → `Ready:`;
  fingerprint stable across three evaluations.
- **Spill tier verified live:** persist-on-keep mirrors to NVMe with
  `session_evictions_total=0`; entries below `SESSION_DISK_MIN=8192` refused.
- **Caveat:** `./start.sh restart` hits the known rank-1 `AddressInUse` race (no cooldown
  in the restart path) — use `stop.sh` → `sleep 60` → `./start.sh`.
- Full report: [TEST-REPORT-v161.md](TEST-REPORT-v161.md).

---

## Patch 0148 — keep device-drafted rounds with `top_k` (2026-12-25)

Upstream [PR #334](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/334) and independent [issue #335](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/335) found a stale condition left behind by patch `0131`: `tryLaunch` started device "full" draft rounds for `top_k` 1–64, but `takeDevice` still required `top_k == 0` (from `0047`). Every such round was dropped and launched a second time. Our `scripts/local.sh` sets `--top-k 20` by default, so every request paid ~10% decode tax.

We took only PR #334's final commit (patch `0148`, 75 lines), not its bundled `SESSION_REWIND` (#316 / `0138`). Pre-image blob hashes matched our tree byte-for-byte (`8ccca80c`, `2181ac5e`); 142/142 patches applied with 0 rejects. Host `test-dsv41-device-host` emitted binary: **361 passed, 1 skipped, 0 failed** (360 before; new regression test OK).

Live fixed-seed A/B (`seed=42`, 600 tokens, thinking off, `top_k=65` unaffected control because our server defaults to `top_k=20`):

| Case | Before (`7bc1131d96d3`) | After (`b725e65a01c7`) | Change |
| --- | --: | --: | --: |
| prose `top_k=20` (2 reps) | 33.36 ms/round | 30.97 ms/round | **-7.2%** |
| prose `top_k=65` control (2 reps) | 29.91 ms/round | 30.76 ms/round | +2.8% (boot variance) |
| prose `top_k=1` | 34.61 ms/round | 32.01 ms/round | **-7.5%** |
| prose `top_k=64` | 33.37 ms/round | 30.56 ms/round | **-8.4%** |
| code `top_k=20` | 36.16 ms/round | 33.68 ms/round | **-6.9%** |
| code `top_k=65` control | 33.25 ms/round | 34.04 ms/round | +2.4% (boot variance) |

Within-boot penalty ratio `prose_tk20 / prose_tk65`: **1.115 (+11.5%) → 1.007 (+0.7%)**. All 8 fixed-seed reply hashes (`sha=`) identical before/after. Rank-0 shutdown `slot drafts:` counter: `972 ... started, 87491 unused` → `2367 ... started, 0 unused`. Image `b725e65a01c7` live on Cave; rollback = `git checkout 0404ad0` + `prepare.sh` + `stop.sh` → `sleep 60` → `start.sh` (old image retained). Full report, raw data and caveats: [TEST-REPORT-0148.md](TEST-REPORT-0148.md).

---

## Credits

**Full credits are in [CREDITS.md](CREDITS.md).** In short — this is assembly work, and every hard
part belongs to someone else:

- **The TensorFold team** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold)) — the engine.
  Everything measured here runs on TensorFold; it is what makes a 552B MoE with 1M context decode in
  2×128 GB unified memory. The headline finding of this repo is a statement about engine work.
- **jayleaton** — [deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark):
  the `flash17`/`dsq-1` bit-allocation plan, the Engram packer, and the original 2× Spark serving
  recipe that micachi's pack reproduces exactly.
- **Mia-AiLab** — the [engine lineage](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw)
  that actually delivers the throughput here, plus the prefix-caching and session fixes behind the
  93.8 % cache hit rate.
- **micachi** — the [2.8003 bpw pack](https://huggingface.co/micachi/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw)
  and its [public recipe](https://github.com/micachi/deepseek-v41-flash-1214-exl3-recipe).
- **DeepSeek** — [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT).
- **turboderp** — [exllamav3](https://github.com/turboderp-org/exllamav3), the EXL3 quantizer.

No engine source, weights or quantizations are redistributed here. This repository holds
configuration, a launcher, one diagnostic script, and measurements. Each component keeps its own
license; fetch them from the sources above.

## License

MIT — applies to the scripts and documentation in this repository only.
