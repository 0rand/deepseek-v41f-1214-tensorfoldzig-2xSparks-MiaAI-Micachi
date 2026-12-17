# DeepSeek-V4.1-Flash-1214 · TensorFold · 2× DGX Spark (GB10) · Mia engine + micachi pack

A **working, measured recipe** for serving `deepseek-ai/DeepSeek-V4.1-Flash-1214` across two
NVIDIA DGX Spark units (GB10, 128 GB unified memory each) at `TP=2` over RoCE.

This is not a fork of anyone's engine. It is the **configuration, launcher and set of
measurements** that survived a long night of testing four different 1214 quantizations against
two engine lineages — written down so you don't have to repeat it.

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

**Warm the engine before measuring.** A run taken immediately after a cold start read 63.2 t/s
where the same build warmed up read 70.3 — an 11 % swing that looked exactly like a regression.

---

## Prerequisites

- 2× NVIDIA DGX Spark (GB10, 128 GB), aarch64
- RoCEv2 interconnect between them (we used 200 Gb/s ConnectX-7; two HCAs per node)
- ~410 GB free NVMe per node: 204 GB pack + 198 GB packed Engram tables
- Docker, and the TensorFold serving image from your chosen engine lineage
- ~10 minutes of patience: weight load is ~99 GiB per rank

## Setup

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

```bash
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  model.safetensors.index.json --local-dir ./engram-src
python scripts/pack_engram.py …   # from your engine lineage's repo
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

7. **Vision is engine-dependent, and we run it off.** One lineage needs a separate Python ViT
   sidecar container (CUDA vision was Metal-only at that revision); the other serves images
   **natively** via `TF_DSV41_IMAGES=native` + `TF_DSV41_BIAS_VL=1`, because `bias_vl` ships
   inside `native.safetensors`. `TF_DSV41_BIAS_VL` is a **boolean**, not a path — an earlier
   revision of this kit documented it as `/model`, which is wrong. `TF_DSV41_IMAGES` accepts
   exactly `native` or `0`; anything else raises `error.InvalidEnvironment`. We run `0`: the
   sidecar was slow and its caching unreliable, so images route through a separate vision model
   behind a proxy. Stopping the sidecar container is not sufficient — the engine keeps the image
   path compiled in unless the flags change too, and the asset census still enumerates image
   variants.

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
