# Test report — v1.4.5 recipe build (`d880c8eff2ba`)

Date: 2026-12-18. This is the full per-build test record for the current kit build:
what was run, what passed, what failed, and what is still open. The [README](README.md)
keeps the headline numbers and the methodology lessons; this document is the evidence
behind them, including the defects. A test report that only lists passes is advertising,
not a report.

## Build identity

| item | value |
|---|---|
| Recipe | upstream **v1.4.5** merged; our fork tip `32a8be9`, branch `main-0rand` |
| Image | `tensorfold-dsv41:dsv41-mul1-tp2-d880c8eff2ba` |
| Patch layer | **114 patches** — upstream `0001–0110` plus our telemetry layer `9001–9005`, applied in **lexicographic glob order**, ours last |
| Engine pin | `TF_REF=83b5b7f186570f74066f31454b43f499d54a8628` |
| Engine version reported by `/health` | **1.4.2** |
| Hardware | 2× NVIDIA DGX Spark (GB10, sm_121), 2-rank tensor parallel over RoCE — referred to throughout as **head node** and **worker node** |

> **Read this before filing a version bug.** "v1.4.5" is the **recipe** version — the
> patch series and launcher around the engine. The engine itself is pinned at
> `TF_REF=83b5b7f1…` and `/health` reports `version: 1.4.2`. v1.4.5 is not the engine
> version. This has already caused confusion once; it will cause it again.

---

## 1. Build & boot — PASS

**Measured:**
- Docker build: **802 s** with a cached engine base.
- First full run (asset census + model load): **≈35 min**.
- All **114 patches** applied in sorted glob order, telemetry layer last.
- Negative control on the patch count: the known gap at `0089` was confirmed genuinely
  absent from the upstream series, not miscounted — the count of 114 is 110 upstream
  (minus the gap accounting) + 5 telemetry, verified against the patch directory.

**How to reproduce:** build the image, then count applied patches in the build log:
`docker build … 2>&1 | grep -c '^=> APPLY'`-style, and diff the applied list against
`ls patches/*.patch | sort`.

## 2. Prepared-state / census gate — PASS (headline regression test for this build)

This is the fix for the "census re-runs on every boot" trap documented in the README.

**Measured:**
- First boot after the fingerprint formula changed correctly reported **"would prepare"**.
- After prepare, `DRY_RUN` reports **`Ready:`**.
- **Stop + restart with no config change → `Ready:` again, zero census lines.**
  Restart-to-serving **≈7 min** (engine load 370.6 s) versus **20+ min** on the census path.
- Controls: a tampered prepared-state marker (changed `pool=` field) correctly reports a
  mismatch. The same command printed "would run now" *before* the marker rewrite and
  `Ready:` *after* — the gate is actually reading the marker, not rubber-stamping.
- Vision-on mode: settles in **1 restart**, zero census lines.

**How to reproduce:** boot once (census runs), restart with no config change and confirm
the `Ready:` line and absence of `aot-needs` enumeration; then edit one field in the
marker file and confirm the mismatch path.

## 3. Configuration in effect

Read from the **running container env** (`docker exec <rank> env`), not from files —
files lie, the container does not.

```
VISION=1
TF_DSV41_IMAGES=native
TF_DSV41_BIAS_VL=1
VISION_ON_WORKER=1
VISION_WARMUP=1
VISION_MALLOC_TUNING=1
VISION_EMBED_CACHE_MIB=512
PREFILL_PIECES=1
TF_DSV41_PREFILL_DECODE_ROWS=512
TF_DSV41_POOL_TOKENS=2097152
TF_DSV41_SESSION_MARKS=0
VISION_METRICS_PORT=18952
```

### ⚠️ Gotcha that cost real debugging time

The shell variables you set in `scripts/local.sh` are **`IMAGES_MODE` and `BIAS_VL`**.
`config.sh` forwards them to the `TF_DSV41_IMAGES` / `TF_DSV41_BIAS_VL` **container** env
vars. **Writing `TF_DSV41_IMAGES=…` directly into `local.sh` is silently ignored** — no
warning, no error, the flag just never takes effect. Check the running container env, not
your shell file, when vision behaviour looks wrong.

Also: `TF_DSV41_BIAS_VL` is a **boolean (0/1), not a path** (the README's gotcha #7
repeats this; an earlier revision of this kit documented it as `/model`, which was wrong).

## 4. Throughput — measured, same engine throughout

tg (decode) tokens/s:

| shape | c1 | c2 | c4 |
|---|---:|---:|---:|
| pp2048 / tg512 (mixed) | 70.3 | 86.2 | 107.6 |
| pp1024 / tg1024 (tg-focused) | 65.2 | 90.8 | **117.8** |

**Noise floor: ~4 %.** Two back-to-back runs of the *identical* build differed 1.7–4.4 %
per metric, in the direction of the nominally slower path. Under ~4 %, repeat; don't
interpret.

**Cold vs warm on the same build: 63.2 → 70.3 t/s (+11.2 %)** — a swing that looks exactly
like a regression. Warm up before measuring.

**Methodology (learned the expensive way):**
- Test tg with **short prefill, long generation** — mixed shapes understate tg.
- Test prefill **only at c1** — pp does not scale with concurrency (1,329 → 929 t/s from
  c1 to c4); concurrent pp measures queueing, not the engine.

**How to reproduce:** standard `pp`/`tg` sweep at c1/c2/c4 with distinct prompts per
stream (identical prompts hit the prefix cache and fake scaling), after a warm-up
request, discarding the first call (graph capture reads ~19 t/s).

## 5. Quality — tool-eval-bench `--hardmode`

109 scenarios, seed 42, parallel 4, temp 0.4, 3 trials each side.

| build | trials | score | points | Pass@3 | Pass^3 |
|---|---|---|---|---|---|
| v1.4.1 baseline | 97 / 96 / 94 | **95.7 ± 1.5** | 208.7 ± 3.5 | 97.2 % | 90.8 % |
| v1.4.2 / v1.4.5 | 95 / 94 / 94 | **94.3 ± 0.6** | 206.0 ± 1.0 | 94.5 % | **90.8 %** |

Difference −1.3 pts, **t = −1.41, inside the 2-SEM band [93.8, 97.6] → not a regression.**

- **Pass^3 identical at 90.8 %** — the reliability floor did not move; only the best-case
  ceiling (Pass@3 97.2 → 94.5 %).
- Movement sits **entirely in the two noisiest categories** (Context & State −8.3 pp,
  Safety & Boundaries −6.3 pp); **13 categories were 100 % on both builds**.
- The one safety-critical failure (premature send in a multi-turn email scenario) appears
  in **21 of 25 historical runs** — chronic model behaviour, not version-related.

Caveat carried from the README: n=3 per side cannot separate a small reproducible shift
from luck; the tighter sd (0.6 vs 1.5) is noted. What the evidence *cannot* support is a
capability regression.

**How to reproduce:** `tool-eval-bench --hardmode` with the pinned scenario set,
`--seed 42 --parallel 4 --temperature 0.4`, 3 trials, compare Pass^3 before Pass.

## 6. Vision — the big change this build

**Correctness gate (measured).** `tools/vision_order.py`: **22/22** — single 6/6,
mixed 8/8, similar 8/8, repeated_first 0 — matching upstream's claim. The gate has a
**control that demonstrably fails**: the same harness against a stub returning all-white
answers scored **1/22 and exited 1**. The 22/22 is not a broken test.

**Narrow-question OCR (measured).** On a dense multi-window desktop screenshot:
**7/7 hard sub-targets** at `reasoning_effort: low` + explicit `thinking_budget: 2048`;
6/7 with thinking fully off; 6/7 at medium effort (lost an accent). Included correctly
distinguishing two similar process names, a decimal-comma number, and **correctly
admitting text was occluded rather than inventing it**.

**Video (measured).** 5/5 in all three reasoning modes. All three modes correctly
identified a near-static 30.9 s recording as static — **no scene-change hallucination**
from 32 near-identical frames.

**Negative control (measured).** With no image attached the model refuses ("no image was
provided") rather than producing text. Vision answers are genuine.

**Native vs proxy (measured).** Native and a proxy that detours images to a separate
vision model both scored **10/10 objective correctness** on a 10-image set, but native was
**2–4× faster** (median 1.35 s vs 3.15 s). The proxy stays marginally richer on dense
handwriting and multi-line math. Scope caveat: one operator's 10-image set, not a broad
eval.

### The failure mode worth warning people about

A broad *"transcribe all visible text exactly"* prompt on an image containing
ASCII/braille art produced **16,384 tokens of output, 65 % of them the single character
`│`**, and never delivered the answer. **Deterministic 3/3, and no reasoning budget
prevents it** — this is content verbosity, not over-thinking. **Ask targeted questions
of dense images.**

### `reasoning_effort` does not do what you think on this deployment

**`reasoning_effort: "low"` alone does NOT cap reasoning here.** The server-side
`THINKING_BUDGET_LOW/MEDIUM` default to **0**, so the effort string returns the full
4096-token budget. **An explicit per-request `thinking_budget: N` does cap, and always
takes precedence.** Verified: `effort: high` with no explicit budget used 3,981 reasoning
tokens — per-effort caps do not clip high effort.

**Latency (measured):** thinking off 0.9–1.1 s; low effort 2.0–25.6 s; medium up to 31.4 s.

**How to reproduce:** run `tools/vision_order.py` against the live endpoint, then against
the all-white stub to confirm the control fails; OCR/video sets are per-question JSON
prompts with `thinking_budget` varied explicitly per request.

## 7. Memory — measured

- `VISION_ON_WORKER=1` verified: the sidecar (~927 MiB–1.009 GiB) runs **only on the
  worker node**; no vision container on the head.
- **But the head still grows ~0.8–1.0 GiB with vision on** — that is the engine's own
  image-ingestion path, not the sidecar. Enabling native vision is **not free on the
  head node**.
- Worker `MemAvailable` dropped **6.46 → 3.27 GiB** with vision on — the worker becomes
  the tight node. Budget for that before raising pool sizes.

**How to reproduce:** `docker stats` / `MemAvailable` from `/proc/meminfo` on both nodes,
before and after enabling vision, with the sidecar container name checked on each node.

## 8. Telemetry — measured

- Head `/metrics`: **153 unique metric families** (306 HELP+TYPE lines).
  **Correction: an earlier draft of these docs said "306 families" — that was counting
  comment lines, not families. The number is 153.**
- Follower metrics on port 8101: unauthenticated → **401**; wrong key → **401**; correct
  key → **200** with `tensorfold:rank_info{rank="1",world="2"} 1`.
- Metric names use a **colon** prefix (`tensorfold:`), not an underscore.

**How to reproduce:** `curl -s <head>/metrics | grep -c '^# TYPE'` for the family count;
hit the follower port with no/wrong/right key and check the status codes.

## 9. Engine rule counts — measured with the pinned Zig toolchain

`zig build test-dsv41-env-host`: **{124, 76, 45, 56}**, **31/31 tests, rc=0**, including
a planted-wrong-value control that fails as expected — the harness detects, not just
passes.

## 10. Known defects found this build

1. **Vision sidecar health-ping miscount.** Every engine health *ping* is counted as
   `outcome="internal"` in the sidecar's request counter, so the counter climbs on a
   perfectly healthy sidecar (observed: 165 "internal" = 165 pings, 0 real failures).
   **Do not alert on it as written.** Root cause: the ping path `continue`s inside a
   `try` whose `finally` records the pre-set outcome.
2. **`stop.sh` immediately followed by `start.sh` fails on the worker** with
   `FAIL tf-dsv41 follow: AddressInUse` — rank 1 relaunches before the old engine's
   sockets drain. **Wait ~60 s between stop and start.** With the wait: 3/3 cycles clean.
3. **Dashboard vision panels show nothing** if they read bare metric names — the sidecar
   emits them under the `tensorfold:` prefix.

## 11. Still open

- **Reasoning-mode content corruption on exact short strings.** With thinking **on**,
  asking for `V142 SERVING` returns `V142 SERV\nING`, and `ALPHA BRAVO` returns a
  truncated `ALP\n`. With thinking **off**: byte-exact 3/3. Never A/B'd against an older
  engine, so we do not know when it started. **Consequence: anything parsing exact
  strings out of reasoning-mode output should disable thinking or cap the budget.**

---

*Sanitisation note: this report intentionally uses "head node" / "worker node" and generic
ports. No hostnames, IPs, or absolute paths — this is a public repo.*
