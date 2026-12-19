# Test report — v1.4.6 + patch 9006

Per-build test record for image `tensorfold-dsv41:dsv41-mul1-tp2-e46d37dc61ab`.
Written 2026-12-19. The previous build's record is [TEST-REPORT-v145.md](TEST-REPORT-v145.md)
and is kept as-is; this file does not replace it.

## Build identity

| | |
|---|---|
| Recipe | upstream **v1.4.6** merged, fork tip **`e1bcaff`**, branch `main-0rand` |
| Merge commit | `6a320ce` — true merge, parents `32a8be9` + `fc5cc7f` |
| Image | `tensorfold-dsv41:dsv41-mul1-tp2-e46d37dc61ab` |
| Patch layer | **115 patches** — upstream `0001`–`0110` (the `0089` gap is real) + our telemetry layer `9001`–`9006`, applied in **lexicographic glob order**, ours last |
| Engine pin | `TF_REF=83b5b7f186570f74066f31454b43f499d54a8628` |
| Engine version | `/health` reports **`1.4.2`** |
| Hardware | 2× NVIDIA DGX Spark (GB10, sm_121), 2-rank tensor parallel over RoCE |

**v1.4.6 is the recipe version, not the engine version.** The engine pin did not move, so
`/health` still reports `1.4.2`. This trips people up every release.

**Where the engine lives.** This repository is the write-up — 9 files: config example,
launcher, measurements, test reports. It contains **no engine source and no patches**. The
engine is the fork
[0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks](https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/tree/main-0rand)
(branch `main-0rand`, 279 files, `zig/patches-upstream/`, `scripts/prepare.sh`, `start.sh`,
`tools/`). Clone that first; this repo is what you read alongside it.

## What changed in this build

Two things: upstream v1.4.6, and our patch 9006.

**v1.4.6 is a stability release** — 1,194 insertions across 12 files, **no new patches**
(upstream is still 109, so our layer needed no renumbering). It hardens runtime memory
floors, caches, the vision sidecar, memguard diagnostics and a foreground watchdog. It also
fixes one of the two defects we reported against v1.4.5 (below).

**Patch 9006 fixes the prefill progress bar** — the headline of this build.

## Patch 9006 — the prefill progress bar

**Symptom.** The EngineMetrics prefill bar sat at 0 % for the whole prompt and jumped to
100 % at the end, while the engine's own log correctly reported progress every 30 s.

**Root cause.** The bar reads `/v1/load.prefill_progress` → `fillProgress()` →
`job.stream.fill_at`. `fill_at` is advanced **only** by the steps prefill path, selected
when `opts.steps` is true. `opts.steps` comes from `serve_lanes.stepsFor()` — **called in
exactly one place in the tree: `metal/entry.zig`.** The CUDA serve path never sets it, so
`steps` stays false, `reports_fill` stays false, and `fill_at` is written once in `begin()`
and never moves. The 30-second log line is correct because it reads a **different** source:
the scheduler's piece offsets (`x.end` / `q.n`).

**Fix.** 9006 exports the scheduler source as **new** gauges rather than redefining the
existing ones:

- `prefill_sched_done_tokens` / `prefill_sched_total_tokens` in `/metrics`
- `sched_done_tokens` / `sched_total_tokens` in `/v1/load.prefill_progress`

`prefill_processed_tokens` keeps its existing meaning, so nothing already reading it is
misled. HELP text states these are **scheduled** tokens, not **computed** — they track
closely but are not identical. Aggregated over the foreground workset: no per-request
labels, so no Prometheus series leak. Head-only, where the scheduler lives. Written by the
engine thread in `plan()` every scheduler tick; the read path touches only atomics.

**Verified live on the running build.** One 266,676-token prefill, polling `/v1/load`:

```
t+    32s  sched= 80896 / 266676   fill_at=0 / 266676
t+    52s  sched=132096 / 266676   fill_at=0 / 266676
t+    76s  sched=189440 / 266676   fill_at=0 / 266676
t+   100s  sched=240640 / 266676   fill_at=0 / 266676
t+   112s  sched=265216 / 266676   fill_at=0 / 266676
```

28 distinct `sched_done` values; `fill_at` stayed 0 throughout the same 112 s. Both columns
are the same request at the same moment — that is the bug and the fix side by side.

**The ETA is real, not just non-null.** The dashboard showed `left 169.4K / ETA 59.7s` →
2,837 tok/s, matching the independently reported `prefill_compute 2.8K tok/wall-s`. The
rate the ETA was computed from is the rate the scheduler reports as actual compute.

**EngineMetrics side** (`0rand/EngineMetrics` @ `f2ac3e2`) prefers the scheduler source and
falls back to `fill_at` for engines without the patch. `fill_unknown` — which describes the
`fill_at` path — no longer suppresses a scheduler-driven bar. 3 tests added; negative
control: forcing `use_sched = False` makes 2 of them fail.

## Verification

All read-only against the running stack; no restart, no rebuild, no load.

| check | result |
|---|---|
| `/health` | `status: ok`, `vision: ok`, `version: 1.4.2`, `backend: cuda` |
| 9006 in the running binary | `grep -c prefill_sched_done_tokens` on the engine binary = 1 |
| `/metrics` families | **164** unique `# TYPE` families (v1.4.5: 153) |
| Patch replay on a fresh pin | **115 applied, 0 rejects**, ours last in glob order |
| `zig build test-dsv41-env-host` | **4/4 steps, 31/31**, tuple **{124, 76, 45, 56}**; planted-wrong-value control → rc=1, 30/31, restored → green |
| `zig build test-lane-api-host` | **1183/1185** — both failures in `load_ledger_test.zig`, **pre-existing** (control without 9006: 1181/1183, same 2 failures) |
| `zig build test-dsv41-cuda-host` | **15/15 steps, 685/685** |
| `zig build test-dsv41-state` | 4/4 steps, 5/5 |
| `test_systemd_unit.py` | 6 OK (3 skipped) |
| `test_vision_malloc.py` | 5 OK |
| `tools/vision/test_vision_cache.py` | 8 OK |
| `scripts/test_scripts.py` | **108/108** — see the note below |

**`test_scripts.py` and port 8888.** The suite fails 6 tests unless port 8888 is free. On
this box **SearXNG holds 8888**, not the TensorFold stack. `PORT=18999` does **not** fix it
— the harness builds a closed env dict that drops an outer `PORT`. Hiding only `:8888` from
`ss` gives 108/108. Pristine upstream `fc5cc7f` shows the identical 6 failures, so this is
environmental, not a regression.

**Test counts, stated precisely.** 9006 adds 2 tests to `test-lane-api-host` (1183 → 1185).
Its other new tests live in `kv/sched.zig` and `server/load_metrics_test.zig`, outside that
step's root module — `test-dsv41-state` is 5/5 with and without 9006.

## Defects

### CLOSED — vision sidecar counted health pings as `outcome="internal"`

v1.4.6 fixes it: the ping path changed from `continue` (falling into a `finally` that
recorded the pre-set outcome) to `counted = False; return True` before the `finally`.

**Verified live, not just from the diff.** One real `{"ping": true}` frame was sent to the
sidecar RPC — the launcher's own health protocol, takes no locks, no encoder work. Reply
`{'ok': True}`, counter total **0.0 → 0.0, delta 0**, `outcome="internal"` stayed 0.

### STILL OPEN — `AddressInUse` on stop → start

v1.4.6 does **not** add a drain/settle wait. `stop.sh` immediately followed by `start.sh`
fails on the worker with `FAIL tf-dsv41 follow: AddressInUse` — rank 1 relaunches before
the old engine's sockets drain. **Wait ~60 s between stop and start.** With the wait, 3/3
cycles clean.

### STILL OPEN — reasoning-mode content corruption

On exact short strings with thinking on: asking for `V142 SERVING` returns `V142 SERV\nING`
and `ALPHA BRAVO` returns a truncated `ALP\n`; with thinking off it is byte-exact 3/3.
Never A/B'd against an older engine. Anything parsing exact strings out of reasoning-mode
output should disable thinking or cap the budget.

### Minor — `test_sushi.py` in EngineMetrics

Fails with `ModuleNotFoundError: No module named 'engines'` — it imports without inserting
the repo root on `sys.path`, which its sibling tests do. Pre-existing, unrelated to this
build.

## Numbers from v1.4.5 — NOT re-measured on this build

**Read this before quoting any throughput or quality figure.**

Throughput (70.3 / 86.2 / 107.6 mixed; 65.2 / 90.8 / 117.8 tg-focused) and TEB quality
(94.3 ± 0.6) are **measured on v1.4.5 / `d880c8eff2ba`** and were **not re-measured on this
build**. v1.4.6 changes runtime memory floors and caches — the running container env now
carries `TF_DSV41_GRAPHS_MAX=24`, `TF_DSV41_PROGRAMS_MAX=64`, `TF_DSV41_GRAPH_FLOOR_GIB=3.5`
and `TF_DSV41_PF_WS_FLOOR_GIB=3.0`, none of which appear in the v1.4.5 configuration block —
plus memguard and a foreground watchdog. **Treat those figures as unverified for
`e46d37dc61ab`** until re-measured.

The v1.4.5 report's methodology sections (noise floor ~4 %, warm before measuring, test tg
with short prefill, test prefill only at concurrency 1) still hold — they are statements
about the rig, not about a build.

## How to reproduce

```bash
git clone -b main-0rand https://github.com/0rand/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh    # edit WORKER, FABRIC_PEER, MODEL_DIR
./scripts/prepare.sh                            # builds the image, 115 patches, 0 rejects
./start.sh
```

Then, from this kit, `./scripts/run-stack.sh start`.

Check the prefill gauge on a long prompt:

```bash
curl -s http://<head>:8100/v1/load | python3 -c \
  "import json,sys; print(json.load(sys.stdin)['prefill_progress'])"
```

`sched_done_tokens` should climb during the prefill; `processed_tokens` may stay 0 — that is
the frozen `fill_at` path, and the reason 9006 exists.
